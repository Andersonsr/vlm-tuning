from typing import Any
import numpy as np
import torch
import clip
import os
from PIL import Image, ImageFile
import lightning as L
from torch.optim import AdamW, Adam
from torch.optim.lr_scheduler import LambdaLR
from omegaconf import OmegaConf
import loratorch 
from model.lora_utils import mark_only_lora_as_trainable
from model.adapter import residual_adapter
from LongCLIP.model import longclip
from lora_utils import mark_only_lora_as_trainable, load_lora, get_list_lora_layers, apply_lora
from loratorch_utils import apply_lora_attn_mlp
from model.GeoRSCLIPpreprocess import get_preprocess
from model.dual_encoder import DualEncoder, TextTokenizer, load_ssl_backbone, pairwise_similarity, pool_queries
import torch, open_clip
from peft import LoraConfig, get_peft_model
from adapter import ResidualProjection
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import random
import math
import copy


GEO_INDICES = {0: 'classification', 1: 'composition', 2: 'texture', 3: 'porosity', 4:'diagenesis'}

# train.optimizer, defaults of OpenCLIP's training (open_clip_train): AdamW with decoupled weight decay 0.2 (not on
# biases, gains/norms or other 1-d parameters, nor the temperature), betas (0.9, 0.98), eps 1e-6, linear warm-up of
# 10000 steps, then cosine decay to 0; no gradient clipping
OPTIMIZER_DEFAULTS = {
    'name': 'adamw',  # adamw, or adam (weight decay added to the gradient, L2)
    'weight_decay': 0.2,
    'betas': [0.9, 0.98],
    'eps': 1.0e-6,
    'schedule': 'cosine',  # cosine (after the warm-up) or constant
    'warmup': 0.05,  # fraction of the training steps when < 1, or warm-up steps
    'min_lr_ratio': 0.0,  # cosine decays to min_lr_ratio * learning rate
    'head_lr': None,  # learning rate of new heads (DualEncoder heads, DINOtxt vision head, adapters); null: learning_rate
    'grad_clip': None,  # gradient norm clipping (trainer gradient_clip_val); null: none
}


def no_weight_decay(name, param):
    # as OpenCLIP: biases, gains and norm weights (1-d), the temperature and the sigmoid bias
    return param.ndim < 2 or 'bias' in name or 'logit_' in name


def is_head(name):
    # parameters of new heads (trained from scratch), which head_lr applies to; LoRA adapters are not heads
    return 'lora_' not in name and any(m in name for m in ('vision_head.', 'text_head.', '.head.', 'adapter.'))


def lr_factor(step, warmup, total, schedule, min_lr_ratio):
    """Learning rate multiplier at an optimizer step: linear warm-up (OpenCLIP: (step + 1) / warmup), then constant or
    cosine decay from 1 to min_lr_ratio at the last step."""
    if step < warmup:
        return (step + 1) / warmup
    if schedule == 'constant':
        return 1.0
    progress = min((step - warmup) / max(1, total - warmup), 1.0)
    return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ImageFile.LOAD_TRUNCATED_IMAGES = True

def resize_transform(image, image_size: int = 224, patch_size: int = 16,) -> torch.Tensor:
    # image may be a PIL image or a [C, H, W] float tensor in [0, 1]
    is_tensor = isinstance(image, torch.Tensor)
    if is_tensor:
        h, w = image.shape[-2:]
    else:
        w, h = image.size
    h_patches = int(image_size / patch_size)
    w_patches = int((w * image_size) / (h * patch_size))
    image_resized = TF.resize(image, (h_patches * patch_size, w_patches * patch_size))
    if not is_tensor:
        image_resized = TF.to_tensor(image_resized)
    return TF.normalize(image_resized, mean=IMAGENET_MEAN, std=IMAGENET_STD)


# Augmentations adapted from https://github.com/rafaelrubo/lithofaciesclassification
# (Rubo et al., 2022, "Carbonate lithofacies classification in optical microscopy").
# Geometric: random shift of the crop window, horizontal flip and rotations restricted to multiples of 90
#            degrees, so no interpolation is needed (the repo's free rotation, zoom and shear are left out).
# Spectral:  ImageJ macro (NLM denoising, histogram equalization, contrast stretching, sharpen,
#            dichromacy, color casting, vignette) plus Keras brightness_range=[0.6, 1.0].

ROTATIONS = [None, Image.Transpose.ROTATE_90, None, Image.Transpose.ROTATE_180, None, Image.Transpose.ROTATE_270]


def geometric_augment(image: Image) -> Image:
    """Random horizontal flip and rotation by 0, 90, 180 or 270 degrees (lossless pixel transposes).

    Together they cover all 8 rotations/reflections of the square crop, vertical flips included.
    """
    # 50% de chance de flip horizontal
    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    rotation = random.choice(ROTATIONS)
    return image if rotation is None else image.transpose(rotation)


def _stretch(x: torch.Tensor, saturated: float = 0.3) -> torch.Tensor:
    # ImageJ "Enhance Contrast" (saturated=0.3): saturate saturated% of pixels, split between both tails.
    # thresholds from the 8-bit histogram, like ImageJ (much faster than torch.quantile)
    cdf = torch.bincount((x * 255).round().long().flatten(), minlength=256).cumsum(0)
    q = saturated / 200.0 * cdf[-1]
    lo = (cdf > q).nonzero()[0, 0] / 255
    hi = (cdf >= cdf[-1] - q).nonzero()[0, 0] / 255
    return ((x - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)


def _equalize(x: torch.Tensor) -> torch.Tensor:
    return TF.equalize((x * 255).round().to(torch.uint8)).float() / 255


def _sharpen(x: torch.Tensor) -> torch.Tensor:
    # ImageJ Process > Sharpen kernel
    kernel = torch.tensor([[-1., -1., -1.], [-1., 12., -1.], [-1., -1., -1.]]) / 4
    kernel = kernel.to(x).expand(x.shape[0], 1, 3, 3)
    out = F.conv2d(F.pad(x.unsqueeze(0), (1, 1, 1, 1), mode='replicate'), kernel, groups=x.shape[0])
    return out.squeeze(0).clamp(0, 1)


# Machado et al. (2009) dichromacy simulation matrices (severity 1.0), applied in linear RGB
DEUTERANOPE = torch.tensor([
    [0.367322, 0.860646, -0.227968],
    [0.280085, 0.672501, 0.047413],
    [-0.011820, 0.042940, 0.968881],
])
TRITANOPE = torch.tensor([
    [1.255528, -0.076749, -0.178779],
    [-0.078411, 0.930809, 0.147602],
    [0.004733, 0.691367, 0.303900],
])


def _dichromacy(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    linear = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    linear = torch.einsum('ij,jhw->ihw', matrix.to(x), linear).clamp(0, 1)
    return torch.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def _color_cast(x: torch.Tensor, keep: int) -> torch.Tensor:
    # stretch every channel except `keep`, so the image is cast towards that channel (0=R, 1=G, 2=B)
    out = x.clone()
    for c in range(3):
        if c != keep:
            out[c] = _stretch(x[c])
    return out


def _vignette(x: torch.Tensor) -> torch.Tensor:
    # radial shading, approximating the BaSiC flat-field profile used in the ImageJ macro
    _, h, w = x.shape
    strength = random.uniform(0.2, 0.5)
    cy = h / 2 + random.uniform(-0.1, 0.1) * h
    cx = w / 2 + random.uniform(-0.1, 0.1) * w
    ys = torch.arange(h, dtype=x.dtype).view(-1, 1)
    xs = torch.arange(w, dtype=x.dtype).view(1, -1)
    r2 = ((ys - cy) / (h / 2)) ** 2 + ((xs - cx) / (w / 2)) ** 2
    return (x * (1 - strength * r2 / r2.max())).clamp(0, 1)


def _brightness(x: torch.Tensor) -> torch.Tensor:
    return (x * random.uniform(0.6, 1.0)).clamp(0, 1)


_NLM_WARNED = False


def _nlm(x: torch.Tensor, sigma: float = 15.0, search_window: int = 11) -> torch.Tensor:
    # ImageJ "Non-local Means Denoising" (sigma=15); needs opencv, skipped if unavailable.
    # search_window=11 instead of opencv's default 21: ~3.5x faster, slightly weaker denoising
    global _NLM_WARNED
    try:
        import cv2
    except ImportError:
        if not _NLM_WARNED:
            print('WARNING: opencv not installed, skipping NLM denoising augmentation')
            _NLM_WARNED = True
        return x
    img = (x.permute(1, 2, 0).numpy() * 255).round().astype('uint8')
    img = cv2.fastNlMeansDenoisingColored(img, None, sigma, sigma, 7, search_window)
    return torch.from_numpy(img).permute(2, 0, 1).float() / 255


SPECTRAL_OPS = {
    'equalize': _equalize,
    'stretch': _stretch,
    'sharpen': _sharpen,
    'deuteranope': lambda x: _dichromacy(x, DEUTERANOPE),
    'tritanope': lambda x: _dichromacy(x, TRITANOPE),
    'red_cast': lambda x: _color_cast(x, 0),
    'green_cast': lambda x: _color_cast(x, 1),
    'blue_cast': lambda x: _color_cast(x, 2),
    'vignette': _vignette,
    'brightness': _brightness,
}


def spectral_augment(x: torch.Tensor, p: float = 0.8) -> torch.Tensor:
    """Applies one random spectral op with probability p.

    :param x: [3, H, W] float tensor in [0, 1]
    """
    if random.random() < p:
        x = random.choice(list(SPECTRAL_OPS.values()))(x)
    return x


def crop_transform(
    path: list,
    crop_size: int = 224,
    patch_size: int = 16,
    geometric: bool = False,
    spectral: bool = False,
    nlm: bool = False,
    max_shift: float = 0.2,
    p_nlm: float = 0.1,
    p_spectral: float = 0.8,
) -> torch.Tensor:
    """Center crop of crop_size; augmentations are only applied when requested (training).

    :param geometric: random shift of the crop window (up to max_shift * crop_size), horizontal flip and
        90 degree rotation
    :param spectral: one random spectral op with probability p_spectral, see spectral_augment
    :param nlm: NLM denoising with probability p_nlm, before the spectral op (slow, ~0.15 s per 512px crop)
    """
    image = Image.open(path[0])

    w, h = image.size

    if w < crop_size or h < crop_size:
        raise ValueError(
            f"Image size ({w}, {h}) is smaller than crop size ({crop_size}, {crop_size})"
        )

    center_x = w // 2
    center_y = h // 2

    if geometric:
        max_shift_x = min(
            int(crop_size * max_shift),
            center_x - crop_size // 2,
            w - (center_x + crop_size // 2),
        )

        max_shift_y = min(
            int(crop_size * max_shift),
            center_y - crop_size // 2,
            h - (center_y + crop_size // 2),
        )

        center_x += random.randint(-max_shift_x, max_shift_x)
        center_y += random.randint(-max_shift_y, max_shift_y)

    left = center_x - crop_size // 2
    top = center_y - crop_size // 2
    right = left + crop_size
    bottom = top + crop_size

    cropped_image = image.crop((left, top, right, bottom))

    if geometric:
        cropped_image = geometric_augment(cropped_image)

    if spectral or nlm:
        cropped_image = TF.to_tensor(cropped_image.convert('RGB'))

    if nlm and random.random() < p_nlm:
        cropped_image = _nlm(cropped_image)

    if spectral:
        cropped_image = spectral_augment(cropped_image, p=p_spectral)

    return resize_transform(
        cropped_image,
        image_size=crop_size,
        patch_size=patch_size,
    )



# def crop_transform(path: list, crop_size: int = 224, patch_size: int = 16) -> torch.Tensor:
#     image = Image.open(path[0])
#     center_x = image.width // 2
#     center_y = image.height // 2
#     left = center_x - crop_size // 2
#     top = center_y - crop_size // 2
#     right = center_x + crop_size // 2
#     bottom = center_y + crop_size // 2
#     cropped_image = image.crop((left, top, right, bottom))
#     return resize_transform(cropped_image, image_size=crop_size, patch_size=patch_size)

def get_model(conf):
    split = conf.model.name.split(':')
    modelFam = split[0]
    modelName = split[1]

    if modelFam == 'CLIP':
        model, preprocess = clip.load(modelName, device='cpu')
        tokenize = clip.tokenize
        
    elif modelFam == 'LongCLIP':
        model, preprocess = longclip.load(f"{os.environ['CLUSTER_HOME']}/.cache/long-clip/{modelName}.pt", device='cpu')
        tokenize = longclip.tokenize

    elif modelFam == 'RemoteCLIP':      
        model, _, preprocess = open_clip.create_model_and_transforms(modelName)
        tokenize = open_clip.get_tokenizer(modelName)
        ckpt = torch.load(f"{os.environ['CLUSTER_HOME']}/.cache/remote-clip/RemoteCLIP-{modelName}.pt", map_location="cpu")
        model.load_state_dict(ckpt)
    
    elif modelFam == 'GeoRSCLIP':
        model, _, _ = open_clip.create_model_and_transforms(modelName, pretrained="openai")
        tokenize = open_clip.get_tokenizer(modelName)
        checkpoint = torch.load(f"{os.environ['CLUSTER_HOME']}/.cache/geors-clip/{modelName}.pt", map_location="cpu")
        # print(checkpoint.keys())
        
        msg = model.load_state_dict(checkpoint, strict=False)
        model = model.to("cpu")
        preprocess = get_preprocess(
                image_resolution=224,
        )
        
    elif modelFam == 'OpenCLIP':
        raise NotImplementedError()
    
    elif modelFam == 'DINOtxt':
        weights = f'{os.environ["CLUSTER_HOME"]}/cache/dinov3_vitl16_dinotxt.pth'
        repo = 'facebookresearch/dinov3'
        model, tokenizer = torch.hub.load(repo, 'dinov3_vitl16_dinotxt_tet1280d20h24l', source='github', weights=weights)
        # backbone_weights: a DINOv3 SSL checkpoint whose backbone replaces DINO-TXT's; the pretrained text tower and
        # vision head are kept, to be re-aligned to it (e.g. with --vision_head: head + LoRA on the text tower)
        if conf.model.get('backbone_weights'):
            load_ssl_backbone(model.visual_model.backbone, conf.model.backbone_weights,
                              conf.model.get('backbone_branch', 'teacher'))
        model = DINOwrap(model)
        model.dim = 2048 if conf.model.average_local else 1024
        model.averaga_local = conf.model.average_local
        tokenize = tokenizer.tokenize
        preprocess =  lambda x: resize_transform(x, conf.model.image_size, 16)

    elif modelFam == 'DualEncoder':
        # DINOv3 SSL backbone + HF text encoder (e.g. e5-large) aligned by trainable heads, see model/dual_encoder.py
        model = DualEncoder(conf)
        tokenize = TextTokenizer(conf.model.text.model_id, conf.model.text.get('prefix', ''),
                                 conf.model.text.get('max_length', 512))
        preprocess = lambda x: resize_transform(x, conf.model.image_size, 16)

    else:
        raise ValueError('{} not recognized'.format(modelFam))
    
    return model, preprocess, tokenize

def recall_at_k(scores, targets, k):
    """Recall@k averaged over the queries (rows): positives in the top k / positives of the query, queries without
    positives skipped. Same as evaluateModel.retrieval_at_k; torchmetrics' RetrievalRecall is not used because it only
    counts positives with a score above 0, which misses matches with a negative cosine similarity."""
    top = scores.topk(min(k, scores.shape[1]), dim=1).indices
    hits = targets.gather(1, top).sum(1)
    positives = targets.sum(1)
    valid = positives > 0
    return (hits[valid] / positives[valid]).mean()


class ExtraWrap(torch.nn.Module):
    # this is used to have all models with the same module names as CLIP 
    def __init__(self, model):
        super(ExtraWrap, self).__init__()
        self.transformer = model

class DINOwrap(torch.nn.Module):
    def __init__(self, model):
        super(DINOwrap, self).__init__()
        self.logit_scale = torch.nn.Parameter(torch.log(torch.ones(1) * 100.))
        self.transformer = model.text_model
        self.visual = ExtraWrap(model.visual_model)
        self.original_encode_text = model.encode_text
        self.original_encode_image = model.encode_image
        self.dim = 0
        self.averaga_local = None
        

    def encode_image(self, image):
        # cls_tokens, _, patch_tokens = self.visual.transformer.get_class_and_patch_tokens(image)
        x = self.original_encode_image(image)
        if not self.averaga_local:
            x = x[:, :1024]

        return x
    
    def encode_text(self, text):
        x = self.original_encode_text(text)
        if not self.averaga_local:
            x = x[:, :1024]
            
        return x
        
class CLIP(L.LightningModule):
    def __init__(self, conf):
        super(CLIP, self).__init__()
        self.model, self.preprocess, self.tokenize = get_model(conf)
        self.local_loss = conf.train.local_loss if hasattr(conf.train, 'local_loss') else True
        self.multi_val = False
        self.multi_positive = conf.train.multi_positive if hasattr(conf.train, 'multi_positive') else False
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.family = conf.model.name.split(':')[0]
        if self.family == 'DualEncoder':
            self.dim = self.model.dim
        elif self.family != 'DINOtxt':
            self.dim = 512 if conf.model.name.split(':')[1] == 'ViT-B/32' else 768

        if conf.dataset.name == 'geo':
            self.multi_val = True
            self.geo_indices_val = conf.dataset.geo_index_val
        # validation metrics averaged over the fields (on_validation_epoch_end): val_loss, mean_i2t r@k, mean_t2i r@k (names with a space, as older runs)
        self.val_metrics = ['val_loss'] + [f'{d} r@{k}' for d in ('i2t', 't2i') for k in (1, 5, 10)]
        self.val_sums = None
        # optimizer steps skipped because of non-finite gradients (on_before_optimizer_step), kept across resumes
        self.skipped_steps = 0

        self.model.logit_scale = torch.nn.Parameter(
            torch.log(torch.ones(1) * conf.model.temperature),
            requires_grad=conf.model.train_temperature
        )
        
        self.train_temperature = conf.model.train_temperature
        self.cooling = None
        self.lr = conf.train.learning_rate
        self.optim_conf = OmegaConf.merge(OPTIMIZER_DEFAULTS, conf.train.get('optimizer') or {})
        self.lora = conf.model.lora.lib if conf.model.lora.apply else 'none'
        # DualEncoder: the towers are frozen (or LoRA), so only the heads, adapters and temperature are saved
        self.save_lora_only = bool(conf.model.lora.apply) or self.family == 'DualEncoder'
        if self.family == 'DualEncoder':
            self.lora = 'none'  # LoRA (peft) is injected by DualEncoder itself, per tower

        if conf.train.cooling.apply:
            self.cooling = conf.train.cooling.apply
            self.initial_temperature = conf.model.temperature
            self.target_temperature = conf.train.cooling.final_temp
            self.cooling_steps = conf.train.cooling.iterations
            self.step = 0

        if self.family == 'DualEncoder':
            pass  # trainable parameters are set by DualEncoder (heads, and LoRA per conf.model.lora.encoder)

        elif hasattr(conf.model, 'vision_head_only') and conf.model.vision_head_only is True :
            # only works with dinotxt 
            for name, param in self.model.visual.named_parameters():
                if 'transformer.head.' not in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
                    # print('requires grad', name)
                    
            if conf.model.lora.apply:
                # lora will be applied only to the text tower  
                config = LoraConfig(
                    r=conf.model.lora.r, 
                    lora_alpha=conf.model.lora.alpha, 
                    target_modules=["qkv"], 
                    lora_dropout=conf.model.lora.dropout_rate, 
                    bias="none"
                )

                self.model.transformer = get_peft_model(self.model.transformer, config)                


        elif conf.model.lora.apply:
            if conf.model.lora.lib == 'cliplora':
                # print(conf.model.lora.params)
                apply_lora(conf.model.lora, self.model)
                mark_only_lora_as_trainable(self)
                print('LoRA applied!')

            if conf.model.lora.lib == 'peft':
                config = LoraConfig(
                    r=conf.model.lora.r, 
                    lora_alpha=conf.model.lora.alpha, 
                    target_modules=["qkv"], 
                    lora_dropout=conf.model.lora.dropout_rate, 
                    bias="none"
                )

                self.model = get_peft_model(self.model, config)
                # print(self.model)
            
            elif conf.model.lora.lib == 'loratorch':
                self.model = apply_lora_attn_mlp(self.model, conf.model.lora)

        elif conf.model.residual_adapter.apply:
            for param in self.model.parameters():
                param.requires_grad = False

            if conf.model.residual_adapter.target in ['both', 'vision']:
                self.vision_adapter = ResidualProjection(self.dim, conf.model.residual_adapter.bottleneck_reduction, conf.model.residual_adapter.alpha)

            if conf.model.residual_adapter.target in ['both', 'text']:
                self.text_adapter = ResidualProjection(self.dim, conf.model.residual_adapter.bottleneck_reduction, conf.model.residual_adapter.alpha)

            # print(self.model)

        # 'contrastive' (softmax, CLIP), 'siglip' (pairwise sigmoid) or 'clip_refine' (RaFA + HyCD)
        self.loss_type = conf.train.loss if hasattr(conf.train, 'loss') else 'contrastive'
        self.teacher = None
        if self.loss_type == 'clip_refine':
            if self.family == 'DualEncoder':
                raise ValueError('clip_refine distills the pretrained model, the DualEncoder heads are not pretrained')
            refine = conf.train.get('clip_refine') or {}
            self.refine_alpha = refine.get('alpha', 0.5)
            self.refine_temperature = refine.get('temperature', 1.0)
            # HyCD teacher: the pretrained model, frozen (the LoRA adapters start as zero updates, so it is the model
            # before training). Kept out of the module tree: not trained, not saved in checkpoints, moved to the
            # device in training_step
            teacher = copy.deepcopy(self.model).eval()
            for param in teacher.parameters():
                param.requires_grad = False
            object.__setattr__(self, 'teacher', teacher)
        sigmoid_bias = conf.model.sigmoid_bias if hasattr(conf.model, 'sigmoid_bias') else -10.
        train_bias = conf.model.train_bias if hasattr(conf.model, 'train_bias') else False
        self.logit_bias = torch.nn.Parameter(torch.ones(1) * sigmoid_bias, requires_grad=train_bias)

        # checkpoints without the frozen weights (save_lora_only) can only be resumed with a non-strict load
        self.strict_loading = not self.save_lora_only
        self.save_hyperparameters(conf) 


    def prepareImages(self, images: list[Any],) -> torch.Tensor:
        """
        :param images: list of paths to images
        :return: images embeddings
        """
        inputs = []
        for image in images:
            if type(image) == str:
                image = Image.open(image)

            input = self.preprocess(image)
            inputs.append(input)

        return torch.stack(inputs)

    def encode_image(self, image):
        x = self.model.encode_image(image)
        if hasattr(self, 'vision_adapter'):
            x = self.vision_adapter(x)
        return x

    def encode_text(self, text):
        x = self.model.encode_text(text)
        if hasattr(self, 'text_adapter'):
            x = self.text_adapter(x) 
        return x

    def update_temperature(self):
        if self.cooling == 'linear':
            cooling_rate = (self.initial_temperature - self.target_temperature) / self.cooling_steps
            temperature = max(self.initial_temperature - (self.step * cooling_rate), self.target_temperature)

        elif self.cooling == 'step':
            delta = self.initial_temperature - self.target_temperature
            num_steps = max(self.cooling_steps // max(delta // 5, 1), 1)
            cur_step = self.step // num_steps
            temperature = max(self.initial_temperature - (cur_step * 5), self.target_temperature)

        elif self.cooling == 'cosine':
            progress = min(self.step / self.cooling_steps, 1.0)
            temperature = self.target_temperature + 0.5 * (self.initial_temperature - self.target_temperature) * (1 + math.cos(math.pi * progress))

        elif self.cooling == 'log':
            # linear in log space (the logit_scale parameter itself): geometric decay, the same ratio every step,
            # so it falls faster while the scale is high and slower near final_temp than 'linear'
            progress = min(self.step / self.cooling_steps, 1.0)
            temperature = math.exp((1 - progress) * math.log(self.initial_temperature) + progress * math.log(self.target_temperature))

        else:
            raise ValueError(f'Cooling rate {self.cooling} not recognized')

        new_temp = torch.nn.Parameter(torch.log(torch.ones(1) * temperature)) #, requires_grad=self.train_temperature)
        with torch.no_grad():
            self.model.logit_scale.copy_(new_temp)

        self.step += 1

    def forward(self, batch,):
        image_features = self.encode_image(batch['image'])
        text_features = self.encode_text(batch['text'])
        return image_features, text_features
    
    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self.train()
        
        if self.lora == 'cliplora':
            mark_only_lora_as_trainable(self.model)
            self.model.logit_scale.requires_grad = self.train_temperature
        
        elif self.lora == 'loratorch':
            loratorch.mark_only_lora_as_trainable(self.model)
            self.model.logit_scale.requires_grad = self.train_temperature

    def lora_state_dict(self, state_dict=None):
        # keeps only the LoRA weights, any other trainable params (e.g. vision head) and the temperature
        if state_dict is None:
            state_dict = self.state_dict()
        trainable = {name for name, param in self.named_parameters() if param.requires_grad}
        return {k: v for k, v in state_dict.items() if 'lora_' in k or k in trainable or k.endswith('logit_scale') or k.endswith('logit_bias')}

    def on_save_checkpoint(self, checkpoint):
        if self.save_lora_only and 'state_dict' in checkpoint:
            checkpoint['state_dict'] = self.lora_state_dict(checkpoint['state_dict'])
            checkpoint['lora_only'] = True
        if self.cooling is not None:
            checkpoint['cooling_step'] = self.step
        checkpoint['skipped_steps'] = self.skipped_steps

    def on_load_checkpoint(self, checkpoint):
        # resuming (trainLight --resume): continue the temperature schedule where it stopped
        if self.cooling is not None and 'cooling_step' in checkpoint:
            self.step = checkpoint['cooling_step']
        self.skipped_steps = checkpoint.get('skipped_steps', 0)

    def on_after_backward(self):
        if self.lora == 'loratorch':
            loratorch.register_model_param_after_backward(self.model)

    def on_before_optimizer_step(self, optimizer):
        """Logs the gradient norm (before clipping) and skips the step when it is not finite (a nan/inf loss or
        gradient): the gradients are dropped, so the optimizer leaves the weights and its moments unchanged, and
        skipped_steps counts it. With DDP the gradients are already averaged over the GPUs, so every rank takes the
        same decision. DeepSpeed keeps the gradients in its own buffers: no norm or skipping there.
        Also logs the learning rate of this step: learning_rate, and head_learning_rate when train.optimizer.head_lr
        sets another one for the new heads (groups told apart by their peak, 'initial_lr', set by the scheduler)."""
        for group in optimizer.param_groups:
            peak = group.get('initial_lr', group['lr'])
            name = 'learning_rate' if peak == self.lr else 'head_learning_rate'
            self.log(name, float(group['lr']), batch_size=1)
        grads =[p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        if not grads:
            return
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in grads]))
        finite = bool(torch.isfinite(norm))
        if not finite:
            for group in optimizer.param_groups:
                for p in group['params']:
                    p.grad = None
            self.skipped_steps += 1
            print(f'step {self.global_step}: non-finite gradient norm ({norm.item()}), optimizer step skipped '
                  f'({self.skipped_steps} so far)')
        if finite:  # an inf in the plot would hide the scale of the finite norms
            self.log('grad_norm', norm, batch_size=1)
        self.log('skipped_steps', float(self.skipped_steps), batch_size=1)

    def configure_optimizers(self):
        o = self.optim_conf
        if o.name not in ('adamw', 'adam'):
            raise ValueError(f'unknown train.optimizer.name {o.name} (adamw, adam)')
        if o.schedule not in ('cosine', 'constant'):
            raise ValueError(f'unknown train.optimizer.schedule {o.schedule} (cosine, constant)')
        # one group per (learning rate, weight decay)
        groups = {}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            lr = o.head_lr if o.head_lr is not None and is_head(name) else self.lr
            wd = 0.0 if no_weight_decay(name, param) else o.weight_decay
            groups.setdefault((lr, wd), []).append(param)
        param_groups = [{'params': params, 'lr': lr, 'weight_decay': wd} for (lr, wd), params in groups.items()]
        for (lr, wd), params in groups.items():
            print(f'optimizer group: lr {lr} weight decay {wd}: {sum(p.numel() for p in params) / 1e6:.3f}M params')
        optimizer = (AdamW if o.name == 'adamw' else Adam)(param_groups, betas=tuple(o.betas), eps=o.eps)

        total = self.trainer.estimated_stepping_batches
        warmup = int(o.warmup * total) if o.warmup < 1 else int(o.warmup)
        if warmup >= total / 2:
            print(f'WARNING: train.optimizer.warmup is {warmup} of {total} training steps; set a fraction (e.g. 0.05) '
                  'or fewer steps for short runs')
        schedule = LambdaLR(optimizer, lambda step: lr_factor(step, warmup, total, o.schedule, o.min_lr_ratio))
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': schedule, 'interval': 'step'}}

    def on_validation_epoch_start(self):
        if self.multi_val:
            # per field (validation loader): batch-size weighted sums of val_metrics, and the number of samples
            self.val_sums = torch.zeros(len(self.geo_indices_val), len(self.val_metrics), device=self.device)
            self.val_counts = torch.zeros(len(self.geo_indices_val), device=self.device)
            # per field: (image name, labels, image embedding) of this rank's samples, for the label retrieval metrics
            self.val_items = [[] for _ in self.geo_indices_val]

    def log_label_retrieval(self):
        """Image retrieval by labels on the whole validation set of each field, as retrieval/image_retrieval.py: every
        image queries the others, ranked by cosine similarity; exact-label R@1/5/10 and mAP, Jaccard-graded nDCG@10.
        Logged as '<field>_img <metric>' and their mean over the fields 'mean_img <metric>' (e.g. 'mean_img mAP').
        Images without labels of the field ('no info') are left out, as in the retrieval benchmarks."""
        from retrieval.common import METRICS, jaccard_matrix, retrieval_metrics
        means = {m: [] for m in METRICS}
        for i, items in enumerate(self.val_items):
            if self.trainer.world_size > 1:
                gathered = [None] * self.trainer.world_size
                torch.distributed.all_gather_object(gathered, items)
                items = [item for rank in gathered for item in rank]
            # the sampler repeats batches to even out the ranks: each image once
            items = list({name: (labels, x) for name, labels, x in items}.values())
            items = [(labels, x) for labels, x in items if labels != (('no info', True),)]
            if len(items) < 2:
                continue
            label_sets = [{(k, v) for k, vs in labels for v in (vs if isinstance(vs, tuple) else (vs,))}
                          for labels, _ in items]
            keys = [repr(labels) for labels, _ in items]
            embeddings = np.stack([x for _, x in items])
            out = retrieval_metrics(embeddings, keys, jaccard_matrix(label_sets))
            field = GEO_INDICES[self.geo_indices_val[i]]
            for m in METRICS:
                if not np.isnan(out[m]):
                    self.log(f'{field}_img {m}', out[m], sync_dist=False)
                    means[m].append(out[m])
        for m, values in means.items():
            if values:
                self.log(f'mean_img {m}', float(np.mean(values)), sync_dist=False)

    def log_val(self, prefix, dataloader_idx, metric, value, bs):
        self.log(f'{prefix}{metric}', value, sync_dist=True, add_dataloader_idx=False, batch_size=bs)
        if self.multi_val and metric in self.val_metrics:
            self.val_sums[dataloader_idx, self.val_metrics.index(metric)] += value.detach().float() * bs

    def on_validation_epoch_end(self):
        if not self.multi_val or self.val_sums is None:
            return
        self.log_label_retrieval()
        # all ranks' batches, then each field's mean and the mean over the fields (each field weighs the same)
        sums = self.trainer.strategy.reduce(self.val_sums, reduce_op='sum')
        counts = self.trainer.strategy.reduce(self.val_counts, reduce_op='sum')
        seen = counts > 0
        if not seen.any():
            return
        means = (sums[seen] / counts[seen, None]).mean(0)
        for metric, value in zip(self.val_metrics, means):
            self.log(metric if metric == 'val_loss' else f'mean_{metric}', value, sync_dist=False)

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        dataset = ''
        
        if self.multi_val:
            dataset = '{}_'.format(GEO_INDICES[self.geo_indices_val[dataloader_idx]])
        
        with torch.no_grad():
            image_features = self.model.encode_image(batch['image'])
            text_features = self.model.encode_text(batch['tokens'])
            
            
            if hasattr(self, 'vision_adapter'):
                image_features = self.vision_adapter(image_features)

            if hasattr(self, 'text_adapter'):
                text_features = self.text_adapter(text_features)
            
            # normalized features
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            bs = text_features.shape[0]
            # one vector per image for the distances (DualEncoder 'max' pooling gives [n, k, d], one per query)
            pooled_image = pool_queries(image_features)
            if self.multi_val and 'labels' in batch:
                self.val_items[dataloader_idx] += list(zip(batch['image_name'], batch['labels'],
                                                           pooled_image.float().cpu().numpy()))
            image_centroid = pooled_image.mean(dim=0)
            texts_centroid = text_features.mean(dim=0)

            centroid_distance = torch.linalg.norm(image_centroid - texts_centroid)
            pairwise_distance = torch.diagonal(torch.cdist(pooled_image, text_features, p=2)).mean()
            self.log(f'{dataset}centroid distance', centroid_distance, sync_dist=True, add_dataloader_idx=False, batch_size=bs)
            self.log(f'{dataset}pairwise distance', pairwise_distance, sync_dist=True, add_dataloader_idx=False, batch_size=bs)

            logit_scale = self.model.logit_scale.exp()
            logits_per_image = logit_scale.to(image_features.device) * pairwise_similarity(image_features, text_features)
            logits_per_text = logits_per_image.t()

            # cosine similarity as logits
            if self.loss_type == 'siglip':
                labels = batch['class'] if self.multi_positive else torch.arange(bs, device=image_features.device)
                loss = self.siglip_loss(logits_per_image, labels, labels)

            elif not self.multi_positive:
                labels = torch.arange(
                    image_features.shape[0],
                    device=image_features.device,
                    dtype=torch.long,
                )

                loss = (self.loss_fn(logits_per_image, labels) + self.loss_fn(logits_per_text, labels)) / 2

            else:
                labels = batch['class']
                loss_i2t = self.multi_positive_loss(
                    logits_per_image,
                    labels,
                    labels
                )

                loss_t2i = self.multi_positive_loss(
                    logits_per_text,
                    labels,
                    labels
                )

                # Symmetric image-text loss
                loss = (loss_i2t + loss_t2i) / 2

            # per field: <field>_val_loss (geo), else val_loss
            if self.multi_val:
                self.val_counts[dataloader_idx] += bs
            self.log_val(dataset, dataloader_idx, 'val_loss', loss, bs)

            #retrieval
            if not self.multi_positive:
                targets = torch.eye(logits_per_image.shape[0]).to(logits_per_image.device)
            
            else:
                labels = batch['class']
                targets = (
                    labels[:, None] == labels[None, :]
                ).float().to(logits_per_image.device)
                                

            # images as queries, and texts as queries (transposed matrices), measured separately
            for k in [1, 5, 10]:
                self.log_val(dataset, dataloader_idx, f'i2t r@{k}', recall_at_k(logits_per_image, targets, k), bs)
                self.log_val(dataset, dataloader_idx, f't2i r@{k}', recall_at_k(logits_per_text, targets.T, k), bs)

    def multi_positive_loss(self, logits, query_labels, key_labels):
        """
        Multi-positive contrastive loss.

        Every key with the same class as the query is considered positive.

        Args:
            logits:       [N_query, N_key]
            query_labels: [N_query]
            key_labels:   [N_key]
        """

        positive_mask = (
            query_labels[:, None] == key_labels[None, :]
        ).float()
        

        target = positive_mask / positive_mask.sum(
            dim=1, keepdim=True
        ).clamp(min=1.0)

        log_probs = F.log_softmax(logits, dim=-1)

        loss = -(target * log_probs).sum(dim=-1).mean()

        return loss


    def siglip_loss(self, logits, query_labels, key_labels):
        """
        Sigmoid loss (SigLIP, Zhai et al. 2023), every query-key pair is an independent binary classification.

        Pairs with the same label are positives, works for both single and multi positive.

        Args:
            logits:       [N_query, N_key] scaled cosine similarities, without bias
            query_labels: [N_query]
            key_labels:   [N_key]
        """
        signs = (query_labels[:, None] == key_labels[None, :]).float() * 2 - 1
        logits = logits + self.logit_bias
        return -F.logsigmoid(signs * logits).sum() / logits.shape[0]

    def distill_loss(self, logits, teacher_logits, target):
        """
        HyCD (CLIP-Refine, Yamaguchi et al. 2025): KL divergence from the hybrid soft labels, alpha * ground truth +
        (1 - alpha) * teacher softmax, to the student softmax. As the official code: logits are cosine similarities
        divided by the temperature, batchmean reduction and the loss scaled by temperature^2.

        Args:
            logits:         [N_query, N_key] student cosine similarities
            teacher_logits: [N_query, N_key] teacher cosine similarities
            target:         [N_query, N_key] ground truth distribution (rows sum to 1)
        """
        t = self.refine_temperature
        soft_labels = self.refine_alpha * target + (1 - self.refine_alpha) * F.softmax(teacher_logits / t, dim=-1)
        return F.kl_div(F.log_softmax(logits / t, dim=-1), soft_labels, reduction='batchmean') * t ** 2

    def training_step(self, batch, batch_idx):

        if self.cooling is not None:
            self.update_temperature()

        image_features = self.encode_image(batch['image'])
        text_features = self.encode_text(batch['tokens'])

        if hasattr(self, 'vision_adapter'):
            image_features = self.vision_adapter(image_features)

        if hasattr(self, 'text_adapter'):
            text_features = self.text_adapter(text_features)

        # normalize before gathering
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        if self.multi_positive:
            class_labels = batch['class'].to(image_features.device)

        world_size = self.trainer.world_size
        local_bs = image_features.shape[0]
        # print('use local loss?', self.local_loss)

        # need to compute loss on all ranks for local loss, or on rank 0 for global loss
        if world_size > 1:
            # gather features from all ranks without syncing gradients
            gathered_image_features = self.all_gather(
                image_features, sync_grads=not self.local_loss
            )
            gathered_text_features = self.all_gather(
                text_features, sync_grads=not self.local_loss
            )

            if self.multi_positive:
                gathered_class_labels = self.all_gather(class_labels)

            # restore gradients for local features
            if self.local_loss:
                gathered_image_features[self.trainer.global_rank] = image_features
                gathered_text_features[self.trainer.global_rank] = text_features
                # print('inserted features requires grad', gathered_image_features[self.trainer.global_rank].requires_grad)
            
            # [world, b, ...] -> [world * b, ...], image features may be [b, k, d] (one per query)
            all_image_features = gathered_image_features.reshape(-1, *image_features.shape[1:])
            all_text_features = gathered_text_features.reshape(-1, *text_features.shape[1:])

            if self.multi_positive:
                all_class_labels = gathered_class_labels.reshape(-1)

        else:
            # single GPU case, no need to gather features
            all_image_features = image_features
            all_text_features = text_features
            if self.multi_positive:
                all_class_labels = class_labels


        if self.local_loss:
            query_image_features = image_features
            query_text_features = text_features
            if self.multi_positive:
                query_class_labels = class_labels

        else:
            query_image_features = all_image_features
            query_text_features = all_text_features
            if self.multi_positive:
                query_class_labels = all_class_labels

        logit_scale = self.model.logit_scale.exp()
        self.log("temperature", logit_scale, batch_size=local_bs)
        
        similarity_per_image = pairwise_similarity(query_image_features, all_text_features)
        similarity_per_text = pairwise_similarity(all_image_features, query_text_features).T
        logits_per_image = logit_scale * similarity_per_image
        logits_per_text = logit_scale * similarity_per_text

        if self.loss_type == 'clip_refine':
            # RaFA: the image and text features of a pair are pulled towards the same random vector from N(0, I)
            reference = torch.randn_like(image_features)
            loss_rafa = F.mse_loss(image_features, reference) + F.mse_loss(text_features, reference)

            # HyCD: the same pairs as the student (queries against the gathered batch) through the frozen teacher
            if next(self.teacher.parameters()).device != image_features.device:
                self.teacher.to(image_features.device)
            with torch.no_grad():
                teacher_image = self.teacher.encode_image(batch['image'])
                teacher_text = self.teacher.encode_text(batch['tokens'])
                teacher_image = teacher_image / teacher_image.norm(dim=-1, keepdim=True)
                teacher_text = teacher_text / teacher_text.norm(dim=-1, keepdim=True)
                if world_size > 1:
                    all_teacher_image = self.all_gather(teacher_image).reshape(-1, teacher_image.shape[-1])
                    all_teacher_text = self.all_gather(teacher_text).reshape(-1, teacher_text.shape[-1])
                else:
                    all_teacher_image, all_teacher_text = teacher_image, teacher_text
                query_teacher_image = teacher_image if self.local_loss else all_teacher_image
                query_teacher_text = teacher_text if self.local_loss else all_teacher_text
                teacher_per_image = query_teacher_image @ all_teacher_text.T
                teacher_per_text = query_teacher_text @ all_teacher_image.T

            # ground truth: the paired sample, or every sample of the same class (multi positive)
            if self.multi_positive:
                positive = query_class_labels[:, None] == all_class_labels[None, :]
            else:
                key_index = torch.arange(all_image_features.shape[0], device=image_features.device)
                query_index = key_index
                if self.local_loss and world_size > 1:
                    query_index = torch.arange(local_bs, device=image_features.device) + self.trainer.global_rank * local_bs
                positive = query_index[:, None] == key_index[None, :]
            target = positive.float() / positive.sum(dim=1, keepdim=True)

            loss_hycd = (self.distill_loss(similarity_per_image, teacher_per_image, target)
                         + self.distill_loss(similarity_per_text, teacher_per_text, target)) / 2
            loss = loss_rafa + loss_hycd
            self.log("rafa_loss", loss_rafa, sync_dist=True, batch_size=local_bs)
            self.log("hycd_loss", loss_hycd, sync_dist=True, batch_size=local_bs)
            self.log("train_loss", loss, sync_dist=True, batch_size=local_bs, )
            return loss

        if self.loss_type == 'siglip':
            self.log("sigmoid_bias", self.logit_bias, batch_size=local_bs)
            if self.multi_positive:
                query_labels, key_labels = query_class_labels, all_class_labels
            else:
                # sample indices in the gathered batch, positives are the matching pairs
                key_labels = torch.arange(all_image_features.shape[0], device=image_features.device)
                query_labels = key_labels
                if self.local_loss and world_size > 1:
                    query_labels = torch.arange(local_bs, device=image_features.device) + self.trainer.global_rank * local_bs

            loss = (self.siglip_loss(logits_per_image, query_labels, key_labels) + self.siglip_loss(logits_per_text, query_labels, key_labels)) / 2
            self.log("train_loss", loss, sync_dist=True, batch_size=local_bs, )
            return loss

        if not self.multi_positive:
            if self.local_loss:
                # in distributed training with local loss, create labels for the current rank's batch
                labels = torch.arange(
                    local_bs,
                    device=image_features.device,
                    dtype=torch.long,
                ) + self.trainer.global_rank * local_bs

            else:
                # logits are a square matrix, so labels are just the indices
                labels = torch.arange(
                    all_image_features.shape[0],
                    device=image_features.device,
                    dtype=torch.long,
                )

            loss = (self.loss_fn(logits_per_image, labels) + self.loss_fn(logits_per_text, labels)) / 2
            self.log("train_loss", loss, sync_dist=True, batch_size=local_bs, )  

            return loss

        else:
            loss_i2t = self.multi_positive_loss(
                logits_per_image,
                query_class_labels,
                all_class_labels
            )

            loss_t2i = self.multi_positive_loss(
                logits_per_text,
                query_class_labels,
                all_class_labels
            )

            # Symmetric image-text loss
            loss = (loss_i2t + loss_t2i) / 2
            self.log("train_loss", loss, sync_dist=True, batch_size=local_bs, )  
            # print(f'Muti positive loss {loss}')
            return loss

    def learnable_parameters(self):
        learnable = 0
        total = 0
        for param in self.model.parameters():
            total += param.numel()
            if param.requires_grad:
                learnable += param.numel()

        print(f'total params: {total / 1e6:.2f}M,  learnable params: {learnable / 1e6:.2f}M')
        return total, learnable

