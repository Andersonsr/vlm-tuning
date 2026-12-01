"""
Two-stage contrastive training, otherwise the same as trainLight.py (config, options, datasets, checkpoints, resume and
requeue). DINOtxt with peft LoRA, or DualEncoder.

  stage 1: only the projection heads train, the rest of the model is frozen and there is no LoRA.
           train.stage1.epochs epochs at train.stage1.learning_rate (null: train.learning_rate).
           DINOtxt: DINO-TXT's vision head (model.visual.transformer.head) and the text projection
           (model.transformer.head). DualEncoder: its aligner heads (vision_head, text_head; qformer, mlp or linear),
           plus DINO-TXT's vision head when vision.type is dinotxt and vision.train_head is true, as DualEncoder sets.
  stage 2: starts from the best stage 1 heads, adds LoRA (model.lora; DualEncoder: on the towers of lora.encoder) and
           trains the LoRA layers and the heads for train.epochs epochs at train.learning_rate (heads:
           train.optimizer.head_lr, if set). train.stage2.freeze_heads (--stage2_freeze_heads) keeps the heads frozen
           (still saved in the checkpoints; not with deepspeed).

The stage 1 run is saved in <output_dir>/<name>/stage1 (its own config.yaml, checkpoints and wandb run <name>-stage1),
stage 2 in <output_dir>/<name>, so the evaluation scripts read the final model from the run folder as for trainLight.
Its checkpoints hold the LoRA layers and the heads. --resume / --requeue continue the stage that was running: stage 1
is done once stage1/stage1_done.txt exists (it holds the stage 1 checkpoint stage 2 started from).

Usage (same options as trainLight.py, plus --stage1_epochs and --stage1_lr):
    python trainTwoStage.py --config model/configs/geo_default.yaml --name my-run --stage1_epochs 20
"""
import copy
import inspect
import os
import torch
import wandb
import lightning as L
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.strategies import DeepSpeedStrategy
from torch.utils.data import DataLoader, ConcatDataset

import trainLight
from trainLight import build_parser, run_config, resume_checkpoint, newest_checkpoint, is_rank_zero, save_config
from dataset.datasets import CaptionDataset, GeoDataset, GEO_INDICES, DistributedSingleDatasetBatchSampler, share_classes, load_paraphrases
from dataset.cc3m import CC3MDataset
from model.encoders import crop_transform, is_head
from model.createModel import createModel, read_state_dict

# stage 1 entries of the config, and their command line options (trainLight's run_config reads these two dicts)
trainLight.DEFAULTS['train']['stage1'] = {'epochs': 10, 'learning_rate': None}
trainLight.OPTION_KEYS['stage1_epochs'] = 'train.stage1.epochs'
trainLight.OPTION_KEYS['stage1_lr'] = 'train.stage1.learning_rate'
trainLight.DEFAULTS['train']['stage2'] = {'freeze_heads': False}
trainLight.OPTION_KEYS['stage2_freeze_heads'] = 'train.stage2.freeze_heads'


def build_loaders(conf, model):
    """Train and validation loaders, as in trainLight.py."""
    if conf.dataset.name == 'cc3m':
        train_dataset = CC3MDataset(conf.dataset.root, 'train', model.prepareImages, model.tokenize)
        val_dataset = CC3MDataset(conf.dataset.root, 'validation', model.prepareImages, model.tokenize)
        print('train dataset size: {} val dataset size {}'.format(len(train_dataset), len(val_dataset)))

        # the sampler shards the batches over the gpus (use_distributed_sampler=False)
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=DistributedSingleDatasetBatchSampler(
                dataset_lengths=[len(train_dataset)], batch_size=conf.train.batch_size, shuffle=True, drop_last=True),
            collate_fn=train_dataset.collate,
            num_workers=conf.dataset.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_sampler=DistributedSingleDatasetBatchSampler(
                dataset_lengths=[len(val_dataset)], batch_size=conf.train.batch_size, shuffle=False, drop_last=False),
            collate_fn=val_dataset.collate,
            num_workers=conf.dataset.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )
        return train_loader, val_loader

    if conf.dataset.name != 'geo':
        train_dataset = CaptionDataset(conf.dataset.root, conf.dataset.train_annotation, conf.dataset.name,
                                       model.prepareImages, model.tokenize, random=conf.dataset.random)
        val_dataset = CaptionDataset(conf.dataset.root, conf.dataset.val_annotation, conf.dataset.name,
                                     model.prepareImages, model.tokenize, random=False)
        print('train dataset size: {} val dataset size {}'.format(len(train_dataset), len(val_dataset)))
        return train_dataset.get_loader(conf.train.batch_size, True), val_dataset.get_loader(conf.train.batch_size, False)

    train_datasets = []
    geometric_aug = getattr(conf.dataset, 'geometric_aug', False)
    spectral_aug = getattr(conf.dataset, 'spectral_aug', False)
    nlm_aug = getattr(conf.dataset, 'nlm_aug', False)
    p_spectral = getattr(conf.dataset, 'p_spectral', 0.8)
    p_paraphrase = getattr(conf.dataset, 'p_paraphrase', 0.5)
    for idx in conf.dataset.geo_index:
        paraphrases = load_paraphrases(getattr(conf.dataset, 'paraphrases', None), idx)
        train_datasets.append(GeoDataset(
            conf.dataset.root,
            conf.dataset.train_annotation,
            lambda x: crop_transform(x, conf.dataset.resolutions[-1], 16, geometric=geometric_aug, spectral=spectral_aug, nlm=nlm_aug, p_spectral=p_spectral),
            model.tokenize,
            conf.dataset.geo_group,
            idx,
            size=conf.dataset.resolutions[-1],
            randomImage=True,
            larger=True,
            paraphrases=paraphrases,
            p_paraphrase=p_paraphrase,
        ))
        if conf.dataset.multiresolution:
            train_datasets.append(GeoDataset(
                conf.dataset.root,
                conf.dataset.train_annotation,
                lambda x: crop_transform(x, conf.dataset.resolutions[0], 16, geometric=geometric_aug, spectral=spectral_aug, nlm=nlm_aug, p_spectral=p_spectral),
                model.tokenize,
                conf.dataset.geo_group,
                idx,
                size=conf.dataset.resolutions[-1],
                randomImage=True,
                larger=False,
                paraphrases=paraphrases,
                p_paraphrase=p_paraphrase,
            ))

    if len(train_datasets) > 1:
        # each gpu's batch may come from another dataset, the gathered classes must share one numbering
        share_classes(train_datasets)
        train_loader = DataLoader(
            ConcatDataset(train_datasets),
            batch_sampler=DistributedSingleDatasetBatchSampler(
                dataset_lengths=[len(d) for d in train_datasets], batch_size=conf.train.batch_size, shuffle=True, drop_last=True),
            collate_fn=train_datasets[0].collate,
            num_workers=8,
        )
    else:
        train_loader = train_datasets[0].get_loader(conf.train.batch_size, True)

    # one validation loader per field, with both resolutions when multiresolution is on (see trainLight.py)
    val_loader = []
    for idx in conf.dataset.geo_index_val:
        sizes = [(conf.dataset.resolutions[-1], True)]
        if conf.dataset.multiresolution:
            sizes.append((conf.dataset.resolutions[0], False))
        field_datasets = [
            GeoDataset(
                conf.dataset.root,
                conf.dataset.val_annotation,
                lambda x, crop=crop: crop_transform(x, crop, 16),
                model.tokenize,
                conf.dataset.geo_group,
                idx,
                size=conf.dataset.resolutions[-1],
                randomImage=False,
                larger=larger,
            )
            for crop, larger in sizes
        ]
        print('validation {}: {} samples'.format(GEO_INDICES[idx], [len(d) for d in field_datasets]))
        val_loader.append(DataLoader(
            ConcatDataset(field_datasets),
            batch_sampler=DistributedSingleDatasetBatchSampler(
                dataset_lengths=[len(d) for d in field_datasets], batch_size=conf.train.batch_size, shuffle=False, drop_last=False),
            collate_fn=field_datasets[0].collate,
            num_workers=8,
        ))
    return train_loader, val_loader


def stage_config(conf, stage, run_dir):
    """Config of one stage: stage 1 without LoRA, with the stage 1 epochs and learning rate; stage 2 is the run config.
    output_dir is the stage folder."""
    conf = copy.deepcopy(conf)
    if stage == 1:
        conf.model.lora.apply = False
        conf.train.epochs = conf.train.stage1.epochs
        conf.train.learning_rate = conf.train.stage1.learning_rate or conf.train.learning_rate
        conf.output_dir = os.path.join(run_dir, 'stage1')
    else:
        conf.output_dir = run_dir
    return conf


def train_heads_only(model):
    """Stage 1: only the projection heads (and the temperature / sigmoid bias, if they are set to train) keep
    requires_grad; only the trainable weights are saved in the checkpoints. DualEncoder without LoRA already trains
    only its heads (towers frozen) and saves only them."""
    if model.family == 'DualEncoder':
        return
    for name, param in model.named_parameters():
        if 'logit_' not in name:
            param.requires_grad = is_head(name)
    model.save_lora_only = True  # lora_state_dict keeps the trainable weights: the heads
    model.strict_loading = False


def train_heads_too(model):
    """Stage 2: peft froze everything but LoRA, the heads train as well (and so are saved with the LoRA layers).
    DualEncoder keeps its heads trainable with LoRA already."""
    if model.family == 'DualEncoder':
        return
    for name, param in model.named_parameters():
        if is_head(name):
            param.requires_grad = True


def freeze_heads(model):
    """Stage 2 with train.stage2.freeze_heads: the stage 1 heads stay fixed (LoRA layers inside a head still train).
    The checkpoints keep only trainable weights, so the frozen heads are added to them."""
    for name, param in model.named_parameters():
        if is_head(name) and 'lora_' not in name:
            param.requires_grad = False
    base = model.lora_state_dict

    def with_heads(state_dict=None):
        state_dict = model.state_dict() if state_dict is None else state_dict
        return {**base(state_dict), **{k: v for k, v in state_dict.items() if is_head(k)}}
    model.lora_state_dict = with_heads


def canonical(name):
    # parameter name without the peft wrappers: model.base_model.model.x.qkv.base_layer.weight -> model.x.qkv.weight
    # (DualEncoder injects LoRA without the base_model.model wrapper, only .base_layer)
    return name.replace('base_model.model.', '').replace('.base_layer', '')


def load_stage1_heads(model, path):
    """Loads the stage 1 weights (heads, temperature, sigmoid bias) into the stage 2 model, whose names have the peft
    wrappers."""
    names = {canonical(n): n for n in model.state_dict()}
    state = read_state_dict(path)
    unknown = [k for k in state if canonical(k) not in names]
    if unknown:
        raise KeyError(f'stage 1 weights not in the stage 2 model, e.g. {unknown[:5]}')
    model.load_state_dict({names[canonical(k)]: v for k, v in state.items()}, strict=False)
    print(f'loaded {len(state)} tensors from stage 1: {path}')


def print_trainable(model):
    model.learnable_parameters()
    groups = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            key = '.'.join(name.replace('visual.transformer', 'visual').split('.')[:3])
            groups[key] = groups.get(key, 0) + param.numel()
    for name, n in sorted(groups.items(), key=lambda x: -x[1]):
        print(f'{n / 1e6:8.3f}M  {name}')


def set_cooling(conf, model, train_loader):
    # as trainLight: a cooling duration <= 1 is a fraction of the stage's training batches
    if conf.train.cooling.iterations <= 1:
        training_len = (len(train_loader) // conf.train.gpus) * conf.train.epochs
        model.cooling_steps = int(conf.train.cooling.iterations * training_len)
        conf.train.cooling.iterations = int(conf.train.cooling.iterations * training_len)


def make_trainer(conf, wandb_name, wandb_id, strategy):
    wandb_logger = WandbLogger(project="VLM-finetuning", name=wandb_name, id=wandb_id, resume='allow')
    print(f'monitoring metric: {conf.train.monitor}')
    checkpoint_callback = ModelCheckpoint(
        monitor=conf.train.monitor,
        dirpath=conf.output_dir,
        filename="checkpoint-{epoch:02d}",
        save_top_k=1,
        mode="min" if 'loss' in conf.train.monitor else "max",
        save_last=True,
    )
    trainer = L.Trainer(
        max_epochs=conf.train.epochs,
        devices=conf.train.gpus,
        accelerator=conf.train.accelerator,
        num_nodes=conf.train.nnodes,
        logger=wandb_logger,
        use_distributed_sampler=False,
        callbacks=[checkpoint_callback],
        log_every_n_steps=conf.log_interval,
        gradient_clip_val=conf.train.optimizer.grad_clip,
        strategy=strategy,
        default_root_dir=conf.output_dir,  # where the slurm requeue signal handler saves hpc_ckpt_*.ckpt
    )
    return trainer, checkpoint_callback


def saved_config(conf):
    # the saved config loads the stage's own weights, as the evaluation scripts read it
    conf = copy.deepcopy(conf)
    conf.model.load_weights = True
    return conf


def fit(trainer, model, train_loader, val_loader, folder, resume):
    ckpt_path = newest_checkpoint(folder) if resume else None
    if ckpt_path:
        print('resuming from', ckpt_path)
    else:
        print('training from the start')
    # the checkpoints hold the omegaconf config (hyperparameters), which torch's weights_only loading rejects
    fit_kwargs = {'weights_only': False} if ckpt_path and 'weights_only' in inspect.signature(trainer.fit).parameters else {}
    trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path, **fit_kwargs)


if __name__ == '__main__':
    parser = build_parser()
    parser.add_argument('--stage1_epochs', type=int, default=None, help='epochs of stage 1, heads only (train.stage1.epochs)')
    parser.add_argument('--stage1_lr', type=float, default=None, help='learning rate of stage 1 (train.stage1.learning_rate, null: train.learning_rate)')
    parser.add_argument('--stage2_freeze_heads', action='store_true', default=None,
                        help='keep the stage 1 heads frozen in stage 2 (train.stage2.freeze_heads)')
    args = parser.parse_args()

    conf, run_dir, resume = run_config(args)
    family = conf.model.name.split(':')[0]
    if not conf.model.lora.apply:
        raise ValueError('two-stage training adds LoRA in stage 2: set model.lora.apply=true')
    if family == 'DINOtxt' and (conf.model.lora.lib != 'peft' or conf.model.vision_head_only):
        raise ValueError('two-stage training of DINOtxt needs model.lora.lib=peft and model.vision_head_only=false')
    if family not in ('DINOtxt', 'DualEncoder'):
        raise ValueError(f'two-stage training supports DINOtxt and DualEncoder, not {family}')
    if conf.train.stage2.freeze_heads and str(conf.train.strategy).startswith('deepspeed'):
        # deepspeed writes its own checkpoints without the frozen parameters: the frozen heads would be lost
        raise ValueError('train.stage2.freeze_heads does not work with deepspeed: use ddp')
    if resume_checkpoint(args):
        raise ValueError('--resume <checkpoint> is not supported: give the run folder, the stage is found from it')
    print(f"run {conf.name}: {'resumed' if resume else 'new, config ' + args.config}")
    seed_everything(777, workers=True)

    # conf.model.load_weights is what the run starts from (train.init_weights): the pretrained model, or a file
    conf1, conf2 = stage_config(conf, 1, run_dir), stage_config(conf, 2, run_dir)
    os.makedirs(conf1.output_dir, exist_ok=True)
    done_file = os.path.join(conf1.output_dir, 'stage1_done.txt')
    if not resume and (os.path.isfile(done_file) or newest_checkpoint(conf1.output_dir, prune=False)):
        raise FileExistsError(f'{conf1.output_dir} already has a stage 1: use --resume (or --requeue) or another --name')
    train_loader = val_loader = None

    if os.path.isfile(done_file):
        with open(done_file) as f:
            stage1_best = f.read().strip()
        print('stage 1 already done, best checkpoint', stage1_best)
    else:
        print('stage 1: projection heads')
        model = createModel(conf1)
        train_heads_only(model)
        print_trainable(model)
        train_loader, val_loader = build_loaders(conf, model)
        set_cooling(conf1, model, train_loader)
        if is_rank_zero():
            save_config(saved_config(conf1), os.path.join(conf1.output_dir, 'config.yaml'))
            # the run's config, so a requeued job resumes the run (in stage 1 until stage1_done.txt exists)
            save_config(saved_config(conf2), os.path.join(run_dir, 'config.yaml'))
        # deepspeed is not needed for the heads, and its checkpoints would be folders: ddp
        strategy1 = 'auto' if str(conf.train.strategy).startswith('deepspeed') else conf.train.strategy
        trainer, checkpoint_callback = make_trainer(conf1, f'{conf.name}-stage1', f'{conf.wandb_id}-stage1', strategy1)
        fit(trainer, model, train_loader, val_loader, conf1.output_dir, resume)  # resumed: from stage 1's checkpoints
        stage1_best = checkpoint_callback.best_model_path or os.path.join(conf1.output_dir, 'last.ckpt')
        if trainer.is_global_zero:
            with open(done_file, 'w') as f:
                f.write(stage1_best)
            wandb.finish()  # stage 2 logs to its own wandb run
        model.cpu()  # free the gpu for stage 2
        del model, trainer, checkpoint_callback
        torch.cuda.empty_cache()
        resume = False  # stage 2 starts now

    # stage 2: LoRA layers and heads, from the stage 1 heads
    print('stage 2: LoRA + projection heads')
    model = createModel(conf2)
    load_stage1_heads(model, stage1_best)
    if conf.train.stage2.freeze_heads:
        freeze_heads(model)
    else:
        train_heads_too(model)
    print_trainable(model)
    if train_loader is None:
        train_loader, val_loader = build_loaders(conf, model)
    set_cooling(conf2, model, train_loader)
    if is_rank_zero():
        save_config(saved_config(conf2), os.path.join(run_dir, 'config.yaml'))

    strategy2 = conf.train.strategy
    if strategy2 == 'deepspeed_stage_2':
        # deepspeed writes its own shards, so frozen backbone weights must be excluded here
        strategy2 = DeepSpeedStrategy(stage=2, exclude_frozen_parameters=True)
    trainer, _ = make_trainer(conf2, conf.name, conf.wandb_id, strategy2)
    fit(trainer, model, train_loader, val_loader, run_dir, resume)
    trainer.save_checkpoint(os.path.join(run_dir, 'manual_save.ckpt'))
