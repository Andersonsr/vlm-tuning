"""
Paraphrases of the geo captions (text augmentation for GeoDataset, dataset.paraphrases) with a local LLM (vLLM).

Each unique caption of a field is rewritten num_paraphrases times. The LLM gets the caption and the slide's labels of
that field (LABEL_MAP), the labels only to keep the technical terms right: the paraphrase keeps exactly the caption's
information (the GPT-5 captions leave out some labels, e.g. most cements, and turn the porosity estimate into
baixa/media/alta, so writing from the labels would give texts unlike the test captions).

A paraphrase is accepted only if it keeps the caption's label terms and numbers and adds none: the terms of the label
values of the field (accents removed, first 6 letters, so plurals and adjective forms match), minus the generic words
the captions use without them being in their labels (e.g. lamina, estrutura), plus qualitative words (baixa, media,
alta, fraca, nao ...). Rejected or repeated paraphrases are sampled again, up to --rounds times.

Output (json): {"model": ..., "fields": {field: {original caption: [paraphrases]}}}; captions left without any valid
paraphrase are listed with an empty list.

Usage:
    python paraphraseCaptions.py --annotation train.csv --model /path/to/Qwen3-32B --output paraphrases.json
"""
import argparse
import ast
import collections
import json
import os
import re
import unicodedata
import pandas as pd

from dataset.datasets import GEO_INDICES, LABEL_MAP

STOPWORDS = set('a o as os e de do da dos das em no na nos nas com por para entre um uma uns umas ou que se ao aos '
                'pelo pela pelos pelas sem sobre'.split())
# meaning-bearing words the labels do not hold as such (porosity estimate, intensities, negation)
QUALIFIERS = {'baixa', 'baixo', 'media', 'medio', 'alta', 'alto', 'fraca', 'fraco', 'modera', 'intens', 'forte',
              'muito', 'pouco', 'bem', 'mal', 'nao'}

SYSTEM = 'Você é um petrógrafo especialista em rochas carbonáticas e escreve descrições de lâminas delgadas em português.'
PROMPT = """Reescreva a descrição abaixo de outra forma: mude a estrutura e a ordem das frases e o vocabulário não técnico.

Regras:
- Mantenha exatamente as mesmas informações da descrição original, sem acrescentar nem remover nada.
- Mantenha todos os termos técnicos (constituintes, minerais, tipos de poro, classes de tamanho, intensidades, números e porcentagens).
- Os rótulos servem apenas para conferir os termos técnicos: não inclua informações dos rótulos que não estejam na descrição.
- Escreva um único parágrafo, com tamanho semelhante ao da descrição original.
- Responda apenas com a nova descrição.

Rótulos ({field}): {labels}

Descrição original: {caption}"""


def normalize(text):
    text = unicodedata.normalize('NFD', text.lower())
    return ''.join(c for c in text if unicodedata.category(c) != 'Mn')


def terms(text):
    """Numbers (decimal comma as point) and word stems (first 6 letters, no accents), stopwords left out."""
    out = set()
    for token in re.findall(r'\d+(?:[.,]\d+)?|[a-z]+', normalize(text)):
        if token[0].isdigit():
            out.add(token.replace(',', '.'))
        elif token not in STOPWORDS:
            out.add(token[:6])
    return out


def field_labels(labels, geo_idx):
    return {k: [v.strip() for v in vs] for k, vs in labels.items() if k in LABEL_MAP[geo_idx]}


def checked_terms(captions, labels, min_generic=0.02):
    """Terms the paraphrases must keep: the label terms of the field, without the ones the captions use generically
    (in at least min_generic of the captions whose labels lack them), plus the qualifiers."""
    label_terms = [terms(' '.join(v for vs in l.values() for v in vs)) for l in labels]
    vocab = set().union(*label_terms)
    generic = collections.Counter()
    for caption, own in zip(captions, label_terms):
        generic.update((terms(caption) & vocab) - own)
    generic = {t for t, n in generic.items() if n >= min_generic * len(captions)}
    return (vocab - generic) | QUALIFIERS, generic


def problems(original, paraphrase, checked, max_ratio):
    """Why a paraphrase is rejected (empty: accepted)."""
    def key(t):
        return {x for x in terms(t) if x in checked or x[0].isdigit()}
    o, p = key(original), key(paraphrase)
    out = []
    if o - p:
        out.append(f'missing {sorted(o - p)}')
    if p - o:
        out.append(f'added {sorted(p - o)}')
    if len(paraphrase.split()) > max_ratio * len(original.split()) + 3:
        out.append('too long')
    if normalize(paraphrase) == normalize(original):
        out.append('same text')
    return out


def clean(text):
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    for prefix in ('Nova descrição:', 'Descrição:'):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return ' '.join(text.split()).strip('"')


def paraphrase_field(llm, tokenizer, sampling, data, geo_idx, args):
    field = GEO_INDICES[geo_idx]
    rows = data.dropna(subset=[field]).drop_duplicates(field)
    captions = [' '.join(c.split()) for c in rows[field]]
    labels = [field_labels(ast.literal_eval(l), geo_idx) for l in rows['labels']]
    checked, generic = checked_terms(captions, labels)
    print(f'\n{field}: {len(captions)} unique captions, {len(checked)} checked terms, generic (not checked): {sorted(generic)}')

    prompts = []
    for caption, l in zip(captions, labels):
        messages = [{'role': 'system', 'content': SYSTEM},
                    {'role': 'user', 'content': PROMPT.format(field=field, labels=json.dumps(l, ensure_ascii=False), caption=caption)}]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False))

    accepted = {c: [] for c in captions}
    reasons = collections.Counter()
    shown = 0
    todo = list(range(len(captions)))
    for r in range(args.rounds):
        if not todo:
            break
        outputs = llm.generate([prompts[i] for i in todo], sampling)
        for i, out in zip(todo, outputs):
            caption, keep = captions[i], accepted[captions[i]]
            for sample in out.outputs:
                text = clean(sample.text)
                why = problems(caption, text, checked, args.max_ratio)
                if not why and normalize(text) in {normalize(t) for t in keep}:
                    why = ['repeated']
                reasons.update(w.split(' [')[0] for w in why)
                if not why and len(keep) < args.num_paraphrases:
                    keep.append(text)
                if why and shown < args.show_rejected:
                    shown += 1
                    print(f'  rejected ({"; ".join(why)}):\n    {caption}\n    {text}')
        todo = [i for i in todo if len(accepted[captions[i]]) < args.num_paraphrases]
        print(f'  round {r + 1}: {len(captions) - len(todo)}/{len(captions)} captions complete')

    counts = collections.Counter(len(v) for v in accepted.values())
    print(f'  rejections: {dict(reasons)}')
    print(f'  paraphrases per caption: {dict(sorted(counts.items()))}')
    return accepted


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Paraphrase the geo captions with a local LLM (vLLM)')
    parser.add_argument('--annotation', type=str, required=True, help='csv of the geo dataset (the training one)')
    parser.add_argument('--model', type=str, default='Qwen/Qwen3-32B', help='hub name or local folder')
    parser.add_argument('--output', type=str, required=True, help='json file; fields already in it are kept unless redone')
    parser.add_argument('--fields', type=int, nargs='+', default=[1, 2, 3, 4], help='geo indices (1 composition, 2 texture, 3 porosity, 4 diagenesis)')
    parser.add_argument('--num_paraphrases', type=int, default=5, help='paraphrases kept per caption')
    parser.add_argument('--samples', type=int, default=8, help='samples drawn per caption and round')
    parser.add_argument('--rounds', type=int, default=4, help='rounds of sampling for captions still short of paraphrases')
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--max_ratio', type=float, default=1.3, help='longest paraphrase, in words, relative to the caption')
    parser.add_argument('--tensor_parallel', type=int, default=1, help='gpus')
    parser.add_argument('--max_model_len', type=int, default=4096)
    parser.add_argument('--show_rejected', type=int, default=20, help='rejected examples printed per field')
    parser.add_argument('--limit', type=int, default=None, help='first N unique captions per field only (a quick test)')
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    data = pd.read_csv(args.annotation)
    if args.limit:
        data = pd.concat([data.dropna(subset=[GEO_INDICES[i]]).drop_duplicates(GEO_INDICES[i]).head(args.limit)
                          for i in args.fields]).drop_duplicates()
    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel, max_model_len=args.max_model_len)
    tokenizer = llm.get_tokenizer()
    # Qwen3 non-thinking recommendations, with more samples per prompt
    sampling = SamplingParams(n=args.samples, temperature=args.temperature, top_p=0.9, top_k=20, max_tokens=400)

    result = {'model': args.model, 'fields': {}}
    if os.path.isfile(args.output):
        with open(args.output, encoding='utf-8') as f:
            result['fields'] = json.load(f)['fields']
    for idx in args.fields:
        result['fields'][GEO_INDICES[idx]] = paraphrase_field(llm, tokenizer, sampling, data, idx, args)
        with open(args.output, 'w', encoding='utf-8') as f:  # saved after each field
            json.dump(result, f, ensure_ascii=False, indent=1)
    print('saved', args.output)
