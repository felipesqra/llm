"""Tokenização por documento e janelas idênticas às dos notebooks originais."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset, DataLoader

from .io import sha256, write_json

SEP = '\n<|endoftext|>\n'


def prepare(data_dir, cache_dir):
    data_dir, cache_dir = Path(data_dir), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = data_dir / 'tokenizer_16k/tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tok_path))
    eot = tokenizer.token_to_id('<|endoftext|>')
    if eot is None or tokenizer.get_vocab_size() != 16000:
        raise ValueError('É necessário o tokenizador de referência BPE de 16k com EOT.')
    for split in ('train', 'val'):
        source = data_dir / f'{split}.txt'
        target = cache_dir / f'{split}_ids.npy'
        meta = target.with_suffix('.json')
        identity = dict(source_sha256=sha256(source), tokenizer_sha256=sha256(tok_path),
                        protocol='documentos_sem_separador_mais_EOT_v1')
        if target.exists() and meta.exists() and json.loads(meta.read_text()) == identity:
            continue
        docs = [d for d in source.read_text(encoding='utf-8').split(SEP) if d.strip()]
        pieces = []
        for start in range(0, len(docs), 256):
            for encoded in tokenizer.encode_batch(docs[start:start + 256]):
                pieces.append(np.asarray(encoded.ids + [eot], dtype=np.uint16))
        if not pieces:
            raise ValueError(f'Partição vazia: {source}')
        with open(str(target) + '.tmp', 'wb') as f:
            np.save(f, np.concatenate(pieces))
        os.replace(str(target) + '.tmp', target)
        write_json(meta, identity)
    return tokenizer


class TokenWindows(Dataset):
    def __init__(self, ids, context):
        self.ids = np.asarray(ids)
        self.context = context

    def __len__(self):
        return max(0, (len(self.ids) - 1) // self.context)

    def __getitem__(self, i):
        start = i * self.context
        window = torch.tensor(self.ids[start:start + self.context + 1].astype(np.int64))
        return window[:-1], window[1:]


def loader(ids, context, batch, seed=123, shuffle=True, pin=True, start_batch=0):
    dataset = TokenWindows(ids, context)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(dataset), generator=generator).tolist() if shuffle else list(range(len(dataset)))
    # A posição é aplicada ao sampler: não refaz batches já consumidos na retomada.
    order = order[start_batch * batch:]
    return DataLoader(dataset, batch_size=batch, sampler=order, drop_last=True,
                      pin_memory=pin, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))
