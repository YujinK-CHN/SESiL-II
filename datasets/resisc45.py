"""
NWPU-RESISC45 (Cheng et al. 2017), shrunk to 64x64, behaving like torchvision's
CIFAR classes: `.data` is uint8 [N, 64, 64, 3], `.targets` a list of ints,
`.classes` the class names. That lets every part of the code that reads CIFAR
read this too.

Source: the copy on Hugging Face, timm/resisc45, which carries the standard
split of Neumann et al. 2019 (the one torchgeo uses): 18,900 train, 6,300
validation, 6,300 test, 256x256. Here train and validation are pooled into the
training set (25,200) -- sesil.data carves its own validation split out of it,
as it does from CIFAR's 50,000 -- and test stays the test set.

    <root>/raw/{train,validation,test}.parquet    as downloaded
    <root>/resisc45_64.npz                        built from them once

Build it ahead of a run with

    python -m datasets.resisc45 --root ./data/resisc45
"""

import argparse
import io
import json
import os
import urllib.request

import numpy as np
import torch
from PIL import Image

SIZE = 64
SPLITS = {'train': ('train', 'validation'), 'test': ('test',)}
URL = ('https://huggingface.co/datasets/timm/resisc45/resolve/main/'
       'data/{}-00000-of-00001.parquet')
CACHE = f'resisc45_{SIZE}.npz'


def _download(root):
    raw = os.path.join(root, 'raw')
    os.makedirs(raw, exist_ok=True)
    for part in ('train', 'validation', 'test'):
        path = os.path.join(raw, f'{part}.parquet')
        if not os.path.exists(path):
            print(f'Downloading RESISC45 {part} -> {path}')
            urllib.request.urlretrieve(URL.format(part), path + '.part')
            os.replace(path + '.part', path)


def _class_names(table):
    meta = (table.schema.metadata or {}).get(b'huggingface')
    names = json.loads(meta)['info']['features']['label']['names']
    return list(names)


def build(root, download=True):
    """Shrink the parquet images to SIZE x SIZE and save them as one file."""
    import pyarrow.parquet as pq

    if download:
        _download(root)
    out, classes = {}, None
    for split, parts in SPLITS.items():
        images, labels = [], []
        for part in parts:
            table = pq.read_table(os.path.join(root, 'raw', f'{part}.parquet'))
            names = _class_names(table)
            if classes is None:
                classes = names
            elif names != classes:
                raise ValueError(f'{part}.parquet lists different classes.')
            for cell, label in zip(table.column('image').to_pylist(),
                                   table.column('label').to_pylist()):
                im = Image.open(io.BytesIO(cell['bytes'])).convert('RGB')
                im = im.resize((SIZE, SIZE), Image.BICUBIC)
                images.append(np.asarray(im, dtype=np.uint8))
                labels.append(int(label))
        out[f'{split}_data'] = np.stack(images)
        out[f'{split}_targets'] = np.asarray(labels, dtype=np.int64)
    out['classes'] = np.asarray(classes)
    path = os.path.join(root, CACHE)
    np.savez(path + '.tmp.npz', **out)
    os.replace(path + '.tmp.npz', path)
    return path


class RESISC45(torch.utils.data.Dataset):
    """Same constructor and attributes as torchvision.datasets.CIFAR100."""

    def __init__(self, root, train=True, download=True, transform=None):
        path = os.path.join(root, CACHE)
        if not os.path.exists(path):
            build(root, download)
        split = 'train' if train else 'test'
        with np.load(path) as f:
            self.data = f[f'{split}_data']
            self.targets = f[f'{split}_targets'].tolist()
            self.classes = [str(c) for c in f['classes']]
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        im = Image.fromarray(self.data[i])
        if self.transform is not None:
            im = self.transform(im)
        return im, self.targets[i]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--root', default='./data/resisc45')
    ap.add_argument('--no-download', action='store_true')
    a = ap.parse_args()
    print('Saved', build(a.root, download=not a.no_download))
    d = RESISC45(a.root, train=True)
    t = RESISC45(a.root, train=False)
    mean = d.data.reshape(-1, 3).mean(0)
    std = d.data.reshape(-1, 3).std(0)
    print(f'train {d.data.shape}, test {t.data.shape}, {len(d.classes)} classes')
    print('train mean (0-255):', [round(float(v), 4) for v in mean])
    print('train std  (0-255):', [round(float(v), 4) for v in std])
