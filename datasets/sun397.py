"""
SUN397 (Xiao et al. 2010), shrunk to 64x64, behaving like torchvision's CIFAR
classes: `.data` is uint8 [N, 64, 64, 3], `.targets` a list of ints, `.classes`
the class names. Same pattern as datasets/resisc45.py.

Source: the copy on Hugging Face, tanganke/sun397, which carries the split the
model-merging papers use (Task Arithmetic and after): 19,850 train and 19,850
test, 50 + 50 per class. sesil.data carves its own validation split out of the
train part, as it does from CIFAR's 50,000.

The images are not square, so each is resized to 64 on its shorter side and
centre-cropped to 64x64.

    <root>/raw/{train,test}-000NN-of-00018.parquet    as downloaded
    <root>/sun397_64.npz                              built from them once

Build it ahead of a run with

    python -m datasets.sun397 --root ./data/sun397
"""

import argparse
import io
import os
import urllib.request

import numpy as np
import torch
from PIL import Image

from datasets.resisc45 import _class_names

SIZE = 64
SHARDS = 18
SPLITS = ('train', 'test')
URL = 'https://huggingface.co/datasets/tanganke/sun397/resolve/main/data/{}'
CACHE = f'sun397_{SIZE}.npz'


def _files(split):
    return [f'{split}-{i:05d}-of-{SHARDS:05d}.parquet' for i in range(SHARDS)]


def _download(root):
    raw = os.path.join(root, 'raw')
    os.makedirs(raw, exist_ok=True)
    for split in SPLITS:
        for name in _files(split):
            path = os.path.join(raw, name)
            if not os.path.exists(path):
                print(f'Downloading SUN397 {name} -> {path}')
                urllib.request.urlretrieve(URL.format(name), path + '.part')
                os.replace(path + '.part', path)


def shrink(im):
    """Shorter side to SIZE, then the centre SIZE x SIZE."""
    im = im.convert('RGB')
    w, h = im.size
    scale = SIZE / min(w, h)
    nw, nh = max(SIZE, round(w * scale)), max(SIZE, round(h * scale))
    im = im.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - SIZE) // 2, (nh - SIZE) // 2
    return im.crop((left, top, left + SIZE, top + SIZE))


def build(root, download=True):
    """Shrink every parquet image and save the lot as one file."""
    import pyarrow.parquet as pq

    if download:
        _download(root)
    out, classes = {}, None
    for split in SPLITS:
        images, labels = [], []
        for name in _files(split):
            table = pq.read_table(os.path.join(root, 'raw', name))
            names = _class_names(table)
            if classes is None:
                classes = names
            elif names != classes:
                raise ValueError(f'{name} lists different classes.')
            for cell, label in zip(table.column('image').to_pylist(),
                                   table.column('label').to_pylist()):
                im = shrink(Image.open(io.BytesIO(cell['bytes'])))
                images.append(np.asarray(im, dtype=np.uint8))
                labels.append(int(label))
            del table
            print(f'  {name}: {len(labels)} {split} images so far')
        out[f'{split}_data'] = np.stack(images)
        out[f'{split}_targets'] = np.asarray(labels, dtype=np.int64)
    out['classes'] = np.asarray(classes)
    path = os.path.join(root, CACHE)
    np.savez(path + '.tmp.npz', **out)
    os.replace(path + '.tmp.npz', path)
    return path


class SUN397(torch.utils.data.Dataset):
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
    ap.add_argument('--root', default='./data/sun397')
    ap.add_argument('--no-download', action='store_true')
    a = ap.parse_args()
    print('Saved', build(a.root, download=not a.no_download))
    d = SUN397(a.root, train=True)
    t = SUN397(a.root, train=False)
    counts = np.bincount(d.targets)
    mean = d.data.reshape(-1, 3).mean(0)
    std = d.data.reshape(-1, 3).std(0)
    print(f'train {d.data.shape}, test {t.data.shape}, {len(d.classes)} classes, '
          f'{counts.min()}-{counts.max()} train images per class')
    print('train mean (0-255):', [round(float(v), 4) for v in mean])
    print('train std  (0-255):', [round(float(v), 4) for v in std])
