import torch
import torchvision
import numpy as np

from .imagenet import ImageNet1k
from .nabird import NABird
from .cub import CUB2011
from .oxford_pets import OxfordPets
from .stanford_dogs import StanfordDogs
from .caltech101 import Caltech101
from .resisc45 import RESISC45
from .sun397 import SUN397
from sesil.data import RESISC45_MEAN, RESISC45_STD, SUN397_MEAN, SUN397_STD

cifar50 = {
    'dir': './data/cifar-100-python', 
    'num_classes': 100,
    'wrapper': torchvision.datasets.CIFAR100,
    'batch_size': 50,
    'type': 'cifar',
    'shuffle_train': True,
    'shuffle_test': False,
    'num_workers': 2,
}

cifar5 = {
    'dir': './data/cifar-10-python',
    'num_classes': 10,
    'wrapper': torchvision.datasets.CIFAR10,
    'batch_size': 500,
    'type': 'cifar',
    'shuffle_train': True,
    'shuffle_test': False,
    'num_workers': 8,
}

cifar10 = {
    'dir': './data/cifar-10-python',
    'num_classes': 10,
    'wrapper': torchvision.datasets.CIFAR10,
    'batch_size': 500,
    'type': 'cifar',
    'shuffle_train': True,
    'shuffle_test': False,
    'num_workers': 8,
}

# NWPU-RESISC45 at 64x64 (datasets/resisc45.py). It reads like a CIFAR class,
# so it goes through datasets/cifar.py, with its own image size, crop padding
# and normalisation -- the same as sesil.data's.
resisc45 = {
    'dir': './data/resisc45',
    'num_classes': 45,
    'wrapper': RESISC45,
    'batch_size': 50,
    'type': 'cifar',
    'shuffle_train': True,
    'shuffle_test': False,
    'num_workers': 2,
    'size': 64,
    'pad': 8,
    'mean': RESISC45_MEAN,
    'std': RESISC45_STD,
}

# SUN397 at 64x64 (datasets/sun397.py), the same way.
sun397 = {
    'dir': './data/sun397',
    'num_classes': 397,
    'wrapper': SUN397,
    'batch_size': 50,
    'type': 'cifar',
    'shuffle_train': True,
    'shuffle_test': False,
    'num_workers': 2,
    'size': 64,
    'pad': 8,
    'mean': SUN397_MEAN,
    'std': SUN397_STD,
}

imagenet1k = {
    'dir': './data/ffcv/',
    'num_classes': 1000,
    'wrapper': ImageNet1k,
    'batch_size': 16,
    'res': 224,
    'inception_norm': True,
    'shuffle_test': False,
    'type': 'imagenet',
    'num_workers': 8,
}

nabird = {
    'wrapper': NABird,
    'batch_size': 8,
    'res': 224,
    'type': 'nabird',
    'num_workers': 8,
    'shuffle_train': True,
    'shuffle_test': False,
    'dir': './data/nabirds'
}

cub = {
    'wrapper': CUB2011,
    'batch_size': 8,
    'res': 224,
    'type': 'cub',
    'num_workers': 8,
    'shuffle_train': True,
    'shuffle_test': False,
    'dir': './data/cub200'
}

caltech101 = {
    'wrapper': Caltech101,
    'batch_size': 8,
    'res': 224,
    'type': 'caltech101',
    'num_workers': 8,
    'shuffle_train': True,
    'shuffle_test': False,
    'dir': './data/caltech101'
}

stanford_dogs = {
    'wrapper': StanfordDogs,
    'batch_size': 8,
    'res': 224,
    'type': 'stanford_dogs',
    'shuffle_train': True,
    'shuffle_test': False,
    'num_workers': 8,
    'dir': './data/stanford_dogs'
}

oxford_pets = {
    'wrapper': OxfordPets,
    'batch_size': 8,
    'res': 224,
    'type': 'oxford_pets',
    'num_workers': 8,
    'shuffle_train': True,
    'shuffle_test': False,
    'dir': './data/oxford_pets'
}