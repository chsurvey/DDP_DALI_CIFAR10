from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals
import numpy as np
from nvidia.dali.plugin.pytorch import DALIGenericIterator
import torch
import torch.distributed as dist
import torchvision
from torchvision import datasets
import torchvision.transforms as transforms
from torch.utils.data.distributed import DistributedSampler
import os
import sys
import pickle
from math import ceil
try:
    import nvidia.dali as dali
    from nvidia.dali.plugin.pytorch import DALIClassificationIterator, LastBatchPolicy
    from nvidia.dali.pipeline import pipeline_def
    import nvidia.dali.types as types
    import nvidia.dali.fn as fn
    from nvidia.dali.pipeline import Pipeline
    from nvidia.dali import ops as ops
except ImportError:
    raise ImportError("Please install DALI from https://www.github.com/NVIDIA/DALI to run this example.")

base_dir="/SSD/CIFAR"

classes = (
    'plane',
    'car',
    'bird',
    'cat',
    'deer',
    'dog',
    'frog',
    'horse',
    'ship',
    'truck')

# DALI uses uint8 range [0, 255]
CIFAR_MEAN = [0.4913999 * 255, 0.48215866 * 255, 0.44653133 * 255]
CIFAR_STD = [0.24703476 * 255, 0.24348757 * 255, 0.26159027 * 255]

def fn_dali_cutout(images, cutout_length):
    side = float(cutout_length) / 32.0
    ax = fn.random.uniform(range=(0.0, 1.0 - side))
    ay = fn.random.uniform(range=(0.0, 1.0 - side))
    anchor = fn.stack(ay, ax)
    # CHW -> erase over H,W => axes=(1,2)
    return fn.erase(images,
                    anchor=anchor, shape=[side, side],
                    normalized_anchor=True, normalized_shape=True,
                    axes=(1, 2), fill_value=0.0)

class DALIWrapper:
    def __init__(self, dali_iter):
        self.dali_iter = dali_iter
    def __iter__(self):
        return self
    def __next__(self):
        data = self.dali_iter.__next__()[0]
        return data['data'], data['label'].squeeze(-1).long()
    def __len__(self):
        return ceil(self.dali_iter.size / self.dali_iter.batch_size)
    def reset(self):
        self.dali_iter.reset()

class CifarPipeline(Pipeline):
    '''Problem 7:
    Implement a DALI pipeline for CIFAR-10 dataset.
    As it different from the DDP loader, you need to implement data augmentation process in DALI pipeline style.
    Refer the following DDP transform.
    # DDP transform style
    transform_train = \
        transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4913999, 0.48215866, 0.44653133),
                (0.24703476, 0.24348757, 0.26159027))
            ])

    transform_test = \
        transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4913999, 0.48215866, 0.44653133),
                (0.24703476, 0.24348757, 0.26159027))
            ])
    '''

    def __init__(self, data_dir, batch_size, is_train, cutout_length,
                 device_id, shard_id, num_shards, num_workers):
        super(CifarPipeline, self).__init__(batch_size, num_workers, device_id, seed=12345)
        # Attach per-shard iterator
        self.iterator = iter(CIFAR_INPUT_ITER(batch_size,
                                              'train' if is_train else 'test',
                                              root=data_dir,
                                              shard_id=shard_id,
                                              num_shards=num_shards))
        self.data_dir = data_dir
        self.is_train = is_train
        self.cutout_length = cutout_length
        self.shard_id = shard_id
        self.num_shards = num_shards
        self.images = ops.ExternalSource()
        self.input_labels = ops.ExternalSource()
        
    def iter_setup(self):
        (images, labels) = self.iterator.next()
        self.feed_input(self.jpegs, images, layout="HWC")
        self.feed_input(self.labels, labels)
        
    def define_graph(self):
        # Keep references to ExternalSource outputs for feed_input
        self.jpegs = self.images()
        self.labels = self.input_labels()
        images_in = self.jpegs.gpu()

        if self.is_train:
            # 1. Padding
            images = fn.pad(
                images_in,
                axes=(0, 1),          # H, W 축에만 패딩
                shape=(40, 40),       # 32 + 4 + 4 = 40
                fill_value=0,
            )
            # 2. flip, Crop, Mirror, Normalize
            mirror_rng = fn.random.coin_flip(probability=0.5)
            crop_pos_x = fn.random.uniform(range=(0, 1))  # torchvision.transforms.RandomCrop range is [0, 1]
            crop_pos_y = fn.random.uniform(range=(0, 1))
            images = fn.crop_mirror_normalize(
                images,
                device="gpu",
                output_layout="CHW",
                dtype=types.FLOAT,
                crop=(32, 32),
                crop_pos_x=crop_pos_x,
                crop_pos_y=crop_pos_y,
                mirror=mirror_rng,
                mean=CIFAR_MEAN,
                std=CIFAR_STD,
            )
            # 3. Cutout
            if self.cutout_length > 0:
                images = fn_dali_cutout(images, self.cutout_length)
        else:
            # 1. Crop, Normalize
            images = fn.crop_mirror_normalize(
                images_in,
                device="gpu",
                output_layout="CHW",
                dtype=types.FLOAT,
                mean=CIFAR_MEAN,
                std=CIFAR_STD,
            )

        return images, self.labels
    
class CIFAR_INPUT_ITER():
    base_folder = 'cifar-10-batches-py'
    train_list = [
        ['data_batch_1', 'c99cafc152244af753f735de768cd75f'],
        ['data_batch_2', 'd4bba439e000b95fd0a9bffe97cbabec'],
        ['data_batch_3', '54ebc095f3ab1f0389bbae665268c751'],
        ['data_batch_4', '634d18415352ddfa80567beed471001a'],
        ['data_batch_5', '482c414d41f54cd18b22e5b47cb7c3cb'],
    ]

    test_list = [
        ['test_batch', '40351d587109b95175f43aff81a1287e'],
    ]

    def __init__(self, batch_size, type='train', root='/userhome/memory_data/cifar10', shard_id=0, num_shards=1):
        self.root = root
        self.batch_size = batch_size
        self.train = (type == 'train')
        self.shard_id = shard_id
        self.num_shards = max(1, num_shards)
        if self.train:
            downloaded_list = self.train_list
        else:
            downloaded_list = self.test_list

        self.data = []
        self.targets = []
        for file_name, checksum in downloaded_list:
            file_path = os.path.join(self.root, self.base_folder, file_name)
            with open(file_path, 'rb') as f:
                if sys.version_info[0] == 2:
                    entry = pickle.load(f)
                else:
                    entry = pickle.load(f, encoding='latin1')
                self.data.append(entry['data'])
                if 'labels' in entry:
                    self.targets.extend(entry['labels'])
                else:
                    self.targets.extend(entry['fine_labels'])

        self.data = np.vstack(self.data).reshape(-1, 3, 32, 32)
        self.targets = np.vstack(self.targets)
        # Convert to HWC and make it C-contiguous for DALI ExternalSource
        self.data = self.data.transpose((0, 2, 3, 1)).copy()
        # Build shard indices (round-robin)
        total = len(self.data)
        self.indices = np.arange(total)[self.shard_id::self.num_shards]
        self.n = len(self.indices)

    def __iter__(self):
        self.i = 0
        return self

    def __next__(self):
        if self.i >= self.n:
            raise StopIteration
        batch = []
        labels = []
        # Fill up to batch_size or until shard exhausted
        while len(batch) < self.batch_size and self.i < self.n:
            idx = self.indices[self.i]
            img, label = self.data[idx], self.targets[idx]
            batch.append(img)
            labels.append(label)
            self.i += 1
        return (batch, labels)

    next = __next__

def get_DALI_loader(test_batch, train_batch, root=base_dir, valid_size=0, valid_batch=0,
               cutout=16, num_workers=4, download=True, random_seed=12345, shuffle=True):
    ''' Problem 7: Get DALI loader
    (./handler/DALI/cifar10_loader.py)
    Implement get_DALI_loader function.
    get_DALI_loader function is used to get DALI loader.
    Because DALI loader is slightly different with DP/DDP loader, you may change few parts of get_DP_loader.

    DALIGenericIterator loads data slightly different from the original loader.
    ex) data['data'], data['label'].squeeze(-1).long()
    We give you the DALIWrapper class, which is a wrapper of DALIGenericIterator, to maintain the same interface with the original loader.
    '''

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    
    train_dir = root
    valid_dir = root
    test_dir = root

    train_loader, valid_loader, test_loader = None, None, None

    if train_batch > 0:
        pipe = CifarPipeline(train_dir, train_batch, True, cutout, rank, rank, world_size, num_workers)
        pipe.build()
        dali_iter = DALIGenericIterator(pipe,
        last_batch_policy=LastBatchPolicy.PARTIAL,
        auto_reset=True,
        output_map=["data", "label"],
        )
        train_loader = DALIWrapper(dali_iter)
        
    if valid_size > 0:
        assert valid_batch > 0, "Validation batch size must be > 0"
        pipe = CifarPipeline(valid_dir, valid_batch, False, 0, rank, rank, world_size, num_workers)
        pipe.build()
        dali_iter = DALIGenericIterator(pipe,
        last_batch_policy=LastBatchPolicy.PARTIAL,
        auto_reset=True,
        output_map=["data", "label"]
        )
        valid_loader = DALIWrapper(dali_iter)
    
    if test_batch > 0:
        pipe = CifarPipeline(test_dir, test_batch, False, 0, rank, rank, world_size, num_workers)
        pipe.build()
        dali_iter = DALIGenericIterator(pipe,
        last_batch_policy=LastBatchPolicy.PARTIAL,
        auto_reset=True,
        output_map=["data", "label"]
        )
        test_loader = DALIWrapper(dali_iter)

    return test_loader, train_loader, valid_loader
