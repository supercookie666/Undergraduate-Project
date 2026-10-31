# Copyright (c) OpenMMLab. All rights reserved.
import copy
import random
from typing import List, Optional, Union

import numpy as np
from mmengine.dataset import BaseDataset, force_full_init

from mmdet.registry import DATASETS


@DATASETS.register_module()
class RandomSubsetDataset:
    """A wrapper that keeps a fixed random subset of a dataset.

    The subset is sampled once during initialization from the fully
    initialized wrapped dataset, so any filtering logic in the wrapped
    dataset is applied before sampling.

    Args:
        dataset (BaseDataset or dict): Wrapped dataset config or instance.
        num_samples (int): Number of samples to keep in the subset.
        seed (int): Random seed for deterministic subset sampling.
        lazy_init (bool): Whether to delay initialization. Defaults to False.
    """

    def __init__(self,
                 dataset: Union[BaseDataset, dict],
                 num_samples: int,
                 seed: int = 3407,
                 lazy_init: bool = False) -> None:
        if num_samples <= 0:
            raise ValueError(f'num_samples must be positive, got {num_samples}')

        if isinstance(dataset, dict):
            self.dataset = DATASETS.build(copy.deepcopy(dataset))
        elif isinstance(dataset, BaseDataset):
            self.dataset = dataset
        else:
            raise TypeError(
                'dataset should be config dict or BaseDataset instance, '
                f'but got {type(dataset)}')

        self.num_samples = num_samples
        self.seed = seed
        self._metainfo = self.dataset.metainfo
        self.subset_indices: List[int] = []
        self._fully_initialized = False

        if not lazy_init:
            self.full_init()

    @property
    def metainfo(self) -> dict:
        return copy.deepcopy(self._metainfo)

    def full_init(self) -> None:
        if self._fully_initialized:
            return

        self.dataset.full_init()
        dataset_len = len(self.dataset)
        if self.num_samples > dataset_len:
            raise ValueError(
                'num_samples cannot exceed the wrapped dataset length. '
                f'Got num_samples={self.num_samples}, dataset_len={dataset_len}')

        rng = random.Random(self.seed)
        self.subset_indices = sorted(rng.sample(range(dataset_len),
                                                self.num_samples))

        if hasattr(self.dataset, 'flag'):
            self.flag = np.asarray(self.dataset.flag)[self.subset_indices]

        self._fully_initialized = True

    @force_full_init
    def __len__(self) -> int:
        return len(self.subset_indices)

    @force_full_init
    def __getitem__(self, idx: int):
        return self.dataset[self.subset_indices[idx]]

    @force_full_init
    def get_data_info(self, idx: int) -> dict:
        return self.dataset.get_data_info(self.subset_indices[idx])

    @force_full_init
    def get_cat_ids(self, idx: int):
        if not hasattr(self.dataset, 'get_cat_ids'):
            raise AttributeError(
                f'{type(self.dataset)} does not implement `get_cat_ids`')
        return self.dataset.get_cat_ids(self.subset_indices[idx])
