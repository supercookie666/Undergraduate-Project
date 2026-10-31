# Copyright (c) OpenMMLab. All rights reserved.
from mmcv.transforms import BaseTransform

from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class SetDatasetSource(BaseTransform):
    """Tag each sample with its source dataset for per-task loss routing.

    When using ConcatDataset for mixed training, this transform injects
    a ``dataset_source`` string into the results dict. After packing by
    ``PackDetInputs`` (with ``dataset_source`` in ``meta_keys``), the
    tag is accessible as ``sample.dataset_source`` in model code and hooks.

    Args:
        source (str): Dataset identifier, e.g. ``'stanfordcar'`` or ``'coco'``.
    """

    def __init__(self, source: str):
        self.source = source

    def transform(self, results: dict) -> dict:
        results['dataset_source'] = self.source
        return results

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(source={self.source!r})'
