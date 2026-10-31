# Copyright (c) OpenMMLab. All rights reserved.
import copy
import json
from typing import Callable, List, Optional, Sequence, Union

from mmcv.transforms import Compose
from mmengine.dataset import BaseDataset, force_full_init

from mmdet.registry import DATASETS, TRANSFORMS


@DATASETS.register_module()
class MultiModalDataset:
    """Wrapper to add text annotations to fixed-class detection datasets.

    This wrapper is designed for datasets with fixed class sets (e.g., Objects365,
    COCO) to enable multi-modal training. It wraps any detection dataset and adds
    the `texts` field containing class name information.

    IMPORTANT: This wrapper extracts the pipeline from the wrapped dataset config
    and runs it AFTER injecting the `texts` field. This ensures that transforms
    like RandomLoadText can access the texts field.

    The class text file format can be:
    1. List format: ["person", "car", "bicycle", ...]
    2. Dict with synonyms: {"0": ["person", "human"], "1": ["car", "automobile"], ...}
    3. Dict without synonyms: {"0": "person", "1": "car", ...}

    Args:
        dataset (dict): Config for the wrapped dataset.
        class_text_path (str): Path to JSON file with class names.
        lazy_init (bool): Whether to load annotation during instantiation.
            Defaults to False.

    Example:
        >>> dataset = dict(
        ...     type='MultiModalDataset',
        ...     class_text_path='data/objects365v1/o365v1_class_texts.json',
        ...     dataset=dict(
        ...         type='Objects365V1Dataset',
        ...         data_root='data/objects365v1/',
        ...         ann_file='objects365_train.json',
        ...         data_prefix=dict(img='train/'),
        ...         pipeline=train_pipeline))
        >>> data = dataset[0]
        >>> print(data['texts'])  # [["person"], ["car"], ..., ["airplane"]]
    """

    def __init__(self,
                 dataset: Union[BaseDataset, dict],
                 class_text_path: str,
                 lazy_init: bool = False) -> None:
        self.class_text_path = class_text_path

        # Extract pipeline from dataset config and build it ourselves
        # This is critical: we need to run the pipeline AFTER injecting texts
        if isinstance(dataset, dict):
            dataset_cfg = copy.deepcopy(dataset)
            # Extract and remove pipeline from wrapped dataset config
            pipeline_cfg = dataset_cfg.pop('pipeline', [])
            # Build the pipeline ourselves
            self.pipeline = Compose(pipeline_cfg)
            # Build wrapped dataset WITHOUT pipeline
            self.dataset = DATASETS.build(dataset_cfg)
        elif isinstance(dataset, BaseDataset):
            # If already built, we can't intercept the pipeline
            # This case should be avoided in practice
            self.dataset = dataset
            self.pipeline = None
        else:
            raise TypeError(
                'dataset should be config dict or BaseDataset instance, '
                f'but got {type(dataset)}')

        # Load class texts
        self.class_texts = self._load_class_texts(class_text_path)

        # Copy metainfo from wrapped dataset
        self._metainfo = self.dataset.metainfo

        # Copy flag if exists (for aspect ratio sampling)
        if hasattr(self.dataset, 'flag'):
            self.flag = self.dataset.flag

        self._fully_initialized = False
        if not lazy_init:
            self.full_init()

    def _load_class_texts(self, path: str) -> List[List[str]]:
        """Load class texts from JSON file.

        Supports multiple formats:
        1. List: ["class1", "class2", ...] -> [["class1"], ["class2"], ...]
        2. Dict with int keys: {"0": ["syn1", "syn2"], ...}
        3. Dict with string values: {"0": "class1", ...}

        Args:
            path (str): Path to JSON file.

        Returns:
            List[List[str]]: Class texts where each class can have synonyms.
        """
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, list):
            # List format: ["class1", "class2", ...]
            return [[cls] if isinstance(cls, str) else cls for cls in data]
        elif isinstance(data, dict):
            # Dict format: {"0": "class1", ...} or {"0": ["syn1", "syn2"], ...}
            # Sort by key to ensure correct order
            max_key = max(int(k) for k in data.keys())
            texts = []
            for i in range(max_key + 1):
                key = str(i)
                if key in data:
                    val = data[key]
                    if isinstance(val, str):
                        texts.append([val])
                    else:
                        texts.append(val)
                else:
                    # Handle missing keys
                    texts.append([''])
            return texts
        else:
            raise ValueError(f'Unsupported class text format: {type(data)}')

    @property
    def metainfo(self) -> dict:
        """Get the meta information of the wrapped dataset.

        Returns:
            dict: The meta information of the wrapped dataset.
        """
        return copy.deepcopy(self._metainfo)

    def full_init(self):
        """Initialize the wrapped dataset."""
        if self._fully_initialized:
            return

        self.dataset.full_init()
        self._fully_initialized = True

        # Update flag after full init
        if hasattr(self.dataset, 'flag'):
            self.flag = self.dataset.flag

    @force_full_init
    def __len__(self) -> int:
        """Get the length of the dataset.

        Returns:
            int: The length of the dataset.
        """
        return len(self.dataset)

    @force_full_init
    def __getitem__(self, idx: int) -> dict:
        """Get item from dataset and add texts field.

        The flow is:
        1. Get raw data_info from wrapped dataset (no pipeline)
        2. Inject texts field
        3. Run our pipeline (which includes RandomLoadText)

        Args:
            idx (int): Index of data.

        Returns:
            dict: Data dict with added texts field, processed by pipeline.
        """
        # Get raw data info WITHOUT pipeline processing
        data_info = self.dataset.get_data_info(idx)

        # Inject texts BEFORE running pipeline
        data_info['texts'] = self.class_texts

        # Run pipeline (includes RandomLoadText which now has access to texts)
        if self.pipeline is not None:
            data_info = self.pipeline(data_info)

        return data_info

    @force_full_init
    def get_data_info(self, idx: int) -> dict:
        """Get annotation by index.

        Args:
            idx (int): Index of data.

        Returns:
            dict: Annotation info of specified index.
        """
        data_info = self.dataset.get_data_info(idx)
        data_info['texts'] = self.class_texts
        return data_info

    def get_cat_ids(self, idx: int) -> List[int]:
        """Get category ids by index.

        Args:
            idx (int): Index of data.

        Returns:
            List[int]: All categories in the image of specified index.
        """
        return self.dataset.get_cat_ids(idx)
