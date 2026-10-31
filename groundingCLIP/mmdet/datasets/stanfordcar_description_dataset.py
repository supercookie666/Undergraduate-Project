# Copyright (c) OpenMMLab. All rights reserved.
import copy
import json
import os.path as osp
import random
from collections import defaultdict
from typing import List, Sequence, Union

from mmcv.transforms import Compose
from mmengine.dataset import BaseDataset, force_full_init

from mmdet.registry import DATASETS, TRANSFORMS


@DATASETS.register_module()
class StanfordCarDescriptionDataset:
    """Inject per-image StanfordCar CLIP descriptions for text sampling.

    This wrapper is for Stanford Cars COCO-style annotations where each image
    has one positive vehicle class and a separate JSON provides a
    ``clip_description`` per image. It builds a class-indexed description pool
    from the wrapped dataset split, injects the current image description at
    the positive class slot, and fills all other class slots with one random
    description from the corresponding class pool.

    The output ``texts`` format is ``List[List[str]]`` so it can be consumed by
    ``RandomLoadText``. With ``RandomLoadText(max_num_samples=11)``, training
    receives the positive description plus 10 randomly sampled negative class
    descriptions, and labels are remapped to the sampled text indices.

    Args:
        dataset (BaseDataset or dict): Wrapped StanfordCar detection dataset.
        description_file (str): JSON file containing per-image descriptions.
        description_key (str): Key to read from each JSON record.
            Defaults to ``"clip_description"``.
        file_name_key (str): Key used to match descriptions to images.
            Defaults to ``"file_name"``.
        lazy_init (bool): Whether to lazily initialize the wrapped dataset.
            Defaults to False.
    """

    def __init__(
        self,
        dataset: Union[BaseDataset, dict],
        description_file: str,
        description_key: str = "clip_description",
        file_name_key: str = "file_name",
        lazy_init: bool = False,
    ) -> None:
        self.description_file = description_file
        self.description_key = description_key
        self.file_name_key = file_name_key

        if isinstance(dataset, dict):
            dataset_cfg = copy.deepcopy(dataset)
            pipeline_cfg = dataset_cfg.pop("pipeline", [])
            self.pipeline = self._build_pipeline(pipeline_cfg)
            self.dataset = DATASETS.build(dataset_cfg)
        elif isinstance(dataset, BaseDataset):
            self.dataset = dataset
            self.pipeline = None
        else:
            raise TypeError(
                "dataset should be a config dict or BaseDataset instance, "
                f"but got {type(dataset)}")

        self.description_map = self._load_description_map(description_file)
        self._metainfo = self.dataset.metainfo
        self.num_classes = len(self._metainfo.get("classes", ()))
        self.class_description_pool = None

        if hasattr(self.dataset, "flag"):
            self.flag = self.dataset.flag

        self._fully_initialized = False
        if not lazy_init:
            self.full_init()

    def _build_pipeline(self, pipeline_cfg: list) -> Compose:
        """Build a pipeline with the mmdet transform registry."""
        transforms = []
        for transform in pipeline_cfg:
            if isinstance(transform, dict):
                transforms.append(TRANSFORMS.build(transform))
            else:
                transforms.append(transform)
        return Compose(transforms)

    def _load_description_map(self, path: str) -> dict:
        """Load ``file_name -> description`` mapping."""
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)

        if not isinstance(records, list):
            raise ValueError(
                "StanfordCar description file must contain a list of records.")

        description_map = {}
        for record in records:
            file_name = record.get(self.file_name_key)
            description = record.get(self.description_key)
            if not file_name or not description:
                continue
            description_map[osp.basename(file_name)] = description

        if not description_map:
            raise ValueError(
                f"No descriptions were loaded from {self.description_file}.")
        return description_map

    @property
    def metainfo(self) -> dict:
        """Get the meta information of the wrapped dataset."""
        return copy.deepcopy(self._metainfo)

    def full_init(self) -> None:
        """Initialize wrapped dataset and class description pools."""
        if self._fully_initialized:
            return

        self.dataset.full_init()
        self._metainfo = self.dataset.metainfo
        self.num_classes = len(self._metainfo.get("classes", ()))
        self.class_description_pool = self._build_class_description_pool()
        self._fully_initialized = True

        if hasattr(self.dataset, "flag"):
            self.flag = self.dataset.flag

    def _build_class_description_pool(self) -> List[List[str]]:
        """Build description candidates for each local class index."""
        pools = defaultdict(list)
        for idx in range(len(self.dataset)):
            data_info = self.dataset.get_data_info(idx)
            description = self._get_description(data_info)
            for label in self._get_positive_labels(data_info):
                pools[label].append(description)

        class_names = self._metainfo.get("classes", ())
        class_description_pool = []
        for label in range(self.num_classes):
            descriptions = pools.get(label, [])
            if descriptions:
                class_description_pool.append(descriptions)
            elif label < len(class_names):
                class_description_pool.append([class_names[label]])
            else:
                class_description_pool.append([""])
        return class_description_pool

    def _get_file_name(self, data_info: dict) -> str:
        """Return basename used by the description JSON."""
        img_path = data_info.get("img_path", "")
        return osp.basename(img_path)

    def _get_description(self, data_info: dict) -> str:
        """Get the CLIP description for a data sample."""
        file_name = self._get_file_name(data_info)
        if file_name not in self.description_map:
            raise KeyError(
                f"Missing description for {file_name} in "
                f"{self.description_file}.")
        return self.description_map[file_name]

    def _get_positive_labels(self, data_info: dict) -> List[int]:
        """Collect non-ignored local class labels from a data sample."""
        labels = []
        for instance in data_info.get("instances", []):
            if instance.get("ignore_flag", 0):
                continue
            if "bbox_label" in instance:
                labels.append(int(instance["bbox_label"]))
        return sorted(set(labels))

    def _build_texts_for_sample(self, data_info: dict) -> List[List[str]]:
        """Build one text candidate per class for ``RandomLoadText``."""
        positive_labels = set(self._get_positive_labels(data_info))
        positive_description = self._get_description(data_info)

        texts = []
        for label in range(self.num_classes):
            if label in positive_labels:
                texts.append([positive_description])
                continue

            candidates = self.class_description_pool[label]
            texts.append([random.choice(candidates)])
        return texts

    def _prepare_data_info(self, idx: int) -> dict:
        """Get raw wrapped data info and inject description texts."""
        data_info = copy.deepcopy(self.dataset.get_data_info(idx))
        data_info["texts"] = self._build_texts_for_sample(data_info)
        return data_info

    @force_full_init
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.dataset)

    @force_full_init
    def __getitem__(self, idx: int) -> dict:
        """Get one processed training sample."""
        data_info = self._prepare_data_info(idx)
        if self.pipeline is not None:
            data_info = self.pipeline(data_info)
        return data_info

    @force_full_init
    def get_data_info(self, idx: int) -> dict:
        """Get raw data info with injected description texts."""
        return self._prepare_data_info(idx)

    def get_cat_ids(self, idx: int) -> Sequence[int]:
        """Get category ids by index from the wrapped dataset."""
        return self.dataset.get_cat_ids(idx)
