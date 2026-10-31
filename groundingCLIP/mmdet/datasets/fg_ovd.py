# Copyright (c) OpenMMLab. All rights reserved.
import json
import os.path as osp
from collections import OrderedDict
from typing import List

from mmengine.fileio import get_local_path

from mmdet.fg_ovd_schema import audit_fg_ovd_data
from mmdet.registry import DATASETS
from .base_det_dataset import BaseDetDataset


@DATASETS.register_module()
class FGOVDDataset(BaseDetDataset):
    """FG-OVD dataset with one local hard-negative vocabulary per sample."""

    def __init__(self,
                 *args,
                 max_negatives: int = 10,
                 text_padding_length: int = 11,
                 **kwargs) -> None:
        if max_negatives < 0:
            raise ValueError('max_negatives must be non-negative')
        if text_padding_length < max_negatives + 1:
            raise ValueError(
                'text_padding_length must fit the positive and negatives')
        self.max_negatives = max_negatives
        self.text_padding_length = text_padding_length
        super().__init__(*args, **kwargs)

    def load_data_list(self) -> List[dict]:
        """Load and expand the official annotation file into query samples."""
        with get_local_path(
                self.ann_file, backend_args=self.backend_args) as local_path:
            with open(local_path, 'r') as file:
                data = json.load(file)
        audit_fg_ovd_data(data, source=local_path)

        images = {image['id']: image for image in data['images']}
        categories = {
            category['id']: category
            for category in data['categories']
        }
        grouped = OrderedDict()
        for annotation in data['annotations']:
            key = (
                annotation['image_id'],
                annotation['category_id'],
                tuple(annotation['neg_category_ids']),
            )
            grouped.setdefault(key, []).append(annotation)

        data_list = []
        for sample_id, (key, annotations) in enumerate(grouped.items()):
            image_id, positive_id, all_negative_ids = key
            image = images[image_id]
            negative_ids = list(all_negative_ids[:self.max_negatives])
            vocabulary_ids = [positive_id] + negative_ids
            text = [
                categories[category_id]['name']
                for category_id in vocabulary_ids
            ]
            padding = self.text_padding_length - len(text)

            boxes = []
            instances = []
            for annotation in annotations:
                x, y, width, height = annotation['bbox']
                box = [x, y, x + width, y + height]
                boxes.append(box)
                instances.append({
                    'bbox': box,
                    'bbox_label': 0,
                    'ignore_flag': 0,
                })

            data_list.append({
                'img_id':
                sample_id,
                'img_path':
                osp.join(self.data_prefix['img'], image['file_name']),
                'height':
                image['height'],
                'width':
                image['width'],
                'instances':
                instances,
                'text':
                text,
                'texts':
                text + [''] * padding,
                'text_masks': [True] * len(text) + [False] * padding,
                'fg_image_id':
                image_id,
                'fg_annotation_ids':
                [annotation['id'] for annotation in annotations],
                'fg_positive_id':
                positive_id,
                'fg_vocabulary_ids':
                vocabulary_ids,
                'fg_num_negatives_available':
                len(all_negative_ids),
                'fg_gt_bboxes':
                boxes,
                'fg_gt_areas': [
                    annotation.get(
                        'area',
                        annotation['bbox'][2] * annotation['bbox'][3],
                    ) for annotation in annotations
                ],
                'fg_gt_iscrowd':
                [annotation.get('iscrowd', 0) for annotation in annotations],
            })
        return data_list
