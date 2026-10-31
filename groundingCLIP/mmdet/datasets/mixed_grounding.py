# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from typing import List, Optional

from pycocotools.coco import COCO

from mmdet.registry import DATASETS
from .base_det_dataset import BaseDetDataset


@DATASETS.register_module()
class MixedGroundingDataset(BaseDetDataset):
    """Dataset for grounding data with dynamic per-image phrases.

    Parses COCO-style JSON where each annotation has `tokens_positive`
    pointing to phrase spans in the image caption. This dataset outputs
    per-image unique phrases as the `texts` field.

    The annotation JSON format should be:
    {
        "images": [
            {
                "id": 1,
                "file_name": "image.jpg",
                "caption": "A red car parked next to a tall building",
                "width": 640,
                "height": 480
            }
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "bbox": [x, y, w, h],
                "tokens_positive": [[2, 9]],  # "red car"
                "area": 1000,
                "iscrowd": 0
            }
        ]
    }

    Output format:
        data_info['texts']: List[List[str]] - per-image class texts
            Example: [["red car"], ["tall building"], ["person"]]
            Each phrase in its own list for synonym compatibility.
        data_info['instances']: List[dict] - bbox_label is local index (0, 1, 2, ...)

    Args:
        ann_file (str): Annotation file path (COCO-style JSON with tokens_positive).
        data_root (str): Data root directory.
        data_prefix (dict): Data prefix with 'img' key.
        caption_key (str): Key to extract caption from image info.
            Defaults to 'caption'.
        tokens_positive_key (str): Key to extract tokens_positive from annotation.
            Defaults to 'tokens_positive'.

    Example:
        >>> dataset = MixedGroundingDataset(
        ...     data_root='data/gqa/',
        ...     ann_file='gqa_train.json',
        ...     data_prefix=dict(img='images/'))
        >>> data = dataset[0]
        >>> print(data['texts'])  # [["red car"], ["tall building"]]
        >>> print(data['instances'][0]['bbox_label'])  # 0 (local index)
    """

    METAINFO = {
        'classes': None,  # Dynamic classes per image
        'palette': None,
    }

    def __init__(self,
                 caption_key: str = 'caption',
                 tokens_positive_key: str = 'tokens_positive',
                 *args,
                 **kwargs) -> None:
        self.caption_key = caption_key
        self.tokens_positive_key = tokens_positive_key
        super().__init__(*args, **kwargs)

    def load_data_list(self) -> List[dict]:
        """Load annotations from COCO-style JSON file.

        Returns:
            List[dict]: Annotation data list.
        """
        self.coco = COCO(self.ann_file)
        self.ids = sorted(list(self.coco.imgs.keys()))

        data_list = []
        for img_id in self.ids:
            raw_data_info = self._load_raw_data_info(img_id)
            parsed_data_info = self.parse_data_info(raw_data_info)
            if parsed_data_info is not None:
                data_list.append(parsed_data_info)

        return data_list

    def _load_raw_data_info(self, img_id: int) -> dict:
        """Load raw data info for a single image.

        Args:
            img_id (int): Image ID.

        Returns:
            dict: Raw data info containing image and annotation info.
        """
        coco_img = self.coco.loadImgs(img_id)[0]
        ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=None)
        annos = self.coco.loadAnns(ann_ids)

        return dict(
            img_id=img_id,
            img_info=coco_img,
            ann_info=annos
        )

    def parse_data_info(self, raw_data_info: dict) -> Optional[dict]:
        """Parse raw data info to extract phrases and build instances.

        The key logic:
        1. Extract caption from image info
        2. For each annotation, extract phrase from caption using tokens_positive
        3. Build unique phrase list with local indices
        4. Each annotation's bbox_label is the local index of its phrase

        Args:
            raw_data_info (dict): Raw data info from _load_raw_data_info.

        Returns:
            dict: Parsed data info with texts and instances.
        """
        img_info = raw_data_info['img_info']
        ann_info = raw_data_info['ann_info']

        # Basic image info
        file_name = img_info['file_name']
        img_path = osp.join(self.data_prefix['img'], file_name)
        width = img_info['width']
        height = img_info['height']

        # Extract caption
        caption = img_info.get(self.caption_key, '')
        if not caption:
            return None

        # Build unique phrase list and instances
        phrase_to_id = {}
        texts = []
        instances = []

        for anno in ann_info:
            # Skip crowd annotations
            if anno.get('iscrowd', 0):
                continue

            # Get tokens_positive (list of [start, end] spans)
            tokens_positive = anno.get(self.tokens_positive_key, [])
            if not tokens_positive:
                continue

            # Extract phrase from caption
            # tokens_positive can be [[start, end]] or [[start1, end1], [start2, end2]]
            # Join multiple spans with space
            phrase_parts = []
            for span in tokens_positive:
                if isinstance(span[0], list):
                    # Nested format: [[start, end]]
                    for s in span:
                        phrase_parts.append(caption[s[0]:s[1]])
                else:
                    # Direct format: [start, end]
                    phrase_parts.append(caption[span[0]:span[1]])

            phrase = ' '.join(phrase_parts).strip().lower()
            if not phrase:
                continue

            # Assign local index to phrase
            if phrase not in phrase_to_id:
                phrase_to_id[phrase] = len(phrase_to_id)
                texts.append([phrase])  # Wrap in list for synonym compatibility

            bbox_label = phrase_to_id[phrase]

            # Convert bbox from [x, y, w, h] to [x1, y1, x2, y2]
            bbox = anno['bbox']
            x1, y1 = bbox[0], bbox[1]
            x2, y2 = bbox[0] + bbox[2], bbox[1] + bbox[3]

            instance = {
                'bbox': [x1, y1, x2, y2],
                'bbox_label': bbox_label,
                'ignore_flag': 0
            }
            instances.append(instance)

        # Skip images with no valid instances
        if not instances:
            return None

        data_info = dict(
            img_path=img_path,
            img_id=raw_data_info['img_id'],
            height=height,
            width=width,
            instances=instances,
            texts=texts,
            text=caption,  # Keep original caption for reference
        )

        return data_info
