# Copyright (c) OpenMMLab. All rights reserved.
"""Framework-independent FG-OVD annotation validation."""

import math
from collections import OrderedDict
from typing import Dict, List


def _index_unique(items: List[dict], kind: str,
                  source: str) -> Dict[int, dict]:
    """Index schema objects by ID while rejecting malformed IDs."""
    indexed = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f'{source}: {kind} entries must be objects')
        item_id = item.get('id')
        if not isinstance(item_id, int):
            raise ValueError(
                f'{source}: {kind} id must be an integer: {item_id}')
        if item_id in indexed:
            raise ValueError(f'{source}: duplicate {kind} id: {item_id}')
        indexed[item_id] = item
    return indexed


def _validate_bbox(annotation: dict, image: dict, source: str) -> None:
    """Validate a source COCO-format bounding box."""
    bbox = annotation.get('bbox')
    annotation_id = annotation.get('id')
    if (not isinstance(bbox, list) or len(bbox) != 4 or not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in bbox)):
        raise ValueError(
            f'{source}: annotation {annotation_id} has invalid bbox: {bbox}')
    x, y, width, height = bbox
    if width <= 0 or height <= 0:
        raise ValueError(
            f'{source}: annotation {annotation_id} bbox width/height must '
            'be positive')
    tolerance = 1e-5
    if (x < -tolerance or y < -tolerance
            or x + width > image['width'] + tolerance
            or y + height > image['height'] + tolerance):
        raise ValueError(
            f'{source}: annotation {annotation_id} bbox is outside image '
            'bounds')


def audit_fg_ovd_data(data: dict, source: str = '<memory>') -> dict:
    """Validate an official FG-OVD JSON object."""
    if not isinstance(data, dict):
        raise ValueError(f'{source}: dataset must be an object')
    for key in ('images', 'annotations', 'categories'):
        if not isinstance(data.get(key), list):
            raise ValueError(f'{source}: {key} must be a list')

    images = _index_unique(data['images'], 'image', source)
    categories = _index_unique(data['categories'], 'category', source)
    _index_unique(data['annotations'], 'annotation', source)

    for image in images.values():
        if (not isinstance(image.get('file_name'), str)
                or not image['file_name']):
            raise ValueError(
                f"{source}: image {image['id']} has invalid file_name")
        for dimension in ('width', 'height'):
            value = image.get(dimension)
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(
                    f"{source}: image {image['id']} has invalid {dimension}")
    for category in categories.values():
        if (not isinstance(category.get('name'), str)
                or not category['name'].strip()):
            raise ValueError(
                f"{source}: category {category['id']} has invalid name")

    queries = OrderedDict()
    for annotation in data['annotations']:
        annotation_id = annotation['id']
        image_id = annotation.get('image_id')
        positive_id = annotation.get('category_id')
        if image_id not in images:
            raise ValueError(
                f'{source}: annotation {annotation_id} references unknown '
                'image')
        if positive_id not in categories:
            raise ValueError(
                f'{source}: annotation {annotation_id} references unknown '
                'positive category')

        negatives = annotation.get('neg_category_ids')
        if not isinstance(negatives, list):
            raise ValueError(
                f'{source}: annotation {annotation_id} neg_category_ids '
                'must be a list')
        if len(negatives) != len(set(negatives)):
            raise ValueError(
                f'{source}: annotation {annotation_id} has duplicate '
                'negative category')
        for category_id in negatives:
            if category_id == positive_id:
                raise ValueError(
                    f'{source}: annotation {annotation_id} uses the positive '
                    'category as a negative')
            if category_id not in categories:
                raise ValueError(
                    f'{source}: annotation {annotation_id} references unknown '
                    f'negative category {category_id}')

        _validate_bbox(annotation, images[image_id], source)
        area = annotation.get('area')
        if area is not None and (not isinstance(area, (int, float))
                                 or not math.isfinite(area) or area < 0):
            raise ValueError(
                f'{source}: annotation {annotation_id} has invalid area')
        query_key = (image_id, positive_id, tuple(negatives))
        queries.setdefault(query_key, []).append(annotation)

    return {
        'images': len(images),
        'annotations': len(data['annotations']),
        'categories': len(categories),
        'queries': len(queries),
    }
