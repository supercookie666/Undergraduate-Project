# Copyright (c) OpenMMLab. All rights reserved.
import re
from typing import Optional, Sequence

from mmcv.ops import nms
from mmengine.evaluator import BaseMetric

from mmdet.datasets.api_wrappers import COCO, COCOeval
from mmdet.registry import METRICS

FG_OVD_WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")


def count_fg_ovd_words(text: str) -> int:
    """Count model-independent words in one FG-OVD description."""
    return len(FG_OVD_WORD_PATTERN.findall(text))


@METRICS.register_module()
class FGOVDMetric(BaseMetric):
    """Vocabulary-aware bbox metric for FG-OVD query samples."""

    default_prefix: Optional[str] = 'fg_ovd'

    def __init__(self,
                 num_negatives: int = 10,
                 nms_iou_threshold: float = 0.5,
                 word_length_splits: Optional[Sequence[int]] = None,
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        if num_negatives < 0:
            raise ValueError('num_negatives must be non-negative')
        if not 0 <= nms_iou_threshold <= 1:
            raise ValueError('nms_iou_threshold must be in [0, 1]')
        if word_length_splits is None:
            normalized_splits = None
        else:
            if isinstance(word_length_splits, (str, bytes)):
                raise ValueError(
                    'word_length_splits must contain exactly two integers')
            try:
                normalized_splits = tuple(word_length_splits)
            except TypeError as error:
                raise ValueError(
                    'word_length_splits must contain exactly two integers'
                ) from error
            if (len(normalized_splits) != 2 or any(
                    type(value) is not int for value in normalized_splits)):
                raise ValueError(
                    'word_length_splits must contain exactly two integers')
            if (normalized_splits[0] <= 0
                    or normalized_splits[0] >= normalized_splits[1]):
                raise ValueError(
                    'word_length_splits must be positive and increasing')
        self.num_negatives = num_negatives
        self.nms_iou_threshold = nms_iou_threshold
        self.word_length_splits = normalized_splits

    @staticmethod
    def _validate_sample(sample: dict) -> None:
        required = (
            'img_id',
            'ori_shape',
            'fg_image_id',
            'fg_annotation_ids',
            'fg_positive_id',
            'fg_vocabulary_ids',
            'fg_num_negatives_available',
            'fg_gt_bboxes',
            'fg_gt_areas',
            'fg_gt_iscrowd',
            'pred_instances',
        )
        missing = [key for key in required if key not in sample]
        if missing:
            raise KeyError(f'FG-OVD sample is missing metadata: {missing}')
        vocabulary_ids = sample['fg_vocabulary_ids']
        if (not vocabulary_ids
                or vocabulary_ids[0] != sample['fg_positive_id']):
            raise ValueError(
                'fg_vocabulary_ids must begin with fg_positive_id')
        target_lengths = {
            len(sample['fg_annotation_ids']),
            len(sample['fg_gt_bboxes']),
            len(sample['fg_gt_areas']),
            len(sample['fg_gt_iscrowd']),
        }
        if len(target_lengths) != 1:
            raise ValueError('FG-OVD ground-truth metadata lengths differ')

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Map per-query local predictions back to official category IDs."""
        for data_sample in data_samples:
            sample = (
                data_sample.to_dict()
                if hasattr(data_sample, 'to_dict') else data_sample)
            self._validate_sample(sample)
            positive_word_count = None
            if self.word_length_splits is not None:
                text = sample.get('text')
                if (not isinstance(text, (list, tuple)) or not text
                        or not isinstance(text[0], str)
                        or not text[0].strip()):
                    raise ValueError(
                        'word-length evaluation requires non-empty positive '
                        'text')
                positive_word_count = count_fg_ovd_words(text[0])
                if positive_word_count == 0:
                    raise ValueError(
                        'word-length evaluation requires positive text with '
                        'words')
            vocabulary_ids = list(sample['fg_vocabulary_ids'])
            pred = sample['pred_instances']
            boxes = pred['bboxes'].detach().cpu()
            scores = pred['scores'].detach().cpu()
            labels = pred['labels'].detach().cpu()
            if len(boxes):
                _, keep = nms(boxes, scores, self.nms_iou_threshold)
                boxes = boxes[keep]
                scores = scores[keep]
                labels = labels[keep]

            predictions = []
            for box, score, label in zip(boxes, scores, labels):
                local_label = int(label)
                if local_label < 0 or local_label >= len(vocabulary_ids):
                    continue
                x1, y1, x2, y2 = box.tolist()
                predictions.append({
                    'bbox': [x1, y1, x2 - x1, y2 - y1],
                    'score': float(score),
                    'category_id': vocabulary_ids[local_label],
                })

            result = {
                'query_id':
                int(sample['img_id']),
                'source_image_id':
                int(sample['fg_image_id']),
                'height':
                int(sample['ori_shape'][0]),
                'width':
                int(sample['ori_shape'][1]),
                'positive_id':
                int(sample['fg_positive_id']),
                'vocabulary_ids':
                vocabulary_ids,
                'num_negatives_available':
                int(sample['fg_num_negatives_available']),
                'annotation_ids':
                list(sample['fg_annotation_ids']),
                'gt_bboxes':
                list(sample['fg_gt_bboxes']),
                'gt_areas':
                list(sample['fg_gt_areas']),
                'gt_iscrowd':
                list(sample['fg_gt_iscrowd']),
                'predictions':
                predictions,
            }
            if positive_word_count is not None:
                result['positive_word_count'] = positive_word_count
            self.results.append(result)

    @staticmethod
    def _empty_metrics(results: Sequence[dict]) -> dict:
        return {
            'bbox_mAP': 0.0,
            'bbox_mAP_50': 0.0,
            'bbox_mAP_75': 0.0,
            'num_queries': len(results),
            'num_images': len({item['source_image_id']
                               for item in results}),
        }

    def _compute_selected_metrics(self, selected: Sequence[dict]) -> dict:
        """Run the existing COCO bbox evaluation on selected queries."""
        if not selected:
            return self._empty_metrics(selected)

        image_groups = {}
        for result in selected:
            source_image_id = result['source_image_id']
            image_size = (result['height'], result['width'])
            if source_image_id in image_groups:
                existing = image_groups[source_image_id]
                if (existing['height'], existing['width']) != image_size:
                    raise ValueError(
                        'Inconsistent dimensions for FG-OVD source image '
                        f'{source_image_id}')
                existing['queries'].append(result)
            else:
                image_groups[source_image_id] = {
                    'height': result['height'],
                    'width': result['width'],
                    'queries': [result],
                }

        images = [{
            'id': source_image_id,
            'height': group['height'],
            'width': group['width'],
        } for source_image_id, group in image_groups.items()]
        annotations = []
        category_ids = set()
        predictions = []
        annotation_index = 1
        seen_annotation_ids = set()
        for source_image_id, group in image_groups.items():
            for result in group['queries']:
                category_ids.update(result['vocabulary_ids'])
                for annotation_id, box, area, iscrowd in zip(
                        result['annotation_ids'], result['gt_bboxes'],
                        result['gt_areas'], result['gt_iscrowd']):
                    if annotation_id in seen_annotation_ids:
                        continue
                    seen_annotation_ids.add(annotation_id)
                    x1, y1, x2, y2 = box
                    annotations.append({
                        'id': annotation_index,
                        'image_id': source_image_id,
                        'category_id': result['positive_id'],
                        'bbox': [x1, y1, x2 - x1, y2 - y1],
                        'area': area,
                        'iscrowd': iscrowd,
                    })
                    annotation_index += 1
                for prediction in result['predictions']:
                    predictions.append({
                        'image_id': source_image_id,
                        **prediction,
                    })

        if not predictions:
            return self._empty_metrics(selected)

        coco_gt = COCO()
        coco_gt.dataset = {
            'images':
            images,
            'annotations':
            annotations,
            'categories': [{
                'id': category_id,
                'name': str(category_id),
            } for category_id in sorted(category_ids)],
        }
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(predictions)
        evaluator = COCOeval(coco_gt, coco_dt, 'bbox')
        evaluator.params.imgIds = [image['id'] for image in images]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        return {
            'bbox_mAP': round(float(evaluator.stats[0]), 3),
            'bbox_mAP_50': round(float(evaluator.stats[1]), 3),
            'bbox_mAP_75': round(float(evaluator.stats[2]), 3),
            'num_queries': len(selected),
            'num_images': len({item['source_image_id']
                               for item in selected}),
        }

    def _word_length_group(self, word_count: int) -> str:
        """Map one positive-description length to a configured group."""
        short_max, middle_max = self.word_length_splits
        if word_count <= short_max:
            return 'short'
        if word_count <= middle_max:
            return 'middle'
        return 'long'

    def compute_metrics(self, results: list) -> dict:
        """Evaluate overall and optional word-length FG-OVD subsets."""
        selected = [
            result for result in results
            if result['num_negatives_available'] >= self.num_negatives
        ]
        metrics = self._compute_selected_metrics(selected)
        if self.word_length_splits is None:
            return metrics

        grouped_results = {
            'short': [],
            'middle': [],
            'long': [],
        }
        for result in selected:
            group = self._word_length_group(result['positive_word_count'])
            grouped_results[group].append(result)

        for group, group_results in grouped_results.items():
            group_metrics = self._compute_selected_metrics(group_results)
            metrics.update({
                f'{group}_{key}': value
                for key, value in group_metrics.items()
            })
        return metrics
