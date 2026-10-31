# Copyright (c) OpenMMLab. All rights reserved.
import random
from typing import List, Optional

import numpy as np
from mmcv.transforms import BaseTransform

from mmdet.registry import TRANSFORMS
from mmdet.structures.bbox import BaseBoxes


@TRANSFORMS.register_module()
class RandomLoadText(BaseTransform):
    """Unified text sampling transform for mixed multi-modal training.

    This transform handles two scenarios:
    1. Fixed-class datasets (e.g., O365 with 365 classes):
       - num_classes >= max_num_samples
       - Sample positive classes + negative classes
       - Remap gt_bboxes_labels to new indices
       - All masks are True (no padding)

    2. Dynamic-class datasets (e.g., GQA/Flickr with per-image phrases):
       - num_classes < max_num_samples
       - Keep all classes in original order
       - Pad with empty strings to max_num_samples
       - Masks: True for valid, False for padding

    Args:
        max_num_samples (int): Maximum number of class texts per image.
            This ensures uniform tensor shapes across the batch.
            Defaults to 80.
        padding_to_max (bool): Whether to pad to max_num_samples.
            Defaults to True.
        padding_value (str): Value used for padding.
            Defaults to "".

    Input keys:
        - texts: List[List[str]] - per-class texts (each class can have synonyms)
        - gt_bboxes_labels: np.ndarray - original label indices

    Output keys:
        - texts: List[str] - sampled/padded class texts (flat strings)
        - gt_bboxes_labels: np.ndarray - remapped label indices
        - text_masks: List[bool] - True for valid, False for padding

    Example:
        >>> # O365 with 365 classes, max_num_samples=80
        >>> transform = RandomLoadText(max_num_samples=80)
        >>> results = {
        ...     'texts': [['person'], ['car'], ..., ['airplane']],  # 365 classes
        ...     'gt_bboxes_labels': np.array([12, 45, 200])
        ... }
        >>> results = transform(results)
        >>> len(results['texts'])  # 80
        >>> all(results['text_masks'])  # True (no padding)

        >>> # GQA with 3 phrases, max_num_samples=80
        >>> results = {
        ...     'texts': [['red car'], ['tall building'], ['person']],
        ...     'gt_bboxes_labels': np.array([0, 1, 2])
        ... }
        >>> results = transform(results)
        >>> len(results['texts'])  # 80
        >>> results['text_masks'][:3]  # [True, True, True]
        >>> results['text_masks'][3:]  # [False, False, ..., False]
    """

    def __init__(self,
                 max_num_samples: int = 80,
                 padding_to_max: bool = True,
                 padding_value: str = "") -> None:
        self.max_num_samples = max_num_samples
        self.padding_to_max = padding_to_max
        self.padding_value = padding_value

    def transform(self, results: dict) -> dict:
        """Transform function.

        Args:
            results (dict): Result dict containing texts and gt_bboxes_labels.

        Returns:
            dict: Transformed result dict with sampled/padded texts and masks.
        """
        texts = results['texts']  # List[List[str]]
        gt_bboxes = results.get('gt_bboxes')
        gt_labels = results.get('gt_bboxes_labels')

        # Handle BaseBoxes
        if isinstance(gt_bboxes, BaseBoxes):
            gt_bboxes = gt_bboxes.tensor.numpy()
        elif gt_bboxes is not None and hasattr(gt_bboxes, 'numpy'):
            gt_bboxes = gt_bboxes.numpy()

        if gt_labels is not None and hasattr(gt_labels, 'numpy'):
            gt_labels = gt_labels.numpy()

        num_classes = len(texts)

        # Get positive labels (classes that have at least one bbox)
        if gt_labels is not None and len(gt_labels) > 0:
            positive_labels = set(gt_labels.tolist())
        else:
            positive_labels = set()

        if num_classes >= self.max_num_samples:
            # O365 path: positive + negative sampling with label remapping
            sampled_texts, new_labels, masks = self._sample_with_negatives(
                texts, gt_labels, positive_labels)
        else:
            # GQA/Flickr path: keep all, pad with empty strings
            sampled_texts, new_labels, masks = self._pad_to_max(
                texts, gt_labels)

        # Update results
        results['texts'] = sampled_texts
        if new_labels is not None:
            results['gt_bboxes_labels'] = new_labels
        results['text_masks'] = masks

        return results

    def _sample_with_negatives(
            self,
            texts: List[List[str]],
            gt_labels: Optional[np.ndarray],
            positive_labels: set
    ) -> tuple:
        """Sample positive and negative classes for fixed-class datasets.

        Args:
            texts: List of class texts with synonyms.
            gt_labels: Original label indices.
            positive_labels: Set of positive label indices.

        Returns:
            tuple: (sampled_texts, new_labels, masks)
        """
        num_classes = len(texts)
        num_pos = len(positive_labels)
        num_neg = self.max_num_samples - num_pos

        # Get candidate negative labels
        candidate_neg = [i for i in range(num_classes) if i not in positive_labels]

        # Sample negatives
        if num_neg > 0 and len(candidate_neg) > 0:
            sampled_neg = random.sample(candidate_neg, min(num_neg, len(candidate_neg)))
        else:
            sampled_neg = []

        # Combine positive and negative, then shuffle
        sampled_indices = list(positive_labels) + sampled_neg
        random.shuffle(sampled_indices)

        # Truncate if needed
        if len(sampled_indices) > self.max_num_samples:
            # Keep all positives, truncate negatives
            pos_list = list(positive_labels)
            neg_list = [i for i in sampled_indices if i not in positive_labels]
            max_neg = self.max_num_samples - len(pos_list)
            sampled_indices = pos_list + neg_list[:max_neg]
            random.shuffle(sampled_indices)

        # Build label remap: old_index -> new_index
        label_map = {old: new for new, old in enumerate(sampled_indices)}

        # Remap labels
        if gt_labels is not None and len(gt_labels) > 0:
            new_labels = np.array([label_map[l] for l in gt_labels], dtype=np.int64)
        else:
            new_labels = gt_labels

        # Extract texts (pick first synonym for each class)
        sampled_texts = [self._get_text(texts[i]) for i in sampled_indices]

        # All are valid (no padding needed for this path)
        masks = [True] * len(sampled_texts)

        # Pad if needed (when num_pos + num_neg < max_num_samples)
        if self.padding_to_max and len(sampled_texts) < self.max_num_samples:
            pad_count = self.max_num_samples - len(sampled_texts)
            sampled_texts.extend([self.padding_value] * pad_count)
            masks.extend([False] * pad_count)

        return sampled_texts, new_labels, masks

    def _pad_to_max(
            self,
            texts: List[List[str]],
            gt_labels: Optional[np.ndarray]
    ) -> tuple:
        """Pad texts to max_num_samples for dynamic-class datasets.

        Args:
            texts: List of class texts with synonyms.
            gt_labels: Original label indices (no remapping needed).

        Returns:
            tuple: (sampled_texts, gt_labels, masks)
        """
        # Extract texts (pick first synonym for each class)
        sampled_texts = [self._get_text(t) for t in texts]
        masks = [True] * len(sampled_texts)

        # Pad to max_num_samples
        if self.padding_to_max:
            pad_count = self.max_num_samples - len(sampled_texts)
            if pad_count > 0:
                sampled_texts.extend([self.padding_value] * pad_count)
                masks.extend([False] * pad_count)

        return sampled_texts, gt_labels, masks

    def _get_text(self, text_item: List[str]) -> str:
        """Get text from a text item (may have synonyms).

        Args:
            text_item: List of synonyms for a class.

        Returns:
            str: Selected text (randomly picks one if multiple synonyms).
        """
        if isinstance(text_item, list):
            if len(text_item) == 0:
                return self.padding_value
            elif len(text_item) == 1:
                return text_item[0]
            else:
                # Random pick from synonyms
                return random.choice(text_item)
        else:
            return str(text_item)

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(max_num_samples={self.max_num_samples}, '
        repr_str += f'padding_to_max={self.padding_to_max}, '
        repr_str += f'padding_value={repr(self.padding_value)})'
        return repr_str
