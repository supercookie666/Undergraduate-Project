# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, Optional
import json
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadClassTextPrompts(BaseTransform):
    """Load text prompts for class labels during evaluation.

    This transform provides text prompts for evaluation pipelines in
    Grounding DINO and similar text-based detection models.

    Args:
        label_map_file (str, optional): Path to JSON file mapping labels to text.
        default_text (str, optional): Default text prompt if no label map provided.
        concat_classes (bool): Whether to concatenate all class names into one prompt.
            Default: True.
    """

    def __init__(self,
                 label_map_file: Optional[str] = None,
                 default_text: Optional[str] = None,
                 concat_classes: bool = True,
                 use_chunked_text: bool = True):
        self.label_map_file = label_map_file
        self.default_text = default_text
        self.concat_classes = concat_classes
        self.use_chunked_text = use_chunked_text
        self.label_map = None

        if label_map_file:
            with open(label_map_file, 'r') as f:
                self.label_map = json.load(f)

    def transform(self, results: Dict) -> Dict:
        """Transform function to add text prompts.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Result dict with added text prompts.
        """
        # If text already exists, don't override
        if 'text' in results:
            return results

        if self.label_map:
            if self.use_chunked_text:
                # For chunked inference, use a simple generic text
                # The actual class names will be handled by chunked prediction
                text = "vehicles. cars. automobiles."
            elif self.concat_classes:
                # Create a single text prompt with all classes (may exceed token limit)
                class_names = list(self.label_map.values())
                text = '. '.join(class_names) + '.'
            else:
                # For specific label, but this requires knowing which labels are present
                # For evaluation, we typically want all possible classes
                text = '. '.join(self.label_map.values()) + '.'
        elif self.default_text:
            text = self.default_text
        else:
            # Fallback text
            text = "objects."

        results['text'] = text
        results['custom_entities'] = True  # Indicate we're using custom entity list

        # For evaluation, we don't have specific tokens_positive since we're
        # looking for all possible classes
        if 'tokens_positive' not in results:
            results['tokens_positive'] = None

        return results