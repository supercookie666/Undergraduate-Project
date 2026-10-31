# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from mmengine.model import BaseModel
from torch import nn

try:
    from transformers import CLIPTokenizerFast
    from transformers import CLIPTextModel as HFCLIPTextModel
except ImportError:
    CLIPTokenizerFast = None
    HFCLIPTextModel = None

from mmdet.registry import MODELS
from .clip_text import CLIPTextEncoder


@MODELS.register_module()
class CLIPTextModelIndependent(BaseModel):
    """CLIP text encoder with independent class processing and EOT extraction.

    This model processes each class name independently through CLIP encoder
    and extracts the EOT (end-of-text) embedding for sentence-level
    representation. This approach solves the token length limitation by
    avoiding concatenation of all class names.

    Key advantages:
    - Each class uses only 4-5 tokens (vs 320+ for concatenation)
    - No SOT pollution between classes
    - Supports arbitrary number of classes (1000+)
    - Pure sentence-level semantics

    Args:
        name (str): Name of pretrained CLIP model from HuggingFace.
            Options:
            - 'openai/clip-vit-base-patch32' (hidden_size=512)
            - 'openai/clip-vit-base-patch16' (hidden_size=512)
            - 'openai/clip-vit-large-patch14' (hidden_size=768)
            Defaults to 'openai/clip-vit-base-patch32'.
        max_tokens (int, optional): Maximum number of tokens. CLIP's
            architecture has a fixed maximum of 77 tokens.
            Defaults to 77.
        pad_to_max (bool, optional): Whether to pad tokens to max_tokens.
            For independent processing, this can be False to save computation.
            Defaults to False.
        prompt_template (str, optional): Template for text prompting to
            improve CLIP performance. Use {} as placeholder for class names.
            Example: "a photo of a {}". If None, no template is applied.
            Defaults to None.
        num_layers_of_embedded (int, optional): Number of final layers to
            average for embeddings. Defaults to 1.
        use_checkpoint (bool, optional): Whether to use gradient checkpointing
            to save memory. Defaults to False.

    Example:
        >>> model = CLIPTextModelIndependent(
        ...     name='openai/clip-vit-base-patch32',
        ...     prompt_template='a photo of a {}')
        >>> class_names = ['person', 'car', 'bicycle']
        >>> output = model(class_names)
        >>> print(output['eot_embeddings'].shape)  # [3, 512]
        >>> print(output['num_classes'])  # 3
    """

    def __init__(self,
                 name: str = 'openai/clip-vit-base-patch32',
                 max_tokens: int = 77,
                 pad_to_max: bool = False,
                 prompt_template: Optional[str] = None,
                 num_layers_of_embedded: int = 1,
                 use_checkpoint: bool = False,
                 freeze: bool = False,
                 **kwargs) -> None:

        super().__init__(**kwargs)
        self.max_tokens = max_tokens
        self.pad_to_max = pad_to_max
        self.prompt_template = prompt_template
        self.freeze = freeze

        if CLIPTokenizerFast is None:
            raise RuntimeError(
                'transformers is not installed, please install it by: '
                'pip install transformers.')

        # Use CLIPTokenizerFast for fast tokenization
        self.tokenizer = CLIPTokenizerFast.from_pretrained(name)

        # Build CLIP text encoder
        from collections import OrderedDict
        self.language_backbone = nn.Sequential(
            OrderedDict([('body',
                          CLIPTextEncoder(
                              name,
                              num_layers_of_embedded=num_layers_of_embedded,
                              use_checkpoint=use_checkpoint))]))

        # Freeze CLIP text encoder if requested
        # This eliminates DDP unused parameters issue and reduces memory
        if freeze:
            for param in self.language_backbone.parameters():
                param.requires_grad = False

    def _apply_prompt_template(self,
                                captions: Sequence[str]) -> Sequence[str]:
        """Apply prompt template to captions if configured.

        Args:
            captions (Sequence[str]): List of class names.

        Returns:
            Sequence[str]: Processed captions with template applied.

        Example:
            >>> model = CLIPTextModelIndependent(prompt_template='a photo of a {}')
            >>> model._apply_prompt_template(['car', 'person'])
            ['a photo of a car', 'a photo of a person']
        """
        if self.prompt_template is None:
            return captions

        processed = []
        for caption in captions:
            if isinstance(caption, str):
                # Check if already templated to avoid double application
                if any(word in caption.lower()
                       for word in ['photo of', 'image of', 'picture of']):
                    processed.append(caption)
                else:
                    processed.append(self.prompt_template.format(caption))
            else:
                processed.append(caption)

        return processed

    def forward(self, captions: Sequence[str]) -> dict:
        """Forward pass with independent class processing and EOT extraction.

        This method processes each class name independently through CLIP encoder
        in a single batch forward pass (GPU parallel), then extracts the EOT
        embedding for each class as its sentence-level representation.

        Args:
            captions (Sequence[str]): List of class names.
                Example: ["person", "car", "bicycle"]
                Each class is processed independently.

        Returns:
            dict: Dictionary containing:
                - eot_embeddings (Tensor): [num_classes, hidden_dim]
                    EOT embedding for each class
                - num_classes (int): Number of classes
                - embedded (Tensor): [num_classes, hidden_dim]
                    Same as eot_embeddings for interface compatibility
                - masks (Tensor): [num_classes]
                    All ones (no padding needed for independent processing)
                - text_token_mask (Tensor): [num_classes]
                    Same as masks for compatibility

        Example:
            >>> model = CLIPTextModelIndependent()
            >>> class_names = ['red car', 'blue truck', 'black motorcycle']
            >>> output = model(class_names)
            >>> print(output['eot_embeddings'].shape)  # [3, 512]
            >>> print(output['num_classes'])  # 3
            >>> print(output['masks'])  # tensor([True, True, True])
        """
        # 1. Apply prompt template if configured
        processed_captions = self._apply_prompt_template(captions)

        # 2. Batch tokenize all classes (GPU parallel)
        # Use padding='longest' to only pad to the longest sequence in batch
        # This saves computation compared to padding to max_tokens
        tokenized = self.tokenizer(
            processed_captions,
            max_length=self.max_tokens,
            padding='max_length' if self.pad_to_max else 'longest',
            truncation=True,
            return_tensors='pt')

        # Move to device
        if hasattr(self, 'device'):
            device = self.device
        else:
            device = next(self.language_backbone.parameters()).device

        tokenized = {k: v.to(device) for k, v in tokenized.items()}

        # 3. Forward through CLIP encoder
        # This processes all classes in parallel (batch forward)
        language_dict_features = self.language_backbone(tokenized)

        # language_dict_features['embedded']: [num_classes, seq_len, hidden_dim]
        # language_dict_features['masks']: [num_classes, seq_len]

        # 4. Extract EOT position for each class
        # EOT is at the position of the last non-padding token
        # attention_mask: [num_classes, seq_len], 1 for valid tokens, 0 for padding
        attention_mask = tokenized['attention_mask']
        eot_indices = attention_mask.sum(dim=1) - 1  # [num_classes]

        # 5. Gather EOT embeddings using advanced indexing (fully differentiable)
        embedded = language_dict_features['embedded']
        batch_indices = torch.arange(
            len(captions), device=eot_indices.device)
        eot_embeddings = embedded[batch_indices, eot_indices, :]
        # eot_embeddings: [num_classes, hidden_dim]

        # 6. Create masks (all ones since each class is valid)
        masks = torch.ones(
            len(captions), dtype=torch.bool, device=eot_embeddings.device)

        # 7. Return sentence-level features
        return {
            'eot_embeddings':
            eot_embeddings,  # [num_classes, hidden_dim]
            'num_classes':
            len(captions),
            'embedded':
            eot_embeddings,  # Same as eot_embeddings for compatibility
            'masks':
            masks,  # [num_classes], all True
            'text_token_mask':
            masks,  # Same as masks for compatibility
            'hidden':
            language_dict_features.get(
                'hidden', embedded),  # For debugging if needed
        }

    def forward_batch(self,
                      batch_texts: List[List[str]],
                      padding_value: str = "") -> dict:
        """Batch forward for per-image different texts.

        This method processes batch texts where each image can have different
        class texts. It efficiently encodes only valid (non-padding) texts
        and scatters the embeddings back to the correct positions.

        Args:
            batch_texts (List[List[str]]): Batch of text lists, shape [B, C].
                Each inner list contains C class names for one image.
                May include empty strings as padding.
            padding_value (str): Value indicating padding positions.
                Defaults to "".

        Returns:
            dict: Dictionary containing:
                - embedded (Tensor): [B, C, hidden_dim] L2 normalized embeddings.
                    Padding positions are filled with zeros.
                - masks (Tensor): [B, C] bool tensor where True indicates valid
                    (non-padding) positions.

        Example:
            >>> model = CLIPTextModelIndependent(freeze=True)
            >>> batch_texts = [
            ...     ["person", "car", "", ""],  # Image 1: 2 valid classes
            ...     ["dog", "cat", "bird", ""]  # Image 2: 3 valid classes
            ... ]
            >>> output = model.forward_batch(batch_texts)
            >>> print(output['embedded'].shape)  # [2, 4, 512]
            >>> print(output['masks'])  # [[True, True, False, False],
            ...                         #  [True, True, True, False]]
        """
        if len(batch_texts) == 0:
            raise ValueError("batch_texts cannot be empty")

        B = len(batch_texts)
        C = len(batch_texts[0])

        # Validate all inner lists have same length
        for i, texts in enumerate(batch_texts):
            if len(texts) != C:
                raise ValueError(
                    f"All inner lists must have same length. "
                    f"Expected {C}, got {len(texts)} at index {i}")

        # 1. Create masks: True for valid, False for padding
        masks = [[t != padding_value and t != "" for t in texts]
                 for texts in batch_texts]
        masks = torch.tensor(masks, dtype=torch.bool, device=self.device)

        # 2. Flatten and filter valid texts for efficient encoding
        all_texts = []
        valid_positions = []
        for b in range(B):
            for c in range(C):
                if masks[b, c]:
                    all_texts.append(batch_texts[b][c])
                    valid_positions.append((b, c))

        # 3. Get hidden dimension
        D = self.language_backbone.body.language_dim

        # 4. Initialize output tensor with zeros
        embedded = torch.zeros(B, C, D, device=self.device, dtype=torch.float32)

        # 5. Encode valid texts only (skip if all are padding)
        if len(all_texts) > 0:
            # Use no_grad for frozen CLIP
            context = torch.no_grad() if self.freeze else torch.enable_grad()
            with context:
                # Apply prompt template
                processed = self._apply_prompt_template(all_texts)

                # Batch tokenize
                tokenized = self.tokenizer(
                    processed,
                    max_length=self.max_tokens,
                    padding='max_length' if self.pad_to_max else 'longest',
                    truncation=True,
                    return_tensors='pt')

                # Move to device
                tokenized = {k: v.to(self.device) for k, v in tokenized.items()}

                # Forward through CLIP encoder
                language_dict_features = self.language_backbone(tokenized)

                # Extract EOT embeddings
                attention_mask = tokenized['attention_mask']
                eot_indices = attention_mask.sum(dim=1) - 1  # [num_valid]

                embedded_all = language_dict_features['embedded']
                batch_indices = torch.arange(
                    len(all_texts), device=eot_indices.device)
                eot_embeddings = embedded_all[batch_indices, eot_indices, :]
                # eot_embeddings: [num_valid, D]

                # L2 normalize
                eot_embeddings = F.normalize(eot_embeddings, p=2, dim=-1)

            # 6. Scatter embeddings back to [B, C, D]
            for i, (b, c) in enumerate(valid_positions):
                embedded[b, c] = eot_embeddings[i]

        return {
            'embedded': embedded,  # [B, C, D]
            'masks': masks,  # [B, C]
        }

    @property
    def device(self):
        """Get device of the model."""
        return next(self.language_backbone.parameters()).device
