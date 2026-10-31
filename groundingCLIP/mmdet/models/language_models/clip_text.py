# Copyright (c) OpenMMLab. All rights reserved.
from collections import OrderedDict
from contextlib import nullcontext
from typing import Optional, Sequence

import torch
from mmengine.model import BaseModel
from torch import nn

try:
    from transformers import CLIPTextConfig, CLIPTokenizerFast
    from transformers import CLIPTextModel as HFCLIPTextModel
except ImportError:
    CLIPTokenizerFast = None
    HFCLIPTextModel = None
    CLIPTextConfig = None

from mmdet.registry import MODELS


@MODELS.register_module()
class CLIPTextModel(BaseModel):
    """CLIP text encoder for language embedding.

    This model wraps the HuggingFace CLIP text encoder to match the interface
    expected by GroundingDINO and other vision-language detectors.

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
            Defaults to True.
        prompt_template (str, optional): Template for text prompting to
            improve CLIP performance. Use {} as placeholder for class names.
            Example: "a photo of a {}". If None, no template is applied.
            Defaults to None.
        num_layers_of_embedded (int, optional): Number of final layers to
            average for embeddings. Defaults to 1.
        use_checkpoint (bool, optional): Whether to use gradient checkpointing
            to save memory. Defaults to False.
        freeze (bool, optional): Whether to freeze the CLIP text encoder.
            Defaults to False.
    """

    def __init__(self,
                 name: str = 'openai/clip-vit-base-patch32',
                 max_tokens: int = 77,
                 pad_to_max: bool = True,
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

        # Use CLIPTokenizerFast for compatibility with GroundingDINO
        # Fast tokenizer supports char_to_token() for token mapping.
        self.tokenizer = CLIPTokenizerFast.from_pretrained(name)
        self.language_backbone = nn.Sequential(
            OrderedDict([('body',
                          CLIPTextEncoder(
                              name,
                              num_layers_of_embedded=num_layers_of_embedded,
                              use_checkpoint=use_checkpoint))]))

        if freeze:
            for param in self.language_backbone.parameters():
                param.requires_grad = False

    def _apply_prompt_template(self,
                                captions: Sequence[str]) -> Sequence[str]:
        """Apply prompt template to captions if configured.

        Args:
            captions (Sequence[str]): List of text captions.

        Returns:
            Sequence[str]: Processed captions with template applied.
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

    def forward(self, captions: Sequence[str], **kwargs) -> dict:
        """Forward function.

        Args:
            captions (Sequence[str]): List of text captions.

        Returns:
            dict: Dictionary containing:
                - 'embedded': Token-level embeddings [batch, seq_len,
                  hidden_dim]
                - 'masks': Attention mask [batch, seq_len]
                - 'hidden': Last hidden layer [batch, seq_len, hidden_dim]
                - 'text_token_mask': Boolean mask for valid tokens
                  [batch, seq_len]
        """
        device = next(self.language_backbone.parameters()).device

        # Apply prompt template if configured
        processed_captions = self._apply_prompt_template(captions)

        # Tokenize
        tokenized = self.tokenizer(
            processed_captions,
            max_length=self.max_tokens,
            padding='max_length' if self.pad_to_max else 'longest',
            truncation=True,
            return_tensors='pt').to(device)

        # Forward through encoder
        context = torch.no_grad() if self.freeze else nullcontext()
        with context:
            language_dict_features = self.language_backbone(tokenized)

        # Add text_token_mask for compatibility with GroundingDINO
        # CLIP uses attention_mask where 1 = valid token, 0 = padding
        language_dict_features['text_token_mask'] = \
            tokenized.attention_mask.bool()

        # Add position_ids for compatibility with GroundingDINO encoder
        # Generate sequential position IDs [0, 1, 2, ..., seq_len-1]
        batch_size, seq_len = tokenized.input_ids.shape
        position_ids = torch.arange(seq_len, dtype=torch.long,
                                     device=device).unsqueeze(0).expand(
                                         batch_size, -1)
        language_dict_features['position_ids'] = position_ids

        return language_dict_features


class CLIPTextEncoder(nn.Module):
    """CLIP text encoder wrapper.

    Args:
        name (str): Name of pretrained CLIP model from HuggingFace.
        num_layers_of_embedded (int, optional): Number of final layers to
            average for embeddings. Defaults to 1.
        use_checkpoint (bool, optional): Whether to use gradient checkpointing.
            Defaults to False.
    """

    def __init__(self,
                 name: str,
                 num_layers_of_embedded: int = 1,
                 use_checkpoint: bool = False):
        super().__init__()

        if HFCLIPTextModel is None:
            raise RuntimeError(
                'transformers is not installed, please install it by: '
                'pip install transformers.')

        # Load config and model
        config = CLIPTextConfig.from_pretrained(name)
        config.gradient_checkpointing = use_checkpoint

        self.model = HFCLIPTextModel.from_pretrained(name, config=config)
        self.language_dim = config.hidden_size
        self.num_layers_of_embedded = num_layers_of_embedded

    def forward(self, x) -> dict:
        """Forward function.

        Args:
            x (dict): Tokenized inputs containing 'input_ids' and
                'attention_mask'.

        Returns:
            dict: Dictionary with 'embedded', 'masks', and 'hidden' keys.
        """
        # CLIP expects input_ids and attention_mask
        outputs = self.model(
            input_ids=x['input_ids'],
            attention_mask=x['attention_mask'],
            output_hidden_states=True)

        # Get hidden states (includes input embeddings + all layer outputs)
        # outputs.hidden_states has 13 elements for 12-layer model:
        # [input_embeddings, layer1, layer2, ..., layer12]
        encoded_layers = outputs.hidden_states[1:]  # Skip input embeddings

        # Average last N layers
        features = torch.stack(encoded_layers[-self.num_layers_of_embedded:],
                               1).mean(1)
        features = features / self.num_layers_of_embedded

        # Apply mask to zero out padding tokens
        mask = x['attention_mask']
        if mask.dim() == 2:
            embedded = features * mask.unsqueeze(-1).float()
        else:
            embedded = features

        # Convert mask to bool for PyTorch 2.x compatibility
        # PyTorch 2.x MultiheadAttention requires bool or float type masks
        return {
            'embedded': embedded,
            'masks': mask.bool(),
            'hidden': encoded_layers[-1]
        }
