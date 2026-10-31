# Copyright (c) OpenMMLab. All rights reserved.
"""Orthogonal semantic preservation for GroundingCLIP adaptation."""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.logging import MMLogger
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from .grounding_dino_independent_no_text_self_attention import (
    GroundingDINOIndependentNoTextSelfAttention, )


@MODELS.register_module()
class GroundingDINOIndependentNoTextSelfAttentionOSP(
        GroundingDINOIndependentNoTextSelfAttention):
    """GroundingCLIP with training-only orthogonal semantic preservation.

    A frozen copy of the original model supplies visual-memory targets on the
    same Stanford Cars images used by the detection objective.  Changes inside
    the span of the Cars text embeddings are allowed, while changes in its
    orthogonal complement are penalized.  The teacher, basis, and EMA state are
    deliberately kept outside ``state_dict`` so the resulting checkpoint is a
    normal single-model GroundingCLIP checkpoint.

    Args:
        osp_cfg (dict): OSP hyperparameters and freezing switches.
    """

    def __init__(self,
                 *args,
                 osp_cfg: Optional[Dict] = None,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        cfg = dict(
            semantic_batch=2,
            max_points=1024,
            target_ratio_start=0.02,
            target_ratio=0.20,
            ratio_ramp_steps=4000,
            ema_decay=0.95,
            lambda_min=0.01,
            lambda_max=1.0e12,
            ratio_ceiling=0.35,
            epsilon=1.0e-12,
            expected_num_classes=189,
            freeze_language_model=True,
            freeze_text_projection=True,
            freeze_regression_head=False,
            freeze_classification_calibration=False,
        )
        if osp_cfg is not None:
            cfg.update(osp_cfg)
        self._validate_osp_cfg(cfg)
        self.osp_cfg = cfg

        # ``object.__setattr__`` avoids registering the training-only teacher.
        # Consequently it is absent from optimizer groups and checkpoints.
        object.__setattr__(self, '_osp_teacher', None)
        object.__setattr__(self, '_osp_basis', None)
        object.__setattr__(self, '_osp_class_names', None)
        object.__setattr__(self, '_osp_student_state', None)
        object.__setattr__(self, '_osp_ema_detection', None)
        object.__setattr__(self, '_osp_ema_preservation', None)
        object.__setattr__(self, '_osp_balance_steps', 0)
        self._osp_capture_student = False
        self._osp_runtime_enabled = True
        self._osp_freeze_counts = self._freeze_protected_parameters()

    @staticmethod
    def _validate_osp_cfg(cfg: Dict) -> None:
        """Validate the OSP configuration before allocating a teacher."""
        if int(cfg['semantic_batch']) < 1:
            raise ValueError('semantic_batch must be positive')
        if int(cfg['max_points']) < 1:
            raise ValueError('max_points must be positive')
        if not 0.0 <= float(cfg['target_ratio_start']) <= 2.0:
            raise ValueError('target_ratio_start must be in [0, 2]')
        if not 0.0 < float(cfg['target_ratio']) <= 2.0:
            raise ValueError('target_ratio must be in (0, 2]')
        if float(cfg['target_ratio_start']) > float(cfg['target_ratio']):
            raise ValueError('target_ratio_start must not exceed target_ratio')
        if int(cfg['ratio_ramp_steps']) < 1:
            raise ValueError('ratio_ramp_steps must be positive')
        if not 0.0 <= float(cfg['ema_decay']) < 1.0:
            raise ValueError('ema_decay must be in [0, 1)')
        if float(cfg['lambda_min']) < 0.0:
            raise ValueError('lambda_min must be non-negative')
        if float(cfg['lambda_max']) <= float(cfg['lambda_min']):
            raise ValueError('lambda_max must exceed lambda_min')
        if float(cfg['ratio_ceiling']) < float(cfg['target_ratio']):
            raise ValueError('ratio_ceiling must be at least target_ratio')

    def _protected_modules(self) -> List[nn.Module]:
        """Return modules corresponding to YOLOE OSP protected components."""
        modules: List[nn.Module] = []
        if self.osp_cfg['freeze_language_model']:
            modules.append(self.language_model)
        if self.osp_cfg['freeze_text_projection']:
            modules.append(self.text_feat_map)
        if self.osp_cfg['freeze_regression_head']:
            modules.append(self.bbox_head.reg_branches)
        if self.osp_cfg['freeze_classification_calibration']:
            modules.append(self.bbox_head.cls_branches)
        return modules

    def _freeze_protected_parameters(self) -> Dict[str, int]:
        """Freeze text alignment, box regression, and score calibration."""
        protected_ids = {
            id(parameter)
            for module in self._protected_modules()
            for parameter in module.parameters()
        }
        trainable = 0
        frozen = 0
        for parameter in self.parameters():
            if id(parameter) in protected_ids:
                parameter.requires_grad_(False)
                frozen += parameter.numel()
            elif parameter.requires_grad:
                trainable += parameter.numel()
        for module in self._protected_modules():
            module.eval()
        return dict(trainable=trainable, frozen=frozen)

    def train(self, mode: bool = True) -> nn.Module:
        """Keep protected modules in evaluation mode during adaptation."""
        output = super().train(mode)
        if mode:
            for module in self._protected_modules():
                module.eval()
        return output

    def forward_encoder(self, *args, **kwargs) -> Dict:
        """Capture differentiable student memory only during OSP training."""
        output = super().forward_encoder(*args, **kwargs)
        if self.training and self._osp_capture_student:
            object.__setattr__(
                self,
                '_osp_student_state',
                (output['memory'], output.get('memory_mask')),
            )
        return output

    def _get_batch_class_names(
        self,
        batch_data_samples: OptSampleList,
    ) -> Tuple[List[str], bool]:
        """Return the common Cars vocabulary and whether texts are batched."""
        if self._has_per_image_texts(batch_data_samples):
            batch_names = [list(sample.texts) for sample in batch_data_samples]
            first = batch_names[0]
            if any(names != first for names in batch_names[1:]):
                raise ValueError(
                    'GroundingCLIP OSP requires one shared task vocabulary')
            return first, True
        prompts = batch_data_samples[0].text
        return self._parse_class_names(prompts), False

    def _prepare_text_dict(
        self,
        network: nn.Module,
        class_names: Sequence[str],
        batch_data_samples: OptSampleList,
        per_image: bool,
    ) -> Dict:
        """Build text inputs exactly as the detector's loss path does."""
        if per_image:
            batch_texts = [list(sample.texts) for sample in batch_data_samples]
            text_dict = network.language_model.forward_batch(batch_texts)
            batch_size, num_classes, width = text_dict['embedded'].shape
            embedded = text_dict['embedded'].reshape(batch_size * num_classes,
                                                     width)
            embedded = network.text_feat_map(embedded)
            text_dict['embedded'] = embedded.reshape(batch_size, num_classes,
                                                     -1)
            return text_dict
        text_dict = network.language_model(list(class_names))
        text_dict['embedded'] = network.text_feat_map(text_dict['embedded'])
        return text_dict

    def _ensure_osp_runtime(
        self,
        class_names: Sequence[str],
        device: torch.device,
    ) -> None:
        """Snapshot the pretrained teacher and build the Cars text basis."""
        expected = int(self.osp_cfg['expected_num_classes'])
        if len(class_names) != expected:
            raise ValueError(
                f'GroundingCLIP OSP expected {expected} Cars classes, '
                f'got {len(class_names)}')
        cached_names = object.__getattribute__(self, '_osp_class_names')
        if cached_names is not None:
            if tuple(class_names) != cached_names:
                raise ValueError(
                    'The OSP task vocabulary changed during training')
            return

        # The first loss call occurs after MMEngine has loaded ``load_from``
        # and moved the student to its training device.  The deep copy is thus
        # an exact frozen snapshot of the actual starting checkpoint.
        teacher = copy.deepcopy(self)
        object.__setattr__(teacher, '_osp_teacher', None)
        object.__setattr__(teacher, '_osp_basis', None)
        object.__setattr__(teacher, '_osp_student_state', None)
        teacher._osp_runtime_enabled = False
        teacher._osp_capture_student = False
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        teacher.to(device)

        with torch.no_grad():
            text_dict = teacher.language_model(list(class_names))
            embeddings = teacher.text_feat_map(text_dict['embedded']).float()
            embeddings = F.normalize(embeddings, p=2, dim=-1)
            _, singular_values, right_vectors = torch.linalg.svd(
                embeddings, full_matrices=False)
            tolerance = (
                max(embeddings.shape) * torch.finfo(embeddings.dtype).eps *
                singular_values.max())
            rank = int((singular_values > tolerance).sum().item())
            if rank < 1 or rank >= embeddings.shape[1]:
                raise RuntimeError(f'Invalid Cars text basis rank {rank} for '
                                   f'width {embeddings.shape[1]}')
            basis = right_vectors[:rank].transpose(0, 1).contiguous()

        object.__setattr__(self, '_osp_teacher', teacher)
        object.__setattr__(self, '_osp_basis', basis)
        object.__setattr__(self, '_osp_class_names', tuple(class_names))
        logger = MMLogger.get_current_instance()
        logger.info('GROUNDINGCLIP_OSP_RUNTIME '
                    f'text_width={basis.shape[0]} task_rank={basis.shape[1]} '
                    f'protected_rank={basis.shape[0] - basis.shape[1]} '
                    f'trainable={self._osp_freeze_counts["trainable"]} '
                    f'frozen={self._osp_freeze_counts["frozen"]}')

    def _teacher_memory(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
        class_names: Sequence[str],
        per_image: bool,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Run the fixed original model only to the multimodal encoder."""
        teacher = object.__getattribute__(self, '_osp_teacher')
        if teacher is None:
            raise RuntimeError('OSP teacher was not initialized')
        semantic_batch = min(
            int(self.osp_cfg['semantic_batch']), int(batch_inputs.shape[0]))
        inputs = batch_inputs[:semantic_batch]
        samples = list(batch_data_samples[:semantic_batch])
        text_dict = self._prepare_text_dict(teacher, class_names, samples,
                                            per_image)
        visual_features = teacher.extract_feat(inputs)
        encoder_inputs, _ = teacher.pre_transformer(visual_features, samples)
        output = teacher.forward_encoder(**encoder_inputs, text_dict=text_dict)
        return output['memory'], output.get('memory_mask')

    @staticmethod
    def _valid_memory_rows(
        memory: Tensor,
        mask: Optional[Tensor],
        batch_size: int,
    ) -> Tensor:
        """Flatten valid image tokens from the requested leading samples."""
        memory = memory[:batch_size]
        if mask is None:
            return memory.reshape(-1, memory.shape[-1])
        valid = ~mask[:batch_size].bool()
        return memory[valid]

    @staticmethod
    def _sample_rows(rows: Tensor, maximum: int) -> Tensor:
        """Deterministically cover rows without changing RNG state."""
        if rows.shape[0] <= maximum:
            return rows
        indices = torch.linspace(
            0,
            rows.shape[0] - 1,
            steps=maximum,
            device=rows.device,
        ).round().long()
        return rows.index_select(0, indices)

    def _orthogonal_semantic_loss(
        self,
        student_state: Tuple[Tensor, Optional[Tensor]],
        teacher_state: Tuple[Tensor, Optional[Tensor]],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Penalize visual-memory drift outside the Cars text span."""
        student_memory, student_mask = student_state
        teacher_memory, teacher_mask = teacher_state
        semantic_batch = min(
            int(self.osp_cfg['semantic_batch']),
            int(student_memory.shape[0]),
            int(teacher_memory.shape[0]),
        )
        student_rows = self._valid_memory_rows(student_memory, student_mask,
                                               semantic_batch)
        teacher_rows = self._valid_memory_rows(teacher_memory, teacher_mask,
                                               semantic_batch)
        if student_rows.shape != teacher_rows.shape:
            raise RuntimeError(
                'Student and teacher semantic-memory shapes differ: '
                f'{tuple(student_rows.shape)} versus '
                f'{tuple(teacher_rows.shape)}')
        maximum = int(self.osp_cfg['max_points'])
        student_rows = self._sample_rows(student_rows, maximum)
        teacher_rows = self._sample_rows(teacher_rows, maximum)
        student_rows = F.normalize(student_rows.float(), p=2, dim=-1)
        teacher_rows = F.normalize(teacher_rows.detach().float(), p=2, dim=-1)
        difference = student_rows - teacher_rows
        basis = object.__getattribute__(self, '_osp_basis')
        if basis is None:
            raise RuntimeError('OSP basis was not initialized')
        basis = basis.to(device=difference.device, dtype=difference.dtype)
        task_component = (difference @ basis) @ basis.transpose(0, 1)
        perpendicular = difference - task_component
        osp = F.smooth_l1_loss(
            perpendicular,
            torch.zeros_like(perpendicular),
            reduction='mean',
        )
        total_drift = difference.square().mean().sqrt()
        task_drift = task_component.square().mean().sqrt()
        return osp, total_drift, task_drift

    @staticmethod
    def _detection_loss_value(losses: Dict) -> Tensor:
        """Mirror MMEngine's aggregation of detection loss components."""
        values: List[Tensor] = []
        for name, value in losses.items():
            if 'loss' not in name:
                continue
            if isinstance(value, Tensor):
                values.append(value.mean())
            elif isinstance(value, Sequence):
                values.append(sum(item.mean() for item in value))
            else:
                raise TypeError(
                    f'Unsupported loss value for {name}: {type(value)}')
        if not values:
            raise RuntimeError('No detection losses were returned by the head')
        return sum(values)

    def _balance_osp_loss(
        self,
        raw_osp: Tensor,
        detection_loss: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Apply a warm-started, numerically stable EMA ratio balance.

        OSP is initially tiny (often around 1e-8), so treating values below
        an arbitrary epsilon as zero silently disabled preservation.  We only
        skip an exactly-zero loss and use epsilon solely in denominators.
        The requested ratio is ramped in optimizer-step time so Cars can form
        a useful detection solution before preservation reaches full strength.
        """
        epsilon = float(self.osp_cfg['epsilon'])
        raw_value = raw_osp.detach().float()
        detection_value = detection_loss.detach().float()
        if raw_value <= 0.0:
            zero = raw_value.new_zeros(())
            return raw_osp * zero, zero, zero, zero, zero

        balance_step = int(
            object.__getattribute__(self, '_osp_balance_steps')) + 1
        object.__setattr__(self, '_osp_balance_steps', balance_step)
        ramp_steps = int(self.osp_cfg['ratio_ramp_steps'])
        progress = min(max((balance_step - 1) / max(ramp_steps - 1, 1),
                           0.0), 1.0)
        target_start = float(self.osp_cfg['target_ratio_start'])
        target_final = float(self.osp_cfg['target_ratio'])
        scheduled_target = raw_value.new_tensor(
            target_start + (target_final - target_start) * progress)

        decay = float(self.osp_cfg['ema_decay'])
        ema_detection = object.__getattribute__(self, '_osp_ema_detection')
        ema_preservation = object.__getattribute__(self,
                                                   '_osp_ema_preservation')
        if ema_detection is None:
            ema_detection = detection_value.clone()
            ema_preservation = raw_value.clone()
        else:
            ema_detection.mul_(decay).add_(detection_value, alpha=1.0 - decay)
            ema_preservation.mul_(decay).add_(raw_value, alpha=1.0 - decay)
        object.__setattr__(self, '_osp_ema_detection', ema_detection)
        object.__setattr__(self, '_osp_ema_preservation', ema_preservation)

        # Compute the potentially large coefficient in float64.  This is
        # important because the raw OSP loss is several orders of magnitude
        # smaller than the detector loss at the beginning of adaptation.
        requested = (
            scheduled_target.double() * ema_detection.double() /
            (ema_preservation.double() + epsilon)).float()
        auto_lambda = requested.clamp(
            float(self.osp_cfg['lambda_min']),
            float(self.osp_cfg['lambda_max']),
        )
        weighted = auto_lambda * raw_osp
        effective_ratio = (
            weighted.detach().float() / (detection_value + epsilon))
        safety_scale = (float(self.osp_cfg['ratio_ceiling']) /
                        (effective_ratio + epsilon)).clamp(max=1.0)
        auto_lambda = auto_lambda * safety_scale
        weighted = auto_lambda * raw_osp
        effective_ratio = (
            weighted.detach().float() / (detection_value + epsilon))
        return (weighted, auto_lambda, requested, effective_ratio,
                scheduled_target)

    def loss(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
    ) -> Dict:
        """Calculate Cars detection loss plus GroundingCLIP OSP loss."""
        if not self._osp_runtime_enabled:
            return super().loss(batch_inputs, batch_data_samples)
        class_names, per_image = self._get_batch_class_names(
            batch_data_samples)
        self._ensure_osp_runtime(class_names, batch_inputs.device)
        self._osp_capture_student = True
        object.__setattr__(self, '_osp_student_state', None)
        try:
            losses = super().loss(batch_inputs, batch_data_samples)
        finally:
            self._osp_capture_student = False
        student_state = object.__getattribute__(self, '_osp_student_state')
        if student_state is None:
            raise RuntimeError('Student semantic memory was not captured')
        with torch.no_grad():
            teacher_state = self._teacher_memory(
                batch_inputs,
                batch_data_samples,
                class_names,
                per_image,
            )
        raw_osp, total_drift, task_drift = self._orthogonal_semantic_loss(
            student_state, teacher_state)
        detection = self._detection_loss_value(losses)
        weighted, auto_lambda, requested, ratio, target_ratio = \
            self._balance_osp_loss(raw_osp, detection)
        basis = object.__getattribute__(self, '_osp_basis')
        losses['loss_osp'] = weighted
        losses['osp_raw'] = raw_osp.detach()
        losses['osp_lambda'] = auto_lambda.detach()
        losses['osp_requested_lambda'] = requested.detach()
        losses['osp_effective_ratio'] = ratio.detach()
        losses['osp_target_ratio'] = target_ratio.detach()
        losses['osp_total_drift'] = total_drift.detach()
        losses['osp_task_drift'] = task_drift.detach()
        losses['osp_basis_rank'] = raw_osp.new_tensor(float(basis.shape[1]))
        return losses
