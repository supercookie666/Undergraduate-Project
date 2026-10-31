# Copyright (c) OpenMMLab. All rights reserved.
import logging
from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from mmengine.hooks import Hook

from mmdet.registry import HOOKS

logger = logging.getLogger(__name__)


@HOOKS.register_module()
class GradientConflictHook(Hook):
    """Measure per-module gradient cosine similarity between two data sources.

    During mixed-dataset training (e.g. StanfordCar + COCO replay), this hook
    periodically splits the current batch by ``dataset_source`` metadata,
    runs a separate forward+backward for each subset, and logs the cosine
    similarity of the resulting gradients per module. This directly reveals
    whether the two tasks pull shared parameters in conflicting directions.

    Requirements:
        - Each ``DetDataSample`` must carry ``dataset_source`` in its metainfo.
          Use the ``SetDatasetSource`` transform + ``PackDetInputs`` with
          ``dataset_source`` in ``meta_keys``.

    Args:
        interval (int): Compute every N training iterations. Each measurement
            costs two extra forward+backward passes, so keep this >= 50.
            Defaults to 100.
        source_a (str): Tag for the first data source. Defaults to
            ``'stanfordcar'``.
        source_b (str): Tag for the second data source. Defaults to
            ``'coco'``.
        modules (Sequence[str]): Module name prefixes to measure separately.
            Cosine similarity is computed over all parameters whose name
            contains the prefix. Defaults to
            ``('encoder', 'decoder', 'bbox_head')``.
        log_grad_norm (bool): If True, also log per-module gradient L2 norms
            for each source. Useful for spotting magnitude imbalance.
            Defaults to True.
    """

    priority = 'BELOW_NORMAL'  # run after standard logging hooks

    def __init__(
        self,
        interval: int = 100,
        source_a: str = 'stanfordcar',
        source_b: str = 'coco',
        modules: Sequence[str] = ('encoder', 'decoder', 'bbox_head'),
        log_grad_norm: bool = True,
    ):
        self.interval = interval
        self.source_a = source_a
        self.source_b = source_b
        self.modules = modules
        self.log_grad_norm = log_grad_norm

    def after_train_iter(
        self,
        runner,
        batch_idx: int,
        data_batch: Optional[dict] = None,
        outputs: Optional[dict] = None,
    ) -> None:
        if (runner.iter + 1) % self.interval != 0:
            return
        if data_batch is None:
            return

        model = runner.model
        # Unwrap DDP / FSDP wrapper
        raw_model = model.module if hasattr(model, 'module') else model

        # --- Split batch by dataset_source ---
        data_samples = data_batch['data_samples']
        inputs = data_batch['inputs']

        a_idx, b_idx = [], []
        for i, s in enumerate(data_samples):
            src = s.metainfo.get('dataset_source', None)
            if src == self.source_a:
                a_idx.append(i)
            elif src == self.source_b:
                b_idx.append(i)

        if not a_idx or not b_idx:
            return  # need both sources present in this batch

        batch_a = {
            'inputs': [inputs[i] for i in a_idx],
            'data_samples': [data_samples[i] for i in a_idx],
        }
        batch_b = {
            'inputs': [inputs[i] for i in b_idx],
            'data_samples': [data_samples[i] for i in b_idx],
        }

        # --- Compute per-task gradients ---
        try:
            grad_a = self._get_gradients(raw_model, batch_a)
            grad_b = self._get_gradients(raw_model, batch_b)
        except Exception as e:
            logger.warning(f'GradientConflictHook: skipping iter '
                           f'{runner.iter + 1} due to error: {e}')
            raw_model.zero_grad()
            return
        finally:
            raw_model.zero_grad()  # always clean up

        # --- Compute per-module cosine similarity ---
        step = runner.iter + 1
        vis = runner.visualizer

        for mod_name in self.modules:
            keys = sorted(k for k in grad_a if mod_name in k and k in grad_b)
            if not keys:
                continue

            g_a = torch.cat([grad_a[k].flatten() for k in keys])
            g_b = torch.cat([grad_b[k].flatten() for k in keys])

            cos = F.cosine_similarity(g_a.unsqueeze(0),
                                      g_b.unsqueeze(0)).item()

            vis.add_scalar(f'grad_conflict/{mod_name}_cosine', cos, step)

            if self.log_grad_norm:
                vis.add_scalar(f'grad_norm/{mod_name}_{self.source_a}',
                               g_a.norm().item(), step)
                vis.add_scalar(f'grad_norm/{mod_name}_{self.source_b}',
                               g_b.norm().item(), step)

    @torch.enable_grad()
    def _get_gradients(self, model,
                       sub_batch: dict) -> Dict[str, torch.Tensor]:
        """Forward + backward a data subset and return cloned gradients."""
        model.zero_grad()

        # data_preprocessor: stack images, move to device, normalize
        processed = model.data_preprocessor(sub_batch, training=True)

        # Forward in loss mode (same path as normal training)
        losses = model._run_forward(processed, mode='loss')

        total_loss = sum(v for v in losses.values()
                         if isinstance(v, torch.Tensor) and v.requires_grad)
        total_loss.backward()

        grads = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                grads[name] = param.grad.detach().clone()
        return grads
