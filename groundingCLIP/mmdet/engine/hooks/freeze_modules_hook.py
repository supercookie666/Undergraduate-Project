# Copyright (c) OpenMMLab. All rights reserved.
from typing import Sequence

import torch.nn as nn
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.runner import Runner

from mmdet.registry import HOOKS


@HOOKS.register_module()
class FreezeModulesHook(Hook):
    """Freeze selected modules or parameters while leaving a small subset
    trainable.

    Args:
        freeze_paths (Sequence[str]): Paths to modules or parameters that
            should be frozen.
        trainable_paths (Sequence[str]): Paths that should remain trainable
            after the freeze pass. Applied after ``freeze_paths`` so they can
            override a broader frozen ancestor module.
    """

    def __init__(self,
                 freeze_paths: Sequence[str],
                 trainable_paths: Sequence[str] = ()) -> None:
        self.freeze_paths = list(freeze_paths)
        self.trainable_paths = list(trainable_paths)

    def before_train(self, runner: Runner) -> None:
        """Freeze paths before the first optimization step."""
        self._apply_freeze_policy(runner)

    def before_train_epoch(self, runner: Runner) -> None:
        """Re-apply the freeze policy after ``model.train()``."""
        self._apply_freeze_policy(runner)

    def _apply_freeze_policy(self, runner: Runner) -> None:
        model = runner.model
        if is_model_wrapper(model):
            model = model.module

        for path in self.freeze_paths:
            target = self._resolve_path(model, path)
            self._set_trainable(target, trainable=False)
        for path in self.trainable_paths:
            target = self._resolve_path(model, path)
            self._set_trainable(target, trainable=True)

    def _resolve_path(self, root: nn.Module, path: str):
        current = root
        for part in path.split('.'):
            if isinstance(current, (nn.ModuleList, nn.Sequential,
                                    nn.ParameterList, list, tuple)):
                if not part.isdigit():
                    raise KeyError(
                        f'Path "{path}" expects an integer index at "{part}".')
                index = int(part)
                try:
                    current = current[index]
                except IndexError as exc:
                    raise KeyError(
                        f'Path "{path}" index {index} is out of range.') from exc
                continue

            if not hasattr(current, part):
                raise KeyError(
                    f'Path "{path}" could not resolve attribute "{part}".')
            current = getattr(current, part)
        return current

    def _set_trainable(self, target, trainable: bool) -> None:
        if isinstance(target, nn.Parameter):
            target.requires_grad = trainable
            return
        if not isinstance(target, nn.Module):
            raise TypeError(
                'FreezeModulesHook only supports modules or parameters, '
                f'but got {type(target)!r}.')
        target.train(mode=trainable)
        for parameter in target.parameters():
            parameter.requires_grad = trainable
