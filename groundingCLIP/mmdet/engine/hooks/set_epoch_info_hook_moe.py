# Copyright (c) OpenMMLab. All rights reserved.
"""Enhanced Epoch Hook for MoE Modules.

The standard SetEpochInfoHook only calls model.set_epoch() at the top level.
For MoE layers like SigmoidMoEFFN that need epoch information for warmup
scheduling, we need to recursively propagate the epoch to all modules.
"""
from mmengine.hooks import Hook
from mmengine.model.wrappers import is_model_wrapper

from mmdet.registry import HOOKS


@HOOKS.register_module()
class SetEpochInfoHook_MoE(Hook):
    """Set runner's epoch information to all model modules that support it.

    This enhanced hook recursively propagates epoch information to all modules
    in the model that have a `set_epoch` method. This is essential for MoE
    modules like SigmoidMoEFFN that need epoch information for gate warmup
    scheduling.

    The standard SetEpochInfoHook only calls `model.set_epoch(epoch)` at the
    top level, which doesn't reach nested modules like decoder FFN layers.

    Example usage in config:
        custom_hooks = [dict(type='SetEpochInfoHook_MoE')]
    """

    def before_train_epoch(self, runner):
        """Set epoch on all modules that have set_epoch method.

        Args:
            runner: The training runner containing the model.
        """
        epoch = runner.epoch
        model = runner.model

        # Unwrap distributed wrapper if present
        if is_model_wrapper(model):
            model = model.module

        # Recursively set epoch on all modules that support it
        for module in model.modules():
            if hasattr(module, 'set_epoch'):
                module.set_epoch(epoch)
