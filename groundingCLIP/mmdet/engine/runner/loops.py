# Copyright (c) OpenMMLab. All rights reserved.
import copy
import json
import os.path as osp
from typing import Dict, List, Optional

from mmengine.model import is_model_wrapper
from mmengine.runner import ValLoop

from mmdet.evaluation.functional import coco_classes
from mmdet.registry import LOOPS


def _parse_loop_losses(losses: Dict, stage: str) -> Dict[str, float]:
    """Parse validation/test losses without relying on MMEngine internals.

    MMEngine added the private ``_parse_losses`` helper in a later 0.10.x
    release. Keeping this local avoids breaking older supported environments.
    """
    all_loss = 0
    loss_dict = dict()

    for loss_name, loss_value in losses.items():
        avg_loss = loss_value.mean()
        loss_dict[loss_name] = avg_loss
        if 'loss' in loss_name:
            all_loss += avg_loss

    loss_dict[f'{stage}_loss'] = all_loss
    return loss_dict


@LOOPS.register_module()
class TeacherStudentValLoop(ValLoop):
    """Loop for validation of model teacher and student."""

    def run(self):
        """Launch validation for model teacher and student."""
        self.runner.call_hook('before_val')
        self.runner.call_hook('before_val_epoch')
        self.runner.model.eval()

        model = self.runner.model
        if is_model_wrapper(model):
            model = model.module
        assert hasattr(model, 'teacher')
        assert hasattr(model, 'student')

        predict_on = model.semi_test_cfg.get('predict_on', None)
        multi_metrics = dict()
        for _predict_on in ['teacher', 'student']:
            model.semi_test_cfg['predict_on'] = _predict_on
            for idx, data_batch in enumerate(self.dataloader):
                self.run_iter(idx, data_batch)
            # compute metrics
            metrics = self.evaluator.evaluate(len(self.dataloader.dataset))
            multi_metrics.update(
                {'/'.join((_predict_on, k)): v
                 for k, v in metrics.items()})
        model.semi_test_cfg['predict_on'] = predict_on

        self.runner.call_hook('after_val_epoch', metrics=multi_metrics)
        self.runner.call_hook('after_val')


@LOOPS.register_module()
class MultiSourceValLoop(ValLoop):
    """Validation loop that evaluates extra dataloader/evaluator pairs.

    The default validation dataloader/evaluator is run first. Each entry in
    ``extra_evals`` is then run with the same model and its metrics are added
    to the final metric dict with ``{prefix}/`` prepended.
    """

    def __init__(
        self,
        runner,
        dataloader,
        evaluator,
        extra_evals: Optional[List[Dict]] = None,
        fp16: bool = False,
    ) -> None:
        super().__init__(runner, dataloader, evaluator, fp16)
        if not hasattr(self, 'val_loss'):
            self.val_loss = dict()
        self.extra_evals = []

        for eval_cfg in extra_evals or []:
            for expanded_cfg in self._expand_extra_eval_cfg(eval_cfg):
                self._register_extra_eval(expanded_cfg)

    def _register_extra_eval(self, eval_cfg: Dict) -> None:
        """Build and register one extra dataloader/evaluator pair."""
        eval_cfg = copy.deepcopy(eval_cfg)
        prefix = eval_cfg.pop('prefix')
        dataloader_cfg = eval_cfg.pop('dataloader')
        evaluator_cfg = eval_cfg.pop('evaluator')

        diff_rank_seed = self.runner._randomness_cfg.get(
            'diff_rank_seed', False)
        dataloader = self.runner.build_dataloader(
            dataloader_cfg,
            seed=self.runner.seed,
            diff_rank_seed=diff_rank_seed)
        evaluator = self.runner.build_evaluator(evaluator_cfg)
        self.extra_evals.append(
            dict(
                prefix=prefix,
                dataloader=dataloader,
                evaluator=evaluator,
            ))

    def _expand_extra_eval_cfg(self, eval_cfg: Dict) -> List[Dict]:
        """Expand preset entries into concrete eval configs."""
        eval_cfg = copy.deepcopy(eval_cfg)
        preset = eval_cfg.pop('preset', None)
        if preset is None:
            return [eval_cfg]

        if preset == 'stanfordcar_type_brand_coco':
            return self._build_stanfordcar_type_brand_coco_evals(**eval_cfg)

        raise ValueError(f'Unsupported extra eval preset: {preset}')

    @staticmethod
    def _load_coco_ann_metainfo(data_root: str, ann_file: str) -> dict:
        """Load class names and a deterministic palette from a COCO ann file."""
        ann_path = osp.join(data_root, ann_file)
        with open(ann_path, 'r', encoding='utf-8') as f:
            categories = sorted(json.load(f)['categories'],
                                key=lambda x: x['id'])
        classes = tuple(cat['name'] for cat in categories)
        palette = [
            (
                int(i * 255 / max(len(classes), 1)),
                int((1 - i / max(len(classes), 1)) * 255),
                int(127 + i * 128 / max(len(classes), 1)),
            )
            for i in range(len(classes))
        ]
        return dict(classes=classes, palette=palette)

    @staticmethod
    def _build_coco_metric(data_root: str, ann_file: str,
                           backend_args=None) -> dict:
        return dict(
            type='CocoMetric',
            ann_file=osp.join(data_root, ann_file),
            metric='bbox',
            classwise=True,
            format_only=False,
            backend_args=backend_args,
        )

    def _build_eval_cfg(self, prefix: str, data_root: str, ann_file: str,
                        img_prefix: str, metainfo: dict, pipeline: list,
                        backend_args=None, batch_size: int = 2,
                        num_workers: int = 2) -> dict:
        return dict(
            prefix=prefix,
            dataloader=dict(
                batch_size=batch_size,
                num_workers=num_workers,
                persistent_workers=True,
                drop_last=False,
                sampler=dict(type='DefaultSampler', shuffle=False),
                dataset=dict(
                    type='CocoDataset',
                    data_root=data_root,
                    ann_file=ann_file,
                    data_prefix=dict(img=img_prefix),
                    metainfo=metainfo,
                    test_mode=True,
                    pipeline=pipeline,
                    return_classes=True,
                    backend_args=backend_args,
                ),
            ),
            evaluator=self._build_coco_metric(
                data_root, ann_file, backend_args),
        )

    def _build_stanfordcar_type_brand_coco_evals(
        self,
        data_root: str,
        stanfordcar_pipeline: list,
        coco_pipeline: list,
        backend_args=None,
        batch_size: int = 2,
        num_workers: int = 2,
        type_ann_file: str = 'annotations/val14label.json',
        brand_ann_file: str = 'annotations/val49Brandlabel.json',
        coco_data_root: str = 'data/coco/',
        coco_ann_file: str = 'annotations/instances_val2017.json',
    ) -> List[Dict]:
        """Build StanfordCar type/brand and COCO val2017 eval configs."""
        return [
            self._build_eval_cfg(
                'stanfordcar_type',
                data_root,
                type_ann_file,
                'images/cars_trainval/',
                self._load_coco_ann_metainfo(data_root, type_ann_file),
                stanfordcar_pipeline,
                backend_args,
                batch_size,
                num_workers,
            ),
            self._build_eval_cfg(
                'stanfordcar_brand',
                data_root,
                brand_ann_file,
                'images/cars_trainval/',
                self._load_coco_ann_metainfo(data_root, brand_ann_file),
                stanfordcar_pipeline,
                backend_args,
                batch_size,
                num_workers,
            ),
            self._build_eval_cfg(
                'coco_val2017',
                coco_data_root,
                coco_ann_file,
                'val2017/',
                dict(classes=tuple(coco_classes())),
                coco_pipeline,
                backend_args,
                batch_size,
                num_workers,
            ),
        ]

    def _run_single_eval(self, dataloader, evaluator) -> dict:
        """Run one dataloader/evaluator pair and return its metrics."""
        original_dataloader = self.dataloader
        original_evaluator = self.evaluator
        original_dataset_meta = getattr(
            self.runner.visualizer, 'dataset_meta', None)
        self.dataloader = dataloader
        self.evaluator = evaluator

        try:
            if hasattr(dataloader.dataset, 'metainfo'):
                evaluator.dataset_meta = dataloader.dataset.metainfo
                self.runner.visualizer.dataset_meta = (
                    dataloader.dataset.metainfo)

            self.val_loss.clear()
            for idx, data_batch in enumerate(dataloader):
                self.run_iter(idx, data_batch)

            metrics = evaluator.evaluate(len(dataloader.dataset))
            if self.val_loss:
                loss_dict = _parse_loop_losses(self.val_loss, 'val')
                metrics.update(loss_dict)
            return metrics
        finally:
            self.dataloader = original_dataloader
            self.evaluator = original_evaluator
            self.runner.visualizer.dataset_meta = original_dataset_meta

    def run(self) -> dict:
        """Launch validation on the main and extra evaluation sources."""
        self.runner.call_hook('before_val')
        self.runner.call_hook('before_val_epoch')
        self.runner.model.eval()

        metrics = self._run_single_eval(self.dataloader, self.evaluator)
        for eval_cfg in self.extra_evals:
            extra_metrics = self._run_single_eval(
                eval_cfg['dataloader'], eval_cfg['evaluator'])
            metrics.update({
                f"{eval_cfg['prefix']}/{key}": value
                for key, value in extra_metrics.items()
            })

        self.runner.call_hook('after_val_epoch', metrics=metrics)
        self.runner.call_hook('after_val')
        return metrics
