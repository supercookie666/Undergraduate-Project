# Copyright (c) OpenMMLab. All rights reserved.
import copy
import inspect
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from mmcv.cnn import fuse_conv_bn
from mmengine import MMLogger
from mmengine.config import Config
from mmengine.device import get_max_cuda_memory
from mmengine.dist import get_world_size
from mmengine.runner import Runner, load_checkpoint
from mmengine.utils.dl_utils import set_multi_processing

from mmdet.registry import MODELS
from .benchmark import print_log, print_process_memory

try:
    import psutil
except ImportError:
    psutil = None

STAGE_NAMES = (
    'text',
    'backbone',
    'pre_transformer',
    'encoder',
    'pre_decoder',
    'decoder',
    'head',
)

_OOM_ATTEMPT_RE = re.compile(
    r'Tried to allocate\s+([0-9]+(?:\.[0-9]+)?)\s+(bytes|KiB|MiB|GiB)')
_OOM_UNIT_BYTES = {
    'bytes': 1,
    'KiB': 1024,
    'MiB': 1024**2,
    'GiB': 1024**3,
}


def collect_cuda_oom_metrics(error: BaseException,
                             device: Optional[int] = None) -> Dict:
    """Collect CUDA allocator telemetry after an out-of-memory error."""
    if device is None:
        device = torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    match = _OOM_ATTEMPT_RE.search(str(error))
    attempted_bytes = None
    if match:
        attempted_bytes = float(match.group(1)) * _OOM_UNIT_BYTES[
            match.group(2)]
    required_bytes = None
    if attempted_bytes is not None:
        required_bytes = total_bytes + max(0.0,
                                           attempted_bytes - free_bytes)

    mib = 1024**2
    metrics = {
        'benchmark_status': 'oom',
        'oom_device_capacity_mb': round(total_bytes / mib, 3),
        'oom_free_at_failure_mb': round(free_bytes / mib, 3),
        'oom_peak_allocated_mb': round(
            torch.cuda.max_memory_allocated(device) / mib, 3),
        'oom_peak_reserved_mb': round(
            torch.cuda.max_memory_reserved(device) / mib, 3),
        'oom_message': ' '.join(str(error).splitlines()),
    }
    if attempted_bytes is not None:
        metrics['oom_attempted_allocation_mb'] = round(
            attempted_bytes / mib, 3)
        metrics['oom_required_capacity_lower_bound_mb'] = round(
            required_bytes / mib, 3)
    return metrics


def log_cuda_oom_metrics(metrics: Dict, logger: MMLogger) -> None:
    """Log CUDA OOM telemetry as stable key-value records."""
    for key, value in metrics.items():
        print_log(f'{key}: {value}', logger)


@dataclass
class StageTimings:
    """Per-stage elapsed time for one model prediction."""

    ms: Dict[str, float] = field(
        default_factory=lambda: {name: 0.0
                                 for name in STAGE_NAMES})
    counts: Dict[str, int] = field(
        default_factory=lambda: {name: 0
                                 for name in STAGE_NAMES})

    @property
    def stage_names(self) -> Tuple[str, ...]:
        return STAGE_NAMES

    @property
    def total_model_ms(self) -> float:
        return sum(self.ms[name] for name in STAGE_NAMES)

    def add(self, stage: str, elapsed_ms: float) -> None:
        self.ms[stage] += elapsed_ms
        self.counts[stage] += 1

    def to_dict(self) -> Dict[str, float]:
        output = {f'{name}_ms': self.ms[name] for name in STAGE_NAMES}
        output['total_model_ms'] = self.total_model_ms
        return output


class _StageTimer:
    """Measure CUDA-aware elapsed time for one profiled prediction."""

    def __init__(self,
                 timings: StageTimings,
                 sync_cuda: Optional[bool] = None):
        self.timings = timings
        self.sync_cuda = torch.cuda.is_available() if sync_cuda is None else (
            sync_cuda)

    def _sync(self) -> None:
        if self.sync_cuda:
            torch.cuda.synchronize()

    def time_call(self, stage: str, func, *args, **kwargs):
        self._sync()
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        self._sync()
        self.timings.add(stage, (time.perf_counter() - start_time) * 1000.0)
        return result


class GroundingStageProfiler:
    """Profile one processed GroundingDINO/GroundingCLIP prediction.

    ``batch_inputs`` and ``batch_data_samples`` must already come from the
    model data preprocessor. Dataloader and preprocessor time are excluded.
    """

    def __init__(self, model: nn.Module, sync_cuda: Optional[bool] = None):
        self.model = model.module if hasattr(model, 'module') else model
        self.sync_cuda = sync_cuda

    def profile_once(
            self,
            batch_inputs: torch.Tensor,
            batch_data_samples: Sequence,
            rescale: bool = True) -> Tuple[StageTimings, Sequence, int]:
        timings = StageTimings()
        timer = _StageTimer(timings, self.sync_cuda)
        if self._is_independent_model():
            results, chunk_count = self._profile_independent(
                batch_inputs, batch_data_samples, rescale, timer)
        else:
            results, chunk_count = self._profile_standard(
                batch_inputs, batch_data_samples, rescale, timer)
        return timings, results, chunk_count

    def _is_independent_model(self) -> bool:
        return any('Independent' in cls.__name__
                   for cls in type(self.model).mro())

    def _profile_independent(self, batch_inputs: torch.Tensor,
                             batch_data_samples: Sequence, rescale: bool,
                             timer: _StageTimer) -> Tuple[Sequence, int]:
        text_dict, class_names = timer.time_call(
            'text', self._prepare_independent_text, batch_data_samples)
        visual_feats = timer.time_call('backbone', self.model.extract_feat,
                                       batch_inputs)
        head_inputs_dict = self._profile_transformer(visual_feats, text_dict,
                                                     batch_data_samples, timer)
        head_inputs_dict['num_classes'] = len(class_names)
        results_list = timer.time_call('head', self._predict_head,
                                       head_inputs_dict, batch_data_samples,
                                       rescale)

        for data_sample in batch_data_samples:
            if hasattr(data_sample, 'set_metainfo'):
                data_sample.set_metainfo({'class_names': class_names})
        return self._attach_predictions(batch_data_samples, results_list), 1

    def _profile_standard(self, batch_inputs: torch.Tensor,
                          batch_data_samples: Sequence, rescale: bool,
                          timer: _StageTimer) -> Tuple[Sequence, int]:
        prompt_data = timer.time_call('text', self._prepare_standard_prompts,
                                      batch_inputs, batch_data_samples)
        token_positive_maps, text_prompts, entities = prompt_data
        visual_feats = timer.time_call('backbone', self.model.extract_feat,
                                       batch_inputs)

        if isinstance(text_prompts[0], list):
            assert len(batch_inputs) == 1
            results_list = []
            count = 0
            chunk_count = len(text_prompts[0])
            for chunk_idx, text_prompt in enumerate(text_prompts[0]):
                text_dict = timer.time_call('text', self._encode_standard_text,
                                            [text_prompt])
                batch_data_samples[0].token_positive_map = (
                    token_positive_maps[0][chunk_idx])
                head_inputs_dict = self._profile_transformer(
                    copy.deepcopy(visual_feats), text_dict, batch_data_samples,
                    timer)
                pred_instances = timer.time_call('head', self._predict_head,
                                                 head_inputs_dict,
                                                 batch_data_samples,
                                                 rescale)[0]
                if len(pred_instances) > 0:
                    pred_instances.labels += count
                count += len(token_positive_maps[0][chunk_idx])
                results_list.append(pred_instances)
            merged_results = self._merge_chunk_results(results_list)
            return (self._attach_predictions(batch_data_samples,
                                             merged_results), chunk_count)

        text_dict = timer.time_call('text', self._encode_standard_text,
                                    list(text_prompts))
        for index, data_sample in enumerate(batch_data_samples):
            data_sample.token_positive_map = token_positive_maps[index]
        head_inputs_dict = self._profile_transformer(visual_feats, text_dict,
                                                     batch_data_samples, timer)
        results_list = timer.time_call('head', self._predict_head,
                                       head_inputs_dict, batch_data_samples,
                                       rescale)
        self._set_standard_label_names(batch_data_samples, results_list,
                                       entities, token_positive_maps)
        return self._attach_predictions(batch_data_samples, results_list), 1

    def _prepare_independent_text(
            self, batch_data_samples: Sequence) -> Tuple[Dict, List]:
        text_prompts = batch_data_samples[0].text
        class_names = self.model._parse_class_names(text_prompts)
        text_dict = self.model.language_model(class_names)
        text_dict = self._map_text_features(text_dict)
        return text_dict, class_names

    def _prepare_standard_prompts(self, batch_inputs: torch.Tensor,
                                  batch_data_samples: Sequence) -> Tuple:
        text_prompts = []
        enhanced_text_prompts = []
        tokens_positives = []
        for data_sample in batch_data_samples:
            text_prompts.append(data_sample.text)
            enhanced_text_prompts.append(
                data_sample.caption_prompt if 'caption_prompt' in
                data_sample else None)
            tokens_positives.append(data_sample.get('tokens_positive', None))

        custom_entities = batch_data_samples[
            0].custom_entities if 'custom_entities' in batch_data_samples[
                0] else False
        if len(text_prompts) == 1:
            positive_maps_and_prompts = [
                self.model.get_tokens_positive_and_prompts(
                    text_prompts[0], custom_entities, enhanced_text_prompts[0],
                    tokens_positives[0])
            ] * len(batch_inputs)
        else:
            positive_maps_and_prompts = [
                self.model.get_tokens_positive_and_prompts(
                    text_prompt, custom_entities, enhanced_text_prompt,
                    tokens_positive)
                for text_prompt, enhanced_text_prompt, tokens_positive in zip(
                    text_prompts, enhanced_text_prompts, tokens_positives)
            ]
        token_positive_maps, text_prompts, _, entities = zip(
            *positive_maps_and_prompts)
        return token_positive_maps, text_prompts, entities

    def _encode_standard_text(self, text_prompts: List[str]) -> Dict:
        text_dict = self.model.language_model(text_prompts)
        return self._map_text_features(text_dict)

    def _map_text_features(self, text_dict: Dict) -> Dict:
        if hasattr(self.model, '_prepare_text_dict'):
            return self.model._prepare_text_dict(text_dict)
        if getattr(self.model, 'text_feat_map', None) is not None:
            text_dict['embedded'] = self.model.text_feat_map(
                text_dict['embedded'])
        return text_dict

    def _profile_transformer(self, visual_feats, text_dict: Dict,
                             batch_data_samples: Sequence,
                             timer: _StageTimer) -> Dict:
        encoder_inputs_dict, decoder_inputs_dict = timer.time_call(
            'pre_transformer', self.model.pre_transformer, visual_feats,
            batch_data_samples)
        encoder_outputs_dict = timer.time_call(
            'encoder',
            self.model.forward_encoder,
            **encoder_inputs_dict,
            text_dict=text_dict)
        tmp_dec_in, head_inputs_dict = timer.time_call(
            'pre_decoder',
            self.model.pre_decoder,
            **encoder_outputs_dict,
            batch_data_samples=batch_data_samples)
        decoder_inputs_dict.update(tmp_dec_in)
        decoder_outputs_dict = timer.time_call('decoder',
                                               self.model.forward_decoder,
                                               **decoder_inputs_dict)
        head_inputs_dict.update(decoder_outputs_dict)
        if (encoder_outputs_dict.get('memory_text_raw') is not None
                and getattr(self.model, 'use_raw_clip_decoder_text', False)):
            head_inputs_dict['memory_text'] = encoder_outputs_dict[
                'memory_text_raw']
            head_inputs_dict['text_token_mask'] = encoder_outputs_dict[
                'text_token_mask']
        return head_inputs_dict

    def _predict_head(self, head_inputs_dict: Dict,
                      batch_data_samples: Sequence, rescale: bool) -> Sequence:
        kwargs = dict(head_inputs_dict)
        kwargs.update(
            dict(rescale=rescale, batch_data_samples=batch_data_samples))
        if self._accepts_kwarg(self.model.bbox_head.predict,
                               'use_decoder_layer') and hasattr(
                                   self.model, '_get_use_decoder_layer'):
            kwargs['use_decoder_layer'] = self.model._get_use_decoder_layer()
        return self.model.bbox_head.predict(**kwargs)

    @staticmethod
    def _accepts_kwarg(func, kwarg_name: str) -> bool:
        try:
            signature = inspect.signature(func)
        except (TypeError, ValueError):
            return False
        return (kwarg_name in signature.parameters
                or any(param.kind == inspect.Parameter.VAR_KEYWORD
                       for param in signature.parameters.values()))

    def _attach_predictions(self, batch_data_samples: Sequence,
                            results_list: Sequence) -> Sequence:
        if hasattr(self.model, 'add_pred_to_datasample'):
            return self.model.add_pred_to_datasample(batch_data_samples,
                                                     results_list)
        for data_sample, pred_instances in zip(batch_data_samples,
                                               results_list):
            data_sample.pred_instances = pred_instances
        return batch_data_samples

    @staticmethod
    def _merge_chunk_results(results_list: List) -> List:
        if len(results_list) == 0:
            return []
        if hasattr(results_list[0], 'cat'):
            return [results_list[0].cat(results_list)]
        return [results_list[0]]

    @staticmethod
    def _set_standard_label_names(batch_data_samples: Sequence,
                                  results_list: Sequence, entities: Sequence,
                                  token_positive_maps: Sequence) -> None:
        for data_sample, pred_instances, entity, positive_map in zip(
                batch_data_samples, results_list, entities,
                token_positive_maps):
            if len(pred_instances) == 0:
                continue
            is_rec_task = positive_map is None
            label_names = []
            for label in pred_instances.labels:
                if is_rec_task:
                    label_names.append(entity)
                elif label >= len(entity):
                    label_names.append('unobject')
                else:
                    label_names.append(entity[label])
            pred_instances.label_names = label_names


class GroundingStageInferenceBenchmark:
    """Benchmark GroundingDINO/GroundingCLIP model stages."""

    def __init__(self,
                 cfg: Config,
                 checkpoint: Optional[str],
                 is_fuse_conv_bn: bool,
                 max_iter: int = 2000,
                 log_interval: int = 50,
                 num_warmup: int = 5,
                 logger: Optional[MMLogger] = None,
                 class_names_override: Optional[Sequence[str]] = None):
        assert get_world_size() == 1, (
            'Stage inference benchmark only supports single GPU')
        if psutil is None:
            raise ImportError('psutil is not installed, please install it by: '
                              'pip install psutil')
        self.cfg = copy.deepcopy(cfg)
        self.checkpoint = checkpoint
        self.is_fuse_conv_bn = is_fuse_conv_bn
        self.max_iter = max_iter
        self.log_interval = log_interval
        self.num_warmup = num_warmup
        self.logger = logger
        self.class_names_override = (
            list(class_names_override)
            if class_names_override is not None else None)
        self._process = psutil.Process()

        env_cfg = self.cfg.get('env_cfg', {})
        if env_cfg.get('cudnn_benchmark'):
            torch.backends.cudnn.benchmark = True
        set_multi_processing(**env_cfg.get('mp_cfg', {}), distributed=False)

        print_log('before build: ', self.logger)
        print_process_memory(self._process, self.logger)
        self.model = self._init_model()
        dataloader_cfg = self.cfg.test_dataloader
        dataloader_cfg['num_workers'] = 0
        dataloader_cfg['batch_size'] = 1
        dataloader_cfg['persistent_workers'] = False
        self.data_loader = Runner.build_dataloader(dataloader_cfg)
        self.profiler = GroundingStageProfiler(self.model)
        print_log('after build: ', self.logger)
        print_process_memory(self._process, self.logger)

    def _init_model(self) -> nn.Module:
        model = MODELS.build(self.cfg.model)
        if self.checkpoint:
            load_checkpoint(model, self.checkpoint, map_location='cpu')
        else:
            print_log(
                'No checkpoint specified; benchmarking initialized '
                'weights.', self.logger)
        if self.is_fuse_conv_bn:
            model = fuse_conv_bn(model)
        model = model.cuda()
        model.eval()
        return model

    def run(self, repeat_num: int = 1) -> Dict:
        results = [self.run_once() for _ in range(repeat_num)]
        return self.average_multiple_runs(results)

    @staticmethod
    def _apply_class_names_override(batch_data_samples: Sequence,
                                    class_names: Sequence[str]) -> None:
        """Replace dataset-provided class names for synthetic benchmarks."""
        for data_sample in batch_data_samples:
            for metadata_field in ('tokens_positive', 'caption_prompt'):
                if hasattr(data_sample, metadata_field):
                    delattr(data_sample, metadata_field)
            override = {
                'text': list(class_names),
                'custom_entities': True,
            }
            if hasattr(data_sample, 'set_metainfo'):
                data_sample.set_metainfo(override)
            else:
                for metadata_field, value in override.items():
                    setattr(data_sample, metadata_field, value)

    def run_once(self) -> Dict:
        accumulated = {name: 0.0 for name in STAGE_NAMES}
        measured_iters = 0
        measured_chunk_count = None
        for iteration, data in enumerate(self.data_loader):
            with torch.no_grad():
                processed = self.model.data_preprocessor(data, False)
                if self.class_names_override is not None:
                    self._apply_class_names_override(processed['data_samples'],
                                                     self.class_names_override)
                timings, _, chunk_count = self.profiler.profile_once(
                    processed['inputs'], processed['data_samples'])

            if iteration >= self.num_warmup:
                measured_iters += 1
                if measured_chunk_count is None:
                    measured_chunk_count = chunk_count
                for name in STAGE_NAMES:
                    accumulated[name] += timings.ms[name]

                if (iteration + 1) % self.log_interval == 0:
                    stage_ms = {
                        name: accumulated[name] / measured_iters
                        for name in STAGE_NAMES
                    }
                    self._log_progress(iteration + 1, stage_ms,
                                       measured_chunk_count)

            if (iteration + 1) == self.max_iter:
                break

        if measured_iters == 0:
            raise RuntimeError('No measured iterations. Increase --max-iter '
                               'or reduce --num-warmup.')
        stage_ms = {
            name: accumulated[name] / measured_iters
            for name in STAGE_NAMES
        }
        total_model_ms = sum(stage_ms.values())
        return dict(
            stage_ms=stage_ms,
            total_model_ms=total_model_ms,
            fps=1000.0 / total_model_ms,
            effective_chunk_count=measured_chunk_count or 1)

    def average_multiple_runs(self, results: List[Dict]) -> Dict:
        avg_stage_ms = {}
        for name in STAGE_NAMES:
            avg_stage_ms[name] = sum(result['stage_ms'][name]
                                     for result in results) / len(results)
        total_model_ms = sum(avg_stage_ms.values())
        output = dict(
            avg_stage_ms=avg_stage_ms,
            avg_total_model_ms=total_model_ms,
            avg_fps=1000.0 / total_model_ms,
            effective_chunk_count=results[0].get('effective_chunk_count', 1),
            repeat_results=results)
        print_log('============== Done ==================', self.logger)
        self._log_stage_table(avg_stage_ms)
        print_log('benchmark_status: ok', self.logger)
        print_log(f"effective_chunk_count: {output['effective_chunk_count']}",
                  self.logger)
        print_log(f'cuda memory: {get_max_cuda_memory()} MB', self.logger)
        print_process_memory(self._process, self.logger)
        return output

    def _log_progress(self, iteration: int, stage_ms: Dict[str, float],
                      effective_chunk_count: int) -> None:
        total_model_ms = sum(stage_ms.values())
        fps = 1000.0 / total_model_ms
        print_log(
            f'Done image [{iteration:<3}/{self.max_iter}], '
            f'model-stage fps: {fps:.2f} img/s, '
            f'model-stage time: {total_model_ms:.2f} ms/img, '
            f'cuda memory: {get_max_cuda_memory()} MB', self.logger)
        self._log_stage_table(stage_ms)
        print_log(f'effective_chunk_count: {effective_chunk_count}',
                  self.logger)
        print_process_memory(self._process, self.logger)

    def _log_stage_table(self, stage_ms: Dict[str, float]) -> None:
        total_model_ms = sum(stage_ms.values())
        print_log(
            'Stage latency breakdown, excluding dataloader and '
            'data_preprocessor:', self.logger)
        for name in STAGE_NAMES:
            percent = stage_ms[name] / total_model_ms * 100.0
            print_log(
                f'  {name:<16}: {stage_ms[name]:8.3f} ms '
                f'({percent:5.1f}%)', self.logger)
        print_log(
            f"  {'total_model':<16}: {total_model_ms:8.3f} ms "
            f'(fps {1000.0 / total_model_ms:.2f})', self.logger)
