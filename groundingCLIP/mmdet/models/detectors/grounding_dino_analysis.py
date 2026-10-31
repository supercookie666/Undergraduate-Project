# Copyright (c) OpenMMLab. All rights reserved.
"""Analysis-only GroundingDINO detector."""

from copy import deepcopy
from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor

from mmdet.models.dense_heads.atss_vlfusion_head import \
    convert_grounding_to_cls_scores
from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy
from mmdet.utils import InstanceList
from .grounding_dino import GroundingDINO


def _detach_to_cpu(value):
    """Detach nested tensors and move them to CPU."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _detach_to_cpu(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_detach_to_cpu(val) for val in value)
    return value


def _pad_class_scores_to_full_space(scores: Tensor, class_offset: int,
                                    total_classes: int) -> Tensor:
    """Pad chunk-local class scores into the full dataset class space."""
    full_scores = scores.new_zeros(*scores.shape[:-1], total_classes)
    class_end = int(class_offset) + int(scores.shape[-1])
    full_scores[..., int(class_offset):class_end] = scores
    return full_scores


def _concat_chunk_references(reference_chunks):
    """Concatenate decoder references collected from multiple prompt chunks."""
    first_chunk = reference_chunks[0]
    if torch.is_tensor(first_chunk):
        return torch.cat(reference_chunks, dim=2)
    if isinstance(first_chunk, (list, tuple)):
        concatenated = []
        for ref_index in range(len(first_chunk)):
            concatenated.append(
                torch.cat(
                    [chunk[ref_index] for chunk in reference_chunks], dim=1))
        return type(first_chunk)(concatenated)
    raise TypeError(
        f"Unsupported decoder reference payload type: {type(first_chunk)!r}")


@MODELS.register_module()
class GroundingDINOAnalysis(GroundingDINO):
    """GroundingDINO variant with encoder-topk diagnostics export."""

    def _maybe_detach(self, value, detach: bool):
        """Detach diagnostics payload when requested."""
        if detach:
            return _detach_to_cpu(value)
        return value

    def _get_use_decoder_layer(self):
        """Return the configured decoder layer for inference, if any."""
        test_cfg = getattr(self, "test_cfg", None)
        if test_cfg is None:
            return None
        if isinstance(test_cfg, dict):
            return test_cfg.get("use_decoder_layer")
        return getattr(test_cfg, "use_decoder_layer", None)

    def _box_iou(self, boxes1: Tensor, boxes2: Tensor) -> Tensor:
        """Compute pairwise IoU for absolute xyxy boxes."""
        if boxes1.numel() == 0 or boxes2.numel() == 0:
            return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

        lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
        rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[..., 0] * wh[..., 1]

        area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0)
        area1 *= (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
        area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0)
        area2 *= (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
        union = area1[:, None] + area2[None, :] - inter
        return inter / union.clamp(min=1e-6)

    def _cxcywh_to_xyxy_abs(self, boxes: Tensor,
                            img_shape: Tuple[int, int]) -> Tensor:
        """Convert normalized cxcywh boxes to absolute xyxy boxes."""
        if boxes.numel() == 0:
            return boxes.new_zeros((0, 4))
        xyxy = bbox_cxcywh_to_xyxy(boxes.float())
        xyxy[:, 0::2] *= float(img_shape[1])
        xyxy[:, 1::2] *= float(img_shape[0])
        return xyxy

    def _scale_boxes_to_processed(self, boxes: Tensor,
                                  scale_factor: Sequence[float]) -> Tensor:
        """Map original-image GT boxes into processed image space."""
        if len(scale_factor) == 2:
            w_scale, h_scale = scale_factor
        else:
            w_scale, h_scale = scale_factor[0], scale_factor[1]
        scaled = boxes.clone().float()
        scaled[:, 0::2] *= float(w_scale)
        scaled[:, 1::2] *= float(h_scale)
        return scaled

    def _prepare_text_prompts(
        self,
        batch_data_samples: OptSampleList,
    ) -> Tuple[Sequence[str], Sequence[dict], Dict]:
        """Prepare token-positive maps and encoded text for analysis."""
        prompt_payloads = self._get_prompt_payloads(batch_data_samples)
        token_positive_maps, text_prompts, _, entities = zip(*prompt_payloads)
        if isinstance(text_prompts[0], list):
            raise NotImplementedError(
                "GroundingDINOAnalysis does not support chunked prompts "
                "through the shared selection-comparison path.")
        if token_positive_maps[0] is None:
            raise ValueError(
                "GroundingDINOAnalysis requires class prompts with "
                "token_positive_map support.")

        text_dict = self.language_model(list(text_prompts))
        if self.text_feat_map is not None:
            text_dict["embedded"] = self.text_feat_map(text_dict["embedded"])

        for index, data_sample in enumerate(batch_data_samples):
            data_sample.token_positive_map = token_positive_maps[index]

        class_names = list(entities[0])
        return class_names, token_positive_maps, text_dict

    def _get_prompt_payloads(self,
                             batch_data_samples: OptSampleList) -> List[Tuple]:
        """Build prompt payloads using the same logic as normal inference."""
        text_prompts = []
        enhanced_text_prompts = []
        tokens_positives = []
        for data_sample in batch_data_samples:
            text_prompts.append(data_sample.text)
            if "caption_prompt" in data_sample:
                enhanced_text_prompts.append(data_sample.caption_prompt)
            else:
                enhanced_text_prompts.append(None)
            tokens_positives.append(data_sample.get("tokens_positive", None))

        if "custom_entities" in batch_data_samples[0]:
            custom_entities = batch_data_samples[0].custom_entities
        else:
            custom_entities = False

        if len(text_prompts) == 1:
            prompt_payloads = [self.get_tokens_positive_and_prompts(
                text_prompts[0], custom_entities, enhanced_text_prompts[0],
                tokens_positives[0])] * len(batch_data_samples)
        else:
            prompt_payloads = [
                self.get_tokens_positive_and_prompts(
                    text_prompt,
                    custom_entities,
                    enhanced_text_prompt,
                    tokens_positive,
                )
                for text_prompt, enhanced_text_prompt, tokens_positive in zip(
                    text_prompts, enhanced_text_prompts, tokens_positives)
            ]
        return prompt_payloads

    def _prepare_analysis_state_from_text_dict(
        self,
        batch_data_samples: OptSampleList,
        class_names: Sequence[str],
        token_positive_maps: Sequence[dict],
        text_dict: Dict,
        visual_feats,
    ) -> Dict:
        """Run one encoder pass for a specific prompt payload."""
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            deepcopy(visual_feats), batch_data_samples)
        encoder_outputs_dict = self.forward_encoder(
            **encoder_inputs_dict, text_dict=text_dict)

        memory = encoder_outputs_dict["memory"]
        memory_mask = encoder_outputs_dict["memory_mask"]
        spatial_shapes = encoder_outputs_dict["spatial_shapes"]
        memory_text = encoder_outputs_dict["memory_text"]
        text_token_mask = encoder_outputs_dict["text_token_mask"]

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)
        enc_outputs_token_logits = self.bbox_head.cls_branches[
            self.decoder.num_layers](output_memory, memory_text,
                                     text_token_mask)
        enc_outputs_class = self._convert_grounding_logits_to_class_scores(
            enc_outputs_token_logits, token_positive_maps)
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals

        return dict(
            class_names=list(class_names),
            num_classes=len(class_names),
            token_positive_maps=list(token_positive_maps),
            batch_img_metas=[
                data_sample.metainfo for data_sample in batch_data_samples
            ],
            batch_data_samples=batch_data_samples,
            decoder_base_inputs=decoder_inputs_dict,
            encoder_outputs_dict=encoder_outputs_dict,
            mapped_text_feat=text_dict["embedded"],
            output_memory=output_memory,
            enc_outputs_class=enc_outputs_class,
            enc_outputs_coord_unact=enc_outputs_coord_unact,
            enc_outputs_coord=enc_outputs_coord_unact.sigmoid(),
            memory_text=memory_text,
            text_token_mask=text_token_mask,
        )

    def _convert_grounding_logits_to_class_scores(
        self,
        logits: Tensor,
        token_positive_maps: Sequence[dict],
    ) -> Tensor:
        """Convert token-level logits to class-level scores."""
        return convert_grounding_to_cls_scores(
            logits=logits.sigmoid(), positive_maps=list(token_positive_maps))

    def _prepare_analysis_state(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
    ) -> Dict:
        """Run encoder-side computation once and cache reusable tensors."""
        class_names, token_positive_maps, text_dict = self._prepare_text_prompts(
            batch_data_samples)
        visual_feats = self.extract_feat(batch_inputs)
        return self._prepare_analysis_state_from_text_dict(
            batch_data_samples=batch_data_samples,
            class_names=class_names,
            token_positive_maps=token_positive_maps,
            text_dict=text_dict,
            visual_feats=visual_feats,
        )

    def _predict_with_diagnostics_chunked(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
        rescale: bool = False,
        detach: bool = True,
    ) -> Tuple[InstanceList, Dict]:
        """Run diagnostics with the same chunked-prompt logic as inference."""
        prompt_payloads = self._get_prompt_payloads(batch_data_samples)
        token_positive_maps, text_prompts, _, entities = zip(*prompt_payloads)
        assert isinstance(text_prompts[0], list)
        if len(batch_data_samples) != 1:
            raise AssertionError("Chunked prompt diagnostics only support bs=1.")

        full_class_names = [name for chunk in entities[0] for name in chunk]
        total_classes = len(full_class_names)
        visual_feats = self.extract_feat(batch_inputs)
        batch_img_metas = [data_sample.metainfo for data_sample in batch_data_samples]

        encoder_score_chunks = []
        encoder_box_chunks = []
        encoder_memory_chunks = []
        encoder_topk_score_chunks = []
        encoder_topk_box_chunks = []
        encoder_topk_memory_chunks = []
        encoder_topk_index_chunks = []
        decoder_score_chunks = []
        decoder_box_chunks = []
        decoder_hidden_chunks = []
        decoder_reference_chunks = []
        memory_text_chunks = []
        text_token_mask_chunks = []
        mapped_text_chunks = []
        pred_instances_chunks = []

        proposal_offset = 0
        class_offset = 0
        for chunk_index, chunk_prompt in enumerate(text_prompts[0]):
            token_positive_map = token_positive_maps[0][chunk_index]
            class_names_chunk = list(entities[0][chunk_index])

            text_dict = self.language_model([chunk_prompt])
            if self.text_feat_map is not None:
                text_dict["embedded"] = self.text_feat_map(text_dict["embedded"])

            batch_data_samples[0].token_positive_map = token_positive_map
            state = self._prepare_analysis_state_from_text_dict(
                batch_data_samples=batch_data_samples,
                class_names=class_names_chunk,
                token_positive_maps=[token_positive_map],
                text_dict=text_dict,
                visual_feats=visual_feats,
            )

            topk_indices = self._select_topk_indices(state, "current_class_topk")
            results_list, diagnostics = self._run_decoder_with_topk_indices(
                state=state,
                topk_indices=topk_indices,
                rescale=rescale,
                detach=False,
            )

            pred_instances = results_list[0]
            if len(pred_instances) > 0:
                pred_instances.labels += class_offset
            pred_instances_chunks.append(pred_instances)

            encoder_score_chunks.append(_pad_class_scores_to_full_space(
                diagnostics["encoder_all_scores"], class_offset, total_classes))
            encoder_box_chunks.append(diagnostics["encoder_all_boxes"])
            encoder_memory_chunks.append(diagnostics["encoder_all_output_memory"])
            encoder_topk_score_chunks.append(_pad_class_scores_to_full_space(
                diagnostics["encoder_topk_scores"], class_offset, total_classes))
            encoder_topk_box_chunks.append(diagnostics["encoder_topk_boxes"])
            encoder_topk_memory_chunks.append(
                diagnostics["encoder_topk_output_memory"])
            encoder_topk_index_chunks.append(
                diagnostics["encoder_topk_indices"] + int(proposal_offset))
            decoder_score_chunks.append(_pad_class_scores_to_full_space(
                diagnostics["decoder_all_cls_scores"], class_offset,
                total_classes))
            decoder_box_chunks.append(diagnostics["decoder_all_bbox_preds"])
            decoder_hidden_chunks.append(diagnostics["decoder_hidden_states"])
            decoder_reference_chunks.append(diagnostics["decoder_references"])
            memory_text_chunks.append(diagnostics["memory_text"])
            text_token_mask_chunks.append(diagnostics["text_token_mask"])
            mapped_text_chunks.append(diagnostics["mapped_text_feat"])

            proposal_offset += int(diagnostics["encoder_all_boxes"].shape[1])
            class_offset += len(class_names_chunk)

        diagnostics = dict(
            class_names=full_class_names,
            num_classes=total_classes,
            encoder_topk_scores=torch.cat(encoder_topk_score_chunks, dim=1),
            encoder_topk_scores_mapped_text=torch.cat(
                encoder_topk_score_chunks, dim=1),
            encoder_topk_boxes=torch.cat(encoder_topk_box_chunks, dim=1),
            encoder_topk_indices=torch.cat(encoder_topk_index_chunks, dim=1),
            encoder_topk_output_memory=torch.cat(
                encoder_topk_memory_chunks, dim=1),
            encoder_all_scores=torch.cat(encoder_score_chunks, dim=1),
            encoder_all_scores_mapped_text=torch.cat(
                encoder_score_chunks, dim=1),
            encoder_all_boxes=torch.cat(encoder_box_chunks, dim=1),
            encoder_all_output_memory=torch.cat(encoder_memory_chunks, dim=1),
            mapped_text_feat=torch.cat(mapped_text_chunks, dim=1),
            memory_text=torch.cat(memory_text_chunks, dim=1),
            text_token_mask=torch.cat(text_token_mask_chunks, dim=1),
            decoder_all_cls_scores=torch.cat(decoder_score_chunks, dim=2),
            decoder_all_cls_scores_mapped_text=torch.cat(
                decoder_score_chunks, dim=2),
            decoder_all_bbox_preds=torch.cat(decoder_box_chunks, dim=2),
            decoder_hidden_states=torch.cat(decoder_hidden_chunks, dim=2),
            decoder_references=_concat_chunk_references(
                decoder_reference_chunks),
            image_metas=batch_img_metas,
        )
        results_list = [pred_instances_chunks[0].cat(pred_instances_chunks)]
        return results_list, self._maybe_detach(diagnostics, detach)

    def _select_topk_indices(
        self,
        state: Dict,
        selection_mode: str,
    ) -> Tensor:
        """Select encoder top-k indices for one analysis mode."""
        enc_outputs_class = state["enc_outputs_class"]
        enc_outputs_coord = state["enc_outputs_coord"]
        batch_data_samples = state["batch_data_samples"]
        batch_img_metas = state["batch_img_metas"]

        if selection_mode == "current_class_topk":
            return torch.topk(
                enc_outputs_class.max(-1)[0],
                k=self.num_queries,
                dim=1,
            )[1]

        if selection_mode != "gt_oracle_topk":
            raise ValueError(f"Unsupported selection mode: {selection_mode}")

        topk_indices = []
        for batch_idx, data_sample in enumerate(batch_data_samples):
            gt_instances = data_sample.gt_instances
            gt_boxes = gt_instances.bboxes
            if gt_boxes.numel() == 0:
                fallback = torch.topk(
                    enc_outputs_class[batch_idx].max(-1)[0],
                    k=self.num_queries,
                    dim=0,
                )[1]
                topk_indices.append(fallback)
                continue

            img_meta = batch_img_metas[batch_idx]
            img_shape = tuple(int(v) for v in img_meta["img_shape"])
            gt_boxes = self._scale_boxes_to_processed(
                gt_boxes.detach().to(enc_outputs_coord.device).float(),
                img_meta["scale_factor"],
            )
            encoder_boxes = self._cxcywh_to_xyxy_abs(
                enc_outputs_coord[batch_idx], img_shape)
            oracle_scores = self._box_iou(
                gt_boxes.to(encoder_boxes.device),
                encoder_boxes,
            ).max(dim=0)[0]
            oracle_topk = torch.topk(
                oracle_scores, k=self.num_queries, dim=0)[1]
            topk_indices.append(oracle_topk)
        return torch.stack(topk_indices, dim=0)

    def _run_decoder_with_topk_indices(
        self,
        state: Dict,
        topk_indices: Tensor,
        rescale: bool = False,
        detach: bool = True,
    ) -> Tuple[InstanceList, Dict]:
        """Rerun decoder and head for a chosen encoder top-k."""
        enc_outputs_class = state["enc_outputs_class"]
        enc_outputs_coord_unact = state["enc_outputs_coord_unact"]
        memory_text = state["memory_text"]
        text_token_mask = state["text_token_mask"]
        token_positive_maps = state["token_positive_maps"]
        cls_out_features = enc_outputs_class.shape[-1]
        bs = enc_outputs_class.shape[0]

        selected_scores = torch.gather(
            enc_outputs_class,
            1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features),
        )
        selected_coords_unact = torch.gather(
            enc_outputs_coord_unact,
            1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4),
        )
        selected_coords = selected_coords_unact.sigmoid()
        selected_output_memory = torch.gather(
            state["output_memory"],
            1,
            topk_indices.unsqueeze(-1).repeat(
                1, 1, state["output_memory"].shape[-1]),
        )

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)
        reference_points = selected_coords_unact.detach().sigmoid()

        decoder_inputs = deepcopy(state["decoder_base_inputs"])
        decoder_inputs.update(
            query=query,
            memory=state["encoder_outputs_dict"]["memory"],
            reference_points=reference_points,
            dn_mask=None,
            memory_text=memory_text,
            text_attention_mask=~text_token_mask,
        )
        decoder_outputs_dict = self.forward_decoder(**decoder_inputs)

        hidden_states = decoder_outputs_dict["hidden_states"]
        references = decoder_outputs_dict["references"]
        decoder_token_logits, all_layers_bbox_preds = self.bbox_head(
            hidden_states=hidden_states,
            references=references,
            memory_text=memory_text,
            text_token_mask=text_token_mask,
        )
        decoder_class_scores = torch.stack([
            self._convert_grounding_logits_to_class_scores(
                decoder_token_logits[layer_id], token_positive_maps)
            for layer_id in range(decoder_token_logits.shape[0])
        ],
                                          dim=0)

        results_list = self.bbox_head.predict_by_feat(
            all_layers_cls_scores=decoder_token_logits,
            all_layers_bbox_preds=all_layers_bbox_preds,
            batch_img_metas=state["batch_img_metas"],
            batch_token_positive_maps=token_positive_maps,
            rescale=rescale,
            use_decoder_layer=self._get_use_decoder_layer(),
        )

        diagnostics = dict(
            class_names=state["class_names"],
            num_classes=state["num_classes"],
            encoder_topk_scores=selected_scores,
            encoder_topk_scores_mapped_text=selected_scores,
            encoder_topk_boxes=selected_coords,
            encoder_topk_indices=topk_indices,
            encoder_topk_output_memory=selected_output_memory,
            encoder_all_scores=enc_outputs_class,
            encoder_all_scores_mapped_text=enc_outputs_class,
            encoder_all_boxes=state["enc_outputs_coord"],
            encoder_all_output_memory=state["output_memory"],
            mapped_text_feat=state["mapped_text_feat"],
            memory_text=memory_text,
            text_token_mask=text_token_mask,
            decoder_all_cls_scores=decoder_class_scores,
            decoder_all_cls_scores_mapped_text=decoder_class_scores,
            decoder_all_bbox_preds=all_layers_bbox_preds,
            decoder_hidden_states=hidden_states,
            decoder_references=references,
            image_metas=state["batch_img_metas"],
        )
        return results_list, self._maybe_detach(diagnostics, detach)

    def predict_with_diagnostics(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
        rescale: bool = False,
    ) -> Tuple[InstanceList, Dict]:
        """Run prediction and return compact diagnostic tensors."""
        prompt_payloads = self._get_prompt_payloads(batch_data_samples)
        _, text_prompts, _, _ = zip(*prompt_payloads)
        if isinstance(text_prompts[0], list):
            return self._predict_with_diagnostics_chunked(
                batch_inputs=batch_inputs,
                batch_data_samples=batch_data_samples,
                rescale=rescale,
            )
        comparison = self.predict_with_selection_comparison(
            batch_inputs=batch_inputs,
            batch_data_samples=batch_data_samples,
            selection_modes=("current_class_topk", ),
            rescale=rescale,
        )
        return comparison["current_class_topk"]

    def predict_with_selection_diagnostics(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
        selection_mode: str = "current_class_topk",
        rescale: bool = False,
    ) -> Tuple[InstanceList, Dict]:
        """Run prediction with a specified encoder top-k selection mode."""
        comparison = self.predict_with_selection_comparison(
            batch_inputs=batch_inputs,
            batch_data_samples=batch_data_samples,
            selection_modes=(selection_mode, ),
            rescale=rescale,
        )
        return comparison[selection_mode]

    def predict_with_selection_comparison(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
        selection_modes: Sequence[str] = (
            "current_class_topk", "gt_oracle_topk"),
        rescale: bool = False,
    ) -> Dict[str, Tuple[InstanceList, Dict]]:
        """Run shared encoder pass and rerun decoder for multiple selections."""
        state = self._prepare_analysis_state(batch_inputs, batch_data_samples)
        outputs = {}
        for selection_mode in selection_modes:
            topk_indices = self._select_topk_indices(state, selection_mode)
            outputs[selection_mode] = self._run_decoder_with_topk_indices(
                state=state,
                topk_indices=topk_indices,
                rescale=rescale,
            )
        return outputs
