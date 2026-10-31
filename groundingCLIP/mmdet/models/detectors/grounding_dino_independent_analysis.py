# Copyright (c) OpenMMLab. All rights reserved.
"""Analysis-only GroundingCLIP detector."""

from copy import deepcopy
from typing import Dict, Sequence, Tuple

import torch
from torch import Tensor

from mmdet.models.layers import coordinate_to_encoding, inverse_sigmoid
from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy
from mmdet.utils import InstanceList
from .grounding_dino_independent import GroundingDINOIndependent
from .grounding_dino_independent_no_text_self_attention import \
    GroundingDINOIndependentNoTextSelfAttention
from .grounding_dino_independent_no_text_sa_no_decoder_sa import \
    GroundingDINOIndependentNoTextSANoDecoderSA
from .grounding_dino_independent_no_text_self_attention_no_text_update import \
    GroundingDINOIndependentNoTextSelfAttentionNoTextUpdate
from .grounding_dino_independent_hybrid_clip import \
    GroundingDINOIndependentHybridCLIP
from .grounding_dino_independent_v3_simple import \
    GroundingDINOIndependentV3Simple
from .grounding_dino_independent_v3_simple_align import \
    GroundingDINOIndependentV3SimpleAlign


def _detach_to_cpu(value):
    """Detach nested tensors and move them to CPU."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _detach_to_cpu(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_detach_to_cpu(val) for val in value)
    return value


@MODELS.register_module()
class GroundingDINOIndependentAnalysis(GroundingDINOIndependent):
    """GroundingDINOIndependent variant with diagnostics export."""

    def _maybe_detach(self, value, detach: bool):
        """Detach diagnostics payload when requested."""
        if detach:
            return _detach_to_cpu(value)
        return value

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

    def _prepare_text_features(
        self,
        batch_data_samples: OptSampleList,
    ) -> Tuple[Sequence[str], int, Dict]:
        """Encode text prompts for one inference batch."""
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)
        text_dict = self.language_model(class_names)
        text_dict["raw_embedded"] = text_dict["embedded"]
        text_dict["embedded"] = self.text_feat_map(text_dict["embedded"])
        return class_names, num_classes, text_dict

    def _prepare_analysis_state(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
    ) -> Dict:
        """Run encoder-side computation once and cache reusable tensors."""
        class_names, num_classes, text_dict = self._prepare_text_features(
            batch_data_samples)
        visual_feats = self.extract_feat(batch_inputs)
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            visual_feats, batch_data_samples)
        encoder_outputs_dict = self.forward_encoder(
            **encoder_inputs_dict, text_dict=text_dict)

        memory = encoder_outputs_dict["memory"]
        memory_mask = encoder_outputs_dict["memory_mask"]
        spatial_shapes = encoder_outputs_dict["spatial_shapes"]
        memory_text = encoder_outputs_dict["memory_text"]
        text_token_mask = encoder_outputs_dict["text_token_mask"]
        mapped_text = text_dict["embedded"]
        raw_text = text_dict["raw_embedded"]

        batch_mapped_text = mapped_text
        if batch_mapped_text.dim() == 2:
            batch_mapped_text = batch_mapped_text.unsqueeze(0).expand(
                memory.shape[0], -1, -1)

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)
        enc_outputs_class = self.bbox_head.cls_branches[
            self.decoder.num_layers](output_memory, memory_text,
                                     text_token_mask)
        enc_outputs_class_mapped = self.bbox_head.cls_branches[
            self.decoder.num_layers](output_memory, batch_mapped_text,
                                     text_token_mask)
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals

        return dict(
            class_names=list(class_names),
            num_classes=num_classes,
            batch_img_metas=[
                data_sample.metainfo for data_sample in batch_data_samples
            ],
            batch_data_samples=batch_data_samples,
            decoder_base_inputs=decoder_inputs_dict,
            encoder_outputs_dict=encoder_outputs_dict,
            raw_text_feat=raw_text,
            mapped_text_feat=mapped_text,
            batch_mapped_text_feat=batch_mapped_text,
            output_memory=output_memory,
            enc_outputs_class=enc_outputs_class,
            enc_outputs_class_mapped=enc_outputs_class_mapped,
            enc_outputs_coord_unact=enc_outputs_coord_unact,
            enc_outputs_coord=enc_outputs_coord_unact.sigmoid(),
            memory_text=memory_text,
            text_token_mask=text_token_mask,
        )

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
                dim=1)[1]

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
                    dim=0)[1]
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
                encoder_boxes).max(dim=0)[0]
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
        include_internal_traces: bool = False,
        trace_layer_numbers: Sequence[int] = (),
    ) -> Tuple[InstanceList, Dict]:
        """Rerun decoder and bbox head for a chosen encoder top-k."""
        enc_outputs_class = state["enc_outputs_class"]
        enc_outputs_class_mapped = state["enc_outputs_class_mapped"]
        enc_outputs_coord_unact = state["enc_outputs_coord_unact"]
        memory_text = state["memory_text"]
        batch_mapped_text = state["batch_mapped_text_feat"]
        text_token_mask = state["text_token_mask"]
        cls_out_features = enc_outputs_class.shape[-1]
        bs = enc_outputs_class.shape[0]

        selected_scores = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        selected_coords = selected_coords_unact.sigmoid()
        selected_scores_mapped = torch.gather(
            enc_outputs_class_mapped, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_output_memory = torch.gather(
            state["output_memory"], 1,
            topk_indices.unsqueeze(-1).repeat(
                1, 1, state["output_memory"].shape[-1]))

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
        if include_internal_traces:
            decoder_outputs_dict = self._forward_decoder_with_traces(
                trace_layer_numbers=trace_layer_numbers, **decoder_inputs)
        else:
            decoder_outputs_dict = self.forward_decoder(**decoder_inputs)

        hidden_states = decoder_outputs_dict["hidden_states"]
        references = decoder_outputs_dict["references"]
        all_layers_cls_scores, all_layers_bbox_preds = self.bbox_head(
            hidden_states=hidden_states,
            references=references,
            memory_text=memory_text,
            num_classes=state["num_classes"])
        all_layers_cls_scores_mapped = torch.stack([
            self.bbox_head.cls_branches[layer_id](
                hidden_states[layer_id], batch_mapped_text, text_token_mask)
            for layer_id in range(hidden_states.shape[0])
        ],
                                                  dim=0)

        batch_img_metas = state["batch_img_metas"]
        results_list = self.bbox_head.predict_by_feat(
            all_layers_cls_scores=all_layers_cls_scores,
            all_layers_bbox_preds=all_layers_bbox_preds,
            batch_img_metas=batch_img_metas,
            batch_token_positive_maps=None,
            rescale=rescale,
            use_decoder_layer=self._get_use_decoder_layer())

        diagnostics = dict(
            class_names=state["class_names"],
            num_classes=state["num_classes"],
            encoder_topk_scores=selected_scores,
            encoder_topk_scores_mapped_text=selected_scores_mapped,
            encoder_topk_boxes=selected_coords,
            encoder_topk_indices=topk_indices,
            encoder_topk_output_memory=selected_output_memory,
            encoder_all_scores=enc_outputs_class,
            encoder_all_scores_mapped_text=enc_outputs_class_mapped,
            encoder_all_boxes=state["enc_outputs_coord"],
            encoder_all_output_memory=state["output_memory"],
            raw_text_feat=state["raw_text_feat"],
            mapped_text_feat=state["mapped_text_feat"],
            memory_text=memory_text,
            text_token_mask=text_token_mask,
            decoder_all_cls_scores=all_layers_cls_scores,
            decoder_all_cls_scores_mapped_text=all_layers_cls_scores_mapped,
            decoder_all_bbox_preds=all_layers_bbox_preds,
            decoder_hidden_states=hidden_states,
            decoder_references=references,
            image_metas=batch_img_metas,
        )
        if "decoder_layer_traces" in decoder_outputs_dict:
            diagnostics["decoder_layer_traces"] = decoder_outputs_dict[
                "decoder_layer_traces"]
        return results_list, self._maybe_detach(diagnostics, detach)

    def _replay_decoder(
        self,
        query: Tensor,
        memory: Tensor,
        memory_mask: Tensor,
        reference_points: Tensor,
        spatial_shapes: Tensor,
        level_start_index: Tensor,
        valid_ratios: Tensor,
        dn_mask: Tensor = None,
        memory_text: Tensor = None,
        text_attention_mask: Tensor = None,
        trace_layer_numbers: Sequence[int] = (),
        include_dual_output: bool = False,
        **kwargs,
    ) -> Dict:
        """Replay the standard decoder with optional dual-output capture."""
        trace_layer_numbers = {int(value) for value in trace_layer_numbers}
        output = query
        references = [reference_points]
        intermediate = []
        intermediate_cls = []
        intermediate_loc = []
        layer_traces = {}

        for layer_id, layer in enumerate(self.decoder.layers):
            layer_number = layer_id + 1
            has_self_attn = hasattr(layer, "self_attn")
            text_norm_idx = 1 if has_self_attn else 0
            image_norm_idx = 2 if has_self_attn else 1
            ffn_norm_idx = 3 if has_self_attn else 2
            if reference_points.shape[-1] == 4:
                reference_points_input = reference_points[:, :, None] * (
                    torch.cat([valid_ratios, valid_ratios], -1)[:, None])
            else:
                reference_points_input = (
                    reference_points[:, :, None] * valid_ratios[:, None])

            query_sine_embed = coordinate_to_encoding(
                reference_points_input[:, :, 0, :],
                num_feats=self.decoder.embed_dims // 2)
            query_pos = self.decoder.ref_point_head(query_sine_embed)

            layer_input = output
            if has_self_attn:
                post_self_attn = layer.self_attn(
                    query=layer_input,
                    key=layer_input,
                    value=layer_input,
                    query_pos=query_pos,
                    key_pos=query_pos,
                    attn_mask=dn_mask,
                    **kwargs)
                post_self_attn = layer.norms[0](post_self_attn)
            else:
                post_self_attn = layer_input

            post_text_cross_attn = layer.cross_attn_text(
                query=post_self_attn,
                query_pos=query_pos,
                key=memory_text,
                value=memory_text,
                key_padding_mask=text_attention_mask)
            post_text_cross_attn = layer.norms[text_norm_idx](
                post_text_cross_attn)

            post_image_cross_attn = layer.cross_attn(
                query=post_text_cross_attn,
                key=memory,
                value=memory,
                query_pos=query_pos,
                attn_mask=None,
                key_padding_mask=memory_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                reference_points=reference_points_input,
                **kwargs)
            post_image_cross_attn = layer.norms[image_norm_idx](
                post_image_cross_attn)

            post_ffn = layer.ffn(post_image_cross_attn)
            post_ffn = layer.norms[ffn_norm_idx](post_ffn)
            output = post_ffn

            tmp_reg_preds = self.bbox_head.reg_branches[layer_id](output)
            assert reference_points.shape[-1] == 4
            new_reference_points = tmp_reg_preds + inverse_sigmoid(
                reference_points, eps=1e-3)
            new_reference_points = new_reference_points.sigmoid()
            reference_points = new_reference_points.detach()

            cls_state = self.decoder.norm(post_text_cross_attn)
            loc_state = self.decoder.norm(output)
            intermediate.append(loc_state)
            references.append(new_reference_points)

            if include_dual_output:
                intermediate_cls.append(cls_state)
                intermediate_loc.append(loc_state)

            if layer_number in trace_layer_numbers:
                layer_traces[f"L{layer_number}"] = dict(
                    layer_input=layer_input,
                    post_self_attn=post_self_attn,
                    post_text_cross_attn=post_text_cross_attn,
                    post_image_cross_attn=post_image_cross_attn,
                    post_ffn=post_ffn,
                    layer_output_norm=loc_state,
                    cls_state=cls_state,
                    loc_state=loc_state,
                )

        outputs = dict(
            hidden_states=torch.stack(intermediate),
            references=list(references),
            decoder_layer_traces=layer_traces,
        )
        if include_dual_output:
            outputs['hidden_states_cls'] = torch.stack(intermediate_cls)
            outputs['hidden_states_loc'] = torch.stack(intermediate_loc)
        return outputs

    def _forward_decoder_with_traces(
        self,
        query: Tensor,
        memory: Tensor,
        memory_mask: Tensor,
        reference_points: Tensor,
        spatial_shapes: Tensor,
        level_start_index: Tensor,
        valid_ratios: Tensor,
        dn_mask: Tensor = None,
        memory_text: Tensor = None,
        text_attention_mask: Tensor = None,
        trace_layer_numbers: Sequence[int] = (),
        **kwargs,
    ) -> Dict:
        """Replay the decoder while collecting per-step query states."""
        return self._replay_decoder(
            query=query,
            memory=memory,
            memory_mask=memory_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            dn_mask=dn_mask,
            memory_text=memory_text,
            text_attention_mask=text_attention_mask,
            trace_layer_numbers=trace_layer_numbers,
            include_dual_output=False,
            **kwargs,
        )

    def pre_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        memory_text: Tensor,
        text_token_mask: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict]:
        """Mirror the base pre-decoder but always keep encoder diagnostics."""
        bs = memory.shape[0]

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)
        enc_outputs_class = self.bbox_head.cls_branches[
            self.decoder.num_layers](output_memory, memory_text,
                                     text_token_mask)
        cls_out_features = enc_outputs_class.shape[-1]
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals

        topk_indices = torch.topk(
            enc_outputs_class.max(-1)[0], k=self.num_queries, dim=1)[1]
        topk_score = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        topk_coords = topk_coords_unact.sigmoid()
        enc_outputs_coord = enc_outputs_coord_unact.sigmoid()
        topk_coords_unact = topk_coords_unact.detach()

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)
        if self.training:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples)
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact],
                                         dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None

        reference_points = reference_points.sigmoid()

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask,
            memory_text=memory_text,
            text_attention_mask=~text_token_mask,
        )
        head_inputs_dict = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            enc_topk_indices=topk_indices,
            all_enc_outputs_class=enc_outputs_class,
            all_enc_outputs_coord=enc_outputs_coord,
            dn_meta=dn_meta,
            memory_text=memory_text,
            text_token_mask=text_token_mask,
        )
        return decoder_inputs_dict, head_inputs_dict

    def predict_with_diagnostics(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
        rescale: bool = False,
    ) -> Tuple[InstanceList, Dict]:
        """Run prediction and return compact diagnostic tensors.

        Args:
            batch_inputs (Tensor): Input images.
            batch_data_samples (list): Batch data samples.
            rescale (bool): Whether to rescale final prediction boxes.

        Returns:
            tuple: ``(results_list, diagnostics)`` where diagnostics are
            detached CPU tensors for experiment-side analysis.
        """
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

    def collect_feature_alignment_diagnostics(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
        selection_modes: Sequence[str] = (
            "current_class_topk", "gt_oracle_topk"),
    ) -> Dict:
        """Collect encoder/decoder features for alignment experiments."""
        state = self._prepare_analysis_state(batch_inputs, batch_data_samples)
        payload = dict(
            class_names=state["class_names"],
            num_classes=state["num_classes"],
            raw_text_feat=state["raw_text_feat"],
            mapped_text_feat=state["mapped_text_feat"],
            memory_text=state["memory_text"],
            text_token_mask=state["text_token_mask"],
            encoder_all_output_memory=state["output_memory"],
            encoder_all_boxes=state["enc_outputs_coord"],
            encoder_all_scores_memory_text=state["enc_outputs_class"],
            encoder_all_scores_mapped_text=state["enc_outputs_class_mapped"],
            image_metas=state["batch_img_metas"],
            selections={},
        )
        for selection_mode in selection_modes:
            topk_indices = self._select_topk_indices(state, selection_mode)
            _, diagnostics = self._run_decoder_with_topk_indices(
                state=state,
                topk_indices=topk_indices,
                rescale=False,
            )
            payload["selections"][selection_mode] = diagnostics
        return _detach_to_cpu(payload)

    def collect_decoder_similarity_drift_diagnostics(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
        selection_mode: str = "current_class_topk",
        trace_layer_numbers: Sequence[int] = (4, 5, 6),
        detach: bool = True,
    ) -> Dict:
        """Collect decoder hidden states and layer-internal traces."""
        state = self._prepare_analysis_state(batch_inputs, batch_data_samples)
        topk_indices = self._select_topk_indices(state, selection_mode)
        _, diagnostics = self._run_decoder_with_topk_indices(
            state=state,
            topk_indices=topk_indices,
            rescale=False,
            detach=detach,
            include_internal_traces=True,
            trace_layer_numbers=trace_layer_numbers,
        )
        return diagnostics

    def collect_decoder_dual_output_diagnostics(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
        selection_mode: str = 'current_class_topk',
        trace_layer_numbers: Sequence[int] = (),
        detach: bool = True,
    ) -> Dict:
        """Collect dual-output hypothesis diagnostics for standard GroundingCLIP."""
        state = self._prepare_analysis_state(batch_inputs, batch_data_samples)
        topk_indices = self._select_topk_indices(state, selection_mode)

        enc_outputs_class = state['enc_outputs_class']
        enc_outputs_class_mapped = state['enc_outputs_class_mapped']
        enc_outputs_coord_unact = state['enc_outputs_coord_unact']
        memory_text = state['memory_text']
        text_token_mask = state['text_token_mask']
        cls_out_features = enc_outputs_class.shape[-1]
        bs = enc_outputs_class.shape[0]

        selected_scores = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_scores_mapped = torch.gather(
            enc_outputs_class_mapped, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        selected_coords = selected_coords_unact.sigmoid()
        selected_output_memory = torch.gather(
            state['output_memory'], 1,
            topk_indices.unsqueeze(-1).repeat(
                1, 1, state['output_memory'].shape[-1]))

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)
        reference_points = selected_coords_unact.detach().sigmoid()

        decoder_inputs = deepcopy(state['decoder_base_inputs'])
        decoder_inputs.update(
            query=query,
            memory=state['encoder_outputs_dict']['memory'],
            reference_points=reference_points,
            dn_mask=None,
            memory_text=memory_text,
            text_attention_mask=~text_token_mask,
        )
        decoder_outputs_dict = self._replay_decoder(
            trace_layer_numbers=trace_layer_numbers,
            include_dual_output=True,
            **decoder_inputs)

        cls_states = decoder_outputs_dict['hidden_states_cls']
        loc_states = decoder_outputs_dict['hidden_states_loc']
        references = decoder_outputs_dict['references']

        cls_scores_from_cls_state_memory = torch.stack([
            self.bbox_head.cls_branches[layer_id](
                visual_feat=cls_states[layer_id],
                class_embeddings=memory_text,
                num_classes=state['num_classes'])
            for layer_id in range(cls_states.shape[0])
        ], dim=0)
        cls_scores_from_loc_state_memory = torch.stack([
            self.bbox_head.cls_branches[layer_id](
                visual_feat=loc_states[layer_id],
                class_embeddings=memory_text,
                num_classes=state['num_classes'])
            for layer_id in range(loc_states.shape[0])
        ], dim=0)
        cls_scores_from_cls_state_mapped = torch.stack([
            self.bbox_head.cls_branches[layer_id](
                visual_feat=cls_states[layer_id],
                class_embeddings=state['batch_mapped_text_feat'],
                num_classes=state['num_classes'])
            for layer_id in range(cls_states.shape[0])
        ], dim=0)
        cls_scores_from_loc_state_mapped = torch.stack([
            self.bbox_head.cls_branches[layer_id](
                visual_feat=loc_states[layer_id],
                class_embeddings=state['batch_mapped_text_feat'],
                num_classes=state['num_classes'])
            for layer_id in range(loc_states.shape[0])
        ], dim=0)

        bbox_preds_from_loc_state = []
        for layer_id in range(loc_states.shape[0]):
            reference = inverse_sigmoid(references[layer_id])
            bbox_delta = self.bbox_head.reg_branches[layer_id](loc_states[layer_id])
            if reference.shape[-1] == 4:
                bbox_delta = bbox_delta + reference
            else:
                bbox_delta[..., :reference.shape[-1]] += reference
            bbox_preds_from_loc_state.append(bbox_delta.sigmoid())
        bbox_preds_from_loc_state = torch.stack(bbox_preds_from_loc_state, dim=0)

        diagnostics = dict(
            class_names=state['class_names'],
            num_classes=state['num_classes'],
            selection_mode=selection_mode,
            image_metas=state['batch_img_metas'],
            encoder_topk_indices=topk_indices,
            encoder_topk_boxes=selected_coords,
            encoder_topk_scores=selected_scores,
            encoder_topk_scores_memory_text=selected_scores,
            encoder_topk_scores_mapped_text=selected_scores_mapped,
            encoder_topk_output_memory=selected_output_memory,
            raw_text_feat=state['raw_text_feat'],
            mapped_text_feat=state['mapped_text_feat'],
            memory_text=memory_text,
            text_token_mask=text_token_mask,
            cls_states=cls_states,
            loc_states=loc_states,
            references=references,
            text_space_specs=[
                dict(
                    name='memory_text',
                    cls_key='cls_scores_from_cls_state_memory_text',
                    loc_key='cls_scores_from_loc_state_memory_text',
                    description='Actual classifier path using encoder-updated sentence embeddings.',
                    is_primary=True,
                ),
                dict(
                    name='mapped_text',
                    cls_key='cls_scores_from_cls_state_mapped_text',
                    loc_key='cls_scores_from_loc_state_mapped_text',
                    description='Pre-encoder mapped text embeddings for comparison only.',
                    is_primary=False,
                ),
            ],
            primary_text_space='memory_text',
            cls_scores_from_cls_state_memory_text=cls_scores_from_cls_state_memory,
            cls_scores_from_loc_state_memory_text=cls_scores_from_loc_state_memory,
            cls_scores_from_cls_state_mapped_text=cls_scores_from_cls_state_mapped,
            cls_scores_from_loc_state_mapped_text=cls_scores_from_loc_state_mapped,
            bbox_preds_from_loc_state=bbox_preds_from_loc_state,
        )
        if 'decoder_layer_traces' in decoder_outputs_dict:
            diagnostics['decoder_layer_traces'] = decoder_outputs_dict[
                'decoder_layer_traces']
        return self._maybe_detach(diagnostics, detach)


@MODELS.register_module()
class GroundingDINOIndependentNoTextSelfAttentionAnalysis(
        GroundingDINOIndependentNoTextSelfAttention,
        GroundingDINOIndependentAnalysis):
    """Analysis variant for the no-text-self-attention detector."""


@MODELS.register_module()
class GroundingDINOIndependentNoTextSANoDecoderSAAnalysis(
        GroundingDINOIndependentNoTextSANoDecoderSA,
        GroundingDINOIndependentAnalysis):
    """Analysis variant for the no-text-SA no-decoder-SA detector."""


@MODELS.register_module()
class GroundingDINOIndependentNoTextSelfAttentionNoTextUpdateAnalysis(
        GroundingDINOIndependentNoTextSelfAttentionNoTextUpdate,
        GroundingDINOIndependentAnalysis):
    """Analysis variant for the no-text-update detector."""


@MODELS.register_module()
class GroundingDINOIndependentV3SimpleAnalysis(
        GroundingDINOIndependentV3Simple,
        GroundingDINOIndependentAnalysis):
    """Analysis variant for the simplified GroundingCLIPv3 detector."""

    def _prepare_text_features(
        self,
        batch_data_samples: OptSampleList,
    ) -> Tuple[Sequence[str], int, Dict]:
        """Encode text prompts and keep both raw and mapped text paths."""
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)
        text_dict = self.language_model(class_names)
        text_dict = self._prepare_text_dict(text_dict)
        return class_names, num_classes, text_dict

    def _prepare_analysis_state(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
    ) -> Dict:
        """Run the shared encoder pass for one v3 batch."""
        class_names, num_classes, text_dict = self._prepare_text_features(
            batch_data_samples)
        visual_feats = self.extract_feat(batch_inputs)
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            visual_feats, batch_data_samples)
        encoder_outputs_dict = self.forward_encoder(
            **encoder_inputs_dict, text_dict=text_dict)

        memory = encoder_outputs_dict["memory"]
        memory_mask = encoder_outputs_dict["memory_mask"]
        spatial_shapes = encoder_outputs_dict["spatial_shapes"]
        memory_text = encoder_outputs_dict["memory_text"]
        memory_text_raw = encoder_outputs_dict["memory_text_raw"]
        text_token_mask = encoder_outputs_dict["text_token_mask"]
        mapped_text = text_dict["embedded_mapped"]
        raw_text = text_dict["embedded_raw"]

        if mapped_text.dim() == 2:
            batch_mapped_text = mapped_text.unsqueeze(0).expand(
                memory.shape[0], -1, -1)
        else:
            batch_mapped_text = mapped_text
        if raw_text.dim() == 2:
            batch_raw_text = raw_text.unsqueeze(0).expand(memory.shape[0], -1,
                                                          -1)
        else:
            batch_raw_text = raw_text

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)
        enc_outputs_class_raw = self._raw_clip_similarity(
            output_memory, batch_raw_text)
        enc_outputs_class_mapped = self.encoder_cls_embed(
            output_memory, batch_mapped_text, text_token_mask)
        if self.use_raw_clip_topk:
            enc_outputs_class = enc_outputs_class_raw
        else:
            enc_outputs_class = enc_outputs_class_mapped
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals

        return dict(
            class_names=list(class_names),
            num_classes=num_classes,
            batch_img_metas=[
                data_sample.metainfo for data_sample in batch_data_samples
            ],
            batch_data_samples=batch_data_samples,
            decoder_base_inputs=decoder_inputs_dict,
            encoder_outputs_dict=encoder_outputs_dict,
            raw_text_feat=raw_text,
            mapped_text_feat=mapped_text,
            batch_raw_text_feat=batch_raw_text,
            batch_mapped_text_feat=batch_mapped_text,
            output_memory=output_memory,
            enc_outputs_class=enc_outputs_class,
            enc_outputs_class_raw=enc_outputs_class_raw,
            enc_outputs_class_mapped=enc_outputs_class_mapped,
            enc_outputs_coord_unact=enc_outputs_coord_unact,
            enc_outputs_coord=enc_outputs_coord_unact.sigmoid(),
            memory_text=memory_text,
            memory_text_raw=memory_text_raw,
            text_token_mask=text_token_mask,
            use_raw_clip_topk=self.use_raw_clip_topk,
            use_raw_clip_decoder_text=self.use_raw_clip_decoder_text,
        )

    def _replay_v3_decoder(
        self,
        query: Tensor,
        memory: Tensor,
        memory_mask: Tensor,
        reference_points: Tensor,
        spatial_shapes: Tensor,
        level_start_index: Tensor,
        valid_ratios: Tensor,
        dn_mask: Tensor = None,
        memory_text: Tensor = None,
        text_attention_mask: Tensor = None,
        trace_layer_numbers: Sequence[int] = (),
        include_dual_output: bool = False,
        **kwargs,
    ) -> Dict:
        """Replay the v3 decoder while collecting optional dual outputs."""
        trace_layer_numbers = {int(value) for value in trace_layer_numbers}
        output = query
        references = [reference_points]
        intermediate = []
        intermediate_cls = []
        intermediate_loc = []
        layer_traces = {}

        for layer_id, layer in enumerate(self.decoder.layers):
            layer_number = layer_id + 1
            if reference_points.shape[-1] == 4:
                reference_points_input = reference_points[:, :, None] * (
                    torch.cat([valid_ratios, valid_ratios], -1)[:, None])
            else:
                reference_points_input = (
                    reference_points[:, :, None] * valid_ratios[:, None])

            query_sine_embed = coordinate_to_encoding(
                reference_points_input[:, :, 0, :],
                num_feats=self.decoder.embed_dims // 2)
            query_pos = self.decoder.ref_point_head(query_sine_embed)

            layer_input = output
            post_self_attn = layer.self_attn(
                query=layer_input,
                key=layer_input,
                value=layer_input,
                query_pos=query_pos,
                key_pos=query_pos,
                attn_mask=dn_mask,
                **kwargs)
            post_self_attn = layer.norms[0](post_self_attn)

            post_text_cross_attn = layer.cross_attn_text(
                query=post_self_attn,
                memory_text=memory_text,
                query_pos=query_pos,
                text_attention_mask=text_attention_mask)
            post_text_cross_attn = layer.norms[1](post_text_cross_attn)

            post_image_cross_attn = layer.cross_attn(
                query=post_text_cross_attn,
                key=memory,
                value=memory,
                query_pos=query_pos,
                attn_mask=None,
                key_padding_mask=memory_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                reference_points=reference_points_input,
                **kwargs)
            post_image_cross_attn = layer.norms[2](post_image_cross_attn)

            post_ffn = layer.ffn(post_image_cross_attn)
            post_ffn = layer.norms[3](post_ffn)
            output = post_ffn

            tmp_reg_preds = self.bbox_head.reg_branches[layer_id](output)
            assert reference_points.shape[-1] == 4
            new_reference_points = tmp_reg_preds + inverse_sigmoid(
                reference_points, eps=1e-3)
            new_reference_points = new_reference_points.sigmoid()
            reference_points = new_reference_points.detach()

            cls_state = self.decoder.norm(post_text_cross_attn)
            loc_state = self.decoder.norm(output)
            intermediate.append(loc_state)
            references.append(new_reference_points)

            if include_dual_output:
                intermediate_cls.append(cls_state)
                intermediate_loc.append(loc_state)

            if layer_number in trace_layer_numbers:
                layer_traces[f"L{layer_number}"] = dict(
                    layer_input=layer_input,
                    post_self_attn=post_self_attn,
                    post_text_cross_attn=post_text_cross_attn,
                    post_image_cross_attn=post_image_cross_attn,
                    post_ffn=post_ffn,
                    layer_output_norm=loc_state,
                    cls_state=cls_state,
                    loc_state=loc_state,
                )

        outputs = dict(
            hidden_states=torch.stack(intermediate),
            references=list(references),
        )
        if layer_traces:
            outputs['decoder_layer_traces'] = layer_traces
        if include_dual_output:
            outputs['hidden_states_cls'] = torch.stack(intermediate_cls)
            outputs['hidden_states_loc'] = torch.stack(intermediate_loc)
        return outputs

    def _forward_decoder_with_traces(
        self,
        query: Tensor,
        memory: Tensor,
        memory_mask: Tensor,
        reference_points: Tensor,
        spatial_shapes: Tensor,
        level_start_index: Tensor,
        valid_ratios: Tensor,
        dn_mask: Tensor = None,
        memory_text: Tensor = None,
        text_attention_mask: Tensor = None,
        trace_layer_numbers: Sequence[int] = (),
        **kwargs,
    ) -> Dict:
        """Replay the v3 decoder while collecting per-step query states."""
        return self._replay_v3_decoder(
            query=query,
            memory=memory,
            memory_mask=memory_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            dn_mask=dn_mask,
            memory_text=memory_text,
            text_attention_mask=text_attention_mask,
            trace_layer_numbers=trace_layer_numbers,
            include_dual_output=False,
            **kwargs,
        )

    def collect_decoder_dual_output_diagnostics(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
        selection_mode: str = 'current_class_topk',
        trace_layer_numbers: Sequence[int] = (),
        detach: bool = True,
    ) -> Dict:
        """Collect dual-output hypothesis diagnostics for the v3 decoder."""
        state = self._prepare_analysis_state(batch_inputs, batch_data_samples)
        topk_indices = self._select_topk_indices(state, selection_mode)

        enc_outputs_class = state['enc_outputs_class']
        enc_outputs_class_raw = state['enc_outputs_class_raw']
        enc_outputs_class_mapped = state['enc_outputs_class_mapped']
        enc_outputs_coord_unact = state['enc_outputs_coord_unact']
        memory_text = state['memory_text']
        text_token_mask = state['text_token_mask']
        cls_out_features = enc_outputs_class.shape[-1]
        bs = enc_outputs_class.shape[0]

        selected_scores = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_scores_raw = torch.gather(
            enc_outputs_class_raw, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_scores_mapped = torch.gather(
            enc_outputs_class_mapped, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        selected_coords = selected_coords_unact.sigmoid()
        selected_output_memory = torch.gather(
            state['output_memory'], 1,
            topk_indices.unsqueeze(-1).repeat(
                1, 1, state['output_memory'].shape[-1]))

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)
        reference_points = selected_coords_unact.detach().sigmoid()

        decoder_inputs = deepcopy(state['decoder_base_inputs'])
        decoder_inputs.update(
            query=query,
            memory=state['encoder_outputs_dict']['memory'],
            reference_points=reference_points,
            dn_mask=None,
            memory_text=memory_text,
            text_attention_mask=~text_token_mask,
        )
        decoder_outputs_dict = self._replay_v3_decoder(
            trace_layer_numbers=trace_layer_numbers,
            include_dual_output=True,
            **decoder_inputs)

        cls_states = decoder_outputs_dict['hidden_states_cls']
        loc_states = decoder_outputs_dict['hidden_states_loc']
        references = decoder_outputs_dict['references']

        cls_scores_from_cls_state_raw = torch.stack([
            self.bbox_head.cls_branches[layer_id](
                visual_feat=cls_states[layer_id],
                text_embed=state['raw_text_feat'],
                num_classes=state['num_classes'])
            for layer_id in range(cls_states.shape[0])
        ], dim=0)
        cls_scores_from_loc_state_raw = torch.stack([
            self.bbox_head.cls_branches[layer_id](
                visual_feat=loc_states[layer_id],
                text_embed=state['raw_text_feat'],
                num_classes=state['num_classes'])
            for layer_id in range(loc_states.shape[0])
        ], dim=0)
        cls_scores_from_cls_state_mapped = torch.stack([
            self.encoder_cls_embed(
                cls_states[layer_id],
                state['batch_mapped_text_feat'],
                state['num_classes'])
            for layer_id in range(cls_states.shape[0])
        ], dim=0)
        cls_scores_from_loc_state_mapped = torch.stack([
            self.encoder_cls_embed(
                loc_states[layer_id],
                state['batch_mapped_text_feat'],
                state['num_classes'])
            for layer_id in range(loc_states.shape[0])
        ], dim=0)

        bbox_preds_from_loc_state = []
        for layer_id in range(loc_states.shape[0]):
            reference = inverse_sigmoid(references[layer_id])
            bbox_delta = self.bbox_head.reg_branches[layer_id](loc_states[layer_id])
            if reference.shape[-1] == 4:
                bbox_delta = bbox_delta + reference
            else:
                bbox_delta[..., :reference.shape[-1]] += reference
            bbox_preds_from_loc_state.append(bbox_delta.sigmoid())
        bbox_preds_from_loc_state = torch.stack(bbox_preds_from_loc_state, dim=0)

        diagnostics = dict(
            class_names=state['class_names'],
            num_classes=state['num_classes'],
            selection_mode=selection_mode,
            image_metas=state['batch_img_metas'],
            encoder_topk_indices=topk_indices,
            encoder_topk_boxes=selected_coords,
            encoder_topk_scores=selected_scores,
            encoder_topk_scores_raw_text=selected_scores_raw,
            encoder_topk_scores_mapped_text=selected_scores_mapped,
            encoder_topk_output_memory=selected_output_memory,
            raw_text_feat=state['raw_text_feat'],
            mapped_text_feat=state['mapped_text_feat'],
            memory_text=memory_text,
            memory_text_raw=state['memory_text_raw'],
            text_token_mask=text_token_mask,
            cls_states=cls_states,
            loc_states=loc_states,
            references=references,
            text_space_specs=[
                dict(
                    name='raw_text',
                    cls_key='cls_scores_from_cls_state_raw_text',
                    loc_key='cls_scores_from_loc_state_raw_text',
                    description='Actual shared raw-CLIP classifier path.',
                    is_primary=True,
                ),
                dict(
                    name='mapped_text',
                    cls_key='cls_scores_from_cls_state_mapped_text',
                    loc_key='cls_scores_from_loc_state_mapped_text',
                    description='Sentence-level mapped-text scorer for comparison only.',
                    is_primary=False,
                ),
            ],
            primary_text_space='raw_text',
            cls_scores_from_cls_state_raw_text=cls_scores_from_cls_state_raw,
            cls_scores_from_loc_state_raw_text=cls_scores_from_loc_state_raw,
            cls_scores_from_cls_state_mapped_text=cls_scores_from_cls_state_mapped,
            cls_scores_from_loc_state_mapped_text=cls_scores_from_loc_state_mapped,
            bbox_preds_from_loc_state=bbox_preds_from_loc_state,
            use_raw_clip_topk=state['use_raw_clip_topk'],
            use_raw_clip_decoder_text=state['use_raw_clip_decoder_text'],
        )
        if 'decoder_layer_traces' in decoder_outputs_dict:
            diagnostics['decoder_layer_traces'] = decoder_outputs_dict[
                'decoder_layer_traces']
        return self._maybe_detach(diagnostics, detach)

    def _run_decoder_with_topk_indices(
        self,
        state: Dict,
        topk_indices: Tensor,
        rescale: bool = False,
        detach: bool = True,
        include_internal_traces: bool = False,
        trace_layer_numbers: Sequence[int] = (),
    ) -> Tuple[InstanceList, Dict]:
        """Rerun the v3 decoder and raw-CLIP classification path."""
        enc_outputs_class = state["enc_outputs_class"]
        enc_outputs_class_raw = state["enc_outputs_class_raw"]
        enc_outputs_class_mapped = state["enc_outputs_class_mapped"]
        enc_outputs_coord_unact = state["enc_outputs_coord_unact"]
        memory_text = state["memory_text"]
        text_token_mask = state["text_token_mask"]
        cls_out_features = enc_outputs_class.shape[-1]
        bs = enc_outputs_class.shape[0]

        selected_scores = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_scores_raw = torch.gather(
            enc_outputs_class_raw, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_scores_mapped = torch.gather(
            enc_outputs_class_mapped, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        selected_coords = selected_coords_unact.sigmoid()
        selected_output_memory = torch.gather(
            state["output_memory"], 1,
            topk_indices.unsqueeze(-1).repeat(
                1, 1, state["output_memory"].shape[-1]))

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
        if include_internal_traces:
            decoder_outputs_dict = self._forward_decoder_with_traces(
                trace_layer_numbers=trace_layer_numbers, **decoder_inputs)
        else:
            decoder_outputs_dict = self.forward_decoder(**decoder_inputs)

        hidden_states = decoder_outputs_dict["hidden_states"]
        references = decoder_outputs_dict["references"]
        all_layers_cls_scores, all_layers_bbox_preds = self.bbox_head(
            hidden_states=hidden_states,
            references=references,
            memory_text=state["raw_text_feat"],
            num_classes=state["num_classes"])
        all_layers_cls_scores_mapped = torch.stack([
            self.encoder_cls_embed(
                hidden_states[layer_id],
                state["batch_mapped_text_feat"],
                state["num_classes"],
            ) for layer_id in range(hidden_states.shape[0])
        ],
                                                  dim=0)

        batch_img_metas = state["batch_img_metas"]
        results_list = self.bbox_head.predict_by_feat(
            all_layers_cls_scores=all_layers_cls_scores,
            all_layers_bbox_preds=all_layers_bbox_preds,
            batch_img_metas=batch_img_metas,
            batch_token_positive_maps=None,
            rescale=rescale,
            use_decoder_layer=self._get_use_decoder_layer())

        diagnostics = dict(
            class_names=state["class_names"],
            num_classes=state["num_classes"],
            encoder_topk_scores=selected_scores,
            encoder_topk_scores_raw_text=selected_scores_raw,
            encoder_topk_scores_mapped_text=selected_scores_mapped,
            encoder_topk_boxes=selected_coords,
            encoder_topk_indices=topk_indices,
            encoder_topk_output_memory=selected_output_memory,
            encoder_all_scores=enc_outputs_class,
            encoder_all_scores_raw_text=enc_outputs_class_raw,
            encoder_all_scores_mapped_text=enc_outputs_class_mapped,
            encoder_all_boxes=state["enc_outputs_coord"],
            encoder_all_output_memory=state["output_memory"],
            raw_text_feat=state["raw_text_feat"],
            mapped_text_feat=state["mapped_text_feat"],
            memory_text=memory_text,
            memory_text_raw=state["memory_text_raw"],
            text_token_mask=text_token_mask,
            decoder_all_cls_scores=all_layers_cls_scores,
            decoder_all_cls_scores_mapped_text=all_layers_cls_scores_mapped,
            decoder_all_bbox_preds=all_layers_bbox_preds,
            decoder_hidden_states=hidden_states,
            decoder_references=references,
            image_metas=batch_img_metas,
            use_raw_clip_topk=state["use_raw_clip_topk"],
            use_raw_clip_decoder_text=state["use_raw_clip_decoder_text"],
        )
        if "decoder_layer_traces" in decoder_outputs_dict:
            diagnostics["decoder_layer_traces"] = decoder_outputs_dict[
                "decoder_layer_traces"]
        return results_list, self._maybe_detach(diagnostics, detach)


@MODELS.register_module()
class GroundingDINOIndependentV3SimpleAlignAnalysis(
        GroundingDINOIndependentV3SimpleAlign,
        GroundingDINOIndependentV3SimpleAnalysis):
    """Analysis variant for the aligned GroundingCLIPv3 detector."""


@MODELS.register_module()
class GroundingDINOIndependentHybridCLIPAnalysis(
        GroundingDINOIndependentHybridCLIP,
        GroundingDINOIndependentAnalysis):
    """Analysis variant for the HybridCLIP detector.

    Encoder top-k selection follows the raw-CLIP path while decoder and head
    stay on the mapped-text features used by the original detector.
    """

    def _prepare_text_features(
        self,
        batch_data_samples: OptSampleList,
    ) -> Tuple[Sequence[str], int, Dict]:
        """Encode text prompts and keep both raw and mapped text paths."""
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)
        text_dict = self.language_model(class_names)
        text_dict = self._prepare_text_dict(text_dict)
        return class_names, num_classes, text_dict

    def _prepare_analysis_state(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList,
    ) -> Dict:
        """Run the shared encoder pass for one HybridCLIP batch."""
        class_names, num_classes, text_dict = self._prepare_text_features(
            batch_data_samples)
        visual_feats = self.extract_feat(batch_inputs)
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            visual_feats, batch_data_samples)
        encoder_outputs_dict = self.forward_encoder(
            **encoder_inputs_dict, text_dict=text_dict)

        memory = encoder_outputs_dict["memory"]
        memory_mask = encoder_outputs_dict["memory_mask"]
        spatial_shapes = encoder_outputs_dict["spatial_shapes"]
        memory_text = encoder_outputs_dict["memory_text"]
        memory_text_raw = encoder_outputs_dict["memory_text_raw"]
        text_token_mask = encoder_outputs_dict["text_token_mask"]
        mapped_text = text_dict["embedded_mapped"]
        raw_text = text_dict["embedded_raw"]

        if mapped_text.dim() == 2:
            batch_mapped_text = mapped_text.unsqueeze(0).expand(
                memory.shape[0], -1, -1)
        else:
            batch_mapped_text = mapped_text
        if raw_text.dim() == 2:
            batch_raw_text = raw_text.unsqueeze(0).expand(
                memory.shape[0], -1, -1)
        else:
            batch_raw_text = raw_text

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)
        enc_outputs_class_raw = self._raw_clip_similarity(
            output_memory, batch_raw_text)
        enc_outputs_class_mapped = self.bbox_head.cls_branches[
            self.decoder.num_layers](output_memory, memory_text,
                                     text_token_mask)
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals

        return dict(
            class_names=list(class_names),
            num_classes=num_classes,
            batch_img_metas=[
                data_sample.metainfo for data_sample in batch_data_samples
            ],
            batch_data_samples=batch_data_samples,
            decoder_base_inputs=decoder_inputs_dict,
            encoder_outputs_dict=encoder_outputs_dict,
            raw_text_feat=raw_text,
            mapped_text_feat=mapped_text,
            batch_raw_text_feat=batch_raw_text,
            batch_mapped_text_feat=batch_mapped_text,
            output_memory=output_memory,
            enc_outputs_class=enc_outputs_class_raw,
            enc_outputs_class_raw=enc_outputs_class_raw,
            enc_outputs_class_mapped=enc_outputs_class_mapped,
            enc_outputs_coord_unact=enc_outputs_coord_unact,
            enc_outputs_coord=enc_outputs_coord_unact.sigmoid(),
            memory_text=memory_text,
            memory_text_raw=memory_text_raw,
            text_token_mask=text_token_mask,
            use_raw_clip_topk=self.use_raw_clip_topk,
            use_raw_clip_decoder_text=self.use_raw_clip_decoder_text,
        )

    def _run_decoder_with_topk_indices(
        self,
        state: Dict,
        topk_indices: Tensor,
        rescale: bool = False,
        detach: bool = True,
        include_internal_traces: bool = False,
        trace_layer_numbers: Sequence[int] = (),
    ) -> Tuple[InstanceList, Dict]:
        """Rerun decoder/head using HybridCLIP's mapped decoder text."""
        enc_outputs_class = state["enc_outputs_class"]
        enc_outputs_class_mapped = state["enc_outputs_class_mapped"]
        enc_outputs_coord_unact = state["enc_outputs_coord_unact"]
        memory_text = state["memory_text"]
        batch_mapped_text = state["batch_mapped_text_feat"]
        text_token_mask = state["text_token_mask"]
        cls_out_features = enc_outputs_class.shape[-1]
        bs = enc_outputs_class.shape[0]

        selected_scores = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_scores_mapped = torch.gather(
            enc_outputs_class_mapped, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        selected_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        selected_coords = selected_coords_unact.sigmoid()
        selected_output_memory = torch.gather(
            state["output_memory"], 1,
            topk_indices.unsqueeze(-1).repeat(
                1, 1, state["output_memory"].shape[-1]))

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
        if include_internal_traces:
            decoder_outputs_dict = self._forward_decoder_with_traces(
                trace_layer_numbers=trace_layer_numbers, **decoder_inputs)
        else:
            decoder_outputs_dict = self.forward_decoder(**decoder_inputs)

        hidden_states = decoder_outputs_dict["hidden_states"]
        references = decoder_outputs_dict["references"]
        all_layers_cls_scores, all_layers_bbox_preds = self.bbox_head(
            hidden_states=hidden_states,
            references=references,
            memory_text=memory_text,
            num_classes=state["num_classes"])
        all_layers_cls_scores_mapped = torch.stack([
            self.bbox_head.cls_branches[layer_id](
                hidden_states[layer_id], batch_mapped_text, text_token_mask)
            for layer_id in range(hidden_states.shape[0])
        ],
                                                  dim=0)

        batch_img_metas = state["batch_img_metas"]
        results_list = self.bbox_head.predict_by_feat(
            all_layers_cls_scores=all_layers_cls_scores,
            all_layers_bbox_preds=all_layers_bbox_preds,
            batch_img_metas=batch_img_metas,
            batch_token_positive_maps=None,
            rescale=rescale,
            use_decoder_layer=self._get_use_decoder_layer())

        diagnostics = dict(
            class_names=state["class_names"],
            num_classes=state["num_classes"],
            encoder_topk_scores=selected_scores,
            encoder_topk_scores_raw_text=selected_scores,
            encoder_topk_scores_mapped_text=selected_scores_mapped,
            encoder_topk_boxes=selected_coords,
            encoder_topk_indices=topk_indices,
            encoder_topk_output_memory=selected_output_memory,
            encoder_all_scores=enc_outputs_class,
            encoder_all_scores_raw_text=enc_outputs_class,
            encoder_all_scores_mapped_text=enc_outputs_class_mapped,
            encoder_all_boxes=state["enc_outputs_coord"],
            encoder_all_output_memory=state["output_memory"],
            raw_text_feat=state["raw_text_feat"],
            mapped_text_feat=state["mapped_text_feat"],
            memory_text=memory_text,
            memory_text_raw=state["memory_text_raw"],
            text_token_mask=text_token_mask,
            decoder_all_cls_scores=all_layers_cls_scores,
            decoder_all_cls_scores_mapped_text=all_layers_cls_scores_mapped,
            decoder_all_bbox_preds=all_layers_bbox_preds,
            decoder_hidden_states=hidden_states,
            decoder_references=references,
            image_metas=batch_img_metas,
            use_raw_clip_topk=state["use_raw_clip_topk"],
            use_raw_clip_decoder_text=state["use_raw_clip_decoder_text"],
        )
        if "decoder_layer_traces" in decoder_outputs_dict:
            diagnostics["decoder_layer_traces"] = decoder_outputs_dict[
                "decoder_layer_traces"]
        return results_list, self._maybe_detach(diagnostics, detach)
