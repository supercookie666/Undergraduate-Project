YOLOE FL KITTI Experiment Comparison

Complete experiments analyzed: 10
Skipped/incomplete:
  - kitti_fedavg_lora_head_r8_val1_incomplete_noagg_20260520120654: no analysis/summary.json
  - kitti_fedavg_lora_neck_head_r8_val1_empty_20260521123840: no analysis/summary.json

Final-round comparison
| Experiment | Mode | Recipe | LoRA target | r | Val | mAP50 | mAP50-95 | Time s/client | Upload MB/client | Transfer MB/round | Transfer reduction | Time vs matched full |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kitti_fedavg_full_pe_all_val10_4c6r | full | pe_all | none | - | 10 | 0.8838 | 0.6398 | 458.0 | 83.554 | 334.214 | 0.0% | 0.0s |
| kitti_fedavg_full_pe_all_val1_4c6r | full | pe_all | none | - | 1 | 0.8841 | 0.6321 | 477.4 | 83.554 | 334.214 | 0.0% | 0.0s |
| kitti_fedavg_full_pe_val1_4c6r | full | pe | none | - | 1 | 0.5783 | 0.2890 | 275.9 | 83.554 | 334.216 | -0.0% | -201.5s |
| kitti_fedavg_lora_all_conv_linear_r8_val1_4c6r | lora | pe | all Conv/Linear | 8 | 1 | 0.6257 | 0.4005 | 651.8 | 6.012 | 24.050 | 92.8% | 174.4s |
| kitti_fedavg_lora_head_r2_val10_4c6r | lora | pe | model.22 | 2 | 10 | 0.6734 | 0.4480 | 484.4 | 0.279 | 1.117 | 99.7% | 26.4s |
| kitti_fedavg_lora_head_r4_val1_4c6r | lora | pe | model.22 | 4 | 1 | 0.7102 | 0.4729 | 524.7 | 0.545 | 2.179 | 99.3% | 47.4s |
| kitti_fedavg_lora_head_r8_val1_4c6r | lora | pe | model.22 | 8 | 1 | 0.7189 | 0.4826 | 512.5 | 1.075 | 4.302 | 98.7% | 35.1s |
| kitti_fedavg_lora_late_neck_head_r4_val1_4c6r | lora | pe | model.6,model.8,model.9,model.12,mo... | 4 | 1 | 0.5766 | 0.3711 | 592.8 | 2.419 | 9.674 | 97.1% | 115.4s |
| kitti_fedavg_lora_neck_head_r4_val1_4c6r | lora | pe | model.12,model.15,model.18,model.21... | 4 | 1 | 0.6172 | 0.4054 | 577.8 | 1.566 | 6.262 | 98.1% | 100.4s |
| kitti_fedavg_lora_neck_head_r8_val1_4c6r | lora | pe | model.12,model.15,model.18,model.21... | 8 | 1 | 0.6606 | 0.4420 | 566.9 | 3.094 | 12.377 | 96.3% | 89.5s |

Reasonableness check / interpretation
- full + pe is much weaker than full + pe_all because pe follows the official PE-style partial tuning path and freezes many layers; pe_all is the stronger full-tuning baseline.
- full + pe_all val10 and val1 have similar mAP, while val10 is slightly faster. This is expected because validation frequency mostly affects measurement overhead, not training updates.
- LoRA head-only r2/r4/r8 shows a reasonable trend: larger rank generally improves mAP and increases transfer size.
- LoRA transfer is dramatically smaller than full. Example: head r2 val10 uses about 1.117 MB/round vs full pe_all val10 334.214 MB/round, about 99.7% lower transfer.
- LoRA local training time is not faster than full pe_all in these runs. This is plausible for YOLOE because forward still runs the full detector and LoRA wrappers add overhead, especially on Conv2d/detect layers.
- neck+head r8 improves over neck+head r4, which supports r=8 when accuracy is prioritized. For lightweight FL, r=4 or head-only r4 is a stronger efficiency argument.
- late backbone + neck + head r4 is worse than neck+head r4 in this run, so adding late backbone layers is not automatically beneficial and may add optimization noise/overhead.
- all Conv/Linear r8 is not the best accuracy despite more LoRA modules; this supports using targeted LoRA rather than blindly adapting every eligible layer.

Recommended reporting groups
1. Speed comparison: full_pe_all_val10 vs lora_head_r2_val10 vs lora_head_r4_val10.
2. Accuracy/communication comparison: full_pe_all_val1 vs lora_head_r8_val1 vs lora_neck_head_r8_val1 vs lora_all_conv_linear_r8_val1.
3. Target ablation: head_r4, neck_head_r4, late_neck_head_r4.
4. Rank ablation: head_r4 vs head_r8, and neck_head_r4 vs neck_head_r8.
