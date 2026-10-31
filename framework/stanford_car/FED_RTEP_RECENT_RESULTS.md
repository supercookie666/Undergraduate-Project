# Fed-RTEP recent decision experiments

All AP50 values below are shown on a 0--100 scale.  Every retained checkpoint
is one ordinary, unfused, text-promptable YOLOE model.  COCO and miniLVIS were
used only for evaluation, never for local training, calibration, aggregation,
or checkpoint selection.

## Common reference

| Checkpoint | Cars | COCO | miniLVIS |
|---|---:|---:|---:|
| Original YOLOE zero-shot | 0.55 | 57.77 | 27.53 |

## Controlled decision runs

| Run | Protocol | Client protection / server rule | Cars | COCO | miniLVIS | Raw harmonic |
|---|---|---|---:|---:|---:|---:|
| Fed-RTEP V2 | R1 x E20 | PCGrad plus whole-model safety rollback | 0.55 | 57.77 | 27.53 | - |
| Fed-RTEP V2.1 | R1 x E20 | PCGrad, protected head branches, raw blockwise FedAvg | 7.90 | 20.98 | 7.58 | 9.79 |
| Fed-RTEP V3 | R4 x E5 | adaptive full guard cap 1.0, proximal cap 0.10, soft sign consensus | 5.78 | 50.87 | 25.37 | 12.92 |
| Fed-RTEP V3.1 | R4 x E5 | identical to V3 except full guard cap 0.35 | 5.38 | 51.80 | 25.59 | 12.28 |

## Findings

1. V2 was safe but performed no adaptation because every client and the server
   selected alpha zero.  A whole-model accept/reject gate is therefore invalid
   for this problem.
2. V2.1 allowed Cars adaptation, but one long local interval caused severe
   client-to-server loss: the four local models averaged 31.56 Cars AP50 while
   the global checkpoint reached only 7.90.
3. V3 fixed the aggregation failure.  At epoch 20 the four clients averaged
   5.92 Cars AP50 and the global model reached 5.78, a gap of only 0.14.
   COCO and miniLVIS retention were 88.05% and 92.15%.
4. V3's total gradient correction was about 85% of the Cars-gradient norm and
   suppressed local Cars learning.  Reducing its cap to 0.35 produced an actual
   correction ratio near 36%, but Cars decreased from 5.78 to 5.38.  Therefore
   scalar guard strength is not a reliable adaptation control and should not be
   swept further.

## Next falsifiable test: Fed-RTEP V4

V4 keeps the successful R4 x E5 synchronization and server sign-consensus
aggregation.  It replaces full-vector semantic pullback and round-anchor
proximal force with blockwise orthogonal semantic correction:

- conflicting Cars components are projected away from the preservation-loss
  gradient as in the existing safety step;
- the additional preservation gradient is projected into the orthogonal
  complement of the Cars gradient before it is applied;
- hence the added preservation direction has zero first-order inner product
  with the Cars gradient;
- no COCO/LVIS data, labels, or vocabulary are used.

Minimum pass: Cars > 7.90, COCO > 20.98, miniLVIS > 7.58, and no material
client-to-global collapse.  Strong pass for promotion to the 100-epoch run:
Cars >= 10, COCO >= 40, and miniLVIS >= 20 at epoch 20.
