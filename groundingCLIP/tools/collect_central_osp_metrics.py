# Copyright (c) OpenMMLab. All rights reserved.
"""Collect Cars curves and final/best retention metrics for Central OSP."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List

from tools.collect_central_fullft_metrics import parse_epoch_zero, parse_log


def find_scalars(result_root: Path) -> Path:
    """Return the newest MMEngine scalar history below a result directory."""
    candidates = list(result_root.glob('*/vis_data/scalars.json'))
    if not candidates:
        raise FileNotFoundError('No MMEngine scalars.json was found')
    return max(candidates, key=lambda path: path.stat().st_mtime)


def read_cars_curve(path: Path) -> List[Dict[str, float]]:
    """Read per-epoch Cars validation AP metrics from MMEngine JSONL."""
    by_epoch: Dict[int, Dict[str, float]] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            record = json.loads(line)
            if 'coco/bbox_mAP' not in record:
                continue
            epoch = int(record['step'])
            by_epoch[epoch] = dict(
                epoch=epoch,
                cars_ap=float(record['coco/bbox_mAP']),
                cars_ap50=float(record['coco/bbox_mAP_50']),
                cars_ap75=float(record['coco/bbox_mAP_75']),
            )
    rows = [by_epoch[epoch] for epoch in sorted(by_epoch)]
    if not rows:
        raise ValueError(f'No Cars validation records in {path}')
    return rows


def harmonic_mean(values: List[float]) -> float:
    """Return the raw harmonic mean of positive AP values."""
    if any(value <= 0.0 for value in values):
        return 0.0
    return len(values) / sum(1.0 / value for value in values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-root', type=Path, required=True)
    parser.add_argument('--zero-summary', type=Path, required=True)
    parser.add_argument('--final-epoch', type=int, default=20)
    parser.add_argument('--best-epoch', type=int, required=True)
    parser.add_argument('--final-eval-tag', default='final_epoch20')
    parser.add_argument('--best-eval-tag', required=True)
    parser.add_argument(
        '--single-best-only',
        action='store_true',
        help='Collect only the Cars-selected best checkpoint.  This avoids '
        'duplicating an expensive retention evaluation when the final epoch '
        'is intentionally not part of the protocol.',
    )
    parser.add_argument('--wandb-project', required=True)
    parser.add_argument('--wandb-run-id', required=True)
    parser.add_argument('--wandb-run-name', required=True)
    args = parser.parse_args()

    cars_curve = read_cars_curve(find_scalars(args.result_root))
    cars_by_epoch = {int(row['epoch']): row for row in cars_curve}
    for epoch in (args.final_epoch, args.best_epoch):
        if epoch not in cars_by_epoch:
            raise ValueError(
                f'Missing Cars validation metrics for epoch {epoch}')
    observed_best = max(cars_curve, key=lambda row: row['cars_ap'])
    if int(observed_best['epoch']) != args.best_epoch:
        raise ValueError(
            f'Checkpoint says best epoch {args.best_epoch}, but scalars say '
            f'{int(observed_best["epoch"])}')

    zero = parse_epoch_zero(args.zero_summary)
    if args.single_best_only:
        specifications = [
            ('best_cars', args.best_epoch, args.best_eval_tag),
        ]
    else:
        specifications = [
            ('final', args.final_epoch, args.final_eval_tag),
            ('best_cars', args.best_epoch, args.best_eval_tag),
        ]
    checkpoint_rows = []
    for role, epoch, tag in specifications:
        eval_root = args.result_root / 'retention_eval' / tag
        coco = parse_log(eval_root / 'coco_val2017' / 'console.log')
        minilvis = parse_log(eval_root / 'minilvis' / 'console.log')
        cars = cars_by_epoch[epoch]
        checkpoint_rows.append(
            dict(
                role=role,
                epoch=epoch,
                cars_ap=cars['cars_ap'],
                cars_ap50=cars['cars_ap50'],
                cars_ap75=cars['cars_ap75'],
                coco_ap=coco['AP'],
                coco_ap50=coco['AP50'],
                coco_ap75=coco['AP75'],
                minilvis_ap=minilvis['AP'],
                minilvis_ap50=minilvis['AP50'],
                minilvis_ap75=minilvis['AP75'],
                harmonic_ap50=harmonic_mean(
                    [cars['cars_ap50'], coco['AP50'], minilvis['AP50']]),
            ))

    curve_path = args.result_root / 'cars_training_curve.csv'
    with curve_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cars_curve[0]))
        writer.writeheader()
        writer.writerows(cars_curve)

    metrics_path = args.result_root / 'central_osp_checkpoint_metrics.csv'
    with metrics_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(checkpoint_rows[0]))
        writer.writeheader()
        writer.writerows(checkpoint_rows)

    payload = dict(
        method='Central-OSP-GC-v2',
        selection_rule='Cars validation AP only',
        zero_shot=zero,
        cars_curve=cars_curve,
        checkpoints=checkpoint_rows,
    )
    summary_path = args.result_root / 'central_osp_summary.json'
    summary_path.write_text(
        json.dumps(payload, indent=2) + '\n', encoding='utf-8')

    try:
        import wandb

        run = wandb.init(
            project=args.wandb_project,
            id=args.wandb_run_id,
            name=args.wandb_run_name,
            group='central_osp_gcv2_model189',
            job_type='post-training-evaluation',
            resume='allow',
            dir=os.environ.get('WANDB_DIR'),
        )
        wandb.define_metric('central/epoch')
        wandb.define_metric('central/model189/*', step_metric='central/epoch')
        for row in cars_curve:
            wandb.log({
                'central/epoch': row['epoch'],
                'central/model189/AP': row['cars_ap'],
                'central/model189/AP50': row['cars_ap50'],
                'central/model189/AP75': row['cars_ap75'],
            })
        for row in checkpoint_rows:
            prefix = f"retention/{row['role']}"
            for key in ('epoch', 'cars_ap', 'cars_ap50', 'cars_ap75',
                        'coco_ap', 'coco_ap50', 'coco_ap75', 'minilvis_ap',
                        'minilvis_ap50', 'minilvis_ap75', 'harmonic_ap50'):
                run.summary[f'{prefix}/{key}'] = row[key]
        run.finish()
    except Exception as exc:
        error_path = args.result_root / 'wandb_postprocess_error.txt'
        error_path.write_text(
            f'{type(exc).__name__}: {exc}\n', encoding='utf-8')
        print(f'WARNING: W&B synchronization failed: {exc}')

    print(f'CARS_CURVE={curve_path}')
    print(f'CHECKPOINT_METRICS={metrics_path}')
    print(f'SUMMARY={summary_path}')
    print(json.dumps(payload['checkpoints'], indent=2))


if __name__ == '__main__':
    main()
