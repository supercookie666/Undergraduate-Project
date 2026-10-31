import os as _research_os  # Publication: configurable private paths.
import csv
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

REPO = Path(_research_os.path.expandvars('${YOLOV9_REPO}'))
RUN_TAG = 'nano4_h200_50e_b192_8gpu'
RUN_ROOT = REPO / 'fed_c2b_runs' / RUN_TAG
OUT = REPO / 'c2b_nano4_results_package'
ZIP = REPO / f'c2b_nano4_{RUN_TAG}_results.zip'
EXPS = {'size': 5, 'random': 6, 'balanced': 6}
CLASS_NAMES = ['person', 'car', 'truck', 'rider', 'motorcycle', 'bicycle', 'bus', 'train']

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
(OUT / 'csv').mkdir()
(OUT / 'figures').mkdir()
(OUT / 'logs').mkdir()


def clean_row(row):
    return {k.strip(): v.strip() for k, v in row.items() if k is not None}


def fnum(v):
    try:
        return float(str(v).strip())
    except Exception:
        return None

client_epoch_rows = []
client_final_rows = []
client_best_rows = []
missing_client = []

for exp, nrounds in EXPS.items():
    cw = RUN_ROOT / exp / 'client_weights'
    for client in range(3):
        for train_round in range(nrounds):
            pattern = f'*_{exp}_client{client}_round{train_round}/results.csv'
            matches = sorted(cw.glob(pattern))
            if not matches:
                missing_client.append({'experiment': exp, 'client': client, 'train_round': train_round, 'pattern': str(cw / pattern)})
                continue
            path = matches[-1]
            with path.open(newline='') as f:
                rows = [clean_row(r) for r in csv.DictReader(f)]
            if not rows:
                continue
            for r in rows:
                out = {
                    'experiment': exp,
                    'client': client,
                    'train_round_index': train_round,
                    'produces_global_round': train_round + 1,
                    'source_file': str(path.relative_to(REPO)),
                }
                out.update(r)
                client_epoch_rows.append(out)
            final = dict(client_epoch_rows[-1])
            client_final_rows.append(final)
            best_raw = max(rows, key=lambda r: fnum(r.get('metrics/mAP_0.5:0.95')) if fnum(r.get('metrics/mAP_0.5:0.95')) is not None else -1)
            best = {
                'experiment': exp,
                'client': client,
                'train_round_index': train_round,
                'produces_global_round': train_round + 1,
                'source_file': str(path.relative_to(REPO)),
            }
            best.update(best_raw)
            client_best_rows.append(best)


def write_csv(name, rows):
    path = OUT / 'csv' / name
    if rows:
        fieldnames = []
        for r in rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
    else:
        path.write_text('')
    return path

write_csv('client_epoch_metrics_long.csv', client_epoch_rows)
write_csv('client_round_final_metrics.csv', client_final_rows)
write_csv('client_round_best_metrics.csv', client_best_rows)
write_csv('missing_client_results.csv', missing_client)

# Parse BDD validation metrics from the Slurm log.
log_candidates = sorted(REPO.glob('c2b_bdd_all_rounds_*.out'), key=lambda p: p.stat().st_mtime)
log_path = log_candidates[-1] if log_candidates else None
bdd_rows = []
bdd_class_rows = []
current = None
row_re = re.compile(r'^\s+(all|\d+)\s+(\d+)\s+(\d+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*$')
section_re = re.compile(r'^===== BDD eval (size|random|balanced) global_round_(\d+) =====')
if log_path and log_path.exists():
    shutil.copy2(log_path, OUT / 'logs' / log_path.name)
    for line in log_path.read_text(errors='replace').splitlines():
        m = section_re.match(line.strip())
        if m:
            current = (m.group(1), int(m.group(2)))
            continue
        rm = row_re.match(line)
        if current and rm:
            label = rm.group(1)
            rec = {
                'experiment': current[0],
                'global_round': current[1],
                'class_id': label,
                'class_name': 'all' if label == 'all' else CLASS_NAMES[int(label)] if int(label) < len(CLASS_NAMES) else label,
                'images': int(rm.group(2)),
                'instances': int(rm.group(3)),
                'precision': float(rm.group(4)),
                'recall': float(rm.group(5)),
                'mAP50': float(rm.group(6)),
                'mAP50_95': float(rm.group(7)),
                'source_log': str(log_path.relative_to(REPO)),
            }
            if label == 'all':
                bdd_rows.append({k: v for k, v in rec.items() if k not in {'class_id', 'class_name'}})
            else:
                bdd_class_rows.append(rec)

write_csv('bdd_global_round_metrics.csv', bdd_rows)
write_csv('bdd_global_round_per_class_metrics.csv', bdd_class_rows)

# Copy compact visual outputs. Exclude model weights and caches.
for exp in EXPS:
    src = RUN_ROOT / exp / 'bdd_eval'
    dst = OUT / 'figures' / exp / 'bdd_eval'
    if src.exists():
        for root, dirs, files in os.walk(src):
            root_path = Path(root)
            dirs[:] = [d for d in dirs if d not in {'weights', 'wandb', '__pycache__'}]
            for name in files:
                path = root_path / name
                if path.suffix.lower() in {'.pt', '.pth', '.onnx', '.engine', '.sif', '.cache'}:
                    continue
                rel = path.relative_to(src)
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)

# Copy a few config/script files for reproducibility.
meta = OUT / 'metadata'
meta.mkdir()
for rel in [
    'scripts/run_c2b_fedavg.slurm',
    'scripts/run_c2b_eval.sh',
    'scripts/eval_all_global_rounds_bdd.slurm',
    'data/c2b_size_val.yaml',
    'data/c2b_random_val.yaml',
    'data/c2b_balanced_val.yaml',
    'data/c2b_size_client0.yaml',
    'data/c2b_size_client1.yaml',
    'data/c2b_size_client2.yaml',
    'data/c2b_random_client0.yaml',
    'data/c2b_random_client1.yaml',
    'data/c2b_random_client2.yaml',
    'data/c2b_balanced_client0.yaml',
    'data/c2b_balanced_client1.yaml',
    'data/c2b_balanced_client2.yaml',
]:
    p = REPO / rel
    if p.exists():
        target = meta / rel.replace('/', '__')
        shutil.copy2(p, target)

summary = {
    'run_tag': RUN_TAG,
    'run_root': str(RUN_ROOT),
    'experiments': EXPS,
    'client_epoch_rows': len(client_epoch_rows),
    'client_final_rows': len(client_final_rows),
    'client_best_rows': len(client_best_rows),
    'bdd_global_rows': len(bdd_rows),
    'bdd_per_class_rows': len(bdd_class_rows),
    'bdd_log': str(log_path.relative_to(REPO)) if log_path else None,
    'notes': [
        'size has 5 aggregated global rounds by design/current completed run.',
        'random and balanced have 6 aggregated global rounds.',
        'Client metrics are City validation metrics from each client training results.csv.',
        'BDD metrics are parsed from c2b_bdd_all_rounds Slurm stdout because this YOLOv9 val script does not write results.csv.',
        'Model weight files are excluded from this package.',
    ],
}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

# Markdown report
lines = []
lines.append('# C2B YOLOv9 Nano4 Results Summary\n')
lines.append(f'- Run tag: `{RUN_TAG}`')
lines.append(f'- Run root: `{RUN_ROOT}`')
lines.append('- Source/client validation: City val')
lines.append('- Target evaluation: BDD val')
lines.append('- Rounds: size=5, random=6, balanced=6')
lines.append('- Large model files excluded (`.pt`, `.pth`, `.onnx`, `.engine`, `.sif`).\n')
lines.append('## BDD Global-Round Metrics\n')
lines.append('| experiment | global_round | precision | recall | mAP50 | mAP50-95 |')
lines.append('|---|---:|---:|---:|---:|---:|')
for r in sorted(bdd_rows, key=lambda x: (x['experiment'], x['global_round'])):
    lines.append(f"| {r['experiment']} | {r['global_round']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['mAP50']:.4f} | {r['mAP50_95']:.4f} |")
lines.append('\n## CSV Files\n')
lines.append('- `csv/client_epoch_metrics_long.csv`: all epochs for every client-round.')
lines.append('- `csv/client_round_final_metrics.csv`: final epoch per client-round.')
lines.append('- `csv/client_round_best_metrics.csv`: best epoch per client-round by City-val mAP50-95.')
lines.append('- `csv/bdd_global_round_metrics.csv`: BDD all-class metric per global round.')
lines.append('- `csv/bdd_global_round_per_class_metrics.csv`: BDD per-class metric per global round.')
lines.append('- `csv/missing_client_results.csv`: should be empty unless a client result is missing.')
lines.append('\n## Visual Outputs\n')
lines.append('`figures/<experiment>/bdd_eval/global_round_N/` contains confusion matrix, PR/P/R/F1 curves, and validation batch preview images.')
(OUT / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

manifest = []
if ZIP.exists():
    ZIP.unlink()
with zipfile.ZipFile(ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(OUT):
        root_path = Path(root)
        dirs[:] = [d for d in dirs if d not in {'wandb', '__pycache__'}]
        for name in files:
            path = root_path / name
            if path.suffix.lower() in {'.pt', '.pth', '.onnx', '.engine', '.sif'}:
                continue
            arc = path.relative_to(OUT.parent)
            zf.write(path, arc.as_posix())
            manifest.append({'path': arc.as_posix(), 'bytes': path.stat().st_size})
    zf.writestr('c2b_nano4_results_package/MANIFEST.json', json.dumps(manifest, indent=2, ensure_ascii=False))

print(json.dumps({'zip': str(ZIP), 'bytes': ZIP.stat().st_size, 'files': len(manifest), **summary}, indent=2))
