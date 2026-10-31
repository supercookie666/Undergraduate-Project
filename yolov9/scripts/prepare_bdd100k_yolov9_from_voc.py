import os as _research_os  # Publication: configurable private paths.
from pathlib import Path
import os
import xml.etree.ElementTree as ET
from collections import Counter

SRC = Path(_research_os.path.expandvars('${WORK_ROOT}/bdd100k/bdd100k'))
OUT = Path(_research_os.path.expandvars('${WORK_ROOT}/bdd100k_yolov9'))
CLASSES = ['person', 'car', 'truck', 'rider', 'motorcycle', 'bicycle', 'bus', 'train']
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}


def read_split(name):
    path = SRC / 'ImageSets' / 'Main' / f'{name}.txt'
    ids = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        ids.append(line.split()[0])
    return ids


def voc_to_yolo(xml_path):
    root = ET.parse(xml_path).getroot()
    size = root.find('size')
    w = int(float(size.findtext('width')))
    h = int(float(size.findtext('height')))
    rows = []
    skipped = Counter()
    for obj in root.findall('object'):
        name = (obj.findtext('name') or '').strip()
        if name not in CLASS_TO_ID:
            skipped[name] += 1
            continue
        box = obj.find('bndbox')
        if box is None:
            skipped['missing_box'] += 1
            continue
        xmin = float(box.findtext('xmin'))
        ymin = float(box.findtext('ymin'))
        xmax = float(box.findtext('xmax'))
        ymax = float(box.findtext('ymax'))
        xmin = max(0.0, min(xmin, w - 1))
        xmax = max(0.0, min(xmax, w - 1))
        ymin = max(0.0, min(ymin, h - 1))
        ymax = max(0.0, min(ymax, h - 1))
        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 1 or bh <= 1:
            skipped['bad_box'] += 1
            continue
        xc = (xmin + xmax) / 2 / w
        yc = (ymin + ymax) / 2 / h
        rows.append(f"{CLASS_TO_ID[name]} {xc:.6f} {yc:.6f} {bw / w:.6f} {bh / h:.6f}")
    return rows, skipped


def rel_symlink(src, dst):
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    target = os.path.relpath(src, dst.parent)
    os.symlink(target, dst)

summary = {}
total_skipped = Counter()
for split in ['train', 'val']:
    ids = read_split(split)
    img_dir = OUT / 'images' / split
    lbl_dir = OUT / 'labels' / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    class_counts = Counter()
    missing = []
    empty = 0
    for stem in ids:
        img = SRC / 'JPEGImages' / f'{stem}.jpg'
        xml = SRC / 'Annotations' / f'{stem}.xml'
        if not img.exists() or not xml.exists():
            missing.append(stem)
            continue
        rel_symlink(img, img_dir / img.name)
        rows, skipped = voc_to_yolo(xml)
        total_skipped.update(skipped)
        if not rows:
            empty += 1
        for row in rows:
            class_counts[CLASSES[int(row.split()[0])]] += 1
        (lbl_dir / f'{stem}.txt').write_text('\n'.join(rows) + ('\n' if rows else ''))
    summary[split] = {
        'listed': len(ids),
        'missing': len(missing),
        'images': sum(1 for _ in img_dir.glob('*.jpg')),
        'labels': sum(1 for _ in lbl_dir.glob('*.txt')),
        'empty_labels': empty,
        'class_counts': dict(class_counts),
    }

(OUT / 'classes.txt').write_text('\n'.join(CLASSES) + '\n')
(OUT / 'summary.txt').write_text(str({'summary': summary, 'skipped': dict(total_skipped)}) + '\n')
print({'out': str(OUT), 'summary': summary, 'skipped': dict(total_skipped)})
