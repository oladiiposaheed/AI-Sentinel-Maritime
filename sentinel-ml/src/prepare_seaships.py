import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple


# Map SeaShips VOC class names to 0-based YOLO IDs (MaritimeDataset shifts +1)
CLASS_TO_ID: Dict[str, int] = {
    'ore carrier': 0,
    'bulk cargo': 1,
    'general cargo': 2,
    'container ship': 3,
    'fishing boat': 4,
    'passenger ship': 5,
}


def _parse_voc_xml(xml_path: Path) -> Tuple[int, int, List[str]]:
    '''Read image size and convert VOC boxes to normalized YOLO label lines.'''
    # Parse XML tree and extract image width and height
    root = ET.parse(xml_path).getroot()
    size_node = root.find('size')
    width = int(float(size_node.findtext('width', default='0'))) if size_node is not None else 0
    height = int(float(size_node.findtext('height', default='0'))) if size_node is not None else 0

    lines: List[str] = []
    if width <= 0 or height <= 0:
        return width, height, lines

    # Convert each VOC <object> box into normalized (cx, cy, w, h)
    for obj in root.findall('object'):
        raw_name = (obj.findtext('name') or '').strip().lower()
        if raw_name not in CLASS_TO_ID:
            continue

        bnd = obj.find('bndbox')
        if bnd is None:
            continue

        xmin = max(0.0, float(bnd.findtext('xmin', default='0')))
        ymin = max(0.0, float(bnd.findtext('ymin', default='0')))
        xmax = min(float(width), float(bnd.findtext('xmax', default='0')))
        ymax = min(float(height), float(bnd.findtext('ymax', default='0')))

        if xmax <= xmin or ymax <= ymin:
            continue

        cx = ((xmin + xmax) / 2.0) / width
        cy = ((ymin + ymax) / 2.0) / height
        bw = (xmax - xmin) / width
        bh = (ymax - ymin) / height

        cls_id = CLASS_TO_ID[raw_name]
        lines.append(f'{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')

    return width, height, lines


def _read_split_ids(split_file: Path) -> List[str]:
    '''Read image stem IDs from a split text file.'''
    # Strip whitespace and skip empty lines
    with open(split_file, 'r', encoding='utf-8') as f:
        return [line.strip().split()[0] for line in f if line.strip()]


def _find_image(jpeg_dir: Path, stem: str) -> Path:
    '''Find image matching stem across common extensions.'''
    # Check standard SeaShips image extensions
    for ext in ('.jpg', '.jpeg', '.png', '.JPG', '.PNG'):
        candidate = jpeg_dir / f'{stem}{ext}'
        if candidate.is_file():
            return candidate
    return Path('')


def _load_splits(raw_dir: Path, val_ratio: float = 0.2, seed: int = 42) -> Tuple[List[str], List[str]]:
    '''Load train/val IDs from ImageSets if present, else split Annotations.'''
    # Look for standard VOC split lists first
    main_dir = raw_dir / 'ImageSets' / 'Main'
    train_txt = main_dir / 'train.txt'
    val_txt = main_dir / 'val.txt'

    if train_txt.is_file() and val_txt.is_file():
        return _read_split_ids(train_txt), _read_split_ids(val_txt)

    # Fallback: collect all XML stems and shuffle deterministically
    stems = sorted([p.stem for p in (raw_dir / 'Annotations').glob('*.xml')])
    rng = random.Random(seed)
    rng.shuffle(stems)
    split_idx = max(1, int(len(stems) * (1.0 - val_ratio)))
    return stems[:split_idx], stems[split_idx:]


def prepare_seaships(
    raw_dir: str = 'data/raw/SeaShips',
    out_dir: str = 'data/processed',
    val_ratio: float = 0.2,
) -> None:
    '''Convert SeaShips XML annotations and splits into processed train/val folders.'''
    # Prepare output directories for images and labels
    src_root = Path(raw_dir)
    jpeg_dir = src_root / 'JPEGImages'
    ann_dir = src_root / 'Annotations'
    dst_root = Path(out_dir)

    for split in ('train', 'val'):
        (dst_root / 'images' / split).mkdir(parents=True, exist_ok=True)
        (dst_root / 'labels' / split).mkdir(parents=True, exist_ok=True)

    train_ids, val_ids = _load_splits(src_root, val_ratio=val_ratio)
    splits = {'train': train_ids, 'val': val_ids}

    for split, ids in splits.items():
        saved = 0
        for stem in ids:
            img_path = _find_image(jpeg_dir, stem)
            xml_path = ann_dir / f'{stem}.xml'
            if not img_path.is_file() or not xml_path.is_file():
                continue

            _, _, label_lines = _parse_voc_xml(xml_path)
            shutil.copy2(img_path, dst_root / 'images' / split / img_path.name)

            lbl_out = dst_root / 'labels' / split / f'{img_path.stem}.txt'
            with open(lbl_out, 'w', encoding='utf-8') as f:
                f.write('\n'.join(label_lines) + ('\n' if label_lines else ''))
            saved += 1

        print(f'Prepared {saved} {split} samples in {dst_root}')


if __name__ == '__main__':
    prepare_seaships()