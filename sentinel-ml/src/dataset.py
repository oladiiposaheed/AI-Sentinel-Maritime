from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class MaritimeDataset(Dataset):
    '''Load maritime images and YOLO text labels for object detection.'''

    def __init__(self, img_dir: Path, label_dir: Path, img_size: int = 640) -> None:
        '''Store image/label folders and collect matching image paths.'''
        # Save dataset directories and target square resize dimension
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.img_size = img_size

        # Gather common image files in sorted order
        exts = {'.jpg', '.jpeg', '.png'}
        self.img_paths: List[Path] = sorted(
            [p for p in self.img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
        )

    def __len__(self) -> int:
        '''Return total number of images in the dataset.'''
        # Return count of available image samples
        return len(self.img_paths)

    def _load_boxes_and_labels(self, label_path: Path, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
        '''Read YOLO labels (class_id cx cy w h) and convert to pixel XYXY boxes.'''
        # Return empty arrays when no label file exists for an image
        if not label_path.is_file():
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

        boxes: List[List[float]] = []
        labels: List[int] = []

        # Parse each line as normalized YOLO coordinates and scale to pixels
        with open(label_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0])) + 1  # Shift 0-based class ID to 1-based for Faster R-CNN
                cx = float(parts[1]) * width
                cy = float(parts[2]) * height
                w = float(parts[3]) * width
                h = float(parts[4]) * height

                x1 = max(0.0, cx - w / 2.0)
                y1 = max(0.0, cy - h / 2.0)
                x2 = min(float(width), cx + w / 2.0)
                y2 = min(float(height), cy + h / 2.0)

                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(cls_id)

        if not boxes:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

        return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        '''Load one resized RGB image tensor and its target dictionary.'''
        # Read image via OpenCV and convert BGR to RGB
        img_path = self.img_paths[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f'Cannot read image: {img_path}')

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_size, self.img_size))

        # Convert HWC uint8 image to CHW float32 tensor in [0.0, 1.0]
        img_tensor = torch.from_numpy(np.transpose(resized, (2, 0, 1))).float() / 255.0

        # Load matching label file from label_dir
        label_path = self.label_dir / f'{img_path.stem}.txt'
        boxes_np, labels_np = self._load_boxes_and_labels(
            label_path=label_path,
            width=self.img_size,
            height=self.img_size,
        )

        target: Dict[str, torch.Tensor] = {
            'boxes': torch.from_numpy(boxes_np),
            'labels': torch.from_numpy(labels_np),
        }
        return img_tensor, target