from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF

from src.config import Config
from src.dataset import MaritimeDataset
from src.model import build_detector
from src.train import collate_fn


def _box_iou(box_a: torch.Tensor, box_b: torch.Tensor) -> float:
    '''Compute Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes.'''
    # Calculate overlapping box coordinates
    x1 = max(float(box_a[0].item()), float(box_b[0].item()))
    y1 = max(float(box_a[1].item()), float(box_b[1].item()))
    x2 = min(float(box_a[2].item()), float(box_b[2].item()))
    y2 = min(float(box_a[3].item()), float(box_b[3].item()))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, float((box_a[2] - box_a[0]).item())) * max(0.0, float((box_a[3] - box_a[1]).item()))
    area_b = max(0.0, float((box_b[2] - box_b[0]).item())) * max(0.0, float((box_b[3] - box_b[1]).item()))
    union_area = area_a + area_b - inter_area

    # Avoid division by zero on degenerate boxes
    return inter_area / union_area if union_area > 0.0 else 0.0


def _load_trained_model(cfg: Config, device: torch.device) -> torch.nn.Module:
    '''Load best_model.pth weights into build_detector and set eval mode.'''
    # Verify checkpoint exists before loading
    ckpt_path = cfg.models_dir / 'best_model.pth'
    if not ckpt_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt

    # Build detector without downloading pretrained weights and load saved state
    model = build_detector(num_classes=cfg.num_classes, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_image(image_path: Path) -> List[Dict[str, object]]:
    '''Run Faster R-CNN inference on one image and save annotated boxes.'''
    # Load config, device, and trained model in eval mode
    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = _load_trained_model(cfg, device)

    # Convert image to float32 tensor in [0.0, 1.0] and run detector
    rgb_img = Image.open(image_path).convert('RGB')
    img_tensor = TF.to_tensor(rgb_img).to(device)
    output = model([img_tensor])[0]

    # Filter detections using conf_threshold and draw boxes on image
    detections: List[Dict[str, object]] = []
    drawer = ImageDraw.Draw(rgb_img)

    for box, label, score in zip(output['boxes'], output['labels'], output['scores']):
        score_val = float(score.item())
        if score_val < cfg.conf_threshold:
            continue

        x1, y1, x2, y2 = [round(float(c), 2) for c in box.tolist()]
        class_id = int(label.item())
        detections.append(
            {
                'class_id': class_id,
                'confidence': round(score_val, 4),
                'bbox': [x1, y1, x2, y2],
            }
        )

        drawer.rectangle([x1, y1, x2, y2], outline='red', width=2)
        drawer.text((x1, max(0.0, y1 - 12)), f'cls:{class_id} {score_val:.2f}', fill='red')

    # Save annotated output image
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.outputs_dir / f'pred_{image_path.name}'
    rgb_img.save(out_path)
    return detections


@torch.no_grad()
def evaluate_precision_recall(iou_threshold: float = 0.5) -> Dict[str, float]:
    '''Compute precision and recall on the validation set at a given IoU threshold.'''
    # Load config, device, and trained detector
    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if not cfg.val_img_dir.is_dir() or not cfg.val_label_dir.is_dir():
        raise FileNotFoundError(f'Validation directories not found under {cfg.root_dir}')

    val_dataset = MaritimeDataset(cfg.val_img_dir, cfg.val_label_dir)
    if len(val_dataset) == 0:
        raise ValueError(f'No validation images found in {cfg.val_img_dir}')

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    model = _load_trained_model(cfg, device)

    tp = 0
    fp = 0
    fn = 0

    for images, targets in val_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for output, target in zip(outputs, targets):
            # Keep only predictions meeting cfg.conf_threshold
            keep = output['scores'] >= cfg.conf_threshold
            pred_boxes = output['boxes'][keep].cpu()
            pred_labels = output['labels'][keep].cpu()

            gt_boxes = target['boxes'].cpu()
            gt_labels = target['labels'].cpu()
            matched_gt: List[bool] = [False] * len(gt_boxes)

            for p_box, p_label in zip(pred_boxes, pred_labels):
                best_iou = 0.0
                best_gt_idx = -1

                # Find highest-IoU unmatched ground-truth box with same class ID
                for idx, (g_box, g_label) in enumerate(zip(gt_boxes, gt_labels)):
                    if matched_gt[idx] or int(g_label.item()) != int(p_label.item()):
                        continue
                    iou = _box_iou(p_box, g_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = idx

                if best_iou >= iou_threshold and best_gt_idx != -1:
                    matched_gt[best_gt_idx] = True
                    tp += 1
                else:
                    fp += 1

            # Any unmatched ground-truth box counts as a false negative
            fn += sum(1 for was_matched in matched_gt if not was_matched)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    return {
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'tp': float(tp),
        'fp': float(fp),
        'fn': float(fn),
    }


if __name__ == '__main__':
    cfg = Config()
    sample = next(cfg.val_img_dir.glob('*.*'), None)
    if sample is None:
        raise FileNotFoundError(f'No images found in {cfg.val_img_dir}')

    print('Predictions:', predict_image(sample))
    print('Validation Metrics:', evaluate_precision_recall())