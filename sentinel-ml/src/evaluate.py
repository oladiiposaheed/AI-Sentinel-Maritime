import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from tqdm import tqdm

from src.dataset import MaritimeDataset
from src.model import SentinelDetector
from src.train import collate_fn


CLASS_NAMES: Dict[int, str] = {
    0: 'Background',
    1: 'Ore Carrier',
    2: 'Bulk Cargo',
    3: 'General Cargo',
    4: 'Container Ship',
    5: 'Fishing Boat',
    6: 'Passenger Ship',
}


def _match_boxes(
    pred_boxes: torch.Tensor,
    pred_labels: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    conf_thresh: float = 0.5,
    iou_thresh: float = 0.5,
) -> Tuple[List[int], List[int]]:
    '''Match predicted boxes to ground-truth boxes above confidence and IoU thresholds.'''
    # Filter low-confidence detections and sort remaining boxes by score
    keep = pred_scores >= conf_thresh
    boxes = pred_boxes[keep]
    labels = pred_labels[keep]
    scores = pred_scores[keep]

    if scores.numel() > 0:
        order = torch.argsort(scores, descending=True)
        boxes = boxes[order]
        labels = labels[order]

    y_true: List[int] = []
    y_pred: List[int] = []
    used_gt = set()

    # Compute IoU matrix between predicted and ground-truth boxes
    iou_mat = (
        box_iou(boxes, gt_boxes)
        if (boxes.shape[0] > 0 and gt_boxes.shape[0] > 0)
        else torch.zeros((boxes.shape[0], gt_boxes.shape[0]), dtype=torch.float32)
    )

    # Greedily match each prediction to the highest-IoU unmatched ground-truth box
    for i in range(boxes.shape[0]):
        p_cls = int(labels[i].item())
        best_j = -1
        best_iou = iou_thresh

        for j in range(gt_boxes.shape[0]):
            if j in used_gt:
                continue
            val = float(iou_mat[i, j].item())
            if val >= best_iou:
                best_iou = val
                best_j = j

        if best_j >= 0:
            used_gt.add(best_j)
            y_true.append(int(gt_labels[best_j].item()))
            y_pred.append(p_cls)
        else:
            # False positive prediction against background class 0
            y_true.append(0)
            y_pred.append(p_cls)

    # Unmatched ground-truth objects count as false negatives (predicted background 0)
    for j in range(gt_boxes.shape[0]):
        if j not in used_gt:
            y_true.append(int(gt_labels[j].item()))
            y_pred.append(0)

    return y_true, y_pred


@torch.no_grad()
def evaluate_model(
    model: SentinelDetector,
    loader: DataLoader,
    device: torch.device,
    conf_thresh: float = 0.5,
    iou_thresh: float = 0.5,
) -> Dict[str, object]:
    '''Run evaluation loop and return metrics plus true/predicted class lists.'''
    # Switch model to eval mode for inference predictions
    model.eval()
    all_true: List[int] = []
    all_pred: List[int] = []

    for images, targets in tqdm(loader, desc='Evaluating'):
        # Run forward pass on image batch and collect predictions
        imgs = [img.to(device) for img in images]
        preds = model(imgs)

        for pred, target in zip(preds, targets):
            b_true, b_pred = _match_boxes(
                pred_boxes=pred['boxes'].detach().cpu(),
                pred_labels=pred['labels'].detach().cpu(),
                pred_scores=pred['scores'].detach().cpu(),
                gt_boxes=target['boxes'].detach().cpu(),
                gt_labels=target['labels'].detach().cpu(),
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
            )
            all_true.extend(b_true)
            all_pred.extend(b_pred)

    acc = float(accuracy_score(all_true, all_pred)) if all_true else 0.0
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_true, all_pred, average='weighted', zero_division=0
    )

    return {
        'accuracy': acc,
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'y_true': all_true,
        'y_pred': all_pred,
    }


def save_plots(
    y_true: List[int],
    y_pred: List[int],
    metrics: Dict[str, float],
    loss_history: Optional[List[float]],
    num_classes: int,
    out_dir: Path,
) -> None:
    '''Save loss, accuracy/precision/F1, and confusion matrix plots to out_dir.'''
    # Create output directory if missing
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Loss plot (uses recorded loss history if available, else current loss value)
    losses = loss_history if loss_history else [metrics.get('loss', 0.0)]
    fig_loss, ax_loss = plt.subplots(figsize=(6, 4))
    ax_loss.plot(range(1, len(losses) + 1), losses, marker='o', color='tab:red')
    ax_loss.set_title('Training / Eval Loss')
    ax_loss.set_xlabel('Step / Epoch')
    ax_loss.set_ylabel('Loss')
    fig_loss.tight_layout()
    fig_loss.savefig(out_dir / 'loss_curve.png', dpi=150)
    plt.close(fig_loss)

    # 2. Accuracy, Precision, Recall, and F1 bar chart
    names = ['Accuracy', 'Precision', 'Recall', 'F1']
    vals = [
        metrics.get('accuracy', 0.0),
        metrics.get('precision', 0.0),
        metrics.get('recall', 0.0),
        metrics.get('f1', 0.0),
    ]
    fig_m, ax_m = plt.subplots(figsize=(6.5, 4))
    bars = ax_m.bar(names, vals, color=['tab:blue', 'tab:green', 'tab:orange', 'tab:purple'])
    ax_m.set_ylim(0.0, 1.05)
    ax_m.set_ylabel('Score')
    ax_m.set_title('Detection Metrics')
    for bar, v in zip(bars, vals):
        ax_m.text(bar.get_x() + bar.get_width() / 2.0, v + 0.02, f'{v:.2f}', ha='center', fontsize=9)
    fig_m.tight_layout()
    fig_m.savefig(out_dir / 'metrics_bar.png', dpi=150)
    plt.close(fig_m)

    # 3. Confusion matrix heatmap
    ids = list(range(num_classes))
    labels = [CLASS_NAMES.get(i, f'Class {i}') for i in ids]
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    fig_cm, ax_cm = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax_cm)
    ax_cm.set_title('Confusion Matrix')
    ax_cm.set_xlabel('Predicted')
    ax_cm.set_ylabel('Actual')
    plt.xticks(rotation=30, ha='right')
    fig_cm.tight_layout()
    fig_cm.savefig(out_dir / 'confusion_matrix.png', dpi=150)
    plt.close(fig_cm)


def run_evaluate(
    val_img_dir: str = 'data/processed/images/val',
    val_label_dir: str = 'data/processed/labels/val',
    ckpt_path: str = 'models/best_model.pth',
    outputs_dir: str = 'outputs',
    loss_log_path: str = 'outputs/loss_history.json',
    num_classes: int = 7,
    batch_size: int = 2,
) -> None:
    '''Load trained checkpoint, evaluate validation set, and save plots.'''
    # Select GPU if available, otherwise CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(outputs_dir)

    dataset = MaritimeDataset(img_dir=Path(val_img_dir), label_dir=Path(val_label_dir))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = SentinelDetector(num_classes=num_classes, pretrained=False).to(device)
    ckpt = torch.load(Path(ckpt_path), map_location=device)
    model.load_state_dict(ckpt.get('model_state_dict', ckpt))

    results = evaluate_model(model=model, loader=loader, device=device)

    # Load optional saved loss history list if present
    loss_history: Optional[List[float]] = None
    log_file = Path(loss_log_path)
    if log_file.is_file():
        with open(log_file, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
            if isinstance(loaded, list):
                loss_history = [float(x) for x in loaded]

    metrics_dict = {
        'accuracy': float(results['accuracy']),
        'precision': float(results['precision']),
        'recall': float(results['recall']),
        'f1': float(results['f1']),
        'loss': loss_history[-1] if loss_history else 0.0,
    }

    save_plots(
        y_true=list(results['y_true']),
        y_pred=list(results['y_pred']),
        metrics=metrics_dict,
        loss_history=loss_history,
        num_classes=num_classes,
        out_dir=out_dir,
    )
    print(
        f"Acc={metrics_dict['accuracy']:.3f} | Prec={metrics_dict['precision']:.3f} | "
        f"Rec={metrics_dict['recall']:.3f} | F1={metrics_dict['f1']:.3f}"
    )


if __name__ == '__main__':
    run_evaluate()