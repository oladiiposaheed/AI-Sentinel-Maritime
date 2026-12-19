from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import get_settings
from src.dataset import MaritimeDataset
from src.model import SentinelDetector


def collate_fn(
    batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]
) -> Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
    '''Combine variable-box detection samples into lists for Faster R-CNN.'''
    # Keep images and target dicts as lists because each image can have a different box count
    images, targets = zip(*batch)
    return list(images), list(targets)


def train_one_epoch(
    model: SentinelDetector,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    epochs: int,
    max_batches: Optional[int] = 400,
) -> float:
    '''Train up to max_batches steps per epoch and return mean training loss.'''
    # Set model to training mode so Faster R-CNN outputs a dictionary of losses
    model.train()
    total_loss = 0.0
    steps = 0

    for step_idx, (images, targets) in enumerate(tqdm(loader, desc=f'Epoch {epoch}/{epochs}'), start=1):
        # Cap batches per epoch so an overnight CPU run finishes before morning
        if max_batches is not None and step_idx > max_batches:
            break

        imgs = [img.to(device) for img in images]
        tgts = [
            {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()}
            for t in targets
        ]

        optimizer.zero_grad()
        loss_dict = model(imgs, tgts)
        loss = sum(loss_dict.values())

        # Skip non-finite loss batches so weights stay valid
        if not torch.isfinite(loss):
            continue

        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        steps += 1

    return total_loss / max(steps, 1)


@torch.no_grad()
def evaluate_loss(
    model: SentinelDetector,
    loader: DataLoader,
    device: torch.device,
) -> float:
    '''Compute average detection loss across a validation DataLoader.'''
    # Torchvision detection models compute losses only while in train() mode
    was_training = model.training
    model.train()
    total_loss = 0.0
    steps = 0

    for images, targets in loader:
        imgs = [img.to(device) for img in images]
        tgts = [
            {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()}
            for t in targets
        ]
        loss_dict = model(imgs, tgts)
        loss = sum(loss_dict.values())
        if torch.isfinite(loss):
            total_loss += float(loss.item())
            steps += 1

    if not was_training:
        model.eval()

    return total_loss / max(steps, 1)


def run_train(
    train_img_dir: Optional[str] = None,
    train_label_dir: Optional[str] = None,
    val_img_dir: Optional[str] = None,
    val_label_dir: Optional[str] = None,
    models_dir: Optional[str] = None,
    num_classes: Optional[int] = None,
    batch_size: Optional[int] = None,
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
    pretrained: Optional[bool] = None,
    max_batches: Optional[int] = 400,
    run_val: bool = False,
) -> None:
    '''Train SentinelDetector within an overnight CPU budget and save checkpoints.'''
    cfg = get_settings()
    cfg.validate_paths(require_train=True)

    train_imgs = Path(train_img_dir) if train_img_dir else cfg.train_img_dir
    train_lbls = Path(train_label_dir) if train_label_dir else cfg.train_label_dir
    val_imgs = Path(val_img_dir) if val_img_dir else cfg.val_img_dir
    val_lbls = Path(val_label_dir) if val_label_dir else cfg.val_label_dir
    out_dir = Path(models_dir) if models_dir else cfg.models_dir

    n_classes = num_classes if num_classes is not None else cfg.num_classes
    bs = batch_size if batch_size is not None else cfg.batch_size
    # Default to 1 epoch for a safe ~10.7h overnight window at ~96s/batch
    n_epochs = epochs if epochs is not None else 1
    learning_rate = lr if lr is not None else cfg.learning_rate
    use_pretrained = pretrained if pretrained is not None else True

    torch.manual_seed(cfg.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir.mkdir(parents=True, exist_ok=True)

    # num_workers=0 avoids Windows multiprocessing issues with custom collate_fn
    train_dataset = MaritimeDataset(img_dir=train_imgs, label_dir=train_lbls)
    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    val_loader = None
    if run_val and val_imgs.exists() and val_lbls.exists():
        val_dataset = MaritimeDataset(img_dir=val_imgs, label_dir=val_lbls)
        if len(val_dataset) > 0:
            val_loader = DataLoader(
                val_dataset,
                batch_size=bs,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_fn,
            )

    model = SentinelDetector(num_classes=n_classes, pretrained=use_pretrained).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=learning_rate, momentum=0.9, weight_decay=0.0005)
    scheduler = StepLR(optimizer, step_size=max(1, n_epochs), gamma=0.1)

    print(
        f'Overnight training on {device} | train_samples={len(train_dataset)} | '
        f'epochs={n_epochs} | max_batches={max_batches} | run_val={run_val}'
    )

    best_loss = float('inf')
    for epoch in range(1, n_epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch,
            n_epochs,
            max_batches=max_batches,
        )
        scheduler.step()

        if val_loader is not None:
            monitor_loss = evaluate_loss(model, val_loader, device)
            print(
                f'Epoch {epoch}/{n_epochs} - train_loss: {train_loss:.4f} | '
                f'val_loss: {monitor_loss:.4f}'
            )
        else:
            monitor_loss = train_loss
            print(f'Epoch {epoch}/{n_epochs} - train_loss: {train_loss:.4f}')

        torch.save({'model_state_dict': model.state_dict()}, out_dir / 'last_model.pth')
        if monitor_loss < best_loss:
            best_loss = monitor_loss
            torch.save({'model_state_dict': model.state_dict()}, out_dir / 'best_model.pth')


if __name__ == '__main__':
    run_train(epochs=1, max_batches=400, run_val=False)