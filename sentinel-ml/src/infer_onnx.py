from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from src.config import AppSettings, get_settings


def load_onnx_session(onnx_path: Path) -> ort.InferenceSession:
    '''Create an ONNX Runtime inference session preferring CUDA then CPU.'''
    # Verify ONNX artifact exists before initializing runtime session
    if not onnx_path.is_file():
        raise FileNotFoundError(f'ONNX model not found: {onnx_path}')

    available = ort.get_available_providers()
    providers = [
        p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in available
    ]
    return ort.InferenceSession(str(onnx_path), providers=providers or ['CPUExecutionProvider'])


def preprocess_image(image_path: Path) -> tuple[Image.Image, np.ndarray]:
    '''Load an RGB image and convert it to a normalized float32 CHW array.'''
    # Convert PIL image to float32 tensor layout (3, H, W) in [0.0, 1.0]
    rgb_img = Image.open(image_path).convert('RGB')
    img_np = np.asarray(rgb_img, dtype=np.float32) / 255.0
    chw_np = np.transpose(img_np, (2, 0, 1))
    return rgb_img, chw_np


def run_onnx_inference(
    image_path: Path,
    settings: Optional[AppSettings] = None,
    save_annotated: bool = True,
) -> List[Dict[str, object]]:
    '''Run ONNX object detection, filter by confidence, and optionally draw boxes.'''
    # Load settings without requiring training folders
    cfg = settings or get_settings()
    cfg.validate_paths(require_train=False)

    onnx_path = cfg.models_dir / 'sentinel_detector.onnx'
    session = load_onnx_session(onnx_path)
    input_name = session.get_inputs()[0].name

    rgb_img, chw_np = preprocess_image(image_path)
    boxes, labels, scores = session.run(None, {input_name: chw_np})

    # Filter detections using configured confidence threshold
    detections: List[Dict[str, object]] = []
    drawer = ImageDraw.Draw(rgb_img)

    for box, label, score in zip(boxes, labels, scores):
        score_val = float(score)
        if score_val < cfg.conf_threshold:
            continue

        x1, y1, x2, y2 = [round(float(coord), 2) for coord in box]
        class_id = int(label)
        detections.append(
            {
                'class_id': class_id,
                'confidence': round(score_val, 4),
                'bbox': [x1, y1, x2, y2],
            }
        )

        if save_annotated:
            drawer.rectangle([x1, y1, x2, y2], outline='red', width=2)
            drawer.text((x1, max(0.0, y1 - 12)), f'cls:{class_id} {score_val:.2f}', fill='red')

    if save_annotated:
        cfg.outputs_dir.mkdir(parents=True, exist_ok=True)
        out_path = cfg.outputs_dir / f'pred_{image_path.name}'
        rgb_img.save(out_path)

    return detections


if __name__ == '__main__':
    cfg = get_settings()
    sample = next(cfg.val_img_dir.glob('*.*'), None)
    if sample is None:
        raise FileNotFoundError(f'No validation images found in {cfg.val_img_dir}')
    results = run_onnx_inference(sample, cfg)
    print(f'Detections on {sample.name}:', results)