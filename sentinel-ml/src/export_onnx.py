from pathlib import Path
from typing import Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from src.model import SentinelDetector


class _OnnxDetectionWrapper(nn.Module):
    '''Wrap SentinelDetector so ONNX exports clean boxes, labels, and scores tensors.'''

    def __init__(self, detector: SentinelDetector) -> None:
        '''Store underlying detector module.'''
        # Save wrapped Faster R-CNN model
        super().__init__()
        self.detector = detector

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        '''Run inference on a (1, 3, H, W) tensor and return boxes, labels, and scores.'''
        # Faster R-CNN expects a list of 3D CHW tensors in eval mode
        img_list = [images[i] for i in range(images.shape[0])]
        outputs = self.detector(img_list)
        pred = outputs[0]
        return pred['boxes'], pred['labels'], pred['scores']


def export_to_onnx(
    ckpt_path: str = 'models/best_model.pth',
    onnx_path: str = 'models/sentinel_detector.onnx',
    num_classes: int = 7,
    img_size: int = 640,
    opset_version: int = 17,
) -> None:
    '''Load PyTorch checkpoint, export to ONNX, and verify with ONNX Runtime.'''
    # Load trained weights onto CPU for clean portable export
    device = torch.device('cpu')
    ckpt_file = Path(ckpt_path)
    out_file = Path(onnx_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    detector = SentinelDetector(num_classes=num_classes, pretrained=False).to(device)
    if ckpt_file.is_file():
        ckpt = torch.load(ckpt_file, map_location=device)
        detector.load_state_dict(ckpt.get('model_state_dict', ckpt))
    detector.eval()

    wrapper = _OnnxDetectionWrapper(detector).to(device)
    wrapper.eval()

    # Export using a dummy batch of shape (1, 3, img_size, img_size)
    dummy_input = torch.zeros((1, 3, img_size, img_size), dtype=torch.float32, device=device)
    torch.onnx.export(
        wrapper,
        dummy_input,
        str(out_file),
        input_names=['images'],
        output_names=['boxes', 'labels', 'scores'],
        opset_version=opset_version,
        do_constant_folding=True,
    )

    # Validate ONNX graph structure and run a quick CPU check
    onnx_model = onnx.load(str(out_file))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(out_file), providers=['CPUExecutionProvider'])
    test_in = np.zeros((1, 3, img_size, img_size), dtype=np.float32)
    boxes, labels, scores = session.run(None, {'images': test_in})
    print(f'Exported {out_file} | boxes={boxes.shape}, labels={labels.shape}, scores={scores.shape}')


if __name__ == '__main__':
    export_to_onnx()