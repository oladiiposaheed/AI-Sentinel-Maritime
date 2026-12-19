from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class SentinelDetector(nn.Module):
    '''Faster R-CNN wrapper for maritime vessel detection.'''

    def __init__(
        self,
        num_classes: int = 7,
        pretrained: bool = False,
        backbone_name: str = 'resnet50',
    ) -> None:
        '''Initialize Faster R-CNN with a custom box predictor head.'''
        super().__init__()
        # Keep backbone_name in signature so train.py calls match
        _ = backbone_name

        # Load COCO weights only when pretrained=True, then swap the box head
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        self.model = fasterrcnn_resnet50_fpn(weights=weights)

        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    def forward(
        self,
        images: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ):
        '''Run forward pass; returns loss dict in train mode or boxes in eval mode.'''
        # Delegate directly to the underlying torchvision Faster R-CNN model
        return self.model(images, targets)