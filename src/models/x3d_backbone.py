import torch
import torch.nn as nn


class X3DSBackbone(nn.Module):
    """
    X3D-S RGB spatio-temporal backbone for binary violence classification.
    Expects input tensor of shape [B, C=3, T=16, H, W] normalized with
    Kinetics-400 stats (mean=0.45, std=0.225).
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.5):
        super().__init__()
        self.backbone = torch.hub.load(
            "facebookresearch/pytorchvideo",
            "x3d_s",
            pretrained=pretrained,
        )

        # Replace the 400-class Kinetics projection head with a binary head.
        head = self.backbone.blocks[5]
        in_features = head.proj.in_features
        head.dropout = nn.Dropout(p=dropout)
        head.proj = nn.Linear(in_features, 1)
        # Kinetics hub model has activation=None or Softmax; disable it and apply sigmoid explicitly.
        head.activation = None

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> torch.Tensor:
        if x.dim() == 5 and x.shape[1] != 3 and x.shape[2] == 3:
            x = x.permute(0, 2, 1, 3, 4)

        logits = self.backbone(x)
        if return_logits:
            return logits
        return torch.sigmoid(logits)
