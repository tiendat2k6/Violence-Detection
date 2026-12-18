import torch
import torch.nn as nn


def normalize_pose_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Normalize raw pose coordinates [B, T, M, 17, 3] into translation-, scale-,
    and slot-invariant per-person features [B, T, M, 85] plus a valid-person mask [B, M].

    Channels per joint (5): [nx, ny, conf, vx, vy]
    - Coordinates are centered at each person's valid-joint mean and divided by
      person bbox scale (clamped >= 20.0 px on 224x224).
    - Velocities (vx, vy) are frame-to-frame differences in normalized coordinates.
    """
    if x.dim() == 4:
        x = x.unsqueeze(0)

    B, T, M, J, C = x.shape
    coords = x[..., :2]
    conf = x[..., 2:3] if C >= 3 else torch.ones_like(coords[..., :1])
    valid_j = (conf > 0.1).float()  # [B, T, M, 17, 1]

    joint_count = valid_j.sum(dim=3, keepdim=True)  # [B, T, M, 1, 1]
    has_person_frame = (joint_count > 0).float()

    # Center per (b, t, m)
    denom = joint_count.clamp(min=1.0)
    center = (coords * valid_j).sum(dim=3, keepdim=True) / denom  # [B, T, M, 1, 2]

    # Bounding-box scale per (b, t, m) using valid joints only
    large = torch.full_like(coords, 1e6)
    small = torch.full_like(coords, -1e6)
    min_xy = torch.where(valid_j > 0, coords, large).amin(dim=3, keepdim=True)
    max_xy = torch.where(valid_j > 0, coords, small).amax(dim=3, keepdim=True)
    span = (max_xy - min_xy).amax(dim=-1, keepdim=True)  # [B, T, M, 1, 1]
    scale = torch.where(has_person_frame > 0, span.clamp(min=20.0), torch.ones_like(span))

    norm_xy = ((coords - center) / scale) * valid_j
    norm_xy = norm_xy.clamp(-3.0, 3.0)

    # Frame-to-frame normalized velocity
    vel = torch.zeros_like(norm_xy)
    if T > 1:
        # Only compute velocity where person is present in consecutive frames
        both_valid = has_person_frame[:, 1:] * has_person_frame[:, :-1]
        vel[:, 1:] = (norm_xy[:, 1:] - norm_xy[:, :-1]) * both_valid

    feats = torch.cat([norm_xy, conf * valid_j, vel], dim=-1)  # [B, T, M, 17, 5]
    feats = feats.view(B, T, M, J * 5)  # [B, T, M, 85]

    person_valid_mask = (has_person_frame.squeeze(-1).squeeze(-1).sum(dim=1) > 0).float()  # [B, M]
    return feats, person_valid_mask


class RobustPoseLSTM(nn.Module):
    """
    Slot-invariant & scale/translation-normalized Pose-LSTM.
    Encodes each person trajectory [T, 85] with a shared BiLSTM/LSTM, then pools
    across valid people (Mean + Max) so slot ordering never affects predictions.
    """

    def __init__(self, joint_feat_dim: int = 85, hidden_dim: int = 128, num_layers: int = 2, num_classes: int = 1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.in_norm = nn.LayerNorm(joint_feat_dim)
        self.lstm = nn.LSTM(
            input_size=joint_feat_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(hidden_dim * 2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> torch.Tensor:
        # x: [B, T, M, 17, 3]
        feats, person_mask = normalize_pose_tensor(x)  # [B, T, M, 85], [B, M]
        B, T, M, F = feats.shape

        # Process all M people independently with shared weights: [B*M, T, 85]
        seq = feats.permute(0, 2, 1, 3).reshape(B * M, T, F)
        seq = self.in_norm(seq)
        lstm_out, _ = self.lstm(seq)  # [B*M, T, H]
        person_repr = lstm_out[:, -1, :].view(B, M, self.hidden_dim)  # [B, M, H]

        # Masked Mean + Max pooling across M people (permutation-invariant)
        mask_exp = person_mask.unsqueeze(-1)  # [B, M, 1]
        valid_count = mask_exp.sum(dim=1).clamp(min=1.0)
        mean_pool = (person_repr * mask_exp).sum(dim=1) / valid_count

        neg_inf = torch.full_like(person_repr, -1e9)
        max_pool = torch.where(mask_exp > 0, person_repr, neg_inf).max(dim=1).values
        has_any = (person_mask.sum(dim=1, keepdim=True) > 0).float()
        max_pool = max_pool * has_any

        pooled = self.out_norm(torch.cat([mean_pool, max_pool], dim=-1))  # [B, 2*H]
        logits = self.fc(pooled)
        if return_logits:
            return logits
        return torch.sigmoid(logits)
