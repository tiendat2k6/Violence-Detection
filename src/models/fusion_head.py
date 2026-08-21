# không còn dùng nữa
# gộp đầu ra từ 3 nhánh độc lập (RGB, Khớp xương, và Hình học 7D) 
# thành một điểm xác suất bạo lực duy nhất trong khoảng [0, 1]

import torch
import torch.nn as nn

class LinearLateFusion(nn.Module):
    def __init__(self):
        super().__init__()
        # Tầng máy chiếu tuyến tính: Gom bộ 7 chỉ số của Đạt về 1 điểm số xác suất hình học
        self.interaction_net = nn.Sequential(
            nn.Linear(7, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
        # Bộ 4 tham số cốt lõi xuất ra config.yaml
        self.w_rgb = nn.Parameter(torch.ones(1) * 0.5)
        self.w_pose = nn.Parameter(torch.ones(1) * 0.3)
        self.w_interaction = nn.Parameter(torch.ones(1) * 0.2)
        self.b = nn.Parameter(torch.zeros(1))
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, score_rgb, score_pose, interaction_feat):
        # Tự động tính điểm bạo lực từ nhánh chuyển động của Đạt
        score_interaction = self.interaction_net(interaction_feat)
        
        # Tính toán hợp nhất tuyến tính có trọng số
        logit = (self.w_rgb * score_rgb + 
                 self.w_pose * score_pose + 
                 self.w_interaction * score_interaction + 
                 self.b)
        
        return self.sigmoid(logit)