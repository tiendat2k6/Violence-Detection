# định nghĩa toàn bộ Nhánh RGB (MoViNet Stream) 
# để nhìn 16 frame video và xuất ra điểm bạo lực s_rgb thuộc [0, 1]

import torch
import torch.nn as nn

class CausalConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        # Đảm bảo tích chập 3D chỉ nhìn về quá khứ (Causal) để tối ưu cho luồng Live Inference
        self.padding = (padding, padding, padding, 0, padding, padding) # padding cho [W, H, T]
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, bias=False)

    def forward(self, x):
        # x shape: [Batch, C, T, H, W]
        x = nn.functional.pad(x, self.padding)
        return self.conv(x)

class MoViNetA0Backbone(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        print("[Anh - Model] Đang cấu hình mạng đề xuất MoViNet-A0 (RGB Stream)...")
        
        # Tầng trích xuất không-thời gian đầu vào cơ sở (Stem)
        self.stem = nn.Sequential(
            CausalConv3d(in_channels=3, out_channels=8, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=1),
            nn.BatchNorm3d(8),
            nn.SiLU()
        )
        
        # Các khối tích chập 3D sâu thu hẹp không gian (Blocks giả lập tính năng đặc trưng MoViNet-A0)
        self.blocks = nn.Sequential(
            CausalConv3d(8, 16, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=1),
            nn.BatchNorm3d(16),
            nn.SiLU(),
            CausalConv3d(16, 32, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=1),
            nn.BatchNorm3d(32),
            nn.SiLU()
        )
        
        # Tầng gộp trung bình toàn cục (Global Average Pooling 3D) giải nén chiều [T, H, W]
        self.avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        # Tầng phân loại nhị phân cuối cùng trả về logic xác suất
        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, num_classes),
            nn.Sigmoid() # Ép đầu ra về khoảng [0.0 -> 1.0] theo yêu cầu số 3 của trưởng nhóm
        )

    def forward(self, x):
        # Định dạng video đầu vào tiêu chuẩn: [Batch_size, T, C, H, W]
        # Cần hoán đổi chiều thành [Batch_size, C, T, H, W] để nạp vào mạng Conv3D
        if x.shape[2] != 3 and x.shape[1] != 3: 
            x = x.permute(0, 2, 1, 3, 4) 
        elif x.shape[1] == 16: # Nếu là [B, T=16, C=3, H, W]
            x = x.permute(0, 2, 1, 3, 4)
            
        x = self.stem(x)
        x = self.blocks(x)
        x = self.avg_pool(x)
        
        # Ép phẳng ma trận tính năng: -> [Batch_size, 32]
        x = x.view(x.size(0), -1)
        return self.classifier(x)