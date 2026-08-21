# Thiết kế kiến trúc ( khung rỗng ) để pytorch có thể nạp file .pth 

import torch
import torch.nn as nn

class RobustPoseLSTM(nn.Module):
    def __init__(self, input_dim=510, hidden_dim=128, num_layers=2, num_classes=1):
        """
        Khởi tạo mạng Pose-LSTM xử lý chuỗi khung xương thời gian.
        
        Args:
            input_dim (int): Số lượng đặc trưng đầu vào cho 1 frame.
                             Default = 510 (tương ứng 10 người * 17 khớp * 3 tọa độ [x, y, conf]).
            hidden_dim (int): Số nút ẩn trong mỗi tầng LSTM (mặc định 128).
            num_layers (int): Số tầng LSTM xếp chồng (mặc định 2 tầng).
            num_classes (int): Số lớp đầu ra (1: Xác suất bạo lực [0.0 -> 1.0]).
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # =========================================================================
        # TẤT CẢ TẦNG MẠNG BẮT BUỘC KHỞI TẠO CỐ ĐỊNH Ở HÀM __init__
        # Giúp PyTorch đăng ký Parameter vào Optimizer và nạp file .pth chuẩn xác.
        # =========================================================================
        
        # 1. Tầng chuẩn hóa BatchNorm1d cho đặc trưng khung xương đầu vào (510 features)
        self.in_bn = nn.BatchNorm1d(input_dim)
        
        # 2. Mạng tuần hoàn LSTM xử lý mối quan hệ thời gian giữa các frame
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,                 # Định dạng [Batch, Sequence_Len, Features]
            dropout=0.3 if num_layers > 1 else 0.0
        )
        
        # 3. Tầng chuẩn hóa BatchNorm1d cho Vector đặc trưng ẩn đầu ra từ LSTM
        self.out_bn = nn.BatchNorm1d(hidden_dim)
        
        # 4. Tầng Mạng Phân Loại (FC Classifier) nén về 1 điểm xác suất [0.0 -> 1.0]
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
            nn.Sigmoid()                     # Ép điểm về khoảng [0, 1]
        )

    def forward(self, x):
        """
        Vòng lặp lan truyền tiến (Forward Pass).
        
        Đầu vào x có thể ở 2 dạng:
        - Dạng 5D từ Đức: [Batch_size, T=16, Max_people=10, Joints=17, Coord=3]
        - Dạng 3D đã gom: [Batch_size, T=16, Features=510]
        """
        batch_size, seq_len = x.size(0), x.size(1)

        # -------------------------------------------------------------------------
        # BƯỚC 1: Tự động duỗi phẳng (Flatten) không gian 5D về 3D chuẩn
        # Dạng gốc: [Batch, 16, 10, 17, 3] -> Dạng mới: [Batch, 16, 510]
        # -------------------------------------------------------------------------
        if x.dim() > 3:
            x = x.view(batch_size, seq_len, -1)

        # -------------------------------------------------------------------------
        # BƯỚC 2: Chuẩn hóa phân phối dữ liệu đầu vào bằng BatchNorm1d
        # Lưu ý: BatchNorm1d trong PyTorch bắt buộc kênh đặc trưng ở vị trí thứ 2.
        # Hoán đổi: [Batch, 16, 510] -> [Batch, 510, 16] -> BatchNorm -> [Batch, 16, 510]
        # -------------------------------------------------------------------------
        x = x.transpose(1, 2)
        x = self.in_bn(x)
        x = x.transpose(1, 2)

        # -------------------------------------------------------------------------
        # BƯỚC 3: Đẩy chuỗi 16 khung hình qua mạng tuần hoàn LSTM
        # lstm_out shape: [Batch, 16, 128]
        # -------------------------------------------------------------------------
        lstm_out, _ = self.lstm(x)

        # -------------------------------------------------------------------------
        # BƯỚC 4: Lấy Trạng Thái Ẩn (Hidden State) tại Cửa Sổ Cuối Cùng (Frame 16)
        # Vì frame cuối cùng chứa thông tin tổng hợp của cả chuỗi chuyển động.
        # out_feat shape: [Batch, 128]
        # -------------------------------------------------------------------------
        out_feat = lstm_out[:, -1, :]

        # -------------------------------------------------------------------------
        # BƯỚC 5: Chuẩn hóa đầu ra & Phân loại điểm rủi ro
        # out_feat -> BatchNorm -> Fully Connected Layers -> Sigmoid -> [Batch, 1]
        # -------------------------------------------------------------------------
        out_feat = self.out_bn(out_feat)
        score = self.fc(out_feat)

        return score