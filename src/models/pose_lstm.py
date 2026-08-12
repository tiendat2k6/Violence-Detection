import torch
import torch.nn as nn

class RobustPoseLSTM(nn.Module):

    def __init__(self, input_dim=510, hidden_dim=128, num_layers=2, num_classes=1):
        """
        input_dim default = 510 (tương ứng với shape [10 people * 17 joints * 3 coords])
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Khởi tạo cố định các tầng ngay tại __init__
        self.in_bn = nn.BatchNorm1d(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0.0
        )
        self.out_bn = nn.BatchNorm1d(hidden_dim)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape gốc: [Batch, T=16, 10, 17, 3] hoặc [Batch, T=16, Features]
        batch_size, seq_len = x.size(0), x.size(1)
        
        if x.dim() > 3:
            x = x.view(batch_size, seq_len, -1) # Flatten về [Batch, 16, 510]
            
        # Chuẩn hóa BatchNorm1d trên chiều đặc trưng: [Batch, Features, Sequence]
        x = x.transpose(1, 2)
        x = self.in_bn(x)
        x = x.transpose(1, 2)
        
        lstm_out, _ = self.lstm(x)
        
        # Lấy hidden state của frame cuối cùng trong cửa sổ
        out_feat = lstm_out[:, -1, :]
        out_feat = self.out_bn(out_feat)
        
        return self.fc(out_feat)
    

    def forward(self, x):
        # x đầu vào từ Đức: [Batch, 16, Joints, Coord, People] hoặc [Batch, 16, Features]
        batch_size, seq_len = x.size(0), x.size(1)
        
        # 1. Ép phẳng tự động về dạng 3D chuẩn: [Batch, 16, Features]
        if x.dim() > 3:
            x = x.view(batch_size, seq_len, -1)
            
        current_feat_dim = x.size(2) # Lấy ra số lượng chiều thực tế (ví dụ: 510 hoặc 34)
        
        # 2. Khởi tạo động các lớp phụ thuộc kích thước dữ liệu đầu vào (chỉ chạy 1 lần duy nhất)
        if self.in_bn is None or self.lstm is None:
            device = x.device
            self.in_bn = nn.BatchNorm1d(current_feat_dim).to(device)
            self.lstm = nn.LSTM(
                input_size=current_feat_dim,
                hidden_size=self.hidden_dim,
                num_layers=self.num_layers,
                batch_first=True,
                dropout=0.3 if self.num_layers > 1 else 0.0
            ).to(device)
            
        # 3. Chuẩn hóa bằng BatchNorm1d theo trục đặc trưng
        x = x.transpose(1, 2)          # Hoán đổi sang [Batch, Features, 16]
        x = self.in_bn(x)              # Chuẩn hóa phân phối thực tế
        x = x.transpose(1, 2)          # Trả về [Batch, 16, Features] cho LSTM
        
        # 4. Gửi chuỗi qua mạng LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Lấy trạng thái ẩn cuối cùng
        out_feat = lstm_out[:, -1, :]
        
        # 5. Chuẩn hóa đầu ra và phân loại lớp
        out_feat = self.out_bn(out_feat)
        return self.fc(out_feat)