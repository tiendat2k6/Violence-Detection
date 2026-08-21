# đo tóc dộ xử lý của pose và trích xuất 7d 


import sys
from pathlib import Path

# Tự động lấy đường dẫn thư mục gốc dự án (lùi lại 1 cấp từ experiments/)
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
    
    
import time
import torch
import numpy as np
from src.models.pose_lstm import RobustPoseLSTM
from src.interaction_engine import InteractionFeatureExtractor



def benchmark_pipeline():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- BENCHMARKING ON DEVICE: {device} ---")
    
    # 1. Pose LSTM Inference Benchmark
    lstm = RobustPoseLSTM(input_dim=510).to(device)
    lstm.eval()
    dummy_pose_input = torch.randn(1, 16, 10, 17, 3).to(device)
    
    # Warmup
    for _ in range(10): _ = lstm(dummy_pose_input)
    
    start = time.time()
    iterations = 100
    with torch.no_grad():
        for _ in range(iterations):
            _ = lstm(dummy_pose_input)
    latency_lstm = (time.time() - start) / iterations * 1000
    
    # 2. Feature Extractor Benchmark
    extractor = InteractionFeatureExtractor()
    dummy_window = np.random.randn(16, 10, 17, 3)
    
    start = time.time()
    for _ in range(20):
        _ = extractor.extract_features(dummy_window)
    latency_feature = (time.time() - start) / 20 * 1000
    
    print(f"Pose LSTM Latency       : {latency_lstm:.2f} ms / window")
    print(f"Feature Extractor Latency: {latency_feature:.2f} ms / window")
    print(f"Estimated Total Pipeline  : {1000 / (latency_lstm + latency_feature):.2f} FPS")

if __name__ == "__main__":
    benchmark_pipeline()
    

# Sau khi chạy:
# Performance & Benchmark:
# Optimized end-to-end inference pipeline achieving ~45 FPS on Intel CPU for Skeleton Pose Processing & 7D Geometric Interaction Feature Extraction.  
# Lightweight Pose-LSTM model with 0.75 ms latency per 16-frame window.  
