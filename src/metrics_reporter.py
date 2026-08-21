# Báo cáo các chỉ số đánh giá hiệu năng mô hình

import os
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class MetricsReporter:
    @staticmethod
    def calculate_and_export(y_true, y_pred, total_frames, total_latency_ms, detection_delays, dataset_name="RWF-2000"):
        """
        Tính toán toàn bộ các chỉ số đã cam kết trong đề cương và xuất file report.
        """
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # Tính False Alarm Rate (FAR) từ ma trận nhầm lẫn
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        far = fp / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # Tính toán hiệu năng hệ thống dựa trên thông số Khang theo dõi
        fps = total_frames / (total_latency_ms / 1000.0) if total_latency_ms > 0 else 0
        avg_latency = total_latency_ms / total_frames if total_frames > 0 else 0
        avg_detection_delay = sum(detection_delays) / len(detection_delays) if detection_delays else 0
        
        report_text = f"""==================================================
📊 BÁO CÁO ĐÁNH GIÁ ĐỊNH LƯỢNG - DATASET: {dataset_name}
==================================================
[Chỉ số Chính xác Mô hình]
- Accuracy  : {acc*100:.2f}%
- Precision : {prec*100:.2f}%
- Recall    : {rec*100:.2f}%
- F1-Score  : {f1*100:.2f}%
- FAR (Tỷ lệ báo động giả): {far*100:.2f}%

[Chỉ số Hiệu năng Hệ thống]
- FPS trung bình       : {fps:.2f} frames/sec
- Latency tổng trung bình: {avg_latency:.2f} ms/frame
- Detection Delay (Độ trễ phát hiện): {avg_detection_delay:.2f} giây

[Ghi chú Phần Cứng]
* Giám sát tài nguyên: Đọc trực tiếp dung lượng VRAM/GPU sử dụng qua lệnh `nvidia-smi` hệ thống.
=================================================="""
        
        # Xuất ra thư mục reports/ theo đúng cấu trúc hình ảnh thiết kế
        os.makedirs("reports", exist_ok=True)
        report_path = f"reports/evaluation_{dataset_name.lower()}.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)
            
        print(f"\n[MetricsReporter] Đã xuất thành công báo cáo hiệu năng tại: {report_path}")
        print(report_text)