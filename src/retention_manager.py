# đóng gói clip bạo lực tự động
# tự động xoá vĩnh viễn các clip đã quá hạn lưu trữ quy định (7 ngày mặc định)

import os
import time
import glob
import cv2

class RetentionManager:
    def __init__(self, storage_dir="data/suspicious_clips", retention_days=7):
        self.storage_dir = storage_dir
        self.retention_seconds = retention_days * 24 * 60 * 60
        os.makedirs(self.storage_dir, exist_ok=True)

    def save_suspicious_clip(self, frame_buffer, fps, resolution):
        """Đóng gói và lưu một đoạn clip ngắn từ frame_buffer xuống máy."""
        if len(frame_buffer) == 0:
            return None

        # Tự động lấy chuẩn Width x Height thực tế từ Frame đầu tiên
        h, w = frame_buffer[0].shape[:2]
        real_resolution = (w, h)

        timestamp = int(time.time())
        filename = f"alert_{timestamp}.mp4"
        filepath = os.path.join(self.storage_dir, filename)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(filepath, fourcc, fps, real_resolution)
        
        for frame in frame_buffer:
            out.write(frame)
        out.release()
        
        print(f"[RetentionManager] Đã lưu clip nghi ngờ: {filepath}")
        return filepath

    def enforce_retention_policy(self):
        """Quét và tự động xóa các clip đã quá hạn lưu trữ quy định."""
        now = time.time()
        # Tìm tất cả các file .mp4 trong thư mục lưu trữ
        for filepath in glob.glob(os.path.join(self.storage_dir, "*.mp4")):
            file_creation_time = os.path.getmtime(filepath)
            if (now - file_creation_time) > self.retention_seconds:
                try:
                    os.remove(filepath)
                    print(f"[RetentionManager] Đã xóa clip quá hạn: {filepath}")
                except Exception as e:
                    print(f"[Error] Không thể xóa file {filepath}: {e}")