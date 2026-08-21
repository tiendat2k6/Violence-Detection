# Trung tâm điều phối kiêm giao diện người dùng

import sys
from pathlib import Path
import time
import yaml
import cv2
import numpy as np
import streamlit as st

# 1. Cấu hình đường dẫn thư mục gốc (ROOT)
FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# 2. Import toàn bộ Module THẬT (Đã loại bỏ hoàn toàn MockModules)
from src.retention_manager import RetentionManager
from src.main_loop import RealTimeInferenceLoop
from src.interaction_engine import InteractionFeatureExtractor  # Module 7D + ByteTrack của Đạt
from src.decision_engine import GatedDecisionEngine              # Module Fusion của Đạt
from src.models.inference_service import InferenceService         # Service nạp weights của Anh & Đạt

st.set_page_config(page_title="School Violence Detection Dashboard", layout="wide")
st.title("Bảng Điều Khiển Giám Sát Bạo Lực Học Đường")


# 3. Load cấu hình từ file config.yaml thật 
config = {}
config_path = ROOT / "config.yaml"
if config_path.exists():
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

# Sidebar cấu hình tham số
st.sidebar.header("⚙️ Cấu hình Ngưỡng (Calibration)")
threshold_alert = st.sidebar.slider(
    "Ngưỡng Báo Động (Threshold Alert)", 
    0.0, 1.0, 
    config.get("thresholds", {}).get("threshold", 0.60), 
    0.05
)
K_windows = st.sidebar.slider(
    "Cửa sổ trượt tích lũy (K)", 
    1, 10, 
    config.get("thresholds", {}).get("K", 3), 
    1
)

mode = st.sidebar.selectbox("Chọn Nguồn Dữ Liệu Input:", ["Video File Upload", "Live Webcam"])

fusion_config = config.get("fusion_weights", {})
threshold_config = config.get("thresholds", {})
ref_config = config.get("ref_params", {})

# Hợp nhất cấu hình cho Decision Engine
merged_decision_config = {
    **fusion_config,
    **threshold_config,
    **ref_config,
    "threshold": threshold_alert,
    "K": K_windows
}

# 4. Khởi tạo các Module THẬT
retention_mgr = RetentionManager()
tracking_engine = InteractionFeatureExtractor()
decision_engine = GatedDecisionEngine(merged_decision_config)

# Bọc hàm khởi tạo bằng @st.cache_resource để Streamlit chỉ nạp weights 1 lần duy nhất
@st.cache_resource
def load_inference_service():
    return InferenceService(
        movinet_weights_path=str(ROOT / "outputs" / "movinet_a0_best.pth"),
        pose_weights_path=str(ROOT / "outputs" / "lstm_multi_dataset.pth")
    )

# Gọi hàm khởi tạo
inference_service = load_inference_service()

# Gắn toàn bộ module thật vào Main Loop
loop_engine = RealTimeInferenceLoop(
    config={"threshold_alert": threshold_alert, "K": K_windows},
    pose_module=inference_service,
    rgb_model=inference_service,
    tracking_module=tracking_engine,
    decision_engine=decision_engine,
    retention_mgr=retention_mgr
)

# 5. Khởi tạo giao diện UI Streamlit
col_video, col_metrics = st.columns([3, 1])

with col_video:
    st.subheader("📺 Luồng Camera Giám Sát Trung Tâm")
    frame_placeholder = st.empty()

with col_metrics:
    st.subheader("📊 Chỉ số trực thời gian thực")
    risk_gauge = st.empty()
    status_alert = st.empty()

# 6. Xử lý luồng Video/Webcam Input
cap = None
if mode == "Video File Upload":
    # Bổ sung key để Streamlit tự động quản lý State file
    uploaded_file = st.sidebar.file_uploader(
        "Tải lên file video (.mp4, .avi)", 
        type=["mp4", "avi"], 
        key="video_uploader_widget"
    )
    
    # Thêm nút bấm Reset nhanh trên Sidebar nếu muốn đổi video tức thì
    if st.sidebar.button("🔄 Đổi Video / Reset App"):
        st.cache_data.clear()
        st.rerun()

    if uploaded_file is not None:
        
        temp_path = ROOT / "temp_video.mp4"
        
        # Đóng cap cũ nếu đang mở để tránh bị khóa file đĩa trên Windows
        if 'cap' in locals() and cap is not None:
            cap.release()
            
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())
            
        cap = cv2.VideoCapture(str(temp_path))
else:
    run_webcam = st.sidebar.checkbox("Bật/Tắt Webcam")
    if run_webcam:
        cap = cv2.VideoCapture(0)

# 7. Vòng lặp Render chính
if cap is not None and cap.isOpened():
    def frame_generator():
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            yield frame

    for frame, risk, is_alerting, pose_data in loop_engine.process_stream(frame_generator()):
        h, w, _ = frame.shape
        
        # Hiển thị điểm rủi ro trực tiếp lên video frame
        color_text = (0, 0, 255) if risk >= threshold_alert else (0, 255, 0)
        cv2.putText(frame, f"Risk Score: {risk:.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color_text, 2)
        
        # Bật viền đỏ nếu kích hoạt Alert
        if is_alerting:
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 8)
            status_alert.error("🚨 CẢNH BÁO: PHÁT HIỆN BẠO LỰC!")
        else:
            status_alert.success("🟢 Trạng thái: An toàn")

        # Convert màu hiển thị chuẩn trên Streamlit
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", width=640)
        
        # Cập nhật thanh Metric rủi ro
        risk_gauge.metric(label="Chỉ số Rủi ro hiện tại", value=f"{risk * 100:.1f}%")
            
        # time.sleep(0.01)

    cap.release()