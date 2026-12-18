import sys
from pathlib import Path
import yaml
import cv2
import numpy as np
import streamlit as st

FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.retention_manager import RetentionManager
from src.main_loop import RealTimeInferenceLoop
from src.interaction_engine import InteractionFeatureExtractor
from src.decision_engine import GatedDecisionEngine
from src.models.inference_service import InferenceService

st.set_page_config(page_title="School Violence Detection Dashboard", layout="wide")
st.title("Bảng Điều Khiển Giám Sát Bạo Lực Học Đường")


def blur_faces_on_display(frame_bgr: np.ndarray, pose_data: np.ndarray | None) -> np.ndarray:
    """Apply tight head-only privacy blur for display/output without touching AI input."""
    if pose_data is None or pose_data.ndim < 3:
        return frame_bgr
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    last_poses = pose_data[-1] if pose_data.ndim == 4 else pose_data  # [M, 17, 3]
    scale_x, scale_y = w / 224.0, h / 224.0

    for person in last_poses:
        head_pts = person[:5]  # nose, eyes, ears
        valid = head_pts[head_pts[:, 2] > 0.2]
        if len(valid) == 0:
            continue
        cx = int(np.mean(valid[:, 0]) * scale_x)
        cy = int(np.mean(valid[:, 1]) * scale_y)
        valid_body = person[person[:, 2] > 0.1]
        body_h = (np.max(valid_body[:, 1]) - np.min(valid_body[:, 1])) * scale_y if len(valid_body) > 0 else 60.0
        radius = max(12, min(int(body_h * 0.14), 60))
        x1, y1 = max(0, cx - radius), max(0, cy - radius)
        x2, y2 = min(w, cx + radius), min(h, cy + radius)
        if x2 > x1 and y2 > y1:
            roi = out[y1:y2, x1:x2]
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (31, 31), 15)
    return out


config = {}
config_path = ROOT / "config.yaml"
if config_path.exists():
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

st.sidebar.header("⚙️ Cấu hình Ngưỡng (Calibration)")
threshold_alert = st.sidebar.slider(
    "Ngưỡng Báo Động (Threshold Alert)",
    0.0, 1.0,
    float(config.get("thresholds", {}).get("threshold", 0.60)),
    0.05,
)
K_windows = st.sidebar.slider(
    "Cửa sổ trượt tích lũy (K)",
    1, 10,
    int(config.get("thresholds", {}).get("K", 3)),
    1,
)
privacy_blur_output = st.sidebar.checkbox("Ẩn danh khuôn mặt khi hiển thị (Output Only)", value=False)

mode = st.sidebar.selectbox("Chọn Nguồn Dữ Liệu Input:", ["Video File Upload", "Live Webcam"])

fusion_config = config.get("fusion_weights", {})
threshold_config = config.get("thresholds", {})
inter_config = config.get("interaction_model", {})
window_config = config.get("window", {})
model_config = config.get("model", {})

merged_decision_config = {
    **fusion_config,
    **threshold_config,
    **inter_config,
    "threshold": threshold_alert,
    "K": K_windows,
}

rgb_arch = model_config.get("rgb_arch", "x3d_s")
rgb_weights_rel = model_config.get("rgb_weights", "outputs/x3d_s_best.pth")
pose_weights_rel = model_config.get("pose_weights", "outputs/lstm_multi_dataset.pth")


@st.cache_resource
def load_inference_service(arch: str, rgb_w: str, pose_w: str):
    return InferenceService(
        rgb_arch=arch,
        rgb_weights_path=str(ROOT / rgb_w),
        pose_weights_path=str(ROOT / pose_w),
    )


retention_mgr = RetentionManager()
tracking_engine = InteractionFeatureExtractor()
decision_engine = GatedDecisionEngine(merged_decision_config)
inference_service = load_inference_service(rgb_arch, rgb_weights_rel, pose_weights_rel)

loop_config = {
    "threshold_alert": threshold_alert,
    "K": K_windows,
    "window_seconds": window_config.get("window_seconds", 2.0),
    "num_frames": window_config.get("num_frames", 16),
    "stride": window_config.get("stride", 4),
}

loop_engine = RealTimeInferenceLoop(
    config=loop_config,
    pose_module=inference_service,
    rgb_model=inference_service,
    tracking_module=tracking_engine,
    decision_engine=decision_engine,
    retention_mgr=retention_mgr,
)

col_video, col_metrics = st.columns([3, 1])
with col_video:
    st.subheader("📺 Luồng Camera Giám Sát Trung Tâm")
    frame_placeholder = st.empty()

with col_metrics:
    st.subheader("📊 Chỉ số trực thời gian thực")
    risk_gauge = st.empty()
    status_alert = st.empty()

cap = None
if mode == "Video File Upload":
    uploaded_file = st.sidebar.file_uploader(
        "Tải lên file video (.mp4, .avi)",
        type=["mp4", "avi"],
        key="video_uploader_widget",
    )
    if st.sidebar.button("🔄 Đổi Video / Reset App"):
        st.cache_data.clear()
        st.rerun()

    if uploaded_file is not None:
        temp_path = ROOT / "temp_video.mp4"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())
        cap = cv2.VideoCapture(str(temp_path))
else:
    run_webcam = st.sidebar.checkbox("Bật/Tắt Webcam")
    if run_webcam:
        cap = cv2.VideoCapture(0)

if cap is not None and cap.isOpened():
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    inference_service.reset_tracks()
    decision_engine.reset()

    def frame_generator():
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            yield frame

    for frame, risk, is_alerting, pose_data in loop_engine.process_stream(frame_generator(), fps=fps):
        display_frame = blur_faces_on_display(frame, pose_data) if privacy_blur_output else frame.copy()
        h, w, _ = display_frame.shape

        color_text = (0, 0, 255) if risk >= threshold_alert else (0, 255, 0)
        cv2.putText(display_frame, f"Risk Score: {risk:.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color_text, 2)

        if is_alerting:
            cv2.rectangle(display_frame, (0, 0), (w, h), (0, 0, 255), 8)
            status_alert.error("🚨 CẢNH BÁO: PHÁT HIỆN BẠO LỰC!")
        else:
            status_alert.success("🟢 Trạng thái: An toàn")

        frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", width=640)
        risk_gauge.metric(label="Chỉ số Rủi ro hiện tại", value=f"{risk * 100:.1f}%")

    cap.release()
