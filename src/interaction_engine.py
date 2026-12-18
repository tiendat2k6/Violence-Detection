# Bộ trích xuất 7 đặc trưng tương tác giữa các học sinh trong 1 cửa sổ T khung hình
# Dùng để phân tích mối quan hệ giữa các đối tượng trong video


import numpy as np
import torch
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.engine.results import Boxes

# Class này chứa đầy đủ các thuộc tính mà ultralytics kiểm tra nội bộ
class TrackerArgs:
    def __init__(self):
        # Các tham số bắt buộc của BYTETracker trong ultralytics
        self.track_high_thresh = 0.5
        self.track_low_thresh = 0.1
        self.new_track_thresh = 0.6
        self.track_buffer = 30
        self.match_thresh = 0.8
        self.mot20 = False
        self.fuse_score = True     # <--- Bắt buộc có để tránh lỗi của bạn
        self.gmc_method = 'sparseOptFlow' # <--- Bắt buộc có

class InteractionFeatureExtractor:
    def __init__(self, max_people=10, max_match_distance=150.0):
        self.max_people = max_people
        self.tracker = BYTETracker(TrackerArgs())
        # Dùng khi BYTETracker không match được ai giữa 2 frame liên tiếp (thường do
        # di chuyển quá nhanh khiến IoU giữa 2 box sụp về ~0 -> ByteTrack coi là mất
        # track). Ngưỡng này chặn việc ghép nhầm 2 người KHÔNG liên quan chỉ vì họ
        # tình cờ là cặp gần nhau nhất còn lại.
        self.max_match_distance = max_match_distance

    def update_tracking(self, bboxes, scores):
        if len(bboxes) == 0:
            return []

        # FIX CẢNH BÁO TENSOR: Tạo mảng numpy trước rồi convert 1 lần
        dets_np = np.zeros((len(bboxes), 6), dtype=np.float32)
        dets_np[:, :4] = np.array(bboxes, dtype=np.float32)
        dets_np[:, 4] = np.array(scores, dtype=np.float32)
        dets_np[:, 5] = 0.0

        # Chuyển sang tensor
        dets = torch.from_numpy(dets_np)

        boxes_obj = Boxes(dets, orig_shape=(224, 224))
        return self.tracker.update(boxes_obj, img=None)

    def get_bounding_box_from_pose(self, person_pose):
        valid_pts = person_pose[person_pose[:, 2] > 0.1]
        if len(valid_pts) == 0:
            return np.zeros(4)
        return np.array([
            np.min(valid_pts[:, 0]), np.min(valid_pts[:, 1]),
            np.max(valid_pts[:, 0]), np.max(valid_pts[:, 1])
        ])

    def compute_iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0: return 0.0
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea)

    def _track_ids_for_frame(self, frame_poses, M):
        """
        Chạy BYTETracker cho 1 frame, trả về {orig_i: track_id}.
        orig_i là index GỐC trên trục M của pose_window (không phải index cục bộ
        trong danh sách bboxes đã lọc theo confidence).

        Cột trả về từ ultralytics BYTETracker.update():
        [x1, y1, x2, y2, track_id, score, cls, idx]
        trong đó idx = vị trí trong danh sách bboxes/scores VỪA truyền vào ở frame này.
        (Đã verify trực tiếp bằng cách chạy thử tracker, xem cột idx map ngược lại
        input thế nào khi thứ tự input bị đảo giữa 2 frame.)
        """
        bboxes, scores, orig_indices = [], [], []
        for i in range(M):
            conf = np.mean(frame_poses[i, :, 2])
            if conf > 0.1:
                bboxes.append(self.get_bounding_box_from_pose(frame_poses[i]))
                scores.append(conf)
                orig_indices.append(i)

        if len(bboxes) == 0:
            return {}

        tracks = np.asarray(self.update_tracking(bboxes, scores))
        id_map = {}
        if tracks.size == 0:
            return id_map
        for row in tracks:
            track_id = int(row[4])
            local_idx = int(row[7])
            if 0 <= local_idx < len(orig_indices):
                id_map[orig_indices[local_idx]] = track_id
        return id_map

    def _match_by_centroid(self, curr_frame_poses, curr_indices, prev_frame_poses, prev_indices):
        """
        Fallback ghép cặp theo khoảng cách trọng tâm có thích ứng theo kích thước người (Scale-Adaptive).
        """
        matches = {}
        if not curr_indices or not prev_indices:
            return matches

        curr_centers = {i: np.mean(curr_frame_poses[i, :, :2], axis=0) for i in curr_indices}
        prev_centers = {i: np.mean(prev_frame_poses[i, :, :2], axis=0) for i in prev_indices}

        remaining_prev = set(prev_indices)
        for ci in curr_indices:
            if not remaining_prev:
                break

            # 1. Tính kích thước người hiện tại (max giữa chiều cao và chiều rộng)
            box_c = self.get_bounding_box_from_pose(curr_frame_poses[ci])
            person_scale = max(box_c[2] - box_c[0], box_c[3] - box_c[1])  # max(W, H)
            
            # Ngưỡng động: Cho phép dịch chuyển tối đa 80% kích thước cơ thể giữa 2 frame liên tiếp
            # (Fallback tối thiểu 20px nếu bbox quá nhỏ)
            adaptive_threshold = max(20.0, 0.8 * person_scale)

            # 2. Tìm người ở frame trước có khoảng cách trọng tâm gần nhất
            best_pi = min(remaining_prev, key=lambda pi: np.linalg.norm(curr_centers[ci] - prev_centers[pi]))
            dist = np.linalg.norm(curr_centers[ci] - prev_centers[best_pi])

            # 3. So khớp với ngưỡng động thay vì fix cứng 150px
            if dist <= adaptive_threshold:
                matches[ci] = best_pi
                remaining_prev.discard(best_pi)

        return matches

    def _person_scale(self, box):
        w = max(0.0, float(box[2] - box[0]))
        h = max(0.0, float(box[3] - box[1]))
        return max(20.0, w, h)

    def extract_features(self, pose_window, dt=2.0 / 15.0):
        """
        Trích xuất 7 đặc trưng động học bất biến theo kích thước người và tốc độ FPS:
          [0] joint_vel       (body_heights / s)
          [1] center_vel      (body_heights / s)
          [2] min_dist        (tỷ lệ khoảng cách / chiều cao người trung bình)
          [3] max_rel_vel     (tốc độ áp sát tương đối: body_heights / s)
          [4] max_overlap     (IoU 0..1)
          [5] sudden_approach (0.0 hoặc 1.0)
          [6] group_density   (số cặp người đứng gần < 1.5 * body_height)
        """
        T, M, _, _ = pose_window.shape
        dt = max(1e-3, float(dt))
        window_features = []

        prev_frame_poses = None
        prev_id_map = {}

        for t in range(T):
            frame_poses = pose_window[t]
            curr_id_map = self._track_ids_for_frame(frame_poses, M)
            curr_track_to_i = {tid: i for i, tid in curr_id_map.items()}
            prev_track_to_i = {tid: i for i, tid in prev_id_map.items()}

            effective_match = {}
            if t > 0 and prev_frame_poses is not None:
                for track_id, i_curr in curr_track_to_i.items():
                    i_prev = prev_track_to_i.get(track_id)
                    if i_prev is not None:
                        effective_match[i_curr] = i_prev

                matched_curr = set(effective_match.keys())
                matched_prev = set(effective_match.values())
                unmatched_curr = [i for i in range(M)
                                   if i not in matched_curr and np.sum(frame_poses[i, :, 2]) > 0]
                unmatched_prev = [i for i in range(M)
                                   if i not in matched_prev and np.sum(prev_frame_poses[i, :, 2]) > 0]
                fallback = self._match_by_centroid(frame_poses, unmatched_curr,
                                                    prev_frame_poses, unmatched_prev)
                effective_match.update(fallback)

            box_list = [self.get_bounding_box_from_pose(frame_poses[i]) for i in range(M)]
            scales = [self._person_scale(box_list[i]) for i in range(M)]

            joint_vel = 0.0
            center_vel = 0.0
            if effective_match:
                jv_list, cv_list = [], []
                for i_curr, i_prev in effective_match.items():
                    s_curr = scales[i_curr]
                    raw_jv = float(np.mean(np.abs(
                        frame_poses[i_curr, :, :2] - prev_frame_poses[i_prev, :, :2]
                    )))
                    c_curr = np.mean(frame_poses[i_curr, :, :2], axis=0)
                    c_prev = np.mean(prev_frame_poses[i_prev, :, :2], axis=0)
                    raw_cv = float(np.linalg.norm(c_curr - c_prev))

                    jv_list.append((raw_jv / s_curr) / dt)
                    cv_list.append((raw_cv / s_curr) / dt)
                joint_vel = float(np.mean(jv_list))
                center_vel = float(np.mean(cv_list))

            norm_distances, overlaps, norm_rel_velocities = [], [], []
            centers = np.mean(frame_poses[:, :, :2], axis=1)

            for i in range(M):
                for j in range(i + 1, M):
                    if np.sum(frame_poses[i, :, 2]) == 0 or np.sum(frame_poses[j, :, 2]) == 0:
                        continue
                    pair_scale = 0.5 * (scales[i] + scales[j])
                    dist = float(np.linalg.norm(centers[i] - centers[j]))
                    norm_distances.append(dist / pair_scale)
                    overlaps.append(self.compute_iou(box_list[i], box_list[j]))

                    if t > 0 and i in effective_match and j in effective_match:
                        i_prev = effective_match[i]
                        j_prev = effective_match[j]
                        prev_dist = float(np.linalg.norm(
                            np.mean(prev_frame_poses[i_prev, :, :2], axis=0) -
                            np.mean(prev_frame_poses[j_prev, :, :2], axis=0)
                        ))
                        norm_rel_velocities.append((abs(dist - prev_dist) / pair_scale) / dt)

            min_dist = float(np.min(norm_distances)) if norm_distances else 10.0
            max_overlap = float(np.max(overlaps)) if overlaps else 0.0
            max_rel_vel = float(np.max(norm_rel_velocities)) if norm_rel_velocities else 0.0
            sudden_approach = 1.0 if (min_dist < 0.8 and max_rel_vel > 1.2) else 0.0
            group_density = float(np.sum(np.array(norm_distances) < 1.5)) if norm_distances else 0.0

            window_features.append([joint_vel, center_vel, min_dist, max_rel_vel,
                                    max_overlap, sudden_approach, group_density])

            prev_frame_poses = frame_poses
            prev_id_map = curr_id_map

        if len(window_features) == 0:
            return np.zeros(7, dtype=np.float32)
        return np.mean(window_features, axis=0).astype(np.float32)