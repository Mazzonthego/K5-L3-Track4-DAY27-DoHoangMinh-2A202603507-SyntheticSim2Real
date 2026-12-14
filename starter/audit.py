"""CP1 · Kiểm toán hiệu năng theo lát cắt (slice) và chống rò rỉ cảnh video (scene leakage)."""
from __future__ import annotations

import numpy as np
from lib.io import SLICE_NAMES


def optimism_gap(honest_recall: float, leaky_recall: float) -> float:
    """Độ thổi phồng điểm kiểm định khi chia tập sai theo khung thay vì theo cảnh.

    Giá trị dương nghĩa là bản chia sai theo khung (leaky) đang báo điểm ảo cao hơn thực tế.
    Ví dụ: honest_recall = 0.42, leaky_recall = 0.68 -> trả về +0.26.
    """
    # B1 (đã sửa): độ thổi phồng = leaky - honest. Bản chia sai theo khung cho điểm CAO hơn
    # bản chia đúng, nên hiệu phải DƯƠNG; bản gốc trả honest - leaky nên bị ngược dấu.
    return float(leaky_recall) - float(honest_recall)


def _binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "count": int(len(y_true))}


def slice_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    slice_ids: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Tính precision, recall, f1 trên toàn tập và riêng cho từng lát cắt trong SLICE_NAMES.

    Tham số:
        y_true    : mảng (N,) chứa nhãn thật {0, 1}.
        y_score   : mảng (N,) xác suất dự đoán trong [0, 1]; dự đoán dương khi y_score >= threshold.
        slice_ids : mảng (N,) mã lát cắt {0: day_clear, 1: day_occluded, 2: night_clear, 3: night_rain}.
        threshold : ngưỡng phân loại (mặc định 0.5).

    Trả về dict gồm:
        - "overall"      : {"precision", "recall", "f1", "count"} trên toàn bộ N mẫu.
        - "per_slice"    : dict ánh xạ tên lát cắt -> {"precision", "recall", "f1", "count"} (nếu lát cắt có 0 mẫu thì các chỉ số bằng 0.0).
        - "macro_recall" : trung bình cộng recall của các lát cắt có count > 0.

    Ví dụ:
        Nếu day_clear có recall 0.90 (100 mẫu) và night_rain có recall 0.40 (10 mẫu), các lát cắt khác rỗng:
        overall recall gần 0.855, nhưng macro_recall = 0.65 và per_slice["night_rain"]["recall"] = 0.40.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()
    slice_ids = np.asarray(slice_ids).astype(int).ravel()

    y_pred = (y_score >= threshold).astype(int)
    overall = _binary_prf(y_true, y_pred)

    per_slice: dict = {}
    recalls_nonempty: list[float] = []
    for slice_idx, slice_name in enumerate(SLICE_NAMES):
        member = slice_ids == slice_idx
        count = int(np.sum(member))
        if count == 0:
            # Lát cắt rỗng: mọi chỉ số bằng 0.0 và KHÔNG đưa vào macro_recall (tránh chia 0 / pha loãng).
            per_slice[slice_name] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "count": 0}
        else:
            per_slice[slice_name] = _binary_prf(y_true[member], y_pred[member])
            recalls_nonempty.append(per_slice[slice_name]["recall"])

    macro_recall = float(np.mean(recalls_nonempty)) if recalls_nonempty else 0.0
    return {"overall": overall, "per_slice": per_slice, "macro_recall": macro_recall}


def check_scene_leakage(train_scenes: np.ndarray, val_scenes: np.ndarray) -> dict:
    """Kiểm tra rò rỉ cảnh video (scene_id xuất hiện ở cả tập huấn luyện và tập kiểm định).

    Trả về dict:
        - "shared_scene_count" : số mã scene_id xuất hiện đồng thời ở cả train_scenes và val_scenes.
        - "leaked_val_frames"  : số khung trong val_scenes thuộc các scene_id bị trùng với train_scenes.
        - "leaked_val_ratio"   : tỷ lệ leaked_val_frames / len(val_scenes) (0.0 nếu val_scenes rỗng).
        - "has_leakage"        : bool (True nếu shared_scene_count > 0).

    Ví dụ:
        train_scenes = [10, 10, 11], val_scenes = [10, 12, 12, 13]
        -> shared_scene_count = 1, leaked_val_frames = 1, leaked_val_ratio = 0.25, has_leakage = True.
    """
    train_scenes = np.asarray(train_scenes).ravel()
    val_scenes = np.asarray(val_scenes).ravel()

    shared = np.intersect1d(np.unique(train_scenes), np.unique(val_scenes))
    shared_scene_count = int(shared.size)

    if val_scenes.size > 0:
        leaked_val_frames = int(np.sum(np.isin(val_scenes, shared)))
        leaked_val_ratio = leaked_val_frames / float(val_scenes.size)
    else:
        leaked_val_frames = 0
        leaked_val_ratio = 0.0

    return {
        "shared_scene_count": shared_scene_count,
        "leaked_val_frames": leaked_val_frames,
        "leaked_val_ratio": float(leaked_val_ratio),
        "has_leakage": bool(shared_scene_count > 0),
    }


def group_scene_split(scene_ids: np.ndarray, val_ratio: float = 0.25, seed: int = 0) -> np.ndarray:
    """Chia tập kiểm định theo đơn vị cảnh (scene_id) sao cho không cảnh nào bị xẻ đôi.

    Quy tắc tất định:
        1. Lấy danh sách các mã scene_id duy nhất đã sắp xếp tăng dần (`np.unique(scene_ids)`).
        2. Dùng `rng = np.random.default_rng(seed)` xáo trộn thứ tự các mã scene_id duy nhất (`rng.permutation`).
        3. Chọn `n_val = max(1, int(round(len(unique_scenes) * val_ratio)))` cảnh đầu tiên sau xáo trộn làm tập kiểm định
           (nếu len(unique_scenes) == 1 thì n_val = 1; nếu len(unique_scenes) > 1 thì chặn trên n_val <= len(unique_scenes) - 1).
        4. Trả về mảng bool `val_mask` cùng chiều với `scene_ids` (True nếu mẫu thuộc cảnh kiểm định).
    """
    scene_ids = np.asarray(scene_ids).ravel()
    unique_scenes = np.unique(scene_ids)  # đã sắp xếp tăng dần

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_scenes)

    n_val = max(1, int(round(len(unique_scenes) * val_ratio)))
    if len(unique_scenes) > 1:
        # Chặn trên để tập train không bao giờ rỗng khi có nhiều hơn 1 cảnh.
        n_val = min(n_val, len(unique_scenes) - 1)

    val_scenes = shuffled[:n_val]
    return np.isin(scene_ids, val_scenes)
