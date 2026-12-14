"""CP4 · Đo khoảng cách Sim-to-Real từ log thật chưa gán nhãn và áp dụng Targeted Domain Randomization."""
from __future__ import annotations

import numpy as np


def channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn riêng cho từng kênh đặc trưng (chiều D) của ma trận X (N, D).

    Độ lệch chuẩn mỗi kênh được chặn dưới bởi 1e-6 để tránh chia cho 0.
    """
    X = np.asarray(X, dtype=float)
    # B3 (đã sửa): thống kê phải tính RIÊNG THEO TỪNG KÊNH (axis=0). Bản gốc gộp toàn bộ ma trận
    # thành một mean/std duy nhất nên mất hết khác biệt thang đo giữa các kênh.
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)
    return mean, std


def sanitize_sim_pool(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    max_abs: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loại bỏ các khung mô phỏng bị lỗi render (chứa NaN, Inf hoặc giá trị gai nhiễu |x| > max_abs).

    Nếu không làm sạch trước, một khung chứa NaN/Inf hoặc gai ±48 sẽ phá hỏng toàn bộ thống kê
    `channel_mean_std` và làm hỏng quá trình huấn luyện.

    Trả về `(clean_embs, clean_labels, stats)` với `stats` gồm:
        `total`, `dropped_nonfinite`, `dropped_outlier`, `kept` (mẫu nonfinite ưu tiên đếm trước outlier).
    """
    X = np.asarray(sim_embs, dtype=float)
    y = np.asarray(sim_labels).ravel()

    finite_rows = np.isfinite(X).all(axis=1)
    outlier_rows = np.abs(X).max(axis=1) > max_abs

    # Ưu tiên đếm nonfinite trước: hàng có NaN/Inf chỉ tính vào dropped_nonfinite,
    # kể cả khi |Inf| > max_abs; hàng finite mới xét tới outlier.
    drop_nonfinite = ~finite_rows
    drop_outlier = finite_rows & outlier_rows
    keep = finite_rows & ~outlier_rows

    stats = {
        "total": int(len(X)),
        "dropped_nonfinite": int(np.sum(drop_nonfinite)),
        "dropped_outlier": int(np.sum(drop_outlier)),
        "kept": int(np.sum(keep)),
    }
    return X[keep], y[keep], stats


def estimate_real_gap(
    sim_embs: np.ndarray,
    real_unlabeled_embs: np.ndarray,
    zero_tol: float = 1e-6,
) -> dict:
    """Ước lượng thống kê khoảng cách Sim-to-Real từ tập đặc trưng đêm mưa thật chưa gán nhãn.

    Cần tính:
        1. `dropout_p` : tỷ lệ phần tử trong `real_unlabeled_embs` bị rớt tín hiệu (`|x| <= zero_tol`).
        2. `sim_mean`, `sim_std` : trung bình và độ lệch chuẩn từng kênh của `sim_embs` (dùng `channel_mean_std`).
        3. `real_active_mean`, `real_active_std` : trên từng kênh j = 0..D-1, lấy các phần tử chưa bị rớt
           (`|real_unlabeled_embs[:, j]| > zero_tol`) để tính mean và std (chặn dưới std >= 1e-6; nếu cả kênh đều rớt
           thì lấy 0.0 và 1.0). Lý do: khi áp dropout sau bước căn chỉnh, phân phối đầu ra sẽ khớp đúng log thật!
        4. `mean_l2_gap` : chuẩn L2 `||real_active_mean - sim_mean||_2`.

    Trả về dict chứa các khoá trên.
    """
    sim = np.asarray(sim_embs, dtype=float)
    real = np.asarray(real_unlabeled_embs, dtype=float)

    sim_mean, sim_std = channel_mean_std(sim)

    active = np.abs(real) > zero_tol  # phần tử CHƯA rớt tín hiệu
    dropout_p = float(1.0 - np.mean(active))

    n_channels = real.shape[1]
    real_active_mean = np.zeros(n_channels, dtype=float)
    real_active_std = np.ones(n_channels, dtype=float)
    for j in range(n_channels):
        values = real[active[:, j], j]  # chỉ lấy các ô còn tín hiệu của kênh j
        if values.size > 0:
            real_active_mean[j] = float(np.mean(values))
            real_active_std[j] = max(float(np.std(values)), 1e-6)
        # Cả kênh đều rớt: giữ mean 0.0, std 1.0 theo quy tắc trong docstring.

    mean_l2_gap = float(np.linalg.norm(real_active_mean - sim_mean))

    return {
        "dropout_p": dropout_p,
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "real_active_mean": real_active_mean,
        "real_active_std": real_active_std,
        "mean_l2_gap": mean_l2_gap,
    }


def apply_targeted_dr(
    sim_embs: np.ndarray,
    gap_stats: dict,
    seed: int = 0,
    jitter_range: float = 0.15,
) -> np.ndarray:
    """Biến đổi đặc trưng mô phỏng sang miền thật kèm Domain Randomization có mục tiêu (Targeted DR).

    Các bước với `rng = np.random.default_rng(seed)` trên `S = np.asarray(sim_embs, dtype=float)`:
        1. Chuẩn hoá theo kênh: `Z = (S - sim_mean) / sim_std`.
        2. Lấy hệ số co giãn ngẫu nhiên `scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)`
           và độ dịch ngẫu nhiên `shift = rng.normal(0.0, jitter_range, size=S.shape) * real_active_std`.
        3. Đưa sang miền thật: `X = Z * (real_active_std * scale) + real_active_mean + shift`.
        4. Giả lập rớt tín hiệu cảm biến: lấy `drop_mask = rng.random(S.shape) < dropout_p`, gán `X[drop_mask] = 0.0`.
        5. Trả về `X` (kiểu float).
    """
    S = np.asarray(sim_embs, dtype=float)
    rng = np.random.default_rng(seed)

    sim_mean = np.asarray(gap_stats["sim_mean"], dtype=float)
    sim_std = np.asarray(gap_stats["sim_std"], dtype=float)
    real_active_mean = np.asarray(gap_stats["real_active_mean"], dtype=float)
    real_active_std = np.asarray(gap_stats["real_active_std"], dtype=float)
    dropout_p = float(gap_stats["dropout_p"])

    # 1. Chuẩn hoá theo kênh về không gian z.
    Z = (S - sim_mean) / sim_std

    # 2. Hệ số co giãn + độ dịch ngẫu nhiên (randomization CÓ MỤC TIÊU, biên độ nhỏ quanh 1).
    scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)
    shift = rng.normal(0.0, jitter_range, size=S.shape) * real_active_std

    # 3. Đưa sang miền thật theo thống kê log thật chưa gán nhãn.
    X = Z * (real_active_std * scale) + real_active_mean + shift

    # 4. Giả lập hiện tượng rớt tín hiệu cảm biến dưới mưa.
    drop_mask = rng.random(S.shape) < dropout_p
    X[drop_mask] = 0.0

    return X
