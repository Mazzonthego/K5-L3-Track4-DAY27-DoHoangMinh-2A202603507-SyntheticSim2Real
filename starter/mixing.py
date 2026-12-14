"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np

from lib.model import train_detector_head
from .audit import slice_metrics
from .curation import dedup_and_decontaminate
from .label_trust import audit_filter_quality, filter_label_trust
from .sim_adapt import apply_targeted_dr, estimate_real_gap, sanitize_sim_pool


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        # Bin cuối dùng cận đóng (p <= hi) để không làm mất các mẫu có p = 1.0.
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            acc_b = float(np.mean(y[m]))
            conf_b = float(np.mean(p[m]))
            # B4 (đã sửa): nhân trọng số n_b / N cho từng bin. Bản gốc lấy np.mean(errs)
            # (trung bình đều qua các bin) nên một bin thưa chứa sai số lớn bị tính quá tay.
            ece += (n_b / n) * abs(acc_b - conf_b)
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if alpha < 0.0 or alpha > 0.95:
        raise ValueError("alpha phải nằm trong đoạn [0.0, 0.95]")

    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y).astype(int).ravel()
    synth_X = np.asarray(synth_X, dtype=float)
    synth_y = np.asarray(synth_y).astype(int).ravel()

    budget = float(len(real_y))

    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float)

    n_real = len(real_y)
    n_synth = len(synth_y)
    # Phân đều trọng số trong mỗi nguồn: nguồn thật nhận (1 - alpha) * B, nguồn sinh nhận alpha * B.
    w_real = np.full(n_real, (1.0 - alpha) * budget / n_real, dtype=float)
    w_synth = np.full(n_synth, alpha * budget / n_synth, dtype=float)

    mixed_X = np.vstack([real_X, synth_X])
    mixed_y = np.concatenate([real_y, synth_y])
    mixed_w = np.concatenate([w_real, w_synth])
    return mixed_X, mixed_y, mixed_w


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    rows = list(sweep_rows)
    if not rows:
        raise ValueError("sweep_rows rỗng, không có dòng nào để chọn")

    baseline = min(rows, key=lambda r: float(r["alpha"]))
    base_guard = float(baseline.get("day_clear_f1", baseline.get("day_clear_recall", 0.0)))
    base_day_recall = float(baseline["day_clear_recall"])

    eligible: list[dict] = []
    rejected: list[dict] = []
    for row in rows:
        guard = float(row.get("day_clear_f1", row.get("day_clear_recall", 0.0)))
        day_recall = float(row["day_clear_recall"])
        ok_guard = guard + 1e-12 >= base_guard - max_day_drop
        ok_recall = day_recall + 1e-12 >= base_day_recall - max_day_drop
        if ok_guard and ok_recall:
            eligible.append(row)
        else:
            rejected.append(row)

    if eligible:
        best_night = max(float(r["night_rain_recall"]) for r in eligible)
        # Hoà night_rain_recall (chênh <= 1e-9) -> ưu tiên alpha nhỏ hơn.
        tied = [r for r in eligible if float(r["night_rain_recall"]) >= best_night - 1e-9]
        chosen = min(tied, key=lambda r: float(r["alpha"]))
    else:
        chosen = baseline  # trường hợp lý thuyết: không dòng nào hợp lệ, quay về baseline

    eligible.sort(key=lambda r: float(r["alpha"]))
    rejected.sort(key=lambda r: float(r["alpha"]))

    return {
        "selected_alpha": float(chosen["alpha"]),
        "baseline_day_clear_f1": float(base_guard),
        "min_allowed_day_clear_f1": float(base_guard - max_day_drop),
        "selected_night_rain_recall": float(chosen["night_rain_recall"]),
        "selected_day_clear_f1": float(chosen.get("day_clear_f1", chosen["day_clear_recall"])),
        "selected_day_clear_recall": float(chosen["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids, dtype=int).ravel()

    day = sl == 0
    night = sl == 3
    day_y = y[day]
    day_p = p[day]
    night_y = y[night]
    night_p = p[night]

    thresholds = [round(0.15 + 0.05 * k, 2) for k in range(15)]  # đúng lưới 15 mốc 0.15..0.85

    candidates: list[dict] = []
    for t in thresholds:
        pred_day = day_p >= t
        fp_day = int(np.sum((day_y == 0) & pred_day))
        tn_day = int(np.sum((day_y == 0) & ~pred_day))
        fpr_day = fp_day / (fp_day + tn_day) if (fp_day + tn_day) > 0 else 0.0

        pred_night = night_p >= t
        tp = int(np.sum((night_y == 1) & pred_night))
        fn = int(np.sum((night_y == 1) & ~pred_night))
        fp_night = int(np.sum((night_y == 0) & pred_night))
        prec = tp / (tp + fp_night) if (tp + fp_night) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        candidates.append({
            "threshold": float(t),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(fpr_day),
        })

    def _pick(pool: list[dict]) -> dict:
        best_f1 = max(c["night_rain_f1"] for c in pool)
        tied = [c for c in pool if c["night_rain_f1"] >= best_f1 - 1e-9]
        # Hoà F1 -> ưu tiên ngưỡng gần 0.50 hơn; vẫn hoà (0.45 vs 0.55) -> ngưỡng nhỏ hơn cho tất định.
        return min(tied, key=lambda c: (abs(c["threshold"] - 0.50), c["threshold"]))

    feasible = [c for c in candidates if c["day_clear_fpr"] <= max_day_fpr]
    if feasible:
        return _pick(feasible)

    # Không ngưỡng nào thoả ràng buộc FPR: chọn ngưỡng có day_clear_fpr nhỏ nhất (hoà F1 -> gần 0.5).
    min_fpr = min(c["day_clear_fpr"] for c in candidates)
    fallback = [c for c in candidates if c["day_clear_fpr"] <= min_fpr + 1e-12]
    return _pick(fallback)


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    real_train_X = np.asarray(real_train_X, dtype=float)
    real_train_y = np.asarray(real_train_y).astype(int).ravel()
    real_val_X = np.asarray(real_val_X, dtype=float)
    real_val_y = np.asarray(real_val_y).astype(int).ravel()
    real_val_slices = np.asarray(real_val_slices).astype(int).ravel()
    real_unlabeled_nr = np.asarray(real_unlabeled_nr, dtype=float)

    # ---------- Bước 1 · Hiệu chỉnh cổng Label Trust từ tập kiểm tay (nếu có) ----------
    # Không gắn cứng theo dữ liệu MSHV: quét lưới ngưỡng trên tập audit để đạt clean_precision_kept >= 0.98
    # mà vẫn giữ được nhiều mẫu nhất; nếu không có tập audit thì dùng ngưỡng mặc định.
    min_iou, min_score, max_ghosts = 0.60, 0.55, 0
    if all(k in gen_pack for k in ("audit_mask", "audit_is_clean")):
        audit_mask = np.asarray(gen_pack["audit_mask"], dtype=bool)
        audit_clean = np.asarray(gen_pack["audit_is_clean"]).astype(int).ravel()
        best: tuple[int, float, float, int] | None = None
        for mi in (0.45, 0.55, 0.60, 0.70, 0.80):
            for ms in (0.40, 0.50, 0.55, 0.65):
                for mg in (0, 1):
                    keep_try, _ = filter_label_trust(gen_pack, min_iou=mi, min_score=ms, max_ghosts=mg)
                    quality = audit_filter_quality(keep_try, audit_mask, audit_clean)
                    if quality["clean_precision_kept"] >= 0.98:
                        if best is None or quality["kept_in_audit"] > best[0]:
                            best = (int(quality["kept_in_audit"]), mi, ms, mg)
        if best is not None:
            _, min_iou, min_score, max_ghosts = best

    # ---------- Bước 2 · Lọc nhãn ảo giác -> khử rò rỉ val -> khử trùng lặp ----------
    keep_trust, _ = filter_label_trust(gen_pack, min_iou=min_iou, min_score=min_score, max_ghosts=max_ghosts)
    gen_keep, _ = dedup_and_decontaminate(
        np.asarray(gen_pack["emb"], dtype=float), keep_trust, real_val_X, dup_thresh=0.95, leak_thresh=0.95
    )
    gen_X = np.asarray(gen_pack["emb"], dtype=float)[gen_keep]
    gen_y = np.asarray(gen_pack["label"]).astype(int).ravel()[gen_keep]

    # ---------- Bước 3 · Chống lệch lớp cực đoan trong kho gen đã lọc ----------
    # Cắt giảm lớp đa số (ưu tiên giữ mẫu bất định cao) để tỷ lệ lớp không vượt ~60/40.
    if len(gen_y) > 0 and len(np.unique(gen_y)) == 2:
        v1_head = train_detector_head(real_train_X, real_train_y)
        gen_probs = v1_head.predict_proba(gen_X)
        uncertainty = 1.0 - np.abs(2.0 * gen_probs - 1.0)
        pos_idx = np.where(gen_y == 1)[0]
        neg_idx = np.where(gen_y == 0)[0]
        if pos_idx.size > 0 and neg_idx.size > 0:
            n_minority = min(pos_idx.size, neg_idx.size)
            cap_majority = int(np.ceil(n_minority * 0.60 / 0.40))
            balance_keep = np.zeros(len(gen_y), dtype=bool)
            for class_idx in (pos_idx, neg_idx):
                ordered = class_idx[np.lexsort((class_idx, -uncertainty[class_idx]))]
                balance_keep[ordered[: min(len(ordered), cap_majority)]] = True
            gen_X, gen_y = gen_X[balance_keep], gen_y[balance_keep]

    # ---------- Bước 4 · Sim: làm sạch lỗi render -> đo gap -> Targeted DR ----------
    clean_sim_X, clean_sim_y, _ = sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    sim_X, sim_y = clean_sim_X, clean_sim_y
    if len(clean_sim_y) > 0 and real_unlabeled_nr.size > 0:
        gap_stats = estimate_real_gap(clean_sim_X, real_unlabeled_nr)
        sim_X = apply_targeted_dr(clean_sim_X, gap_stats, seed=12)
        sim_y = clean_sim_y

    # ---------- Bước 5 · Ghép kho tổng hợp đã tuyển chọn ----------
    parts_X, parts_y = [], []
    if len(gen_y) > 0:
        parts_X.append(gen_X)
        parts_y.append(gen_y)
    if len(sim_y) > 0:
        parts_X.append(np.asarray(sim_X, dtype=float))
        parts_y.append(np.asarray(sim_y).astype(int).ravel())
    if parts_X:
        curated_X = np.vstack(parts_X)
        curated_y = np.concatenate(parts_y)
    else:
        curated_X = np.zeros((0, real_train_X.shape[1]), dtype=float)
        curated_y = np.zeros(0, dtype=int)

    # ---------- Bước 6 · Sweep α trên tập kiểm định thật, ràng buộc bảo vệ ban ngày ----------
    alphas = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
    sweep: list[dict] = []
    heads: dict[float, object] = {}
    for a in alphas:
        mixed_X, mixed_y, mixed_w = make_same_budget_mix(real_train_X, real_train_y, curated_X, curated_y, a)
        head_a = train_detector_head(mixed_X, mixed_y, mixed_w)
        heads[a] = head_a
        metrics = slice_metrics(real_val_y, head_a.predict_proba(real_val_X), real_val_slices)
        sweep.append({
            "alpha": a,
            "day_clear_f1": metrics["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": metrics["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": metrics["per_slice"]["night_rain"]["recall"],
        })
    choice = select_mix_ratio(sweep, max_day_drop=0.02)
    selected_alpha = choice["selected_alpha"]
    head = heads[selected_alpha]

    # ---------- Bước 7 · Hiệu chuẩn xác suất (temperature scaling gập vào w, b) ----------
    # Sigmoid(z/T) tương đương sigmoid((w/T)x + b/T) nên co giãn temperature bằng cách chia w, b cho T.
    best_w = np.asarray(head.w, dtype=float).copy()
    best_b = float(head.b)
    try:
        val_probs = head.predict_proba(real_val_X)
        eps = 1e-12
        logits = np.log(np.clip(val_probs, eps, 1.0 - eps) / np.clip(1.0 - val_probs, eps, 1.0 - eps))
        best_T = 1.0
        best_ece = expected_calibration_error(real_val_y, val_probs)
        for temp in np.round(np.arange(0.5, 3.01, 0.1), 2):
            probs_T = 1.0 / (1.0 + np.exp(-logits / temp))
            ece_T = expected_calibration_error(real_val_y, probs_T)
            better = ece_T < best_ece - 1e-12
            same_but_closer = abs(ece_T - best_ece) <= 1e-12 and abs(temp - 1.0) < abs(best_T - 1.0)
            if better or same_but_closer:
                best_T, best_ece = float(temp), ece_T
        scaled_probs = 1.0 / (1.0 + np.exp(-logits / best_T))
        best_w = best_w / best_T
        best_b = best_b / best_T
    except Exception:
        scaled_probs = head.predict_proba(real_val_X)  # fallback: dùng xác suất gốc

    # ---------- Bước 8 · Hiệu chuẩn ngưỡng quyết định trên val thật ----------
    try:
        calibration = calibrate_decision_threshold(real_val_y, scaled_probs, real_val_slices, max_day_fpr=0.05)
        threshold = float(calibration["threshold"])
    except Exception:
        threshold = 0.5

    return {"w": best_w, "b": float(best_b), "threshold": threshold}
