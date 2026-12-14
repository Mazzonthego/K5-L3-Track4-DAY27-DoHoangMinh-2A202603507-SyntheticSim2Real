# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603507
- **Họ và tên:** Đỗ Hoàng Minh
- **Lớp (L3/L4):** L3

> **Bài toán.** Detector `det-v1` của robot giao hàng bắt tốt vật cản ban ngày (Recall > 90 %), nhưng kém ở **đêm mưa** — ca hiếm, Recall chỉ còn khoảng 20–45 %. Dữ liệu thật cho ca hiếm thì quá đắt. Đề bài cho 2 nguồn thay thế, mỗi nguồn kèm 1 rủi ro:

| Nguồn dữ liệu | Lợi | Rủi ro |
|---|---|---|
| `gen_pool` — 640 mẫu đêm mưa do AI sinh | Nhiều, rẻ | Nhãn ảo giác (vẽ thiếu vật / lệch hộp / vẽ thừa vật), mẫu trùng lặp, lẫn mẫu từ tập kiểm định |
| `sim_pool` — 420 mẫu từ 3D Simulator | Nhãn chuẩn tuyệt đối | Đặc trưng lệch thang đo, thiếu hiện tượng rớt tín hiệu cảm biến dưới mưa (khoảng cách Sim-to-Real) |

> Nhiệm vụ: **lọc** 2 nguồn trên, rồi **trộn cùng ngân sách huấn luyện** (tổng trọng số luôn bằng số mẫu thật) để tạo `det-v2` bàn giao Buổi 13. Toàn bộ số liệu dưới đây đo trên gói dữ liệu sinh riêng từ MSHV `2A202603507` bằng `python run.py all`.

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ **tăng ảo** so với chia theo cảnh. Hai khung liền kề của cùng cảnh video gần giống hệt nhau: một khung ở train, khung kế tiếp ở val thì model "đã từng thấy" bối cảnh đó nên đoán đúng dễ hơn. Dự đoán độ chênh khoảng **+10 đến +30 điểm phần trăm**. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa chỉ cải thiện rất ít hoặc không bền, vì nhãn ảo giác (thiếu vật, lệch hộp, thừa vật) dạy model quy tắc sai. Ban ngày, báo động giả tăng làm Precision/F1 tụt. Kết luận của tôi lúc đó: lợi ít, rủi ro cao. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | **Không.** 360 lượt đó chỉ lặp lại 24 mẫu cũ, không có thông tin mới. Theo công thức ESS = (Σw)²/Σ(w²), dự đoán ESS chỉ còn khoảng **200–350**, bị chặn bởi số mẫu hiếm gốc. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê log thật (Targeted DR) tốt hơn rõ rệt: nó đưa đặc trưng sim về đúng thang đo và đúng tỷ lệ rớt tín hiệu của thực tế, trong khi nhiễu rộng phá cấu trúc đặc trưng. Dự đoán Targeted DR tăng Recall đêm mưa **+30–50 điểm %** so với sim chưa hiệu chỉnh; wide DR có khi kém hơn cả không dùng sim. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | **`day_clear_f1` trên tập kiểm định thật** sẽ tụt quá ngưỡng 4 điểm %: Recall ban ngày có thể còn giữ nhưng Precision giảm kéo F1 xuống. Nếu α cao hơn nữa, Recall ban ngày cũng giảm (model quên phân phối thật). |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

**Vấn đề:** tập val đang được chia ngẫu nhiên **theo từng khung hình** (cách làm của nhóm trước). Vì hai khung liền kề của cùng cảnh video gần giống hệt nhau, khung ở val có "bản sao" nằm ngay trong tập train. Chia vậy làm điểm kiểm định sai lệch bao nhiêu?

Kết quả (`results/cp1_audit.json`):

| Cách chia val | Recall `day_clear` | Recall `night_rain` | `macro_recall` |
|---|---|---|---|
| Đúng theo cảnh (`honest_split`) | 0.9722 | 0.5667 | 0.8681 |
| Sai theo khung (`leaky_split`) | 0.9444 | 0.8636 | 0.9090 |

- Độ thổi phồng `optimism_gap` = 0.8636 − 0.5667 = **+0.2970 (+29,70 điểm phần trăm)**.
- Kiểm tra rò rỉ: bản leaky có **216 `scene_id` trùng** giữa train và val, **432/432 khung val đều rò rỉ** (`leaked_val_ratio` = 1.0). Bản honest không có cảnh nào trùng. Chia lại bằng `group_scene_split` (seed 42) cũng cho `shared_scene_count` = 0 — không xẻ đôi cảnh nào.
- Vì sao điểm tổng che giấu sự cố: recall `overall` = 0.8922 trông cao vì 360/612 mẫu val là `day_clear` (recall 0.9722) — nhóm đông mẫu che nhóm ít mẫu. Trên thực tế vận hành đêm mưa, model chỉ bắt được ~57 % vật thể (đối chiếu `results/fig_cp1_slices.png`).

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

**Vấn đề:** `gen_pool` rẻ và nhiều nhưng lẫn 3 loại nhãn lỗi do AI sinh ra (vẽ thiếu vật — verifier không tìm thấy vật; vẽ lệch hộp — IoU giữa hộp prompt và hộp verifier thấp; vẽ thừa vật không nhãn — ghost), cộng thêm mẫu trùng lặp và mẫu trích từ tập kiểm định thật. Trộn cả lô vào huấn luyện nghĩa là dạy model nhãn sai.

Phễu lọc 4 tầng (số liệu từ `results/cp2_label_trust.json` và `results/cp3_curation.json`):

| Tầng | Việc | Kết quả |
|---|---|---|
| 1 | Đếm tổng | **640** mẫu |
| 2 | Lọc nhãn lỗi bằng detector độc lập (min_iou 0.60, min_score 0.55) | Loại **206**: thiếu vật 68, lệch hộp 68, vật ma 70 → còn **434** (67,81 %) |
| 3 | Khử rò rỉ val **trước**, rồi khử trùng lặp (cosine ≥ 0.95) | Loại **120**: rò rỉ val 23, trùng lặp 97 → còn **314** |
| 4 | Chọn theo ngân sách: mẫu bất định nhất của v1 (p ≈ 0.5), mỗi lớp tối thiểu 40 % | Giữ **140** mẫu gần biên quyết định nhất |

Chất lượng cổng lọc, đo trên 60 mẫu do người kiểm tay:

- Giữ 42/60 mẫu, **cả 42 đều sạch** (`clean_precision_kept` = 1.0, `residual_noise_rate` = 0.0).
- 18 mẫu bẩn trong tập kiểm tay **bị loại hết** (`dirty_rejection_recall` = 1.0).

Cỡ mẫu hiệu dụng `ESS` khi nhân bản 24 khung đêm mưa ×15:

| Đại lượng | Giá trị | Ý nghĩa |
|---|---|---|
| Lượt danh nghĩa | 852 (516 mẫu train thật, 24 khung đêm mưa ×15) | Con số model "nhìn thấy" |
| `ESS` nếu 852 mẫu mới độc lập | 852.0 | Mức đối chứng |
| `ESS` thực tế | **215.27 (~25,3 %)** | 360 lượt lặp lại chỉ tương đương ~215 mẫu độc lập |

Kết luận: oversample giúp ca hiếm xuất hiện nhiều hơn khi huấn luyện, nhưng không tạo thông tin mới — không thay được dữ liệu thật đa dạng.

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

**Vấn đề:** `sim_pool` có nhãn chuẩn nhưng đặc trưng "sạch" hơn thực tế: thang đo lệch và không có hiện tượng rớt tín hiệu cảm biến dưới mưa. Đề bài hỏi: đo khoảng cách từ **log đêm mưa thật chưa gán nhãn** (không tốn chi phí gán nhãn) rồi hiệu chỉnh sim theo đúng thống kê đó, có tốt hơn việc thêm nhiễu đại trà không?

Đo được gì (`results/cp4_sim_adapt.json`):

- Làm sạch trước khi đo: 420 mẫu → loại 9 khung chứa NaN/Inf + 4 khung gai |x| > 20 → còn **407 mẫu**.
- Tỷ lệ rớt tín hiệu từ log thật: `dropout_p` = **0.1808 (18,08 % phần tử)**.
- Khoảng cách thang đo hai miền: `mean_l2_gap` = **8.588**.

So sánh 4 cấu hình:

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày | macro_recall |
|---|---|---|---|---|
| `real_only` — không dùng sim | 0.5667 | 0.9722 | 0.9749 | 0.8681 |
| `raw_sim` — trộn sim chưa hiệu chỉnh | 0.5667 (không tăng) | **0.4889** | **0.5623** | 0.7097 |
| `wide_dr` — nhiễu rộng (rớt 78 %, ±340 %) | 0.7333 | 0.9444 | 0.9497 | 0.8861 |
| `targeted_dr` — nhiễu khớp thống kê log thật | **0.9833** (+41,7 điểm % so với raw_sim) | 0.9333 | 0.9412 | **0.9625** |

Giải thích từng cấu hình:

- `raw_sim` hại cả hai phía: thang đo lệch (gap ≈ 8.6) nên model học trên phân phối không khớp thực tế — đêm mưa không tăng, ban ngày F1 tụt từ 0.9749 xuống 0.5623.
- `wide_dr` có giúp (0.7333) nhưng mức nhiễu xa thực tế: rớt thật chỉ 18,08 %, không phải 78 %.
- `targeted_dr` đạt cao nhất vì dữ liệu sim được đưa về đúng trung bình/độ lệch từng kênh của log thật **và** mô phỏng đúng tỷ lệ rớt 18,08 % — vượt cả hai ngưỡng chấm (≥ +25 điểm % và Recall ≥ 68 %).

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

**Vấn đề:** kho tổng hợp đã sạch (314 gen + 407 sim DR). Trộn bao nhiêu % vào train thật mà **không làm F1/Recall ban ngày tụt quá 4 điểm %** (`max_day_drop` = 4,0 %)? Sau đó hiệu chỉnh ngưỡng quyết định và kiểm tra độ hiệu chuẩn (ECE).

Lưới α (`cp5_mixing.json`):

| α | Recall đêm mưa | F1 ban ngày | Kết luận |
|---|---|---|---|
| 0.00 (v1) | 0.5667 | 0.9749 | baseline |
| 0.10 | 0.9000 | 0.9474 | hợp lệ |
| 0.20 | 0.9667 | 0.9444 | hợp lệ |
| **0.30** | **0.9833** | 0.9415 | **chọn: Recall đêm mưa cao nhất trong nhóm hợp lệ** |
| 0.45 | 0.9833 | 0.9248 | loại — F1 tụt quá 4 điểm % |
| 0.65 | 0.9833 | 0.8975 | loại — F1 tụt quá 4 điểm % |
| 0.85 | 1.0000 | 0.8462 | loại — F1 tụt 12,9 điểm % dù Recall đêm mưa = 1.0 |

- **`α*` = 0.30.** F1 ban ngày tối thiểu cho phép = 0.9349 (baseline 0.9749 − 0.04); [0.45, 0.65, 0.85] đều vi phạm.
- α = 0.85 là ví dụ rõ nhất về quên nhóm cũ: Recall đêm mưa cao nhất bảng (1.0) nhưng F1 ban ngày còn 0.8462 và Recall ban ngày còn 0.8556.
- Ngưỡng sau hiệu chuẩn `calibrated_threshold` = **0.60** — FPR ban ngày = 0.05 (đúng ràng buộc ≤ 0.05), F1 đêm mưa 0.9833. `ECE` = **0.0430**.

So sánh cùng ngân sách (Recall đêm mưa / F1 ban ngày, trên val thật, từ `results/cp5_mixing.json`):

| Ứng viên | Recall đêm mưa | F1 ban ngày |
|---|---|---|
| `v1` (α = 0) | 0.5667 | 0.9749 |
| Trộn bừa chưa lọc (α = 0.30) | **0.4833** — tệ hơn cả không trộn | 0.7155 |
| Oversample ×15 | 0.8500 | 0.9721 |
| **`det-v2` (đã lọc + Targeted DR, α* = 0.30)** | **0.9833** | 0.9415 |

- `det-v2` ở dòng trên đo tại ngưỡng 0.5. Sau khi áp ngưỡng hiệu chuẩn 0.60, `candidate_v2.json` ghi: đêm mưa P/R/F1 = 0.9833/0.9833/0.9833; ban ngày P/R/F1 = 0.9480/0.9111/0.9292.
- Oversample ×15 tốt hơn trộn bừa nhưng vẫn thua `det-v2` — đúng cảnh báo ESS ở mục 3.
- **Bẫy test có lẫn ảnh sinh** (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`): tập test "bẫy" trộn 80 % mẫu tổng hợp — chính là dữ liệu model đã học. Recall trên nó tăng đều theo α (0.683 tại α=0 → 0.907 tại α=0.2 → 0.938 tại α=0.85). Nếu lấy nó làm thước đo phát hành, ta sẽ chọn α = 0.85 vì "điểm cao nhất", trong khi val thật cho thấy α = 0.85 phá F1 ban ngày (0.8462). Bài học: thước đo phát hành phải là dữ liệu thật chưa từng thấy, không phải dữ liệu cùng nguồn với tập huấn luyện.

Bốn lỗi cài sẵn đã tìm thấy:

| Lỗi | Vị trí | Sai gì | Hậu quả nếu không sửa |
|---|---|---|---|
| `B1` | `audit.py` · `optimism_gap` | Trả `honest − leaky` thay vì `leaky − honest` | Độ thổi phồng luôn âm: +0.2970 thành −0.2970, chẩn đoán ngược |
| `B2` | `label_trust.py` · `box_area` | Hai số âm nhân nhau ra diện tích dương (+600 cho hộp [30,50,10,20]) | Hộp lỗi lọt qua cổng "thiếu vật" |
| `B3` | `sim_adapt.py` · `channel_mean_std` | Gộp cả ma trận thành một mean/std duy nhất thay vì theo từng kênh | Chuẩn hoá sai thang đo từng kênh → Targeted DR mất tác dụng, test `R4.targeted_dr_gain` trượt |
| `B4` | `mixing.py` · `expected_calibration_error` | Trung bình đều qua các bin thay vì có trọng số `n_b/N` | Với 10 mẫu thử (9 bin tốt sai lệch 0.15, 1 bin lệch nặng 0.95): bản lỗi báo ECE = 0.55, đúng phải là 0.23 — sai 2,4 lần |

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

**Vấn đề:** 5 dự đoán ở CP0 đã được ghi **trước** khi chạy thí nghiệm. Đối chiếu với số liệu đo được trên dữ liệu MSHV `2A202603507` — dự đoán sai cũng là dữ kiện, quan trọng là hiểu vì sao.

| # | Dự đoán | Số liệu đo được | Đúng/Sai |
|---|---|---|---|
| 1 | Recall đêm mưa tăng ảo khi chia theo khung (+10 đến +30 điểm %) | +29,70 điểm %; 100 % khung val rò rỉ | **Đúng** — nằm ở rìa trên của khoảng dự đoán |
| 2 | Trộn gen chưa lọc: lợi ít, hại ban ngày | Recall đêm mưa còn **giảm** (0.4833 vs 0.5667); F1 ban ngày tụt 25,9 điểm % (0.7155) | **Đúng, và tệ hơn dự đoán** |
| 3 | ESS khoảng 200–350, không bằng mẫu mới độc lập | ESS = 215.27 (~25,3 % của 852) | **Đúng** |
| 4 | Targeted DR hơn wide DR (+30–50 điểm %); wide DR có khi kém cả không dùng sim | Targeted DR +41,7 điểm % (0.5667 → 0.9833) — thuộc khoảng dự đoán; nhưng wide DR vẫn đạt 0.7333 > real_only 0.5667 | **Đúng phần chính, sai 1 chi tiết**: wide DR vẫn có lợi, chỉ kém xa Targeted DR |
| 5 | `day_clear_f1` là chỉ số cảnh báo quên nhóm cũ | Tại α = 0.85: F1 ban ngày tụt 12,9 điểm % (0.8462), Recall tụt 11,7 điểm % (0.8556) | **Đúng** |

Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`, dựa trên `candidate_v2.json` — đã kèm `weights`, `bias`, ngưỡng 0.60:

- Phát lại nhật ký vòng kín trên log thật mới; đo lại Recall đêm mưa và **FPR ban ngày**: ngưỡng 0.60 cho phép FPR tới 0.05, cao hơn mức của v1 (≈ 0.02 tại ngưỡng 0.5) — cần xác nhận mức báo động giả này chấp nhận được trong thực địa.
- Theo dõi riêng lát cắt `day_clear`: Recall của det-v2 (0.9111) thấp hơn v1 (0.9722). Nếu ban ngày là ưu tiên an toàn, cân nhắc α = 0.20.
- Kiểm thử hồi quy theo cả 4 lát cắt (`day_clear`, `day_occluded`, `night_clear`, `night_rain`) với ngưỡng phát hành; đo lại ECE trên dữ liệu mới (val cho 0.0430) để xác nhận hiệu chuẩn không trôi.
- Chạy shadow A/B `v1` vs `v2` song song; chỉ phát hành khi cổng phát hành của Buổi 13 đạt đủ các ngưỡng recall/precision/ECE.
