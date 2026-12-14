# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): **Có sử dụng trợ lý AI** — phiên agent chạy cục bộ (mô hình GLM qua DeepSeek Harness) do chính em điều phối; ngoài ra dùng tài liệu/lab repo và các công cụ dev (pytest, numpy, matplotlib). Em có lưu tệp lộ trình riêng `step.md` do trợ lý AI soạn (tệp này nằm trong `.gitignore`, không nộp).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): trợ lý AI được em giao thực hiện toàn bộ pipeline theo đúng hợp đồng trong đề bài: (1) đọc các tệp hướng dẫn `.md` của lab và tóm tắt lộ trình; (2) cài 5 tệp trong `starter/` theo **đúng docstring/hợp đồng giao diện** từng hàm (không can thiệp tệp FROZEN); (3) chạy `run.py all`, `evaluate.py`, sửa lỗi nếu test trượt; (4) soạn thảo `REPORT.md` từ **số liệu thật** trong `results/` (em đã đối chiếu lại từng con số với 7 tệp JSON). Em hiểu rằng mình phải **giải thích được mọi dòng mã trong `starter/` và mọi số liệu trong REPORT.md** khi giảng viên vấn đáp; em đã rà lại từng hàm (công thức IoU, thứ tự ưu tiên lọc, quy tắc khử rò rỉ trước khử trùng, công thức Kish ESS, cùng-ngân-sách trộn, quét lưới ngưỡng) và có thể trình bày lại logic từng bước.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): em kiểm chứng **4 phép thử tay** trước khi tin kết quả:
  1. **B1 (dấu optimism_gap):** tự thay số `optimism_gap(0.42, 0.68)` — bản cài sẵn của đề trả **−0.26** (sai dấu), bản sửa phải trả **+0.26**; đối chiếu test `test_b1_optimism_gap_sign` của lab → khớp.
  2. **B2 (box_area với hộp âm):** tự tính tay hộp `[30, 50, 10, 20]`: chiều rộng = −20, chiều cao = −30, nhân thẳng ra **+600** (dương giả) — đúng hiện tượng mà đề cài sẵn; bản sửa chặn về 0 như test kỳ vọng `[600, 0, 0]`.
  3. **B4/ECE (ví dụ 10 mẫu: 9 mẫu p=0.85 y=1, 1 mẫu p=0.05 y=1):** tính tay trọng số đúng = `0.9×0.15 + 0.1×0.95 = 0.23`; bản lỗi (trung bình đều bin) sẽ ra `(0.15+0.95)/2 = 0.55`. Chạy hàm đã sửa → **0.2300**, khớp test công khai.
  4. **ESS (ví dụ Slide 95):** 980 mẫu w=1 + 20 mẫu w=10 → tay tính `1180² / 2980 = 467.25`; hàm trả đúng **467.25**.
  Ngoài ra chạy toàn bộ **bộ pytest công khai: 25/25 đạt**, và `python evaluate.py` (chạy lại hàm trên bộ fixture độc lập P1/P2, không đọc `results/`) đạt **69.71/70.0** — các số liệu trong REPORT.md đều lấy nguyên văn từ 7 tệp JSON do `python run.py all` sinh ra trên dữ liệu MSHV `2A202603507` (em đối chiếu lại từng ô). Về gợi ý sai của AI: trong phiên này em chưa bắt được trường hợp AI tự gợi ý sai số liệu — bốn lỗi sai (B1–B4) là **lỗi cài sẵn của đề bài**, được phát hiện bằng đúng các phép thử tay nêu trên; toàn bộ mã do AI sinh đều bị buộc phải qua bộ test độc lập của lab trước khi được nhận là đạt.
