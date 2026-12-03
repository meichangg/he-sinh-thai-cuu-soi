# Hành vi tập thể trong hệ Cỏ → Cừu → Sói

Mô phỏng dựa trên tác tử (Python + Mesa 3.3) trả lời câu hỏi: **trong hệ ba tầng Cỏ → Cừu → Sói, hành vi tập thể làm thay đổi số lượng và khả năng sống sót của các loài như thế nào?**

## Mô hình
- Bản đồ 20 × 20 dạng vòng.
- **Cỏ:** ban đầu xanh ~50%, bị ăn thì 15 bước sau mới mọc lại.
- **Cừu (90):** ăn cỏ; thấy Sói trong 2 ô thì bỏ ăn để chạy (4 hướng).
- **Sói (12):** đuổi Cừu trong bán kính 5 (8 hướng); cùng ô thì bắt với xác suất 90%.

Hai hành vi tập thể, ghép thành 4 trường hợp:
| | Sói săn một mình | Sói săn theo bầy |
|---|---|---|
| **Cừu chạy riêng lẻ** | TH1 (cơ sở) | TH3 |
| **Cừu chạy cả đàn** | TH2 | TH4 |

- *Cừu chạy cả đàn:* một con thấy Sói, báo động lan sang mọi Cừu cách nhau ≤ 2 ô.
- *Sói săn theo bầy:* Sói trong bán kính 4 cùng đuổi một con mồi và chia đều năng lượng.

## Chạy
```bash
pip install -r requirements.txt
python code_cuu_soi_dan.py
```
Giao diện có nút Run/Pause, Step, Reset, hai nút chọn chế độ Cừu/Sói và các thanh trượt tham số. Trên bản đồ, Cừu màu cam là Cừu đang chạy trốn.

## Kết quả (trung bình 10 lần chạy × 300 bước)
| Chỉ số | TH1 | TH2 | TH3 | TH4 |
|---|---|---|---|---|
| Cỏ xanh ở bước 300 | 210 | 61 | 10 | 8 |
| Cừu ở bước 300 | 59 | 116 | 129 | 135 |
| Cừu tuyệt chủng (/10) | 5 | 1 | 0 | 0 |
| Tổng số Cừu bị bắt | 218 | 124 | 18 | 15 |
| Đỉnh số Sói | 42 | 27 | 16 | 15 |
| Sói tuyệt chủng (/10) · bước TB | 9 · ~217 | 9 · ~170 | 10 · ~57 | 10 · ~49 |
