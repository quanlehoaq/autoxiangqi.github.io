# Kỳ Đạo AI — Cờ Tướng Tự Học (Xiangqi Self-Learning AI)

Trang web đánh **Cờ Tướng (Xiangqi)** tích hợp AI tự học **Alpha-Beta + TD-Leaf(λ) Reinforcement Learning & Self-Play**.

## Tính năng chính
- **Luật Cờ Tướng chuẩn**: Tướng đối mặt (Flying General), cản chân Mã, cản mắt Tượng & cấm qua sông, Pháo nhảy ngòi, Tốt qua sông, Chiếu / Chiếu bí / Hết nước đi.
- **Hệ thống 6 cấp độ Bot tùy chọn**: từ **Cấp 1 · Tập sự (~800 Elo)** đến **Cấp 6 · Đại sư (~2200 Elo)** với độ sâu tìm kiếm, sách khai cuộc, giới hạn Quiescence, nhiễu đánh giá và tỷ lệ đi lỗi riêng biệt (kèm tùy chỉnh độ sâu độc lập 1–5).
- **Bot AI tự học & thăng cấp**:
  - Thuật toán **Iterative Deepening Alpha-Beta**, **Transposition Table**, **Quiescence Search**, **MVV-LVA**, **Killer & History Heuristic**.
  - **TD-Leaf(λ)**: tự điều chỉnh giá trị quân cờ, bảng vị trí (PST Heatmap), trọng số chiến thuật và **Sách khai cuộc tự nhớ**.
  - **Phòng Tự Học (Self-Play)**: cho Bot tự đấu với chính mình, đấu kiểm định (Arena) để tăng **Elo**, **XP** và lên cấp (Cấp 1 Tập sự → Cấp 10 Độc cô cầu bại).
  - **Tự học từ ván đấu với người chơi** sau mỗi ván hoàn thành.
- **Chạy kép (Dual-Mode)**:
  - **Static / GitHub Pages**: tự động chạy hoàn toàn trên trình duyệt qua `static/local-ai.js` (lưu não AI vào `localStorage`).
  - **Python Server**: chạy `python server.py` để dùng backend Python + NumPy và lưu não AI vào `models/bot_brain.json`.

## Chạy trên máy (Local Python Server)
```bash
pip install -r requirements.txt
python server.py
```
Mở trình duyệt tại `http://127.0.0.1:8080`.

## Chạy Test
```bash
python -m unittest discover -s tests -v
```
