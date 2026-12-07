# Cờ Ca-rô AI — AlphaZero & Hybrid Alpha-Beta (PyTorch)

Dự án tự xây dựng AI chơi **Cờ Ca-rô (`9×9`, thắng 5 quân liên tiếp)** bằng **PyTorch** và **Pygame**, kết hợp kiến trúc **AlphaZero 2 người chơi (ResNet + MCTS)** với bộ phân tích chiến thuật & tìm kiếm **Alpha-Beta** cho 3 cấp độ khó (`easy`, `medium`, `hard`).

## Điểm nổi bật

- **Kiến trúc AlphaZero 2 người chơi (`ResNet + MCTS`):**
  - Mạng `CaroResNet` (3 khối Residual Block) nhận đầu vào 3 kênh theo góc nhìn người sắp đi (`[Quân mình, Quân địch, Nước vừa đánh gần nhất]`), xuất đồng thời xác suất từng ô (**Policy**) và cơ hội thắng trong `[-1, +1]` (**Value**).
  - Cây tìm kiếm `CaroMCTS` dùng công thức **PUCT**, đảo dấu Value qua từng tầng đối kháng và khoanh vùng ứng viên bán kính 2 ô quanh vùng chiến sự.
  - **Tăng cường dữ liệu 8 đối xứng:** Tự động xoay (0°/90°/180°/270°) và lật gương để nhân 8 lần dữ liệu từ mỗi ván tự chơi.
- **3 cấp độ khó khi đấu trực tiếp với người (`play_caro.py`):**
  - `easy`: MCTS + ResNet thuần.
  - `medium`: MCTS + ResNet pha trộn ưu tiên chiến thuật & phản xạ chặn/thắng tức thời.
  - `hard` *(mặc định)*: Tìm kiếm **Negamax + Alpha-Beta (sâu 4 nước)** kết hợp nhận diện mẫu hình chiến thuật (4 hở 2 đầu, 4 gãy `XX_XX`, 3 hở 2 đầu, nước đôi `4-3` / `3-3`) và đánh giá của ResNet.
- **Tùy chọn luật Ca-rô Việt Nam:** Có thể bật `BLOCK_TWO_ENDS = True` trong `caro/config.py` (chặn 2 đầu không tính thắng) hoặc đổi kích thước bàn cờ sang `11×11`, `15×15`.

## Cấu trúc thư mục

```text
caro-alphazero/
├── caro/
│   ├── __init__.py
│   ├── config.py        # Cấu hình bàn cờ, luật chơi, MCTS, Alpha-Beta và siêu tham số ResNet
│   ├── env.py           # Môi trường Cờ Ca-rô (X/O) hỗ trợ clone() nhanh và khoanh vùng ứng viên
│   ├── model.py         # Mạng Policy-Value ResNet (3 Residual Blocks)
│   ├── mcts.py          # Cây tìm kiếm MCTS 2 người chơi đối kháng (PUCT + đảo dấu Value)
│   ├── tactics.py       # Nhận diện mẫu hình chiến thuật và tìm kiếm Alpha-Beta kết hợp ResNet
│   ├── train_caro.py    # Vòng lặp tự chơi đối kháng (Self-Play) + nhân 8 đối xứng + log CSV
│   └── play_caro.py     # Giao diện Pygame đánh trực tiếp Người vs AI (3 cấp độ khó)
├── checkpoints/
│   └── caro_alphazero.pth  # Trọng số mô hình ResNet đã huấn luyện sẵn
├── logs/                # Thư mục lưu tệp log huấn luyện (.csv)
└── requirements.txt     # Thư viện cần thiết
```

## Cài đặt môi trường

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Cách sử dụng

### 1. Đánh Cờ Ca-rô trực tiếp với AI (click chuột, nhấn `R` để chơi lại)
```powershell
python -m caro.play_caro
```
- Chọn độ khó (`easy` / `medium` / `hard`):
  ```powershell
  python -m caro.play_caro --level hard --depth 4
  ```
- Cầm quân **O** đi sau:
  ```powershell
  python -m caro.play_caro --human O --level hard
  ```

### 2. Huấn luyện tự chơi AlphaZero
- Tiếp tục huấn luyện từ checkpoint hiện có:
  ```powershell
  python -m caro.train_caro
  ```
- Huấn luyện mô hình mới từ đầu:
  ```powershell
  python -m caro.train_caro --new --sims 120 --max-games 300
  ```
