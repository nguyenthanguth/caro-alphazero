"""Cấu hình tập trung cho trò chơi Cờ Ca-rô và mô hình AlphaZero (ResNet + MCTS)."""

try:
    import torch

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    DEVICE = "cpu"

# Thiết lập bàn cờ Ca-rô
BOARD_SIZE = 9  # Kích thước bàn cờ N x N (9x9 tối ưu tốc độ train CPU; có thể đổi sang 11 hoặc 15)
WIN_LENGTH = 5  # Số quân liên tiếp để chiến thắng
BLOCK_TWO_ENDS = False  # True nếu áp dụng luật Ca-rô Việt Nam (chặn 2 đầu không tính thắng)

# Thiết lập hiển thị Pygame (Người đấu AI)
CELL_SIZE = 60  # Kích thước mỗi ô (pixel)
BOARD_MARGIN = 40  # Lề xung quanh bàn cờ
TOP_BAR_HEIGHT = 56  # Thanh trạng thái phía trên

# Thiết lập cây tìm kiếm MCTS và độ khó khi đấu với người
CANDIDATE_RADIUS = 2  # Chỉ xét các ô trống trong bán kính 2 ô quanh quân đã đánh
NUM_SIMULATIONS = 120  # Số lượt mô phỏng MCTS mỗi nước khi tự chơi huấn luyện
PLAY_SIMULATIONS = 300  # Số lượt mô phỏng MCTS khi đấu chế độ medium/easy
DEFAULT_PLAY_LEVEL = "hard"  # Cấp độ mặc định khi đánh với người: easy | medium | hard
ALPHABETA_DEPTH = 4  # Độ sâu tìm kiếm Alpha-Beta cho chế độ hard (4-5 nước rất gắt)
ALPHABETA_TOP_K = 10  # Số nước ứng viên mạnh nhất xét ở mỗi tầng Alpha-Beta
RESNET_BLEND_WEIGHT = 0.25  # Trọng số pha trộn đánh giá của ResNet vào lá Alpha-Beta
C_PUCT = 1.5  # Hệ số cân bằng khai thác/khám phá trong công thức PUCT
DIRICHLET_ALPHA = 0.5  # Tham số nhiễu Dirichlet phù hợp với ~15-20 nhánh ứng viên
DIRICHLET_EPS = 0.25  # Tỉ lệ pha nhiễu Dirichlet tại nút gốc lúc tự chơi
TEMP_THRESHOLD_MOVES = 14  # Số nước khai cuộc lấy mẫu theo xác suất để đa dạng thế trận

# Kiến trúc mạng ResNet (Policy + Value)
IN_CHANNELS = 3  # [Quân người đang đi, Quân đối thủ, Nước vừa đánh gần nhất]
RES_CHANNELS = 64  # Số kênh trong các khối Residual Block
NUM_RES_BLOCKS = 3  # Số lượng Residual Block

# Siêu tham số huấn luyện
REPLAY_BUFFER_SIZE = 40_000  # Bộ đệm lưu mẫu tự chơi (đã nhân 8 đối xứng)
MIN_BUFFER_BEFORE_TRAIN = 2_500  # Gom đủ dữ liệu đa dạng (~15-20 ván) mới bắt đầu train
BATCH_SIZE = 128
TRAIN_STEPS_PER_GAME = 6  # Số bước cập nhật sau mỗi ván (an toàn sau khi đã qua ngưỡng khởi động)
SAVE_EVERY_GAMES = 20  # Tự động lưu checkpoint định kỳ sau mỗi N ván
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4  # Chuẩn hóa L2 theo chuẩn AlphaZero
MAX_GRAD_NORM = 1.0

# Đường dẫn lưu checkpoint và log
CHECKPOINT_DIR = "checkpoints"
MODEL_FILENAME = "caro_alphazero.pth"
LOG_DIR = "logs"

