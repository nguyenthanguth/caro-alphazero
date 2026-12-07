"""Kiến trúc mạng ResNet 2 đầu ra (Policy & Value) cho AI Cờ Ca-rô theo chuẩn AlphaZero."""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from caro import config


class ResidualBlock(nn.Module):
    """Khối Residual Block giúp mạng học sâu các mẫu hình quân cờ (nước 3, nước 4, chặn hai đầu)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class CaroResNet(nn.Module):
    """Mạng ResNet dự đoán xác suất từng ô cờ (Policy) và cơ hội thắng trong [-1, 1] (Value)."""

    def __init__(
        self,
        board_size: int = config.BOARD_SIZE,
        in_channels: int = config.IN_CHANNELS,
        channels: int = config.RES_CHANNELS,
        num_res_blocks: int = config.NUM_RES_BLOCKS,
    ) -> None:
        super().__init__()
        self.board_size = board_size
        self.num_actions = board_size * board_size

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )

        self.res_blocks = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(num_res_blocks)]
        )

        # Nhánh Policy: dự đoán logits cho toàn bộ N*N ô trên bàn cờ
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
        )
        self.policy_fc = nn.Linear(2 * self.num_actions, self.num_actions)

        # Nhánh Value: dự đoán kết quả ván cờ trong đoạn [-1, +1] theo góc nhìn người sắp đi
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
        )
        self.value_fc1 = nn.Linear(self.num_actions, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lan truyền xuôi trả về (policy_logits, value_in_minus1_to_1)."""
        x = self.res_blocks(self.stem(obs))

        p = self.policy_conv(x).flatten(1)
        policy_logits = self.policy_fc(p)

        v = self.value_conv(x).flatten(1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)

        return policy_logits, value

    @torch.no_grad()
    def predict(self, obs_np, valid_mask_np) -> tuple[list[float], float]:
        """Dự đoán nhanh (xác suất các ô hợp lệ, giá trị thế cờ) cho MCTS."""
        obs_t = torch.tensor(obs_np, dtype=torch.float32, device=config.DEVICE).unsqueeze(0)
        mask_t = torch.tensor(valid_mask_np, dtype=torch.bool, device=config.DEVICE).unsqueeze(0)

        logits, value = self.forward(obs_t)
        masked_logits = logits.masked_fill(~mask_t, -1e9)
        probs = F.softmax(masked_logits, dim=-1).squeeze(0).cpu().tolist()
        return probs, float(value.item())

    def save(self, file_name: str = config.MODEL_FILENAME) -> str:
        """Lưu trọng số mô hình Ca-rô vào thư mục checkpoints."""
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        file_path = os.path.join(config.CHECKPOINT_DIR, file_name)
        torch.save(self.state_dict(), file_path)
        return file_path

    def load(self, file_name: str = config.MODEL_FILENAME) -> bool:
        """Tải trọng số mô hình nếu tồn tại và khớp kích thước bàn cờ."""
        file_path = os.path.join(config.CHECKPOINT_DIR, file_name)
        if not os.path.exists(file_path):
            return False
        try:
            state_dict = torch.load(
                file_path, map_location=config.DEVICE, weights_only=True
            )
            self.load_state_dict(state_dict)
        except RuntimeError:
            print(
                f"Cảnh báo: Checkpoint '{file_path}' không khớp kích thước bàn cờ hiện tại "
                f"(BOARD_SIZE={self.board_size}). Sẽ huấn luyện mới."
            )
            return False
        return True

