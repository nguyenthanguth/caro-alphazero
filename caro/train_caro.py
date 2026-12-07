"""Vòng lặp tự chơi đối kháng (Self-Play) và huấn luyện AI Cờ Ca-rô bằng AlphaZero."""

import argparse
from collections import deque
import csv
from datetime import datetime
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from caro import config
from caro.env import CaroEnv
from caro.mcts import CaroMCTS
from caro.model import CaroResNet


class CaroLogger:
    """Ghi log tiến trình huấn luyện Cờ Ca-rô vào tệp CSV trong thư mục logs/."""

    FIELDNAMES = [
        "timestamp",
        "game",
        "winner",
        "moves",
        "buffer_size",
        "policy_loss",
        "value_loss",
    ]

    def __init__(self, log_dir: str = config.LOG_DIR) -> None:
        os.makedirs(log_dir, exist_ok=True)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = os.path.join(log_dir, f"caro_train_{run_id}.csv")
        self._file = open(self.file_path, mode="w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()
        self._file.flush()

    def log(self, row: dict) -> None:
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


def _augment_symmetries(
    obs: np.ndarray, pi: np.ndarray, value: float, board_size: int
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Nhân 8 lần dữ liệu học bằng 4 phép xoay (0/90/180/270 độ) kết hợp lật gương ngang."""
    pi_2d = pi.reshape(board_size, board_size)
    augmented: list[tuple[np.ndarray, np.ndarray, float]] = []

    for k in range(4):
        rot_obs = np.rot90(obs, k=k, axes=(1, 2)).copy()
        rot_pi = np.rot90(pi_2d, k=k).copy()
        augmented.append((rot_obs, rot_pi.reshape(-1), value))

        flip_obs = np.flip(rot_obs, axis=2).copy()
        flip_pi = np.fliplr(rot_pi).copy()
        augmented.append((flip_obs, flip_pi.reshape(-1), value))

    return augmented


def _self_play_game(
    env: CaroEnv, mcts: CaroMCTS
) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], dict]:
    """Chạy một ván tự chơi (AI tự đấu với chính mình) và sinh dữ liệu huấn luyện 8 đối xứng."""
    env.reset()
    history: list[tuple[np.ndarray, np.ndarray, int]] = []

    while not env.done:
        obs = env.get_canonical_observation()
        player = env.current_player
        pi, _ = mcts.search(env, add_noise=True)

        # Các nước khai cuộc lấy mẫu theo xác suất để đa dạng thế trận, về sau đánh tối ưu
        if env.move_count < config.TEMP_THRESHOLD_MOVES:
            action = int(np.random.choice(env.num_actions, p=pi))
        else:
            action = int(np.argmax(pi))

        history.append((obs, pi, player))
        env.step(action)

    # Gán nhãn kết quả cuối cùng (+1 cho bên thắng, -1 cho bên thua, 0 nếu hòa) và nhân 8 đối xứng
    samples: list[tuple[np.ndarray, np.ndarray, float]] = []
    for obs, pi, player in history:
        if env.winner == 0:
            z = 0.0
        else:
            z = 1.0 if player == env.winner else -1.0
        samples.extend(_augment_symmetries(obs, pi, z, env.board_size))

    winner_str = "X" if env.winner == 1 else ("O" if env.winner == -1 else "Draw")
    return samples, {"winner": winner_str, "moves": env.move_count}


def _train_network(
    model: CaroResNet,
    optimizer: optim.Optimizer,
    replay_buffer: deque,
) -> tuple[float, float]:
    """Cập nhật trọng số mạng ResNet bằng tổng Policy Cross-Entropy Loss và Value MSE Loss."""
    if len(replay_buffer) < config.MIN_BUFFER_BEFORE_TRAIN:
        return 0.0, 0.0

    model.train()
    total_p_loss = 0.0
    total_v_loss = 0.0

    for _ in range(config.TRAIN_STEPS_PER_GAME):
        batch = random.sample(replay_buffer, config.BATCH_SIZE)
        obs_b, pi_b, z_b = zip(*batch)

        obs_t = torch.tensor(np.array(obs_b), dtype=torch.float32, device=config.DEVICE)
        pi_t = torch.tensor(np.array(pi_b), dtype=torch.float32, device=config.DEVICE)
        z_t = torch.tensor(np.array(z_b), dtype=torch.float32, device=config.DEVICE)

        logits, pred_values = model(obs_t)
        log_probs = F.log_softmax(logits, dim=-1)

        policy_loss = -(pi_t * log_probs).sum(dim=-1).mean()
        value_loss = F.mse_loss(pred_values, z_t)
        loss = policy_loss + value_loss

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
        optimizer.step()

        total_p_loss += float(policy_loss.item())
        total_v_loss += float(value_loss.item())

    return (
        total_p_loss / config.TRAIN_STEPS_PER_GAME,
        total_v_loss / config.TRAIN_STEPS_PER_GAME,
    )


def train_caro(
    new_model: bool = False,
    max_games: int | None = None,
    num_simulations: int = config.NUM_SIMULATIONS,
) -> None:
    """Chạy vòng lặp tự chơi và huấn luyện AI Cờ Ca-rô theo chuẩn AlphaZero."""
    model = CaroResNet(board_size=config.BOARD_SIZE).to(config.DEVICE)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    if new_model:
        print("Bắt đầu huấn luyện mô hình Cờ Ca-rô AlphaZero mới từ đầu (--new).")
    elif model.load():
        print(
            f"Đã nạp mô hình từ '{config.CHECKPOINT_DIR}/{config.MODEL_FILENAME}' "
            "để tiếp tục huấn luyện."
        )
    else:
        print("Chưa tìm thấy checkpoint Cờ Ca-rô cũ, bắt đầu huấn luyện mới.")

    env = CaroEnv(board_size=config.BOARD_SIZE)
    mcts = CaroMCTS(model=model, num_simulations=num_simulations)
    replay_buffer: deque = deque(maxlen=config.REPLAY_BUFFER_SIZE)
    logger = CaroLogger()

    print(
        f"Thiết bị: {config.DEVICE} | Bàn cờ: {config.BOARD_SIZE}x{config.BOARD_SIZE} "
        f"(thắng {config.WIN_LENGTH} quân) | MCTS sims/nước: {num_simulations}"
    )
    print(f"Đang ghi log tiến trình Cờ Ca-rô tại: {logger.file_path}")

    game_count = 0
    x_wins = 0
    o_wins = 0
    draws = 0

    try:
        while True:
            game_count += 1

            # 1. Tự chơi đối kháng ở chế độ eval
            model.eval()
            samples, info = _self_play_game(env, mcts)
            replay_buffer.extend(samples)

            # 2. Huấn luyện mạng ResNet từ dữ liệu tự chơi (đã nhân 8 đối xứng)
            p_loss, v_loss = _train_network(model, optimizer, replay_buffer)

            if info["winner"] == "X":
                x_wins += 1
            elif info["winner"] == "O":
                o_wins += 1
            else:
                draws += 1

            if game_count % config.SAVE_EVERY_GAMES == 0:
                saved = model.save()
                print(f"Đã lưu checkpoint định kỳ tại {saved}")

            logger.log(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "game": game_count,
                    "winner": info["winner"],
                    "moves": info["moves"],
                    "buffer_size": len(replay_buffer),
                    "policy_loss": f"{p_loss:.4f}",
                    "value_loss": f"{v_loss:.4f}",
                }
            )

            print(
                f"Game {game_count} | Winner: {info['winner']:<4} | Moves: {info['moves']:>2} | "
                f"X/O/D: {x_wins}/{o_wins}/{draws} | Buffer: {len(replay_buffer)} | "
                f"PLoss: {p_loss:.3f} | VLoss: {v_loss:.3f}"
            )

            if max_games is not None and game_count >= max_games:
                saved = model.save()
                print(
                    f"\nĐã hoàn thành {game_count} ván tự chơi Cờ Ca-rô. "
                    f"Mô hình đã lưu tại: {saved}"
                )
                break
    except (KeyboardInterrupt, SystemExit):
        saved = model.save()
        print(
            f"\nĐã dừng huấn luyện. Mô hình đã lưu tại: {saved} | Log: {logger.file_path}"
        )
    finally:
        logger.close()


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho chương trình huấn luyện Cờ Ca-rô."""
    parser = argparse.ArgumentParser(
        description="Huấn luyện AI chơi Cờ Ca-rô bằng AlphaZero (ResNet + MCTS)."
    )
    parser.add_argument(
        "--new",
        action="store_true",
        help="Bỏ qua checkpoint cũ và huấn luyện mô hình mới từ đầu.",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Giới hạn số ván tự chơi rồi tự dừng.",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=config.NUM_SIMULATIONS,
        help="Số lượt mô phỏng MCTS mỗi nước đi khi huấn luyện.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_caro(
        new_model=args.new,
        max_games=args.max_games,
        num_simulations=args.sims,
    )

