"""Giao diện Pygame cho phép người chơi đánh Cờ Ca-rô trực tiếp với AI AlphaZero."""

import argparse

import numpy as np
import pygame

from caro import config
from caro.env import CaroEnv
from caro.mcts import CaroMCTS
from caro.model import CaroResNet
from caro.tactics import TacticalAlphaBetaAI


def _draw_board(
    screen: pygame.Surface,
    font: pygame.font.Font,
    env: CaroEnv,
    human_player: int,
    ai_win_prob: float,
    status_text: str,
) -> None:
    """Vẽ bàn cờ gỗ, quân X/O, đánh dấu nước vừa đi và thanh trạng thái."""
    n = env.board_size
    cell = config.CELL_SIZE
    margin = config.BOARD_MARGIN
    top = config.TOP_BAR_HEIGHT

    screen.fill((235, 200, 145))

    # Thanh trạng thái phía trên
    pygame.draw.rect(
        screen, (30, 34, 44), pygame.Rect(0, 0, screen.get_width(), top)
    )
    txt = font.render(status_text, True, (240, 240, 240))
    screen.blit(txt, (16, 15))

    eval_txt = font.render(f"AI Win%: {ai_win_prob * 100:.0f}%", True, (130, 220, 160))
    screen.blit(eval_txt, (screen.get_width() - eval_txt.get_width() - 16, 15))

    # Vẽ lưới bàn cờ
    grid_px = n * cell
    for i in range(n + 1):
        x = margin + i * cell
        y = top + margin + i * cell
        pygame.draw.line(
            screen, (70, 50, 30), (x, top + margin), (x, top + margin + grid_px), 2
        )
        pygame.draw.line(
            screen, (70, 50, 30), (margin, y), (margin + grid_px, y), 2
        )

    # Vẽ các quân X và O đã đánh
    for r in range(n):
        for c in range(n):
            val = env.board[r, c]
            if val == 0:
                continue

            cx = margin + c * cell + cell // 2
            cy = top + margin + r * cell + cell // 2
            idx = r * n + c

            # Tô nền nhẹ cho nước vừa đánh gần nhất
            if env.last_move == idx:
                pygame.draw.rect(
                    screen,
                    (255, 240, 150),
                    pygame.Rect(
                        margin + c * cell + 3,
                        top + margin + r * cell + 3,
                        cell - 6,
                        cell - 6,
                    ),
                )

            if val == 1:
                # Vẽ quân X (màu đỏ đậm)
                pad = cell // 4
                pygame.draw.line(
                    screen, (200, 40, 40), (cx - pad, cy - pad), (cx + pad, cy + pad), 4
                )
                pygame.draw.line(
                    screen, (200, 40, 40), (cx + pad, cy - pad), (cx - pad, cy + pad), 4
                )
            else:
                # Vẽ quân O (màu xanh dương đậm)
                pygame.draw.circle(screen, (30, 90, 210), (cx, cy), cell // 3, 4)

    pygame.display.flip()


def play_caro(
    human_side: str = "X",
    level: str = config.DEFAULT_PLAY_LEVEL,
    num_simulations: int = config.PLAY_SIMULATIONS,
    depth: int = config.ALPHABETA_DEPTH,
) -> None:
    """Khởi chạy cửa sổ Pygame để người chơi đấu Cờ Ca-rô trực tiếp với AI theo cấp độ chọn."""
    human_player = 1 if human_side.upper() == "X" else -1
    ai_player = -human_player

    model = CaroResNet(board_size=config.BOARD_SIZE).to(config.DEVICE)
    has_checkpoint = model.load()
    if has_checkpoint:
        print(f"Đã nạp mô hình ResNet từ '{config.CHECKPOINT_DIR}/{config.MODEL_FILENAME}'.")
    else:
        print("Chưa có checkpoint đã huấn luyện — AI vẫn có thể chơi mạnh ở chế độ 'hard'.")

    model.eval()
    env = CaroEnv(board_size=config.BOARD_SIZE)

    # Khởi tạo bộ não AI theo cấp độ khó
    mcts: CaroMCTS | None = None
    ab_ai: TacticalAlphaBetaAI | None = None
    if level == "easy":
        mcts = CaroMCTS(model=model, num_simulations=num_simulations, tactical_blend=0.0)
    elif level == "medium":
        mcts = CaroMCTS(model=model, num_simulations=num_simulations, tactical_blend=0.5)
    else:
        ab_ai = TacticalAlphaBetaAI(
            model=model if has_checkpoint else None,
            depth=depth,
        )

    pygame.init()
    board_px = config.BOARD_SIZE * config.CELL_SIZE + 2 * config.BOARD_MARGIN
    screen = pygame.display.set_mode((board_px, board_px + config.TOP_BAR_HEIGHT))
    pygame.display.set_caption(
        f"Cờ Ca-rô AI [{level.upper()}] ({config.BOARD_SIZE}x{config.BOARD_SIZE} - Thắng {config.WIN_LENGTH})"
    )
    font = pygame.font.SysFont("arial", 22)
    clock = pygame.time.Clock()

    ai_win_prob = 0.5

    def get_status() -> str:
        if env.done:
            if env.winner == 0:
                return "Hòa cờ! Nhấn R để chơi lại."
            win_str = "Bạn thắng!" if env.winner == human_player else "AI thắng!"
            return f"{win_str} Nhấn R để chơi lại."
        if env.current_player == human_player:
            side = "X" if human_player == 1 else "O"
            return f"Lượt bạn ({side}) [{level.upper()}] | R: Chơi lại"
        return f"AI [{level.upper()}] đang tính toán..."

    while True:
        _draw_board(screen, font, env, human_player, ai_win_prob, get_status())

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                env.reset()
                ai_win_prob = 0.5
                continue

            if (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and not env.done
                and env.current_player == human_player
            ):
                mx, my = event.pos
                col = (mx - config.BOARD_MARGIN) // config.CELL_SIZE
                row = (my - config.TOP_BAR_HEIGHT - config.BOARD_MARGIN) // config.CELL_SIZE
                if 0 <= row < env.board_size and 0 <= col < env.board_size:
                    if env.board[row, col] == 0:
                        env.step(row * env.board_size + col)

        # Lượt của AI: tính nước đi theo cấp độ đã chọn
        if not env.done and env.current_player == ai_player:
            _draw_board(screen, font, env, human_player, ai_win_prob, get_status())
            if ab_ai is not None:
                action, est_val = ab_ai.choose_move(env)
            else:
                assert mcts is not None
                pi, est_val = mcts.search(env, add_noise=False)
                action = int(np.argmax(pi))
            ai_win_prob = (est_val + 1.0) / 2.0
            env.step(action)

        clock.tick(30)


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho chế độ Người đấu AI Cờ Ca-rô."""
    parser = argparse.ArgumentParser(
        description="Đấu Cờ Ca-rô trực tiếp với AI (AlphaZero / Hybrid Alpha-Beta)."
    )
    parser.add_argument(
        "--human",
        choices=["X", "O", "x", "o"],
        default="X",
        help="Chọn quân của bạn: X (đi trước) hoặc O (đi sau).",
    )
    parser.add_argument(
        "--level",
        choices=["easy", "medium", "hard"],
        default=config.DEFAULT_PLAY_LEVEL,
        help="Độ khó AI: easy (MCTS thuần), medium (MCTS + chiến thuật), hard (Alpha-Beta + ResNet).",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=config.PLAY_SIMULATIONS,
        help="Số lượt mô phỏng MCTS mỗi nước (dùng cho mức easy/medium).",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=config.ALPHABETA_DEPTH,
        help="Độ sâu tìm kiếm Alpha-Beta cho mức hard (4 là mạnh, 5-6 cực khó).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    play_caro(
        human_side=args.human,
        level=args.level,
        num_simulations=args.sims,
        depth=args.depth,
    )

