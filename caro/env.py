"""Môi trường bàn cờ Ca-rô 2 người chơi (X và O) hỗ trợ clone nhanh cho MCTS."""

import numpy as np

from caro import config

# 4 trục kiểm tra thắng: Ngang, Dọc, Chéo chính, Chéo phụ
DIRECTIONS = [(0, 1), (1, 0), (1, 1), (1, -1)]


class CaroEnv:
    """Bàn cờ Ca-rô N x N (1 = X, -1 = O, 0 = ô trống)."""

    def __init__(
        self,
        board_size: int = config.BOARD_SIZE,
        win_length: int = config.WIN_LENGTH,
        block_two_ends: bool = config.BLOCK_TWO_ENDS,
    ) -> None:
        self.board_size = board_size
        self.win_length = win_length
        self.block_two_ends = block_two_ends
        self.num_actions = board_size * board_size

        self.board = np.zeros((board_size, board_size), dtype=np.int8)
        self.current_player = 1  # X đi trước (1), O đi sau (-1)
        self.last_move: int | None = None
        self.move_count = 0
        self.done = False
        self.winner = 0  # 1 (X thắng), -1 (O thắng), 0 (hòa hoặc chưa kết thúc)

    def reset(self) -> None:
        """Đặt lại bàn cờ trống cho ván mới."""
        self.board.fill(0)
        self.current_player = 1
        self.last_move = None
        self.move_count = 0
        self.done = False
        self.winner = 0

    def clone(self) -> "CaroEnv":
        """Tạo bản sao độc lập nhanh của bàn cờ hiện tại để MCTS mô phỏng."""
        cloned = CaroEnv(
            board_size=self.board_size,
            win_length=self.win_length,
            block_two_ends=self.block_two_ends,
        )
        cloned.board = self.board.copy()
        cloned.current_player = self.current_player
        cloned.last_move = self.last_move
        cloned.move_count = self.move_count
        cloned.done = self.done
        cloned.winner = self.winner
        return cloned

    def get_valid_mask(self) -> np.ndarray:
        """Trả về mảng bool độ dài N*N đánh dấu toàn bộ các ô trống hợp lệ."""
        return (self.board.reshape(-1) == 0)

    def get_candidate_mask(self, radius: int = config.CANDIDATE_RADIUS) -> np.ndarray:
        """Khoanh vùng các ô trống tiềm năng trong bán kính `radius` quanh các quân đã đánh.

        Giúp MCTS tập trung mô phỏng vào vùng chiến sự (~12-20 ô) thay vì dàn trải cả 81 ô.
        """
        n = self.board_size
        if self.move_count == 0:
            # Nước đầu tiên: chỉ mở vùng trung tâm 3x3 quanh tâm bàn cờ
            mask_2d = np.zeros((n, n), dtype=bool)
            mid = n // 2
            r0, r1 = max(0, mid - 1), min(n, mid + 2)
            mask_2d[r0:r1, r0:r1] = True
            return mask_2d.reshape(-1)

        occupied = np.argwhere(self.board != 0)
        mask_2d = np.zeros((n, n), dtype=bool)
        for r, c in occupied:
            r0, r1 = max(0, int(r) - radius), min(n, int(r) + radius + 1)
            c0, c1 = max(0, int(c) - radius), min(n, int(c) + radius + 1)
            mask_2d[r0:r1, c0:c1] = True

        # Loại bỏ các ô đã có quân
        mask_2d &= self.board == 0
        flat = mask_2d.reshape(-1)
        if not np.any(flat):
            return self.get_valid_mask()
        return flat

    def get_canonical_observation(self) -> np.ndarray:
        """Tạo tensor 3 kênh (3, N, N) theo góc nhìn của người chuẩn bị đi (canonical form).

        - Kênh 0: Các quân của người chuẩn bị đi (1.0).
        - Kênh 1: Các quân của đối thủ (1.0).
        - Kênh 2: Vị trí nước đối thủ vừa đánh gần nhất (1.0).
        """
        obs = np.zeros(
            (config.IN_CHANNELS, self.board_size, self.board_size), dtype=np.float32
        )
        obs[0] = (self.board == self.current_player).astype(np.float32)
        obs[1] = (self.board == -self.current_player).astype(np.float32)
        if self.last_move is not None:
            r, c = divmod(self.last_move, self.board_size)
            obs[2, r, c] = 1.0
        return obs

    def step(self, action: int) -> tuple[bool, int]:
        """Đặt quân của người chơi hiện tại vào ô `action` và kiểm tra thắng/hòa.

        Args:
            action: Chỉ số ô trên bàn cờ phẳng (r * board_size + c).

        Returns:
            Bộ (done, winner):
                - done: True nếu ván cờ kết thúc (thắng hoặc hòa).
                - winner: 1 nếu X thắng, -1 nếu O thắng, 0 nếu hòa/chưa xong.
        """
        if self.done:
            return True, self.winner

        r, c = divmod(action, self.board_size)
        if self.board[r, c] != 0:
            raise ValueError(f"Ô ({r}, {c}) đã có quân, không thể đánh đè.")

        player = self.current_player
        self.board[r, c] = player
        self.last_move = action
        self.move_count += 1

        if self._check_win(r, c, player):
            self.done = True
            self.winner = player
        elif self.move_count >= self.num_actions:
            self.done = True
            self.winner = 0

        # Đổi lượt sang đối thủ
        self.current_player = -player
        return self.done, self.winner

    def _check_win(self, row: int, col: int, player: int) -> bool:
        """Kiểm tra nước vừa đánh tại (row, col) có tạo thành chuỗi thắng hay không."""
        n = self.board_size
        opponent = -player

        for dr, dc in DIRECTIONS:
            count = 1

            # Đếm về phía dương của trục
            r, c = row + dr, col + dc
            while 0 <= r < n and 0 <= c < n and self.board[r, c] == player:
                count += 1
                r += dr
                c += dc
            pos_blocked = 0 <= r < n and 0 <= c < n and self.board[r, c] == opponent

            # Đếm về phía âm của trục
            r, c = row - dr, col - dc
            while 0 <= r < n and 0 <= c < n and self.board[r, c] == player:
                count += 1
                r -= dr
                c -= dc
            neg_blocked = 0 <= r < n and 0 <= c < n and self.board[r, c] == opponent

            if count >= self.win_length:
                # Nếu bật luật Ca-rô Việt Nam: đúng 5 quân bị chặn cả 2 đầu sẽ không tính thắng
                if self.block_two_ends and count == self.win_length and pos_blocked and neg_blocked:
                    continue
                return True

        return False

