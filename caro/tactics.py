"""Bộ phân tích chiến thuật Cờ Ca-rô (mẫu hình 3/4/nước đôi) và tìm kiếm Alpha-Beta kết hợp ResNet."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from caro import config
from caro.env import DIRECTIONS, CaroEnv

if TYPE_CHECKING:
    from caro.model import CaroResNet

# Điểm trọng số cho các mẫu hình chiến thuật trên một trục
SCORE_WIN = 1_000_000.0
SCORE_OPEN_4 = 100_000.0  # 4 quân hở 2 đầu -> chắc chắn thắng nước sau
SCORE_DOUBLE_4 = 90_000.0  # Nước đôi 2 hàng 4 -> không thể chặn cả 2
SCORE_FOUR_THREE = 70_000.0  # Nước đôi 4-3 -> gần như chắc thắng
SCORE_DOUBLE_3 = 25_000.0  # Nước đôi 3-3 hở 2 đầu -> bẫy cực nguy hiểm
SCORE_HALF_4 = 8_000.0  # 4 bị chặn 1 đầu hoặc 4 gãy (XX_XX, XXX_X) -> ép đối thủ chặn
SCORE_OPEN_3 = 3_500.0  # 3 hở 2 đầu hoặc 3 gãy hở (XX_X)
SCORE_HALF_3 = 350.0  # 3 bị chặn 1 đầu
SCORE_OPEN_2 = 120.0  # 2 hở 2 đầu


def _extract_line_pattern(
    board: np.ndarray, row: int, col: int, dr: int, dc: int, player: int
) -> str:
    """Trích xuất chuỗi 9 ô quanh (row, col) theo trục (dr, dc) giả định đặt `player` ở giữa.

    Ký hiệu: '1' = quân của player, '0' = ô trống, '2' = quân địch hoặc ngoài biên.
    """
    n = board.shape[0]
    chars: list[str] = []
    for offset in range(-4, 5):
        if offset == 0:
            chars.append("1")
            continue
        r = row + offset * dr
        c = col + offset * dc
        if 0 <= r < n and 0 <= c < n:
            val = board[r, c]
            if val == player:
                chars.append("1")
            elif val == 0:
                chars.append("0")
            else:
                chars.append("2")
        else:
            chars.append("2")
    return "".join(chars)


def _score_line_pattern(line: str, block_two_ends: bool = False) -> tuple[float, str]:
    """Đánh giá mẫu hình trên một trục (chuỗi 9 ký tự) và trả về (điểm, loại mối đe dọa)."""
    # Kiểm tra thắng ngay (5 quân liên tiếp)
    if "11111" in line:
        if block_two_ends:
            # Nếu bật luật chặn 2 đầu: chuỗi đúng 5 quân bị chặn cả 2 đầu ('2111112') không thắng
            if "111111" in line or "011111" in line or "111110" in line:
                return SCORE_WIN, "win"
        else:
            return SCORE_WIN, "win"

    # 4 quân hở 2 đầu -> chắc thắng
    if "011110" in line:
        return SCORE_OPEN_4, "open4"

    # 4 quân bị chặn 1 đầu hoặc 4 gãy có 1 ô trống xen giữa (ép chặn ngay)
    if (
        "011112" in line
        or "211110" in line
        or "10111" in line
        or "11011" in line
        or "11101" in line
    ):
        return SCORE_HALF_4, "half4"

    # 3 quân hở 2 đầu hoặc 3 gãy hở 2 đầu (đe dọa tạo 4 hở 2 đầu nước sau)
    if (
        "001110" in line
        or "011100" in line
        or "010110" in line
        or "011010" in line
    ):
        return SCORE_OPEN_3, "open3"

    # 3 quân bị chặn 1 đầu
    if (
        "001112" in line
        or "211100" in line
        or "010112" in line
        or "211010" in line
        or "011012" in line
        or "210110" in line
        or "10011" in line
        or "11001" in line
    ):
        return SCORE_HALF_3, "half3"

    # 2 quân hở 2 đầu (tạo nền phát triển)
    if "001100" in line or "01010" in line or "00110" in line or "01100" in line:
        return SCORE_OPEN_2, "open2"

    return 0.0, "none"


def evaluate_move_for_player(env: CaroEnv, action: int, player: int) -> float:
    """Chấm điểm chiến thuật của nước đi `action` đối với người chơi `player`."""
    r, c = divmod(action, env.board_size)
    total = 0.0
    half4_count = 0
    open3_count = 0

    for dr, dc in DIRECTIONS:
        line = _extract_line_pattern(env.board, r, c, dr, dc, player)
        pts, kind = _score_line_pattern(line, block_two_ends=env.block_two_ends)
        total += pts
        if kind == "half4":
            half4_count += 1
        elif kind == "open3":
            open3_count += 1

    # Thưởng lớn cho các thế nước đôi (Fork) khó hoặc không thể đỡ
    if half4_count >= 2:
        total += SCORE_DOUBLE_4
    elif half4_count >= 1 and open3_count >= 1:
        total += SCORE_FOUR_THREE
    elif open3_count >= 2:
        total += SCORE_DOUBLE_3

    return total


def find_immediate_tactical_move(env: CaroEnv) -> tuple[int | None, float]:
    """Kiểm tra các nước đi bắt buộc/tức thời để AI không bao giờ bỏ sót cơ hội hay mất cảnh giác.

    Thứ tự ưu tiên tuyệt đối:
    1. Đánh thắng ngay trong 1 nước (5 quân).
    2. Chặn ngay nước thắng 1 bước của đối thủ.
    3. Tạo nước 4 hở 2 đầu / nước đôi 4-4 / 4-3 (chắc thắng).
    4. Chặn nước tạo 4 hở 2 đầu hoặc nước đôi của đối thủ.

    Returns:
        Bộ (action hoặc None, giá trị đánh giá trong [-1, +1]).
    """
    me = env.current_player
    opp = -me
    candidates = np.flatnonzero(env.get_candidate_mask(radius=config.CANDIDATE_RADIUS))
    if len(candidates) == 0:
        return None, 0.0

    my_scores: list[tuple[float, int]] = []
    opp_scores: list[tuple[float, int]] = []

    for act in candidates:
        a = int(act)
        my_scores.append((evaluate_move_for_player(env, a, me), a))
        opp_scores.append((evaluate_move_for_player(env, a, opp), a))

    best_my_score, best_my_act = max(my_scores, key=lambda x: x[0])
    best_opp_score, best_opp_act = max(opp_scores, key=lambda x: x[0])

    # 1. Mình thắng ngay
    if best_my_score >= SCORE_WIN:
        return best_my_act, 1.0

    # 2. Đối thủ sắp thắng ngay -> bắt buộc chặn
    if best_opp_score >= SCORE_WIN:
        return best_opp_act, -0.2

    # 3. Mình tạo được 4 hở 2 đầu hoặc nước đôi 4-4 / 4-3 -> đánh ngay để chốt ván
    if best_my_score >= SCORE_FOUR_THREE:
        return best_my_act, 0.95

    # 4. Đối thủ sắp tạo 4 hở 2 đầu hoặc nước đôi 4-4 / 4-3 -> ưu tiên chặn ngay
    if best_opp_score >= SCORE_FOUR_THREE:
        return best_opp_act, -0.1

    return None, 0.0


def score_candidate_moves(env: CaroEnv) -> list[tuple[float, int]]:
    """Chấm điểm tổng hợp (tấn công + phòng thủ + vị trí trung tâm) cho các ô ứng viên."""
    me = env.current_player
    opp = -me
    n = env.board_size
    center = (n - 1) / 2.0
    candidates = np.flatnonzero(env.get_candidate_mask(radius=config.CANDIDATE_RADIUS))

    scored: list[tuple[float, int]] = []
    for act in candidates:
        a = int(act)
        r, c = divmod(a, n)
        atk = evaluate_move_for_player(env, a, me)
        dfn = evaluate_move_for_player(env, a, opp)
        # Ưu tiên nhẹ tấn công hơn phòng thủ khi cùng mức độ, cộng nhẹ vị trí gần tâm
        center_bonus = max(0.0, 20.0 - 2.0 * (abs(r - center) + abs(c - center)))
        total = atk * 1.08 + dfn * 1.0 + center_bonus
        scored.append((total, a))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def get_tactical_prior(env: CaroEnv) -> np.ndarray:
    """Chuyển điểm chiến thuật các ô ứng viên thành phân phối xác suất (dùng dẫn hướng MCTS)."""
    probs = np.zeros(env.num_actions, dtype=np.float32)
    scored = score_candidate_moves(env)
    if not scored:
        mask = env.get_valid_mask().astype(np.float32)
        return mask / mask.sum()

    # Dùng log-scale để các nước cực mạnh nổi bật rõ nhưng vẫn giữ cơ hội cho các nhánh phụ
    raw = np.array([math.log1p(max(0.0, s)) for s, _ in scored], dtype=np.float32)
    raw = raw - raw.max()
    exp_v = np.exp(raw * 1.5)
    exp_v /= exp_v.sum()

    for weight, (_, act) in zip(exp_v, scored):
        probs[act] = float(weight)

    return probs


def evaluate_board_static(env: CaroEnv, perspective_player: int) -> float:
    """Đánh giá tĩnh thế cờ trên toàn bàn cờ theo góc nhìn `perspective_player`, chuẩn hóa về [-1, 1]."""
    if env.done:
        if env.winner == 0:
            return 0.0
        return 1.0 if env.winner == perspective_player else -1.0

    me = perspective_player
    opp = -me
    candidates = np.flatnonzero(env.get_candidate_mask(radius=1))
    if len(candidates) == 0:
        return 0.0

    # Ước lượng sức mạnh thế trận bằng tổng điểm các mối đe dọa mạnh nhất của 2 bên
    my_best: list[float] = []
    opp_best: list[float] = []
    for act in candidates:
        a = int(act)
        ms = evaluate_move_for_player(env, a, me)
        os_ = evaluate_move_for_player(env, a, opp)
        if ms > 0:
            my_best.append(ms)
        if os_ > 0:
            opp_best.append(os_)

    my_best.sort(reverse=True)
    opp_best.sort(reverse=True)

    # Nếu bên đang tới lượt có sẵn nước thắng ngay thì ưu thế áp đảo
    turn_bonus = 1.25 if env.current_player == me else 0.8
    my_threat = sum(my_best[:3]) * turn_bonus
    opp_threat = sum(opp_best[:3]) * (1.25 if env.current_player == opp else 0.8)

    diff = my_threat - opp_threat
    return math.tanh(diff / 12_000.0)


class TacticalAlphaBetaAI:
    """AI Cờ Ca-rô độ khó cao: Tìm kiếm Alpha-Beta nhiều nước kết hợp ResNet và nhận diện chiến thuật."""

    def __init__(
        self,
        model: CaroResNet | None = None,
        depth: int = config.ALPHABETA_DEPTH,
        top_k: int = config.ALPHABETA_TOP_K,
        resnet_weight: float = config.RESNET_BLEND_WEIGHT,
    ) -> None:
        self.model = model
        self.depth = depth
        self.top_k = top_k
        self.resnet_weight = resnet_weight

    def choose_move(self, env: CaroEnv) -> tuple[int, float]:
        """Chọn nước đi mạnh nhất và trả về (action, đánh giá thế cờ trong [-1, 1])."""
        # 1. Phản xạ tức thời nếu có nước thắng 1 bước, chặn thua 1 bước hoặc chốt nước đôi
        forced_act, forced_val = find_immediate_tactical_move(env)
        if forced_act is not None:
            return forced_act, forced_val

        # 2. Sắp xếp các nước ứng viên bằng kết hợp điểm chiến thuật + xác suất ResNet
        ordered_moves = self._get_ordered_moves(env, use_resnet=True)
        if not ordered_moves:
            valid = np.flatnonzero(env.get_valid_mask())
            return int(valid[0]), 0.0

        best_move = ordered_moves[0]
        best_val = -2.0
        alpha = -2.0
        beta = 2.0

        for move in ordered_moves:
            child = env.clone()
            child.step(move)
            val = -self._negamax(child, self.depth - 1, -beta, -alpha)
            if val > best_val:
                best_val = val
                best_move = move
            if val > alpha:
                alpha = val

        return best_move, max(-1.0, min(1.0, best_val))

    def _get_ordered_moves(self, env: CaroEnv, use_resnet: bool = False) -> list[int]:
        """Lấy top-K nước đi tiềm năng nhất để cắt tỉa nhánh Alpha-Beta hiệu quả."""
        scored = score_candidate_moves(env)
        if not scored:
            return []

        if use_resnet and self.model is not None:
            obs = env.get_canonical_observation()
            mask = env.get_candidate_mask(radius=config.CANDIDATE_RADIUS)
            probs, _ = self.model.predict(obs, mask)
            # Kết hợp điểm chiến thuật với trực giác Policy của ResNet
            blended = [
                (s + probs[act] * 600.0, act)
                for s, act in scored
            ]
            blended.sort(key=lambda x: x[0], reverse=True)
            return [act for _, act in blended[: self.top_k]]

        return [act for _, act in scored[: self.top_k]]

    def _negamax(self, env: CaroEnv, depth: int, alpha: float, beta: float) -> float:
        """Thuật toán Negamax có cắt tỉa Alpha-Beta."""
        if env.done:
            if env.winner == 0:
                return 0.0
            # Người vừa đánh ở nút cha đã thắng -> người chuẩn bị đi ở nút này vừa thua
            # Cộng nhẹ depth để ưu tiên thắng sớm / kéo dài khi thua
            return -1.0 - 0.01 * depth

        if depth == 0:
            static_val = evaluate_board_static(env, env.current_player)
            if self.model is not None and self.resnet_weight > 0.0:
                obs = env.get_canonical_observation()
                mask = env.get_candidate_mask(radius=config.CANDIDATE_RADIUS)
                _, nn_val = self.model.predict(obs, mask)
                return (
                    (1.0 - self.resnet_weight) * static_val
                    + self.resnet_weight * nn_val
                )
            return static_val

        # Nếu có nước bắt buộc ở độ sâu trung gian, thu hẹp nhánh về đúng nước đó
        forced_act, _ = find_immediate_tactical_move(env)
        if forced_act is not None:
            moves = [forced_act]
        else:
            moves = self._get_ordered_moves(env, use_resnet=False)

        best = -2.0
        for move in moves:
            child = env.clone()
            child.step(move)
            val = -self._negamax(child, depth - 1, -beta, -alpha)
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break

        return best

