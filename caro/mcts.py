"""Thuật toán tìm kiếm cây Monte Carlo (MCTS) cho trò chơi 2 người có tổng bằng 0 (Cờ Ca-rô)."""

import math

import numpy as np

from caro import config
from caro.env import CaroEnv
from caro.model import CaroResNet
from caro.tactics import find_immediate_tactical_move, get_tactical_prior


class MCTSNode:
    """Một nút trong cây tìm kiếm MCTS biểu diễn một thế cờ Ca-rô.

    Quy ước dấu: `q_value` của nút con luôn tính theo góc nhìn của người vừa đánh
    để đi vào nút con đó (tức là góc nhìn của nút cha).
    """

    def __init__(self, prior: float = 1.0) -> None:
        self.prior = prior  # Xác suất tiên nghiệm P(s, a) từ mạng Policy
        self.visit_count = 0  # Số lượt thăm N(s, a)
        self.value_sum = 0.0  # Tổng giá trị tích lũy W(s, a)
        self.children: dict[int, "MCTSNode"] = {}

    @property
    def q_value(self) -> float:
        """Giá trị trung bình Q(s, a) = W / N nằm trong [-1, 1]."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_expanded(self) -> bool:
        return len(self.children) > 0


class CaroMCTS:
    """Cây tìm kiếm MCTS chuẩn AlphaZero (PUCT + Đổi dấu Value giữa 2 lượt đối kháng)."""

    def __init__(
        self,
        model: CaroResNet,
        num_simulations: int = config.NUM_SIMULATIONS,
        c_puct: float = config.C_PUCT,
        tactical_blend: float = 0.0,
    ) -> None:
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.tactical_blend = tactical_blend  # Tỉ lệ pha trộn ưu tiên chiến thuật vào Policy ResNet

    def search(self, env: CaroEnv, add_noise: bool = True) -> tuple[np.ndarray, float]:
        """Chạy `num_simulations` lượt mô phỏng và trả về (phân phối lượt thăm pi, đánh giá thế cờ).

        Args:
            env: Trạng thái bàn cờ hiện tại (không bị thay đổi).
            add_noise: True để thêm nhiễu Dirichlet tại nút gốc khi tự chơi huấn luyện.

        Returns:
            Bộ (pi, root_value):
                - pi: Vector xác suất nước đi độ dài N*N từ số lượt thăm MCTS.
                - root_value: Đánh giá cơ hội thắng của người sắp đi trong [-1, +1].
        """
        # Ở chế độ có chiến thuật (không nhiễu), chớp ngay nước thắng 1 bước hoặc chặn thua 1 bước
        if self.tactical_blend > 0.0 and not add_noise:
            forced_act, forced_val = find_immediate_tactical_move(env)
            if forced_act is not None:
                pi = np.zeros(env.num_actions, dtype=np.float32)
                pi[forced_act] = 1.0
                return pi, forced_val

        root = MCTSNode()
        root_value = self._expand(root, env, add_noise=add_noise)

        for _ in range(self.num_simulations):
            sim_env = env.clone()
            node = root
            search_path = [node]

            # 1. SELECTION: Chọn nhánh có điểm PUCT cao nhất cho đến khi gặp nút lá
            while node.is_expanded() and not sim_env.done:
                action, node = self._select_child(node)
                sim_env.step(action)
                search_path.append(node)

            # 2. EXPANSION & EVALUATION: Tính giá trị nút lá theo góc nhìn người sắp đi tại nút lá
            if sim_env.done:
                if sim_env.winner == 0:
                    leaf_value = 0.0  # Hòa cờ
                else:
                    # Người vừa đánh trước đó đã thắng -> người chuẩn bị đi tại nút lá vừa thua (-1)
                    leaf_value = -1.0
            else:
                leaf_value = self._expand(node, sim_env, add_noise=False)

            # 3. BACKUP: Đổi dấu giá trị qua từng lượt chơi từ nút lá ngược lên nút gốc
            self._backpropagate(search_path, leaf_value)

        counts = np.zeros(env.num_actions, dtype=np.float32)
        for action, child in root.children.items():
            counts[action] = child.visit_count

        total = counts.sum()
        if total > 0:
            pi = counts / total
            # Ước lượng giá trị thế cờ tốt hơn từ nhánh được thăm nhiều nhất
            best_action = int(np.argmax(counts))
            est_value = root.children[best_action].q_value
            return pi, est_value

        mask = env.get_valid_mask().astype(np.float32)
        return mask / mask.sum(), root_value

    def _expand(self, node: MCTSNode, env: CaroEnv, add_noise: bool) -> float:
        """Mở rộng các nước ứng viên quanh vùng chiến sự bằng dự đoán từ mạng ResNet."""
        obs = env.get_canonical_observation()
        mask = env.get_candidate_mask(radius=config.CANDIDATE_RADIUS)
        priors, value = self.model.predict(obs, mask)

        if self.tactical_blend > 0.0:
            tac_prior = get_tactical_prior(env)
            w = self.tactical_blend
            priors = [
                (1.0 - w) * priors[i] + w * float(tac_prior[i])
                for i in range(env.num_actions)
            ]

        valid_actions = np.flatnonzero(mask)
        if add_noise and len(valid_actions) > 1:
            noise = np.random.dirichlet(
                [config.DIRICHLET_ALPHA] * len(valid_actions)
            )
            for idx, action in enumerate(valid_actions):
                priors[action] = (
                    (1.0 - config.DIRICHLET_EPS) * priors[action]
                    + config.DIRICHLET_EPS * float(noise[idx])
                )

        for action in valid_actions:
            node.children[int(action)] = MCTSNode(prior=priors[int(action)])

        return value

    def _select_child(self, node: MCTSNode) -> tuple[int, MCTSNode]:
        """Chọn nhánh con tối đa hóa công thức PUCT = Q + c_puct * P * sqrt(N_parent) / (1 + N_child)."""
        sqrt_total = math.sqrt(max(1, node.visit_count))
        best_score = -float("inf")
        best_action = -1
        best_child: MCTSNode | None = None

        for action, child in node.children.items():
            u_score = self.c_puct * child.prior * sqrt_total / (1 + child.visit_count)
            score = child.q_value + u_score
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        assert best_child is not None
        return best_action, best_child

    def _backpropagate(self, search_path: list[MCTSNode], leaf_value: float) -> None:
        """Lan truyền ngược giá trị và đảo dấu ở mỗi tầng vì 2 người chơi đối kháng."""
        # Nút cuối cùng nhận giá trị theo góc nhìn của người vừa đánh vào nó (= -leaf_value)
        value = -leaf_value
        for node in reversed(search_path):
            node.value_sum += value
            node.visit_count += 1
            value = -value

