"""给定的 PUCT 框架；Q3B 补全 PUCT 选择与模型接入；其余沿用 HW1 的搜索/回传结构。"""

from __future__ import annotations
import numpy as np
from .node import MCTSNode
from .config import MCTSConfig
from env.base_env import EPS


def terminal_value(node):
    # reward 属于刚行动的一方；此节点的当前行动方已切换。
    return 0.0 if abs(node.reward) == EPS else -float(node.reward)


def legal_policy(prior, mask):
    p = np.asarray(prior, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if (
        p.shape != mask.shape
        or p.ndim != 1
        or not np.all(np.isfinite(p))
        or np.any(p < 0)
    ):
        raise ValueError("模型策略必须为非负有限向量，长度等于动作数。")
    if not mask.any():
        raise ValueError("非终局没有合法动作。")
    p = np.where(mask, p, 0.0)
    total = p.sum()
    return p / total if total > 0 else mask.astype(float) / mask.sum()


class PUCTMCTS:
    def __init__(self, init_env, model, config=None, root=None, cancel=None):
        self.config = config or MCTSConfig(n_search=32, C=1.0)
        if self.config.n_search < 1 or self.config.C < 0:
            raise ValueError("n_search 至少为 1，C 不得为负。")
        self.model = model
        self.cancel = cancel
        self.root = root
        if root is None:
            self.init_tree(init_env)
        self.root.cut_parent()
        self.events = []

    def init_tree(self, init_env):
        self.root = MCTSNode(None, init_env.fork(), 0)

    def evaluate_leaf(self, node):
        """Q3B：训练器 predict 接收单状态，返回 (A,) 策略和 (1,) 价值。
        输入使用当前行动方视角；无需增加批次维。合法掩码由框架处理。
        """
        # BEGIN STUDENT TODO: Q3B-evaluate
        env = node.env
        obs = env.compute_canonical_form_obs(env.observation, env.current_player)
        prior, value = self.model.predict(np.asarray(obs))
        prior = np.asarray(prior, dtype=float).reshape(-1)
        value = float(np.asarray(value).reshape(-1)[0])
        return prior, value
        # END STUDENT TODO

    def _expand(self, node):
        prior, value = self.evaluate_leaf(node)
        if not np.isfinite(value) or not -1.000001 <= value <= 1.000001:
            raise ValueError("价值应为 [-1,1] 内有限标量。")
        node.set_prior(legal_policy(prior, node.action_mask))
        node.evaluated = True
        return float(value)

    def puct_action_select(self, node):
        """Q3B：选择合法动作中 Q + C P sqrt(max(1,ΣN))/(1+N) 最大者。"""
        # BEGIN STUDENT TODO: Q3B-select
        mask = np.asarray(node.action_mask, dtype=bool)
        n = node.child_N_visit.astype(float)
        # child_V_total 已经是站在 node 行动方视角累计的价值
        q = np.divide(node.child_V_total, n, out=np.zeros_like(n), where=n > 0)
        u = self.config.C * node.child_priors * np.sqrt(max(1.0, n.sum())) / (1.0 + n)
        score = np.where(mask, q + u, -np.inf)
        return int(np.argmax(score))
        # END STUDENT TODO

    select = puct_action_select

    def pick_leaf(self):
        node = self.root
        self.path = []
        while not node.done:
            action = self.puct_action_select(node)
            self.path.append(action)
            if not node.has_child(action):
                return node.add_child(action)
            node = node.get_child(action)
        return node

    @staticmethod
    def backup(node, value):
        while node.parent is not None:
            value = -value
            node.parent.child_N_visit[node.action] += 1
            node.parent.child_V_total[node.action] += value
            node = node.parent

    def get_policy(self, node=None):
        node = node or self.root
        return legal_policy(node.child_N_visit, node.action_mask)

    def get_subtree(self, action):
        child = self.root.get_child(action)
        return (
            None
            if child is None
            else type(self)(child.env, self.model, self.config, child, self.cancel)
        )

    def search(self, trace=False):
        if self.root.done:
            raise ValueError("不能搜索终局。")
        if not getattr(self.root, "evaluated", False):
            self._expand(self.root)
        if self.config.with_noise:
            ids = np.flatnonzero(self.root.action_mask)
            noise = np.random.dirichlet(np.full(len(ids), self.config.dir_alpha))
            prior = self.root.child_priors.copy()
            eps = self.config.dir_epsilon
            prior[ids] = (1 - eps) * prior[ids] + eps * noise
            self.root.set_prior(prior)
        self.events = []
        before = int(self.root.child_N_visit.sum())
        for i in range(self.config.n_search):
            if self.cancel:
                self.cancel()
            node = self.pick_leaf()
            path = self.path
            value = terminal_value(node) if node.done else self._expand(node)
            self.backup(node, value)
            if trace:
                n = self.root.child_N_visit.copy()
                self.events.append(
                    dict(
                        iteration=i + 1,
                        path=path,
                        leaf_value=value,
                        leaf_player=node.env.current_player,
                        leaf_board=node.env.board_array.tolist(),
                        terminal=bool(node.done),
                        visits=n.tolist(),
                        q=np.divide(
                            self.root.child_V_total,
                            n,
                            out=np.zeros(len(n)),
                            where=n > 0,
                        ).tolist(),
                    )
                )
        if int(self.root.child_N_visit.sum()) - before != self.config.n_search:
            raise RuntimeError("搜索访问数增量错误。")
        return self.get_policy()
