"""Q3C：落子前采样、终局标签；由 AlphaZero.execute_episode 调用。"""
import numpy as np
from env.base_env import EPS
from mcts.config import MCTSConfig
from mcts.puct_mcts import PUCTMCTS, legal_policy


def capture_sample(env, policy):
    """保存落子前当前行动方视角的独立副本：obs、policy、player、mask。"""
    policy = legal_policy(policy, env.action_mask)
    # BEGIN STUDENT TODO: Q3C-sample
    player = env.current_player
    obs = env.compute_canonical_form_obs(env.observation, player)
    return dict(
        obs=np.array(obs, copy=True),
        policy=policy.copy(),
        player=int(player),
        mask=np.array(env.action_mask, copy=True),
    )
    # END STUDENT TODO


def value_targets(samples, winner):
    """winner 为黑胜 +1、白胜 -1、和棋 0；返回 (B,1)。"""
    if winner not in (-1, 0, 1) or not samples:
        raise ValueError('终局胜方或样本列表非法。')
    # BEGIN STUDENT TODO: Q3C-targets
    # 每个样本的价值标签取该样本行动方的视角：自己赢 +1，输 -1，和棋 0
    players = np.array([s['player'] for s in samples], dtype=float)
    return (players * winner).reshape(-1, 1)
    # END STUDENT TODO


def winner_from_step(actor, reward):
    return 0 if abs(reward) == EPS else int(actor * reward)


def execute_episode(env, model, config, seed=2026, cancel=None):
    env = env.fork(); env.reset()
    rng = np.random.default_rng(seed)
    # 使用给定搜索配置，随机种子控制噪声的可复现性。
    tree = PUCTMCTS(env, model, config, cancel=cancel)
    samples, moves = [], []
    while not env.ended:
        if cancel: cancel()
        policy = tree.search()
        if config.temperature <= 0:
            policy = np.eye(env.action_space_size)[int(np.argmax(policy))]
        elif config.temperature != 1:
            logits = np.log(np.maximum(policy, np.finfo(float).tiny)) / config.temperature
            policy = legal_policy(np.exp(logits - logits.max()), env.action_mask)
        samples.append(capture_sample(env, policy))
        action = int(rng.choice(env.action_space_size, p=policy))
        actor = env.current_player
        moves.append(action)
        _, reward, done = env.step(action)
        if done:
            winner = winner_from_step(actor, reward)
            z = value_targets(samples, winner)
            examples = [(s['obs'], s['policy'], float(v[0])) for s,v in zip(samples,z)]
            return examples, dict(seed=seed, winner=winner, moves=moves, positions=len(samples))
        tree = tree.get_subtree(action) or PUCTMCTS(env, model, config, cancel=cancel)
    raise RuntimeError('未形成完整棋局。')


def get_symmetries(obs, policy):
    """8 种唯一的旋转/翻转；支持 board 与 extra_feature，pass 不动。"""
    n = int(round(np.sqrt(len(policy)-1))); size = n*n
    obs = np.asarray(obs); policy = np.asarray(policy)
    out=[]
    for k in range(4):
        for flip in [False,True]:
            def transform(x):
                y=np.rot90(np.asarray(x).reshape(n,n),k)
                return np.fliplr(y).copy() if flip else y.copy()
            p=np.r_[transform(policy[:-1]).reshape(-1),policy[-1]]
            if obs.ndim == 2:
                x=transform(obs)
            elif obs.shape == (5*size+2,):
                x=np.concatenate([*(transform(obs[j*size:(j+1)*size]).reshape(-1) for j in range(4)),obs[4*size:4*size+1],transform(obs[4*size+1:-1]).reshape(-1),obs[-1:]])
            else:
                raise ValueError('未知观测形状，无法增广。')
            out.append((x,p))
    return out


def augment_examples(examples):
    return [(x,p,z) for obs,pi,z in examples for x,p in get_symmetries(obs,pi)]
