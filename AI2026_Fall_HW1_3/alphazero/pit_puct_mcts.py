from env import *
from players import *
from mcts.puct_mcts import MCTSConfig as PUCTMCTSConfig
from tqdm import trange, tqdm
from multiprocessing import Process
from torch.distributed.elastic.multiprocessing import Std, start_processes

from model.net_trainer import ModelTrainer, ModelTrainingConfig
from model.example_net import *
from model.linear_model import NumpyLinearModel
from model.linear_model_trainer import NumpyLinearModelTrainer

import logging
logger = logging.getLogger(__name__)

import numpy as np

def log_devide_line(n=50):
    logger.info("--"*n)

def pit(game:BaseGame, player1:PUCTPlayer, player2:PUCTPlayer, log_output:bool=False):
    game.reset()
    if log_output:
        logger.info(f"start playing {type(game)}")
        log_devide_line()
    reward = 0
    
    for player in [player1, player2]:
        if hasattr(player, "clear"):
            player.clear()
            
    while True:
        a1 = player1.play(game)
        _, reward, done = game.step(a1)
        if hasattr(player2, "opp_play"):
            player2.opp_play(a1)
        if log_output:
            logger.info(f"Player 1 ({player1}) move: {a1}")
            logger.info(game.to_string())
            log_devide_line()
        if done:
            break
        a2 = player2.play(game)
        _, reward, done = game.step(a2)
        if hasattr(player1, "opp_play"):
            player1.opp_play(a2)
        if log_output:
            logger.info(f"Player 2 ({player2}) move: {a2}")
            logger.info(game.to_string())
            log_devide_line()
        if done:
            reward *= -1
            break
    if log_output:
        if reward == 1:
            logger.info(f"Player 1 ({player1}) win")
        elif reward == -1:
            logger.info(f"Player 2 ({player2}) win")
        else:
            logger.info("Draw")
    # print(game.observation, reward)
    return reward

def multi_match(game:BaseGame, player1:PUCTPlayer, player2:PUCTPlayer, n_match=100, disable_tqdm=False):
    assert n_match % 2 == 0 and n_match > 1, "n_match should be an even number greater than 1"
    n_p1_win, n_p2_win, n_draw = 0, 0, 0
    for _ in trange(n_match//2, disable=disable_tqdm):
        reward = pit(game, player1, player2, log_output=False)
        if reward == 1:
            n_p1_win += 1
        elif reward == -1:
            n_p2_win += 1
        else:
            n_draw += 1
    first_play = n_p1_win, n_p2_win, n_draw
    for _ in trange(n_match//2, disable=disable_tqdm):
        reward = pit(game, player2, player1, log_output=False)
        if reward == 1:
            n_p2_win += 1
        elif reward == -1:
            n_p1_win += 1
        else:
            n_draw += 1
    latter_play = n_p1_win - first_play[0], n_p2_win - first_play[1], n_draw - first_play[2]
    return (n_p1_win, n_p2_win, n_draw), first_play, latter_play

def _init_match_worker(mlp_path, mynet_path, search, device):
    global _match_env, _match_players
    torch.set_num_threads(1)
    _match_env = GoGame(7)
    _match_players = []
    for cls, config, path in [(MLPNet, BaseNetConfig(linear_hidden=[256, 128]), mlp_path),
                              (MyNet, ResNetConfig(channels=32, n_blocks=4, value_hidden=64), mynet_path)]:
        model = ModelTrainer((7, 7), 50, cls((7, 7), 50, config, device), ModelTrainingConfig())
        model.load_checkpoint(path, "best.pth.tar")
        _match_players.append(PUCTPlayer(PUCTMCTSConfig(n_search=search, C=1.0, temperature=1.0), model, deterministic=False))


def _run_match(task):
    index, seed, mlp_is_black = task
    np.random.seed(seed)
    torch.manual_seed(seed)
    mlp, mynet = _match_players
    reward = pit(_match_env, mlp if mlp_is_black else mynet, mynet if mlp_is_black else mlp)
    winner = "draw" if abs(reward) < 0.5 else ("mlp" if (reward > 0) == mlp_is_black else "mynet")
    return dict(index=index, seed=seed, black="mlp" if mlp_is_black else "mynet", winner=winner)


def main():
    import argparse
    import json
    import time
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Balanced, seeded MLP vs MyNet matches")
    parser.add_argument("--mlp", default="checkpoint/mlp_7x7_3layers_exfeat_1")
    parser.add_argument("--mynet", default="checkpoint/mynet")
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--search", type=int, default=240)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=2023010372)
    parser.add_argument("--output", default="checkpoint/head_to_head.json")
    args = parser.parse_args()
    if args.games < 2 or args.games % 2 or args.search < 1 or args.workers < 1:
        parser.error("Use a positive even game count and positive search/worker counts")
    start = time.time()
    tasks = [(i, (args.seed + i) % (2**32), i < args.games // 2) for i in range(args.games)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
        initializer=_init_match_worker, initargs=(args.mlp, args.mynet, args.search, args.device)) as pool:
        games = list(tqdm(pool.map(_run_match, tasks), total=args.games, desc="MLP vs MyNet"))
    summary = {}
    for black in ["mlp", "mynet", "all"]:
        subset = [g for g in games if black == "all" or g["black"] == black]
        summary[black] = {name: sum(g["winner"] == name for g in subset) for name in ["mlp", "mynet", "draw"]}
    result = dict(arguments=vars(args), summary=summary, games=games, seconds=time.time()-start)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output} ({result['seconds']:.1f}s)")


if __name__ == "__main__":
    main()
