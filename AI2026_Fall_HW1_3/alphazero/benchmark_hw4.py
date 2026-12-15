"""Measure single-position inference and complete self-play games before training."""
import argparse
import json
import time

import numpy as np
import torch

from env import GoGame
from mcts.config import MCTSConfig
from model.example_net import BaseNetConfig, MLPNet, MyNet, ResNetConfig
from model.net_trainer import ModelTrainer, ModelTrainingConfig
from self_play import execute_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--search", type=int, default=64)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = []
    for name, cls, config in [("mlp", MLPNet, BaseNetConfig()),
                               ("mynet", MyNet, ResNetConfig(channels=32, n_blocks=4))]:
        torch.manual_seed(0)
        np.random.seed(0)
        game = GoGame(7)
        game.reset()
        model = ModelTrainer((7, 7), 50, cls((7, 7), 50, config, args.device), ModelTrainingConfig())
        for _ in range(30):
            model.predict(game.observation)
        start = time.perf_counter()
        for _ in range(1000):
            model.predict(game.observation)
        record = dict(model=name, device=args.device, parameters=sum(p.numel() for p in model.net.parameters()),
                      prediction_ms=(time.perf_counter() - start))
        print(json.dumps(record), flush=True)
        for seed in range(args.games):
            start = time.perf_counter()
            examples, info = execute_episode(game, model, MCTSConfig(n_search=args.search, with_noise=True), seed=seed)
            info.update(seconds=time.perf_counter()-start, search=args.search)
            record.setdefault("games", []).append(info)
            print(json.dumps(dict(model=name, game=info)), flush=True)
        results.append(record)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
