"""Reproducible HW4 training; all experiment settings are saved with the checkpoints."""
import argparse
import json
import logging
import os
import platform
import random
import time
from datetime import datetime

import numpy as np
import torch

from alphazero import AlphaZeroConfig
from alphazero_parallel import AlphaZeroParallel, logger
from draw_elo import draw
from env import GoGame
from model.example_net import BaseNetConfig, MLPNet, MyNet, ResNetConfig
from model.net_trainer import ModelTrainer, ModelTrainingConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["mlp", "mynet"], nargs="?", default="mlp")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--train-games", type=int, default=20)
    parser.add_argument("--update-games", type=int, default=20)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--search", type=int, default=240)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--worker-device", choices=["auto", "cpu"], default="cpu")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--queue-length", type=int, default=80000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint")
    parser.add_argument("--elo-games", type=int, default=20)
    parser.add_argument("--elo-window", type=int, default=5)
    parser.add_argument("--skip-elo", action="store_true")
    args = parser.parse_args()
    counts = [args.iterations, args.train_games, args.update_games, args.eval_games, args.search,
              args.workers, args.threads, args.epochs, args.batch_size, args.queue_length,
              args.elo_games, args.elo_window]
    if any(x <= 0 for x in counts) or args.lr <= 0:
        parser.error("Counts and learning rate must be positive")
    if any(x % 2 for x in [args.update_games, args.eval_games, args.elo_games]):
        parser.error("Evaluation game counts must be even")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    checkpoint = args.checkpoint or ("checkpoint/mynet" if args.model == "mynet" else "checkpoint/mlp_7x7_3layers_exfeat_1")
    os.makedirs(checkpoint, exist_ok=True)
    if any(name.endswith(".pth.tar") or name == "training_metrics.json" for name in os.listdir(checkpoint)):
        parser.error("Output directory already contains an experiment; choose a new --checkpoint")
    config = AlphaZeroConfig(n_train_iter=args.iterations, n_match_train=args.train_games,
        n_match_update=args.update_games, n_match_eval=args.eval_games,
        max_queue_length=args.queue_length, update_threshold=0.501, n_search=args.search,
        temperature=1.0, C=1.0, checkpoint_path=checkpoint)
    training = ModelTrainingConfig(epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, weight_decay=0.0001 if args.model == "mynet" else 0.001)
    model_config = ResNetConfig(channels=32, n_blocks=4, value_hidden=64, dropout=0.3) if args.model == "mynet" else BaseNetConfig(linear_hidden=[256, 128])
    env = GoGame(7)

    def net_builder(device=device):
        model_class = MyNet if args.model == "mynet" else MLPNet
        net = model_class(env.observation_size, env.action_space_size, model_config, device=device)
        return ModelTrainer(env.observation_size, env.action_space_size, net, training)

    handler = logging.FileHandler(os.path.join(checkpoint, "log.txt"))
    handler.setLevel(logging.INFO)
    logger.addHandler(handler)
    metadata = dict(arguments=vars(args), training=vars(training), model=vars(model_config),
        alphazero=vars(config), device=device, cpu=platform.processor(), python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, started_at=datetime.now().astimezone().isoformat(),
        parameters=sum(p.numel() for p in net_builder("cpu").net.parameters()))
    if device == "cuda":
        metadata["gpu"] = torch.cuda.get_device_name(0)
    metadata_path = os.path.join(checkpoint, "experiment.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    started = time.time()
    experiment = AlphaZeroParallel(env, net_builder, config, args.workers, seed=args.seed,
        worker_device=args.worker_device, cpu_threads=args.threads)
    try:
        experiment.learn()
        metadata["training_seconds"] = time.time() - started
        if not args.skip_elo:
            results = experiment.round_robin(args.elo_games, window_size=args.elo_window)
            match_path = os.path.join(checkpoint, "eval_results.json")
            with open(match_path, "w") as f:
                json.dump(results, f, indent=2)
            draw(match_path, os.path.join(checkpoint, "elo.png"))
        metadata["total_seconds"] = time.time() - started
        metadata["finished_at"] = datetime.now().astimezone().isoformat()
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
    finally:
        experiment.close()


if __name__ == "__main__":
    main()
