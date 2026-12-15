"""Run the two independent training jobs, then their balanced held-out matches."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    output = root / "checkpoint"
    output.mkdir(exist_ok=True)
    common = ["--iterations", "30", "--train-games", "20", "--update-games", "20",
              "--eval-games", "20", "--search", "96", "--workers", "10",
              "--epochs", "10", "--device", "cuda", "--worker-device", "cpu",
              "--elo-games", "10", "--elo-window", "2"]
    processes = []
    commands = []
    try:
        for model in ["mlp", "mynet"]:
            command = [sys.executable, "-B", "train_hw4.py", model, *common]
            commands.append(command)
            handle = (output / f"{model}_console.log").open("w")
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
            handle.close()
            processes.append((model, process))
            print(f"Started {model}: PID {process.pid}", flush=True)
        while any(process.poll() is None for _, process in processes):
            failed = [(name, process.returncode) for name, process in processes
                      if process.poll() is not None and process.returncode != 0]
            if failed:
                raise RuntimeError(f"Training failed: {failed}; see checkpoint/*_console.log")
            time.sleep(5)
        if any(process.returncode for _, process in processes):
            raise RuntimeError("Training failed; see checkpoint/*_console.log")
        command = [sys.executable, "-B", "pit_puct_mcts.py", "--games", "50",
                   "--search", "96", "--workers", "10"]
        commands.append(command)
        with (output / "head_to_head_console.log").open("w") as handle:
            subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
        (output / "commands.json").write_text(json.dumps(commands, indent=2))
        print("Training, Elo evaluation, and 50 held-out matches completed.", flush=True)
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    main()
