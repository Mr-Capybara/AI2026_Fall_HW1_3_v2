"""从训练日志里读出每次接受新模型后对 Random Player 的胜率，画成曲线。

用法：python plot_winrate.py checkpoint/mynet/log.txt [checkpoint/mlp_7x7_3layers_exfeat_1/log.txt ...]
"""
import re
import sys
import os
from matplotlib import pyplot as plt

ITER_RE = re.compile(r"Start Self-Play Iteration (\d+)")
EVAL_RE = re.compile(r"^\[EVALUATION RESULT\]: win(\d+), lose(\d+), draw(\d+)")


def read_log(path):
    points = []
    cur_iter = 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = ITER_RE.search(line)
            if m:
                cur_iter = int(m.group(1))
                continue
            m = EVAL_RE.match(line.strip())
            if m:
                w, l, d = map(int, m.groups())
                points.append((cur_iter, w / (w + l + d)))
    return points


def main(paths):
    plt.figure(figsize=(6, 4))
    for path in paths:
        pts = read_log(path)
        if not pts:
            print(f"{path}: 没有找到评测记录")
            continue
        name = os.path.basename(os.path.dirname(path)) or path
        xs, ys = zip(*pts)
        plt.plot(xs, ys, marker="o", label=name)
        print(name)
        for it, wr in pts:
            print(f"  iter {it:3d}: {wr * 100:.1f}%")
        print(f"  max = {max(ys) * 100:.1f}%")
    plt.axhline(0.9, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("iteration")
    plt.ylabel("win rate vs Random")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    out = "winrate.png" if len(paths) > 1 else os.path.join(os.path.dirname(paths[0]), "winrate.png")
    plt.savefig(out, dpi=150)
    print("saved to", out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
