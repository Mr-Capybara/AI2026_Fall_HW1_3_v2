"""Build HW4 figures and prose strictly from completed local experiment records."""
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
ALPHA = ROOT / "AI2026_Fall_HW1_3" / "alphazero"
if not ALPHA.is_dir():
    ALPHA = ROOT / "alphazero"
sys.path.insert(0, str(ALPHA))
from draw_elo import draw


def load(name):
    folder = ALPHA / "checkpoint" / name
    metadata = json.loads((folder / "experiment.json").read_text())
    rows = json.loads((folder / "training_metrics.json").read_text())
    expected = metadata["arguments"]["iterations"]
    if len(rows) != expected + 1 or rows[-1]["iteration"] != expected or "finished_at" not in metadata:
        raise RuntimeError(f"Experiment is unfinished: {name}")
    return dict(folder=folder, metadata=metadata, rows=rows)


def winrate(row):
    return row["wins"] / (row["wins"] + row["losses"] + row["draws"])


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} 小时 {minutes} 分 {seconds} 秒" if hours else f"{minutes} 分 {seconds} 秒"


def result_table(rows):
    lines = ["| 轮次 | 对 Random 胜 / 负 / 和 | 胜率 | 接受新模型 |",
             "| --- | --- | --- | --- |"]
    for row in rows:
        accepted = "初始模型" if row["iteration"] == 0 else "是" if row["accepted"] else "否"
        lines.append(f"| {row['iteration']} | {row['wins']} / {row['losses']} / {row['draws']} | {winrate(row):.0%} | {accepted} |")
    return "\n".join(lines)


def describe(experiment, label):
    rows = experiment["rows"]
    trained = rows[1:]
    maximum = max(winrate(r) for r in trained)
    best = next(r for r in trained if winrate(r) == maximum)
    final = rows[-1]
    accepted = sum(r["accepted"] for r in trained)
    first_mean = sum(winrate(r) for r in trained[:5]) / len(trained[:5])
    last_mean = sum(winrate(r) for r in trained[-5:]) / len(trained[-5:])
    elo = experiment["elo"]
    return (f"{label} 在 {len(trained)} 轮中接受了 {accepted} 次模型更新。未训练网络加 PUCT 的第 0 轮胜率为 {winrate(rows[0]):.0%}；"
            f"训练期间最高胜率为 {maximum:.0%}，首次出现在第 {best['iteration']} 轮；"
            f"第 {final['iteration']} 轮为 {final['wins']} 胜、{final['losses']} 负、{final['draws']} 和，胜率 {winrate(final):.0%}。"
            f"前 5 轮和后 5 轮的平均胜率分别为 {first_mean:.0%} 和 {last_mean:.0%}。"
            f"循环赛拟合的 Elo 从初始模型的 {elo[0]['elo']:.0f} 变为最后一个接受模型的 {elo[-1]['elo']:.0f}。")


def make_figures(experiment, name, label):
    folder = experiment["folder"]
    draw(str(folder / "eval_results.json"), str(folder / "elo.png"))
    elo = json.loads((folder / "elo.json").read_text())
    experiment["elo"] = elo
    rows = experiment["rows"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    ax.plot([r["iteration"] for r in rows], [100 * winrate(r) for r in rows], color="#27649c", linewidth=1.6, alpha=0.85)
    for accepted, marker, color, text in [(True, "o", "#27649c", "Accepted update"), (False, "x", "#929da8", "Unchanged model")]:
        selected = [r for r in rows[1:] if r["accepted"] == accepted]
        ax.scatter([r["iteration"] for r in selected], [100*winrate(r) for r in selected], marker=marker, s=27, color=color, label=text, zorder=3)
    ax.scatter([0], [100*winrate(rows[0])], marker="s", color="#575757", s=25, label="Before training", zorder=3)
    ax.axhline(90, linestyle="--", linewidth=1, color="#b66b25", label="90% requirement")
    ax.set(xlabel="Training iteration", ylabel="Wins / all games (%)", title=f"{label} vs Random (20 games per iteration)", ylim=(0, 105))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncols=2, loc="lower right")
    fig.savefig(ROOT / "report_assets" / f"{name}_winrate.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    ax.plot([r["iteration"] for r in elo], [r["elo"] for r in elo], marker="o", color="#2c8569", markersize=4, linewidth=1.5)
    ax.axhline(1000, color="#999999", linestyle="--", linewidth=1, label="Random = 1000")
    ax.set(xlabel="Accepted model iteration", ylabel="Fitted Elo", title=f"{label}: historical checkpoint matches")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
    fig.savefig(ROOT / "report_assets" / f"{name}_elo.png", dpi=180)
    plt.close(fig)


def main():
    mlp = load("mlp_7x7_3layers_exfeat_1")
    mynet = load("mynet")
    duel = json.loads((ALPHA / "checkpoint" / "head_to_head.json").read_text())
    if len(duel["games"]) != duel["arguments"]["games"] or len({g["seed"] for g in duel["games"]}) != len(duel["games"]):
        raise RuntimeError("Missing or duplicate head-to-head game records")
    (ROOT / "report_assets").mkdir(exist_ok=True)
    make_figures(mlp, "mlp", "MLP")
    make_figures(mynet, "mynet", "MyNet")
    ma, na = mlp["metadata"]["arguments"], mynet["metadata"]["arguments"]
    for key in ["iterations", "train_games", "update_games", "eval_games", "search", "epochs", "batch_size", "lr", "queue_length", "seed"]:
        if ma[key] != na[key]:
            raise RuntimeError(f"Describe unequal training budgets explicitly: {key}")
    best_file = mynet["folder"] / "best.pth.tar"
    best_bytes = best_file.stat().st_size
    if best_bytes > 32 * 1024**2:
        raise RuntimeError("Model exceeds the 32 MiB submission limit")
    all_counts = duel["summary"]["all"]
    n_games = duel["arguments"]["games"]
    first90 = next((r for r in mynet["rows"][1:] if winrate(r) >= .9), None)
    threshold_met = first90 is not None
    comparison_met = all_counts["mynet"] > all_counts["mlp"]
    maximum = max(winrate(r) for r in mynet["rows"][1:])
    first100 = {}
    for name, experiment in [("MLP", mlp), ("MyNet", mynet)]:
        first100[name] = next((r["iteration"] for r in experiment["rows"][1:] if winrate(r) == 1), None)
    fraction = all_counts["mynet"] / n_games
    z = 1.96
    center = (fraction + z*z/(2*n_games)) / (1+z*z/n_games)
    half = z*math.sqrt(fraction*(1-fraction)/n_games+z*z/(4*n_games*n_games))/(1+z*z/n_games)
    ci = [center-half, center+half]
    table = ["| 先后手 | MLP 胜 | MyNet 胜 | 和棋 |", "| --- | --- | --- | --- |"]
    for key, label in [("mlp", "MLP 执黑"), ("mynet", "MyNet 执黑"), ("all", "合计")]:
        c = duel["summary"][key]
        table.append(f"| {label} | {c['mlp']} | {c['mynet']} | {c['draw']} |")
    success_text = "满足自设计模型胜率高于 MLP 的要求" if comparison_met else "尚未达到自设计模型胜率高于 MLP 的要求"
    convergence = (f"MyNet 首次取得 100% 的轮次是第 {first100['MyNet']} 轮，MLP 是第 {first100['MLP']} 轮。"
                   if all(v is not None for v in first100.values()) else "两种模型的逐轮结果如表和曲线所示。")
    report = f"""## 4 深度学习与 AlphaZero

### 4.1 代码迁移、实验设置与 MLP 结果

本题在下发的 7×7 围棋环境上运行 AlphaZero。迁移并检查了四个函数：`evaluate_leaf` 将叶节点观测转换为当前行动方视角，再调用网络得到 50 维策略先验及标量价值；`puct_action_select` 在合法动作中最大化 Q + C·P·√max(1, ΣN)/(1+N)，未访问动作的 Q 取 0；`capture_sample` 复制落子前的规范化观测、策略、行动方和合法动作掩码；`value_targets` 用行动方乘以最终胜方，生成该行动方视角的价值标签。

完整训练前通过了样本独立性、合法动作与 PUCT 回传、两种网络的输出形状与反向更新、完整棋局终局标签等测试。修正了训练器未把配置中的学习率传入 Adam 的问题，并保留复制训练器时的配置；价值损失统一展平目标和输出，避免列向量目标广播。新旧模型评测采用搜索访问次数分布采样，避免同一先后手反复执行完全相同的棋局。历史模型对 Random 评测时，向工作进程传入对应 checkpoint 文件名。

两种模型使用相同训练轮数、样本预算与搜索配置，具体参数如下。

| 参数 | 本次实际设置 |
| --- | --- |
| 棋盘 / 观测 | 7×7；当前行动方视角的单张棋盘 |
| 动作数 | 50，含 49 个落点和 pass |
| MLP | 49→256→128，共享主干后接策略头和价值头；52,275 个参数 |
| MyNet | 32 通道、4 个残差块，价值头隐藏维度 64；83,773 个参数 |
| 训练轮数 / 每轮自博弈 | {ma['iterations']} / {ma['train_games']} 局 |
| 每轮新旧模型评测 | {ma['update_games']} 局，双方各执黑一半；非和棋胜率 > 0.501 时接受更新 |
| 每轮对 Random 评测 | {ma['eval_games']} 局，双方各执黑一半 |
| PUCT | 每步搜索 {ma['search']} 次，C=1.0，温度 1.0 |
| 自博弈根节点噪声 | Dirichlet α=0.03，混合比例 0.25 |
| 数据增广 / 队列 | 4 种旋转×2 种翻转；最多 {ma['queue_length']:,} 个增广样本 |
| 训练 | 每轮 {ma['epochs']} 个 epoch，batch={ma['batch_size']} |
| 优化器 / 学习率 | Adam / {ma['lr']} |
| weight_decay | MLP：0.001；MyNet：0.0001 |
| 随机种子 | 主种子 {ma['seed']}；工作进程使用主种子加进程编号 |
| 搜索进程 | 每种模型 {ma['workers']} 个 CPU 进程，每进程 1 线程 |
| 训练设备 | NVIDIA RTX 3090 24 GB，物理 GPU 5；两种模型并行运行 |
| 服务器 / 软件 | 双路 Xeon Gold 6240R（48 核、96 线程），377 GiB 内存；Python 3.10.18，PyTorch 2.6.0+cu118，NumPy 2.2.6 |
| MLP 耗时 | 训练 {duration(mlp['metadata']['training_seconds'])}；含 Elo 评测共 {duration(mlp['metadata']['total_seconds'])} |
| MyNet 耗时 | 训练 {duration(mynet['metadata']['training_seconds'])}；含 Elo 评测共 {duration(mynet['metadata']['total_seconds'])} |

本次将下发配置的 240 次搜索调整为 {ma['search']} 次，以控制自博弈及历史模型评测的运行时间；训练、Random 评测和最终模型对弈均保持相同搜索次数。逐局搜索实测采用 CPU 更快，批量梯度训练使用 GPU。训练损失为策略交叉熵与价值均方误差之和。

以下每轮评测当前 best，包括未接受模型更新的轮次。胜率定义为胜局数除以全部对局数，和棋不计为胜局；第 0 轮是未训练网络加 PUCT 的基线。

{result_table(mlp['rows'])}

![MLP 对 Random 胜率](report_assets/mlp_winrate.png)

![MLP Elo 曲线](report_assets/mlp_elo.png)

{describe(mlp, 'MLP')}

Elo 使用所有接受的历史模型和初始模型，与最近两个历史模型各下 10 局、与 Random 各下 20 局，双方交换先后手。拟合时固定 Random=1000，并学习执黑偏置；和棋按双方各半个胜场计入对数似然，修正了原绘图脚本中和棋不影响拟合的问题。曲线只在保存了新模型的轮次有点，表示本实验中的相对棋力。

### 4.2 自设计模型及理由

MyNet 是一个适合小棋盘的残差卷积网络，结构如下。

![MyNet 网络结构](report_assets/mynet_structure.png)

输入为当前行动方视角的 7×7 棋盘，将其拆为己方棋子、对方棋子、空点和全 1 共四个平面。主干先经过一个 3×3 卷积（4→32 通道）、BatchNorm 和 ReLU，再经过 4 个残差块；每块包含两个 3×3 卷积和恒等捷径。策略头用 1×1 卷积降到 2 通道，展平后连接到 50 个动作，输出 log_softmax；价值头用 1×1 卷积降到 1 通道，展平后经过 49→64→1 的全连接层，使用 ReLU、dropout=0.3 和 tanh，价值范围为 [−1,1]。

围棋的气、提子和相邻棋形具有局部结构。卷积在不同位置共享参数，适合复用局部棋形；MLP 展平后需要为不同位置分别学习连接。9 层 3×3 卷积的理论感受野为 19×19，可以覆盖整个 7×7 棋盘，结合局部与全局信息。残差连接为梯度提供恒等路径，BatchNorm 有助于稳定多层网络的优化。

使用独立的棋子和空点平面，可以直接区分不同占用状态；全 1 平面在零填充边界附近产生不同响应，为网络提供边界信息。32 通道、4 个残差块的规模控制了每次搜索调用网络的开销。MyNet 共 83,773 个可训练参数，比 MLP 的 52,275 个更多，因此结果也受到参数量与正则化差异的影响，不能只归因于卷积结构。

### 4.3 MyNet 训练结果

MyNet 的逐轮对 Random 评测如下，胜率分母同样为全部 20 局。

{result_table(mynet['rows'])}

![MyNet 对 Random 胜率](report_assets/mynet_winrate.png)

![MyNet Elo 曲线](report_assets/mynet_elo.png)

{describe(mynet, 'MyNet')}

训练期间最高胜率为 {maximum:.0%}。{"首次在第 " + str(first90['iteration']) + " 轮达到至少 90%，满足第 4.3 小问要求。" if threshold_met else "尚未达到第 4.3 小问的 90% 要求。"}
{convergence}每次评测只有 20 局，单局会使胜率改变 5 个百分点；拒绝更新的轮次仍会因 Random 的落子变化而得到不同胜率。因此一次 100% 不等于真实胜率恒为 100%，也不意味着曲线会单调上升。MLP 和 MyNet 都包含 MCTS 搜索，初始网络的结果不能视为无搜索的随机策略。

### 4.4 MLP 与 MyNet 直接对弈

使用 `pit_puct_mcts.py` 加载双方训练结束时的 `best.pth.tar`。双方均使用 {duel['arguments']['search']} 次 PUCT 搜索、C=1.0、温度 1.0，不加自博弈噪声，按访问次数策略采样落子。共进行 {n_games} 局，双方各执黑 {n_games//2} 局；逐局随机种子为 {duel['arguments']['seed']} 加局编号，与训练种子分开。对弈耗时 {duration(duel['seconds'])}。

{chr(10).join(table)}

MLP 胜率为 {all_counts['mlp']/n_games:.0%}，MyNet 胜率为 {fraction:.0%}，和棋率为 {all_counts['draw']/n_games:.0%}，{success_text}。
MyNet 执黑时胜 {duel['summary']['mynet']['mynet']} 局，执白时胜 {duel['summary']['mlp']['mynet']} 局。局部卷积特征复用和残差主干是模型设计的动机；本次只比较一组训练种子和训练预算，不能据此证明任意配置下 MyNet 都更强。

MyNet 单局获胜概率的 Wilson 95% 区间约为 [{ci[0]:.1%}, {ci[1]:.1%}]（将“获胜”与“未获胜”分开统计）。{"区间包含 50%，样本规模仍限制了对优势大小的判断。" if ci[0] <= .5 <= ci[1] else "该区间描述这组随机对局的采样不确定性，不覆盖重新训练模型产生的差异。"}

### 4.5 运行记录与提交文件

训练入口为 `alphazero/train_hw4.py`，完整重现实验参数、逐轮胜负与损失、历史模型对局和最终 50 局对弈，分别保存在 `experiment.json`、`training_metrics.json`、`eval_results.json` 和 `head_to_head.json`。代码复现步骤见 `alphazero/README_复现.md`。

提交包只保留一个模型：`alphazero/checkpoint/mynet/best.pth.tar`，大小为 {best_bytes:,} 字节（{best_bytes/1024:.1f} KiB），小于 32 MB。提交包排除其余 checkpoint、虚拟环境、编译产物、build 目录与缓存；本地实验记录和模型保留用于复核。

## AI 辅助使用说明

第 4 题使用 Codex 辅助检查并修改代码、配置环境、运行训练与评测、整理日志和图表，并撰写实验报告初稿，代码修改和报告文字包含较多 AI 辅助。本文第 4 题的数据均来自本服务器实际执行的实验，原始逐轮记录和逐局对弈结果一并保存。
"""
    path = ROOT / "report.md"
    previous = path.read_text()
    prefix = previous.split("## 4 深度学习与 AlphaZero")[0]
    path.write_text(prefix + report)
    summary = dict(random_threshold_met=threshold_met, mynet_beats_mlp=comparison_met,
                   mynet_max_winrate=maximum, duel=duel["summary"], model_bytes=best_bytes)
    (ROOT / "report_assets" / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
