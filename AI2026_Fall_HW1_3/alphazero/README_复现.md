# 第四题实验复现

实验环境为 Python 3.10.18、PyTorch 2.6.0+cu118；其余依赖版本见 `requirements-hw4.txt`。
在新环境中先安装适合本机设备的 PyTorch，再安装其他依赖并编译棋盘：

```bash
python -m pip install -r requirements-hw4.txt
bash compile_all_env.sh
PYTHONPATH=. python -m unittest discover -s test_examples -p test_hw4_pipeline.py -v
```

## 训练

从本目录运行。两种模型各训练 30 轮，每轮 20 局自博弈，PUCT 搜索 96 次。
`--device cuda` 用 GPU 批量训练，`--worker-device cpu` 用 CPU 搜索。
无 GPU 时可将 `--device` 改为 `cpu`。`--workers` 根据可用 CPU 核数调整。
下面使用的是本次服务器中空闲的物理 5 号 GPU，其他机器请相应修改编号。

```bash
export CUDA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python train_hw4.py mlp --search 96 --workers 10 --device cuda --elo-games 10 --elo-window 2
python train_hw4.py mynet --search 96 --workers 10 --device cuda --elo-games 10 --elo-window 2
```

两条命令也可以在资源充足时并行运行；`run_hw4_experiments.py` 使用这一方式，随后自动进行 50 局模型对弈。
`alphazero_parallel.py` 的命令行入口同样支持这些选项。

训练目录含 `experiment.json`（完整参数和运行时间）、`training_metrics.json`（逐轮胜负、更新与损失）、
`log.txt`、`eval_results.json`（历史模型循环赛）、`elo.json` 和 `elo.png`。
每轮对 Random 评测 20 局，双方各执黑 10 局；新旧模型评测也各执黑 10 局，按搜索策略采样落子。
更新胜率以非和棋对局为分母，严格大于 0.501 时接受更新；报告中的 Random 胜率以全部 20 局为分母。
第 0 轮是未训练网络加 PUCT 的基线，不能当成单独的网络推理效果。

输出目录存在模型时程序会拒绝覆盖。试跑请指定独立目录，例如：

```bash
python train_hw4.py mynet --iterations 2 --train-games 4 --update-games 4 --eval-games 4 --search 32 --workers 2 --epochs 2 --batch-size 64 --elo-games 4 --elo-window 1 --checkpoint ../../experiment_backups/mynet_smoke
```

## 对弈

```bash
python pit_puct_mcts.py --games 50 --search 96 --workers 10 --seed 2023010372
```

双方各执黑 25 局，均使用相同的 96 次 PUCT 搜索和访问次数策略采样。
随机种子逐局固定，使用与训练不同的种子；逐局记录及汇总保存在 `checkpoint/head_to_head.json`。
提交包只保留 MyNet 的最佳参数。复现两模型对弈时，需要先重新训练 MLP，或使用本地保留的实验目录。

## 本次运行修正

- 优化器实际使用配置中的学习率；本次设为 Adam 0.001。
- 复制训练器保留训练配置；价值损失先统一为一维，避免列向量目标广播成矩阵。
- 新旧模型采用随机策略，避免同一先后手重复完全相同的对局。
- 历史模型对 Random 的评测向工作进程传入实际 checkpoint 文件名。
- 每轮保存评测结果，包括拒绝更新的轮次；独立保存每轮训练损失、参数和时间。
- Elo 以 Random=1000 初始化并固定基线，拟合先后手偏置；和棋按双方各半胜计入拟合。
