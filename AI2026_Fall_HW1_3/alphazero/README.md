# 第4题：深度学习与AlphaZero

具体任务与提交要求见作业根目录中的 [AI2026_HW1_3.pdf](../AI2026_HW1_3.pdf)。

## 环境准备

建议使用 Linux。请先安装 PyTorch，并准备 C/C++ 编译器，在本目录执行：

```bash
python -m pip install -r requirements.txt
bash compile_all_env.sh
```

## 代码迁移

请复用在 HW2 中完成的以下函数：

- `mcts/puct_mcts.py`：`puct_action_select`、`evaluate_leaf`。
- `self_play.py`：`capture_sample`、`value_targets`。

可以直接用本人完成的这两个文件替换对应文件，保留本次的训练脚本。

在 `model/example_net.py` 的 `MyNet` 类中实现自己设计的模型。输入为二维棋盘，输出格式参考已提供的 `MLPNet`。

## 运行

运行前，请修改脚本主函数中的模型、训练参数和保存路径。MLP 与自设计模型使用不同的保存目录，多进程数通过 `N_WORKER` 调整。

```bash
python alphazero.py           # 单进程调试与训练
python alphazero_parallel.py  # 多进程训练
```

训练脚本会保存模型并绘制 Elo 曲线。修改 `pit_puct_mcts.py` 中的模型与加载路径后，运行对弈：

```bash
python pit_puct_mcts.py
```
