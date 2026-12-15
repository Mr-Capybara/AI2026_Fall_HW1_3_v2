"""第2题：逐位置前馈网络与低秩微调。"""


def build_neural(b):
    r, f = b.rng, b.field
    n, d = r.choice([4, 5, 6, 8]), r.choice([4, 6, 8])
    hidden = d * r.choice([2, 3, 4])
    token, unit = r.randint(2, n - 1), r.randint(1, hidden)
    multiple, negative = r.choice([2, 3]), -r.randint(1, 4)
    s = b.section(
        "nnA", "2A 逐位置前馈网络", 7, "",
        "Transformer中的逐位置前馈网络（FFN）对序列中的每个token使用同一个两层MLP。"
        "两个全连接层之间使用ReLU，均不使用偏置，输出维度与输入维度相同。",
        {"headers": ["项目", "配置"], "rows": [
            ["序列长度", str(n)],
            ["每个token的特征维度", str(d)],
            ["第一个全连接层", f"{d} → {hidden}"],
            ["中间激活函数", "ReLU"],
            ["第二个全连接层", f"{hidden} → {d}"],
        ]}, {"kind": "ffn"},
    )
    s["display_data"] = dict(n=n, d=d, hidden=hidden, token=token,
                             unit=unit, multiple=multiple, negative=negative)
    f(s, "locality", f"只改变第{token}个token的输入向量，哪些位置的FFN输出可能改变？",
      "one", 2, "先判断FFN是否在不同token之间传递信息。",
      [("one", f"只可能影响第{token}个token对应的输出"),
       ("all", "所有token对应的输出都可能改变"),
       ("neighbors", f"只可能影响第{token-1}、{token+1}个token对应的输出"),
       ("none", "所有位置的输出都不会改变")])
    f(s, "params", "该FFN的可学习参数总数", 2 * d * hidden, 1,
      "统计两层权重，注意同一组权重在不同位置的使用方式。")
    f(s, "sharing", f"将序列长度由{n}增加到{n*multiple}，其余配置不变，参数量和前向计算量分别怎样变化？",
      "same_more", 1, "区分参数的数量与一组参数参与运算的次数。",
      [("same_more", f"参数量不变，计算量变为原来的{multiple}倍"),
       ("both_more", f"参数量和计算量都变为原来的{multiple}倍"),
       ("both_same", "参数量和计算量都不变"),
       ("more_same", f"参数量变为原来的{multiple}倍，计算量不变")])
    f(s, "linearity", "删除两层之间的ReLU后，能否用一个不含偏置的全连接层表示同一映射？",
      "yes", 1, "考虑两个线性变换的复合。",
      [("yes", "可以，两层权重的乘积可以作为新层的权重"),
       ("no_depth", "不可以，只要有两层就一定是非线性映射"),
       ("no_sharing", "不可以，位置之间共享参数会引入非线性")])
    f(s, "gradient", f"第{token}个token的第{unit}个隐藏单元在ReLU前的值为{negative}。只考虑数据损失，以下说法哪项正确？",
      "local_zero", 2, "区分单个token的梯度贡献与共享参数收到的总梯度。",
      [("local_zero", "该token经此单元传回的梯度为0，但共享权重仍可能收到其他token的梯度"),
       ("all_zero", "该单元输入侧的共享权重在本次反向传播中的梯度一定全部为0"),
       ("learning_rate", "只要增大学习率，该token就能经此单元传回非零梯度"),
       ("nonzero_loss", "只要损失不为0，每个token经每个隐藏单元传回的梯度都不为0")])

    out_dim, in_dim = r.choice([8, 12, 16, 24]), r.choice([8, 12, 16])
    rank = r.choice([1, 2, 4])
    s = b.section(
        "nnB", "2B 低秩微调（LoRA）", 8, "",
        "小宣希望使用LoRA微调一个预训练线性层。输入为x，输出为y，冻结原权重W₀，"
        "使用低秩分支BA表示权重变化。各矩阵的形状与初始值如下。",
        {"headers": ["参数", "形状", "初始值"], "rows": [
            ["W₀", f"{out_dim} × {in_dim}", "预训练权重"],
            ["A", f"{rank} × {in_dim}", "较小的随机值"],
            ["B", f"{out_dim} × {rank}", "全0"],
        ]},
    )
    s["display_data"] = dict(out_dim=out_dim, in_dim=in_dim, rank=rank)
    f(s, "trainable", "按照LoRA的设置，应更新哪些参数？", "ab", 1,
      "区分原有权重与低秩分支中的参数。",
      [("ab", "只更新A、B"),
       ("all", "同时更新W₀、A、B"),
       ("base", "只更新W₀"),
       ("b", "始终只更新B，A不参与训练")])
    f(s, "params", "该LoRA分支的可训练参数总数", rank * (in_dim + out_dim), 1,
      "按矩阵形状统计需要训练的参数。")
    f(s, "initial", "使用表中的初始值进行第一次前向传播，输出与原预训练线性层相比如何？",
      "same", 1, "检查初始的低秩分支对输出有什么贡献。",
      [("same", "完全相同"),
       ("different", "一定不同，因为A使用了随机初始值"),
       ("zero", "输出一定为0，因为B为0"),
       ("invalid", "无法计算，因为A和B的形状不同")])
    f(s, "gradient", "设损失对输出的梯度g不为零，且Ax不为零。使用表中的初始值，第一次反向传播关于A、B的梯度分别怎样？",
      "a_zero", 2, "沿两次矩阵乘法的依赖关系应用链式法则。",
      [("a_zero", "关于A的梯度为0，关于B的梯度不为0"),
       ("b_zero", "关于A的梯度不为0，关于B的梯度为0"),
       ("both_zero", "关于A、B的梯度都为0"),
       ("neither_zero", "关于A、B的梯度都不为0")])
    f(s, "both_zero", "若将A、B都初始化为全0，仅用数据损失的梯度进行普通SGD更新，能否离开这个初始状态？",
      "stuck", 1, "检查两组参数在初始时能否获得梯度。",
      [("stuck", "不能，两组参数都无法获得非零梯度"),
       ("learn", "可以，A、B会在第一次更新时同时变为非零"),
       ("larger_lr", "只要学习率足够大就可以")])
    f(s, "merge", "训练后固定所有参数，将W₀与BA相加并合并成一个线性层。对相同输入，新层的输出与原来的两条分支相比如何？",
      "same", 2, "考虑矩阵乘法对加法的分配关系。",
      [("same", "完全相同，可以用合并后的权重直接推理"),
       ("approx", "只能近似相同，因为低秩分支无法与原权重相加"),
       ("twice", "变为原来的两倍，因为两条分支都被保留"),
       ("base_only", "只剩下原预训练层的输出，低秩分支的效果会消失")])
