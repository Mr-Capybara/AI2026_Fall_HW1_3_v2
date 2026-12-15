"""第 3 题：构造注意力 query，以及比较 LLM 解码方式。"""

import math


def softmax(values):
    offset = max(values)
    exp = [math.exp(x - offset) for x in values]
    total = sum(exp)
    return [x / total for x in exp]


def attend(query, keys, values):
    scores = [sum(q * k for q, k in zip(query, key)) / math.sqrt(len(query))
              for key in keys]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("向量数值过大，请检查输入。")
    weights = softmax(scores)
    out = [sum(p * v[j] for p, v in zip(weights, values))
           for j in range(len(values[0]))]
    return scores, weights, out


def build_attention(b):
    r, f = b.rng, b.field
    # 每个头内部做共同的有符号坐标置换，保持原题的可构造性。
    order = r.sample([0, 1], 2) + r.sample([2, 3], 2)
    signs = [r.choice([-1, 1]) for _ in range(4)]
    transform = lambda vector: [vector[j] * sign for j, sign in zip(order, signs)]
    scales = [r.choice([1, 2]), r.choice([1, 2])]
    keys = [transform(vector) for vector in [[0, 1, -1, 0], [1, 0, 1, 1],
                                             [0, -1, 0, -1], [-1, 0, -1, -1]]]
    keys = [[value * scales[j // 2] for j, value in enumerate(key)] for key in keys]
    magnitude = r.choice([1, 2, 4])
    values = [[magnitude if i == j else 0 for j in range(4)] for i in range(4)]
    s = b.section(
        "atA", "3A 因果掩码与注意力机制", 8, "",
        "考虑将“他｜喜欢｜苹果”翻译为英文，三个中文 token 组成当前输入前缀。"
        "K、V 的行依次对应这三个 token；每个 query 和 key 的维度为 4。"
        "请构造一个非零 q₃，使“他”的注意力权重严格大于其余两个 token，且 ‖q₃‖₂≤1。"
        "只需给出一种可行构造，不要求使该权重达到全局最大值。",
    )
    witness = transform([0, 0.5, -0.5, 0])
    s["display_data"] = dict(k=keys[:3], v=values[:3], tokens=["他", "喜欢", "苹果"])
    f(s, "mask", "并行计算三个位置时，位置 2 的 query 可以使用哪些 key？", "past_self", 2,
      "判断哪些位置的信息在预测下一个 token 时已经可用。",
      [("past_self", "仅位置 1、2；位置 3 在 Softmax 前被屏蔽"),
       ("all", "位置 1、2、3；训练时已经知道整个句子，所以无需屏蔽"),
       ("past_only", "仅位置 1；当前位置也必须屏蔽"),
       ("zero_score", "三个位置均参与归一化，只将位置 3 的分数改为 0")])
    f(s, "query", "填写 q₃ 的四个分量", dict(check="query", keys=keys[:3],
      heads=[[0, 4]], targets=[0], example=witness), 4,
      "比较 q 与各 key 的点积，同时检查完整向量的范数。", kind="vector")
    f(s, "output", "使用你填写的 q₃，填写注意力输出 y₃ 的四个分量",
      dict(check="attention_output", query_field="atA.query", keys=keys[:3],
           values=values[:3], heads=[[0, 4]]), 2,
      "输出应与自己填写的 query 一致；可见位置的权重应归一化。", kind="vector")

    s = b.section(
        "atB", "3B 多头注意力", 7, "",
        "生成“He”后，输入前缀变为“他｜喜欢｜苹果｜He”。K、V 已是投影结果，"
        "前两列与后两列分别属于两个头。请构造一个非零 q₄，满足完整四维向量的 ‖q₄‖₂≤1；"
        "第 1 个头对“喜欢”的权重严格最大，第 2 个头对“He”的权重严格最大。",
        visual={"kind": "heads"},
    )
    s["display_data"] = dict(k=keys, v=values, tokens=["他", "喜欢", "苹果", "He"])
    f(s, "query", "填写 q₄ 的四个分量", dict(check="query", keys=keys,
      heads=[[0, 2], [2, 4]], targets=[1, 3], example=transform([0.5, 0, -0.5, -0.5])),
      3, "两个头分别比较自己的点积；范数约束作用于完整 q₄。", kind="vector")
    f(s, "output", "使用你填写的 q₄，填写两个头依次拼接后的四维输出",
      dict(check="attention_output", query_field="atB.query", keys=keys,
           values=values, heads=[[0, 2], [2, 4]]), 2,
      "各头使用自己的 key 维度缩放并独立归一化，最后按头编号拼接。", kind="vector")
    f(s, "heads", "哪一种计算方式符合本题的多头注意力？", "independent", 2,
      "多个头需要形成各自的注意力分布。",
      [("independent", "每头用二维点积除以 √2，分别 Softmax，再分别加权并拼接"),
       ("shared", "先计算四维点积并 Softmax，两头共享该分布，再拆分输出"),
       ("add", "各头独立计算后将两个二维输出相加，得到最终二维输出"),
       ("full_scale", "每头独立计算，但都按完整四维 key 除以 2")])

    counts = r.choice([[40, 25, 18, 10, 7], [36, 28, 19, 11, 6], [42, 24, 17, 10, 7]])
    names = r.sample(list("ABCDE"), 5)
    ranked = list(zip(names, counts))
    k = r.choice([2, 3])
    threshold = r.choice([0.6, 0.75, 0.9])
    cumulative, nucleus = 0, []
    for name, count in ranked:
        nucleus.append(name)
        cumulative += count
        if cumulative >= round(threshold * 100):
            break
    table = list(ranked)
    r.shuffle(table)
    s = b.section(
        "atC", "3C LLM解码", 6, "",
        "下表给出同一步、同一组固定 logits 在 T=1 时的输出概率，候选仅有 A–E。"
        "可上网学习LLM Decode 参数的含义，并回答下列问题。",
        {"headers": ["候选 token", "T=1 的概率"], "rows": [[name, f"{count}%"] for name, count in table]},
    )
    s["display_data"] = dict(k=k, threshold=threshold, probability_token=names[1])
    f(s, "greedy", "贪心解码输出哪个 token？", names[0], 1,
      "贪心解码只看本步概率最大者。", [(name, name) for name in "ABCDE"])
    f(s, "topk", f"Top-k（k={k}）可能采样到哪些 token？", dict(check="token_set", tokens=names[:k]),
      1, "填写保留集合，不是一次随机采样的结果；顺序不限。", kind="tokens")
    f(s, "topp", f"Top-p（p={threshold:g}）可能采样到哪些 token？", dict(check="token_set", tokens=nucleus),
      1, "先排序，再找满足累计概率阈值的最短前缀。", kind="tokens")
    f(s, "renormalized", f"仅做 Top-k（k={k}）后，采样到 {names[1]} 的概率",
      counts[1] / sum(counts[:k]), 1, "截断后应重新归一化，分母不再包括被删除的候选。")
    f(s, "temperature", "保持 logits 固定，将 T 从 1 升至 2，哪项判断正确？", "rank_same", 2,
      "分别考虑概率的集中程度、token 排序和贪心决策；升温不指定某次采样结果。",
      [("rank_same", "分布更平缓，排序不变；贪心结果不变，但随机采样的概率改变"),
       ("greedy_changes", "分布更平缓，因此贪心解码会改选概率较小的 token"),
       ("topk_count", "升温会让固定 k 的 Top-k 保留更多 token"),
       ("always_tail", "升温后每次随机采样都会选中原来概率最小的 token")])

    while True:
        pa = r.choice([0.55, 0.60, 0.65])
        pax = r.choice([0.51, 0.55, 0.60])
        pbx = r.choice([0.85, 0.90, 0.95])
        if (1 - pa) * pbx > pa * pax + 0.02:
            break
    paths = [f"{prefix}→{last}" for prefix in "AB" for last in "XY"]
    s = b.section(
        "atD", "3D 贪心解码与束搜索", 4, "",
        "考虑一个恰好生成两个 token 后停止的模型。第一步候选为 A、B；第二步候选为 X、Y。"
        "下表列出全部条件概率。用序列联合概率评分。"
        "束宽为 B 的搜索每步保留联合概率最大的B个前缀，最后返回评分最高的完整序列。",
        {"headers": ["生成条件", "候选", "概率"], "rows": [
            ["第一步", "A / B", f"{pa:g} / {1-pa:.2f}"],
            ["第一步已生成 A", "X / Y", f"{pax:g} / {1-pax:.2f}"],
            ["第一步已生成 B", "X / Y", f"{pbx:g} / {1-pbx:.2f}"],
        ]},
    )
    s["display_data"] = dict(pa=pa, pax=pax, pbx=pbx)
    f(s, "greedy", "逐步贪心解码返回哪条序列？", "A→X", 1,
      "每一步只保留当前条件概率最大的候选。", [(path, path) for path in paths])
    f(s, "beam", "束宽为 2 的搜索最终返回哪条序列？", "B→X", 2,
      "先保留两个前缀，再比较完整序列的联合概率。", [(path, path) for path in paths])
    f(s, "guarantee", "从本例可以得出什么结论？", "limited", 1,
      "区分本例的搜索结果与一般有限束宽搜索的保证。",
      [("limited", "保留多个前缀可找到贪心遗漏的更优序列，但一般有限束宽仍不保证全局最优"),
       ("guarantee", "只要束宽大于 1，任意生成长度下都能保证找到全局最优序列"),
       ("sampling", "束搜索是按概率随机选择两个 token，因此每次结果都不同")])
