"""固定学号题组与逐项判题；仅依赖 Python 标准库。"""

from __future__ import annotations
import hashlib
import math
import random
import re
import secrets
from fractions import Fraction

VERSION = "2026-fall-hw3-v3"
SEED_VERSION = "2026-fall-hw3-v2"


def identity(mode="student", student_id="", practice_seed=None, version=VERSION):
    if version != VERSION:
        raise ValueError("记录与本次作业不匹配，请选择本作业导出的计算题记录。")
    if mode == "student":
        student_id = str(student_id).strip()
        if (
            not student_id.isascii()
            or not student_id.isdigit()
            or not 4 <= len(student_id) <= 20
        ):
            raise ValueError("请输入 4–20 位数字学号。")
        return {"mode": mode, "student_id": student_id, "version": VERSION}
    if mode == "practice":
        seed = secrets.randbelow(2**32) if practice_seed is None else int(practice_seed)
        if not 0 <= seed < 2**32:
            raise ValueError("练习题种子超出范围。")
        return {"mode": mode, "practice_seed": seed, "version": VERSION}
    raise ValueError("未知题组模式。")


class Builder:
    def __init__(self, rng):
        self.rng, self.sections, self.answers = rng, [], {}

    def section(self, key, title, points, source, text, table=None, visual=None):
        part = dict(
            id=key,
            title=title,
            points=points,
            source=source,
            text=text,
            table=table,
            visual=visual,
            fields=[],
        )
        self.sections.append(part)
        return part

    def field(self, section, suffix, label, expected, points, hint, options=None, kind=None):
        key = section["id"] + "." + suffix
        field = dict(
            id=key,
            label=label,
            points=points,
            hint=hint,
            kind=kind or ("choice" if options else "number"),
        )
        if options:
            options = [{"value": k, "label": v} for k, v in options]
            self.rng.shuffle(options)
            field["options"] = options
        section["fields"].append(field)
        self.answers[key] = expected


def generate_question(request):
    ident = identity(**request)
    token = ident.get("student_id", str(ident.get("practice_seed")))
    digest = hashlib.sha256((VERSION + ident["mode"] + token).encode()).hexdigest()
    # 保留原来的随机种子规则，使第3题的数值和选项顺序保持不变。
    seed_digest = hashlib.sha256((SEED_VERSION + ident["mode"] + token).encode()).hexdigest()
    # 两道大题独立随机流，修改一道题的内部采样不会改变另一道题。
    from neural import build_neural
    from attention import build_attention

    parts, expected = [], {}
    for topic, build in [("nn", build_neural), ("at", build_attention)]:
        rng = random.Random(
            int(hashlib.sha256((seed_digest + topic).encode()).hexdigest(), 16)
        )
        b = Builder(rng)
        build(b)
        from presentation import statement_html, label_html
        for section in b.sections:
            section["statement_html"] = statement_html(section)
            for field in section["fields"]:
                field["label_html"] = label_html(field)
        parts.extend(b.sections)
        expected.update(b.answers)
    public = dict(
        identity=ident,
        question_id=digest[:16],
        sections=parts,
        source_label=(
            "学号 " + token if ident["mode"] == "student" else "随机练习 " + token
        ),
        tolerance="数值可填整数、小数或分数；近似结果四舍五入保留至少 3 位小数，整数和精确有限小数无需补零。绝对容差 0.0005，相对容差 0.0001（边界含极小浮点误差余量）。",
    )
    return public, expected


def parse_number(value):
    if isinstance(value, bool):
        raise ValueError("请填写数值。")
    text = str(value).strip()
    if len(text) > 80:
        raise ValueError("数值过长。")
    try:
        x = float(Fraction(text)) if "/" in text else float(text)
    except (ValueError, ZeroDivisionError, OverflowError):
        raise ValueError("请填写有限小数或分数（例如 1/3）。") from None
    if not math.isfinite(x):
        raise ValueError("不接受 NaN 或无穷大。")
    return x


def parse_vector(value, size=4):
    if not isinstance(value, str) or len(value) > 400:
        raise ValueError(f"请填写 {size} 个有限数值，用逗号分隔。")
    value = value.strip().strip("[]()（）［］").replace("，", ",").replace("、", ",")
    parts = re.split(r"[,;；\s]+", value.strip())
    if len(parts) != size or any(not part for part in parts):
        raise ValueError(f"向量需要 {size} 个分量，可用逗号或空格分隔。")
    return [parse_number(part) for part in parts]


def grade_value(value, expected, answers):
    if not isinstance(expected, dict):
        if isinstance(expected, str):
            return str(value) == expected, ""
        return math.isclose(parse_number(value), expected, abs_tol=0.0005 + 1e-12, rel_tol=0.0001), ""
    kind = expected["check"]
    if kind == "token_set":
        if not isinstance(value, str) or len(value) > 100:
            raise ValueError("请用逗号分隔 token 名称，如 A,C。")
        parts = re.split(r"[,，、;；\s]+", value.strip().strip("{}[]()（）"))
        parts = [part.upper() for part in parts]
        if not parts or any(part not in "ABCDE" or len(part) != 1 for part in parts) or len(set(parts)) != len(parts):
            raise ValueError("请填写不重复的候选 token，用逗号分隔，如 A,C。")
        return set(parts) == set(expected["tokens"]), ""
    if kind == "query":
        vector = parse_vector(value)
        if math.hypot(*vector) > 1 + 1e-6:
            return False, "完整 query 向量的 2 范数超过 1。"
        for index, ((start, stop), target) in enumerate(zip(expected["heads"], expected["targets"]), 1):
            scores = [sum(vector[j] * key[j] for j in range(start, stop)) for key in expected["keys"]]
            if not all(scores[target] > score for j, score in enumerate(scores) if j != target):
                return False, f"第 {index} 个注意力分布中，目标 token 的权重没有严格大于其余 token。"
        return True, ""
    if kind == "attention_output":
        from attention import attend
        query_text = answers.get(expected["query_field"], "")
        if not str(query_text).strip():
            raise ValueError("请先填写本小题的 query，再核对与它对应的输出。")
        query, output = parse_vector(query_text), parse_vector(value)
        wanted = []
        for start, stop in expected["heads"]:
            wanted.extend(attend(query[start:stop], [key[start:stop] for key in expected["keys"]],
                                 [item[start:stop] for item in expected["values"]])[2])
        return all(math.isclose(actual, target, abs_tol=0.0005 + 1e-12, rel_tol=0.0001)
                   for actual, target in zip(output, wanted)), ""
    raise ValueError("未知的答案类型。")


def check_answer(request, answers, section_id=None):
    question, expected = generate_question(request)
    if not isinstance(answers, dict):
        raise ValueError("答案记录格式不正确。")
    results, sections = {}, {}
    valid_sections = {s["id"] for s in question["sections"]}
    if section_id is not None and section_id not in valid_sections:
        raise ValueError("小题编号不正确。")
    for section in question["sections"]:
        if section_id and section["id"] != section_id:
            continue
        for field in section["fields"]:
            key, value = field["id"], answers.get(field["id"], "")
            result = {"state": "empty", "message": "尚未填写", "earned": 0}
            if value is not None and str(value).strip() != "":
                try:
                    good, detail = grade_value(value, expected[key], answers)
                    result = dict(
                        state="correct" if good else "wrong",
                        message="正确" if good else "答案未通过。" + (detail or "自查提示：" + field["hint"]),
                        earned=field["points"] if good else 0,
                    )
                except ValueError as exc:
                    result = dict(state="invalid", message=str(exc), earned=0)
            results[key] = result
        keys = [f["id"] for f in section["fields"]]
        sections[section["id"]] = dict(
            passed=all(results[k]["state"] == "correct" for k in keys),
            earned=round(sum(results[k]["earned"] for k in keys), 4),
            total=section["points"],
        )
    topics = {}
    for topic in ["nn", "at"]:
        ids = [s["id"] for s in question["sections"] if s["id"].startswith(topic)]
        checked = all(k in sections for k in ids)
        topics[topic] = dict(
            passed=checked and all(sections[k]["passed"] for k in ids),
            earned=round(sum(sections[k]["earned"] for k in ids if k in sections), 4),
            complete_check=checked,
            total=sum(s["points"] for s in question["sections"] if s["id"].startswith(topic)),
        )
    return dict(
        identity=question["identity"],
        question_id=question["question_id"],
        fields=results,
        sections=sections,
        topics=topics,
        all_correct=all(t["passed"] for t in topics.values()),
    )
