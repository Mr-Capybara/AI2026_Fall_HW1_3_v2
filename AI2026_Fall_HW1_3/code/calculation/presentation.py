"""本地 MathML 排版；题目不给出逐步代入公式。"""

from html import escape


def tag(name, body, **attrs):
    attributes = ''.join(f' {key}="{escape(str(value), quote=True)}"' for key, value in attrs.items())
    return f'<{name}{attributes}>{body}</{name}>'


def matrix(values):
    body = ''.join(tag('mtr', ''.join(tag('mtd', tag('mn', escape(str(x)))) for x in line)) for line in values)
    content = tag('mo', '[') + tag('mtable', body, columnspacing='0.9em', rowspacing='0.35em') + tag('mo', ']')
    return tag('math', tag('mrow', content), xmlns='http://www.w3.org/1998/Math/MathML')


def block(caption, values):
    return f'<div class="math-block"><span class="math-caption">{escape(caption)}</span>{matrix(values)}</div>'


def statement_html(section):
    key, data = section['id'], section.get('display_data', {})
    html = '<p>' + escape(section['text']) + '</p>'
    if key == 'nnA':
        html += '<p>本题仅考虑FFN子层，不包含注意力、残差连接、归一化或Dropout。token的位置从1开始编号。</p>'
    elif key == 'nnB':
        formula = tag('mi', 'y') + tag('mo', '=') + tag('mo', '(') + tag('msub', tag('mi', 'W') + tag('mn', '0'))
        formula += tag('mo', '+') + tag('mi', 'B') + tag('mi', 'A') + tag('mo', ')') + tag('mi', 'x')
        html += tag('math', tag('mrow', formula), xmlns='http://www.w3.org/1998/Math/MathML')
        html += '<p>不考虑偏置、Dropout、缩放系数和正则化；只考虑数据损失。涉及两种实现的输出比较时，均不考虑浮点误差。</p>'
    elif key in ['atA', 'atB']:
        html += '<p>矩阵每行对应的 token 顺序：' + ' → '.join(escape(x) for x in data['tokens']) + '。</p>'
        html += block('K 矩阵', data['k']) + block('V 矩阵', data['v'])
        html += '<p>向量填写四个分量，以逗号分隔，可使用分数。'
        html += 'query 与输出分别计分；输出按你实际填写的 query 核对，不限定唯一构造。构造时请保留范数余量，避免舍入后超出约束。</p>'
        if key == 'atB':
            html += '<p>q₄、K、V 都按前两列与后两列拆成两个头；每个头内部只在 token 维度上归一化。</p>'
    elif key == 'atC':
        html += f'<p>本题 Top-k 的 k={data["k"]}，Top-p 的 p={data["threshold"]:g}。集合用 token 名称填写，如 A,C，顺序不限。</p>'
        html += '<p>温度仅改变输出 logits 的缩放；本小题与注意力矩阵的计算相互独立。</p>'
    return html


def label_html(field):
    return escape(field['label'])
