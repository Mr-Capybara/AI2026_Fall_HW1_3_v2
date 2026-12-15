"""Export the local Markdown report to PDF with Chinese fonts and embedded figures."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from bs4 import BeautifulSoup, NavigableString
import markdown


def escape(text):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(c, c) for c in str(text))


def convert(node, root):
    if isinstance(node, NavigableString):
        return escape(node)
    name = node.name
    content = lambda: "".join(convert(child, root) for child in node.children)
    if name == "table":
        rows = [[cell for cell in row.find_all(["th", "td"], recursive=False)]
                for row in node.find_all("tr")]
        count = max(map(len, rows))
        if count == 2:
            widths = [0.29, 0.61]
        else:
            widths = [0.90 / count] * count
        columns = "".join(r">{\raggedright\arraybackslash}p{" + str(w) + r"\linewidth}" for w in widths)
        render_row = lambda row: " & ".join("".join(convert(c, root) for c in cell.children) for cell in row) + r" \\" + "\n"
        return ("\n{\\small\n\\begin{longtable}{" + columns + "}\n\\toprule\n" +
                render_row(rows[0]) + "\\midrule\n\\endfirsthead\n\\toprule\n" +
                render_row(rows[0]) + "\\midrule\n\\endhead\n" +
                "".join(render_row(row) for row in rows[1:]) + "\\bottomrule\n\\end{longtable}\n}\n")
    if name == "img":
        source = (root / node["src"]).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Missing report figure: {source}")
        return ("\n\\begin{center}\n\\includegraphics[width=\\linewidth,height=0.66\\textheight,keepaspectratio]"
                "{\\detokenize{" + str(source) + "}}\n\\end{center}\n")
    if name == "h1":
        return "\n\\begin{center}{\\LARGE\\bfseries " + content() + "}\\end{center}\n"
    if name in ["h2", "h3", "h4", "h5", "h6"]:
        command = "section" if name == "h2" else "subsection" if name == "h3" else "subsubsection"
        return "\n\\" + command + "*{" + content() + "}\n"
    if name == "p":
        return "\n" + content() + "\n\n"
    if name in ["strong", "b"]:
        return r"\textbf{" + content() + "}"
    if name in ["em", "i"]:
        return r"\emph{" + content() + "}"
    if name == "code":
        return r"{\small\texttt{" + content() + "}}"
    if name == "pre":
        return "\n\\begin{Verbatim}[fontsize=\\scriptsize]\n" + node.get_text().rstrip() + "\n\\end{Verbatim}\n"
    if name in ["ul", "ol"]:
        environment = "itemize" if name == "ul" else "enumerate"
        return "\n\\begin{" + environment + "}\n" + content() + "\n\\end{" + environment + "}\n"
    if name == "li":
        return "\\item " + content() + "\n"
    if name == "br":
        return r"\\" + "\n"
    if name == "hr":
        return "\n\\medskip\\hrule\\medskip\n"
    if name == "a":
        return content()
    return content()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default="report.md")
    parser.add_argument("--output", default="report.pdf")
    args = parser.parse_args()
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    html = markdown.markdown(source.read_text(), extensions=["tables", "fenced_code"])
    body = convert(BeautifulSoup(html, "html.parser"), source.parent)
    header = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=22mm]{geometry}
\usepackage{fontspec,xeCJK,graphicx,longtable,booktabs,array,fancyvrb}
\usepackage[unicode,hidelinks]{hyperref}
\setmainfont{DejaVu Serif}
\setsansfont{DejaVu Sans}
\setmonofont{DejaVu Sans Mono}[Scale=0.85]
\setCJKmainfont{Noto Serif CJK SC}
\setCJKsansfont{Noto Sans CJK SC}
\setCJKmonofont{Noto Sans Mono CJK SC}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.2}
\hypersetup{pdftitle={作业3：深度学习},pdfauthor={尹泽华 2023010372}}
\begin{document}
"""
    backup = source.parent / "experiment_backups"
    backup.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pdf-", dir=backup) as directory:
        tex = Path(directory) / "report.tex"
        tex.write_text(header + body + "\n\\end{document}\n")
        environment = dict(os.environ, TEXMFVAR="/tmp/hw4-texmf-var", TEXMFCONFIG="/tmp/hw4-texmf-config")
        command = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"]
        for _ in range(2):
            result = subprocess.run(command, cwd=directory, env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                print(result.stdout[-12000:])
                raise RuntimeError("PDF export failed")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(directory) / "report.pdf", output)
    print(output)


if __name__ == "__main__":
    main()
