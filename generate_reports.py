"""Build offline lab reports from saved notebook outputs. Never execute notebook code."""
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import json
import re

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"
MD = MarkdownIt("commonmark", {"html": False}).enable("table")
FORMAT = HtmlFormatter(cssclass="python", style="friendly")
CSS = (ROOT / "report.css").read_text(encoding="utf-8") + FORMAT.get_style_defs(".python")
TITLES = {4: "Гибридный поиск в Qdrant", 5: "Дообучение диалоговой LLM с LoRA",
          6: "Агент для поиска подтверждённых фактов"}
TOPICS = {4: "SberQuAD · E5 · BM25", 5: "Qwen2.5 · DailyDialog", 6: "Qwen2.5 · HTTP API · Qdrant"}


class Table(HTMLParser):
    """Keep only the cell text from pandas, dropping inline styles, IDs and scripts."""
    def __init__(self, html):
        super().__init__()
        self.rows = []
        self.cell = None
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.rows[-1].append("".join(self.cell).strip())
            self.cell = None

    def render(self):
        def row(values, tag):
            return "<tr>" + "".join(f"<{tag}>{escape(x)}</{tag}>" for x in values) + "</tr>"
        body = "".join(row(r, "td") for r in self.rows[1:])
        return ('<div class="scroll" tabindex="0"><table><thead>' + row(self.rows[0], "th")
                + "</thead><tbody>" + body + "</tbody></table></div>")


def render_output(output, tables, streams, heading):
    data = output.get("data", {})
    if output["output_type"] == "error":
        raise ValueError(f"{heading}: {output['ename']} — {output['evalue']}")
    if "image/png" in data:
        png = "".join("".join(data["image/png"]).split())
        return f'<img alt="{escape(heading)}" src="data:image/png;base64,{png}">'
    if "text/html" in data:
        table = Table("".join(data["text/html"]))
        if table.rows:
            tables.append(table.rows)
            return table.render()
    text = "".join(output.get("text", data.get("text/plain", ""))).strip()
    if not text:
        return ""
    streams.append(text)
    return "".join(f'<pre class="output">{escape(part)}</pre>'
                   for part in re.split(r"\n\s*\n(?=Вопрос:)", text))


def overview(n, tables, streams):
    """Derive summary numbers from the saved evidence, not the prose in REPORT.md."""
    if n == 4:
        rows, = [t[1:] for t in tables if "alpha" in t[0] and "MRR@10" in t[0]]
        best = max(rows, key=lambda r: float(r[4]))
        return [("Лучшее α", f"{float(best[1]):g}"), ("MRR@10", best[4]),
                ("Accuracy@1", f"{float(best[2]):.2%}")], (
            f"При α = {float(best[1]):g} значение MRR@10 составило {best[4]}. "
            f"Для одного BM25 оно равно {rows[0][4]}, для E5 — {rows[-1][4]}. "
            "Параметр подобран на этой же выборке. Для другого корпуса нужен новый замер.")
    if n == 5:
        rows, = [t[1:] for t in tables if "BLEU-4" in t[0] and len(t) == 4]
        metrics = [(name, f"{rows[0][i]} → {rows[1][i]}") for i, name in [(2, "BLEU-4"), (3, "METEOR")]]
        return metrics, ("Сравнение с эталоном отражает совпадение формулировок. "
                         "Для оценки полезности и безопасности нужно читать сами ответы, особенно пример №0.")
    states = re.findall(r"Статус:\s*(\w+)", "\n".join(streams))
    if not states:
        raise ValueError("Нет журнала запусков агента")
    return [("Запусков", len(states)), ("С цитатой", states.count("answered")),
            ("Без ответа", len(states) - states.count("answered"))], (
        "В демонстрации есть два намеренных ограничения — неизвестный термин и бюджет в один шаг. "
        "Остановку без цитаты в этих сценариях проверяем отдельно от точности ответов.")


def page(n, content):
    title = TITLES.get(n, "Лабораторные работы")
    links = "".join(f'<a href="lab_{k}.html" {"aria-current=page" if n == k else ""}>ЛР {k}</a>'
                    for k in TITLES)
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · LLM 2026</title><style>{CSS}</style></head>
<body class="lab{n}" id="top"><header><nav><a class="brand" href="index.html">LLM / 2026</a>
{links}<button onclick="window.print()">Печать</button></nav></header>{content}
<footer><a href="#top">↑ В начало</a> · ИТМО / LLM 2026</footer></body></html>"""


def build(n):
    folder = ROOT / f"lab_{n}"
    cells = json.loads((folder / f"lab_{n}.ipynb").read_text(encoding="utf-8-sig"))["cells"]
    report = (folder / "REPORT.md").read_text(encoding="utf-8-sig")
    sections = [("Введение", [])]
    tables, streams = [], []
    for cell in cells:
        if "manual-query" in cell.get("metadata", {}).get("tags", []):
            continue
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            source = re.sub(r"^# .*?$|^\[Задание\].*?$", "", source, flags=re.M)
            for block in re.split(r"(?m)(?=^## )", source):
                if block.startswith("## "):
                    heading, _, block = block.partition("\n")
                    sections.append((re.sub(r"^## (?:\d+\.\s*)?", "", heading), []))
                sections[-1][1].append(MD.render(block))
        elif cell["cell_type"] == "code":
            if cell["execution_count"] is None:
                raise ValueError(f"ЛР {n}. Выполните ноутбук и сохраните результаты")
            heading, parts = sections[-1]
            parts.append('<details><summary>Код Python</summary>' +
                         highlight(source, PythonLexer(), FORMAT) + "</details>")
            for output in cell["outputs"]:
                parts.append(render_output(output, tables, streams, heading))

    metrics, finding = overview(n, tables, streams)
    sections[-1][1].append(f'<p class="finding">{escape(finding)}</p>')
    for block in re.split(r"(?m)^## ", report)[1:]:
        heading, _, body = block.partition("\n")
        if heading.startswith(("Ограничения", "Что нужно уметь", "6. Эксперимент", "7. Что помнить",
                               "Важный результат")):
            sections.append((re.sub(r"^\d+\.\s*", "", heading), [MD.render(body)]))

    summary = '<dl>' + "".join(f"<div><dt>{label}</dt><dd>{escape(str(value))}</dd></div>"
                               for label, value in metrics) + "</dl>"
    toc, article = "", ""
    for i, (heading, parts) in enumerate(sections[1:], 1):
        title = escape(heading)
        toc += f'<a href="#s{i}"><span>{i:02}</span>{title}</a>'
        article += f'<section id="s{i}"><h2><span>{i:02}</span>{title}</h2>{"".join(parts)}</section>'
    content = f"""<main><aside><b>Ход работы</b>{toc}</aside>
    <article><small>Лабораторная работа {n:02} / {TOPICS[n]}</small><h1>{TITLES[n]}</h1>
    {''.join(sections[0][1])}{summary}{article}</article></main>"""
    card = f"""<a class="card lab{n}" href="lab_{n}.html"><small>ЛР {n:02} / {TOPICS[n]}</small>
    <h2>{TITLES[n]} <span>↗</span></h2>{summary}</a>"""
    return page(n, content), card


if __name__ == "__main__":
    reports = {n: build(n) for n in TITLES}
    OUT.mkdir(exist_ok=True)
    for n, (html, _) in reports.items():
        (OUT / f"lab_{n}.html").write_text(html, encoding="utf-8")
    cards = "".join(card for _, card in reports.values())
    index = f'<div class="index"><small>ИТМО / 2026</small><h1>Лабораторные работы</h1>{cards}</div>'
    (OUT / "index.html").write_text(page(0, index), encoding="utf-8")
    print(OUT / "index.html")
