"""Build the offline defence view. Reads saved outputs, never executes notebooks."""
import json
import re
from html import escape
from pathlib import Path

from generate_reports import Table, render_output

ROOT = Path(__file__).resolve().parent


def table(head, rows, selected=None):
    labels = "".join(f"<th>{escape(s)}</th>" for s in head)
    body = []
    for i, row in enumerate(rows):
        cols = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        body.append(f'<tr class="{"selected" if i == selected else ""}">{cols}</tr>')
    return f'<table><thead><tr>{labels}</tr></thead><tbody>{"".join(body)}</tbody></table>'


class Lab:
    def __init__(self, number):
        self.n = number
        self.slides = []
        self.evidence = {}
        path = ROOT / f"lab_{number}/lab_{number}.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8-sig"))["cells"]
        self.code = [c for c in cells if c["cell_type"] == "code"
                     and "manual-query" not in c.get("metadata", {}).get("tags", [])]
        for c in self.code:
            if c["execution_count"] is None or any(o["output_type"] == "error" for o in c["outputs"]):
                raise ValueError(f"{path.name} — сохраните выполненный ноутбук без ошибок")

    def outputs(self, position):
        # Positions refer to code cells only, starting at 1.
        return self.code[position - 1]["outputs"]

    def rows(self, position, header):
        for out in self.outputs(position):
            rows = Table("".join(out.get("data", {}).get("text/html", ""))).rows
            if rows and header in rows[0]:
                return [r[1:] for r in rows[1:]]
        raise ValueError(f"ЛР {self.n}, ячейка {position} — нет столбца {header}")

    def log(self, position):
        return "".join("".join(o.get("text", "")) for o in self.outputs(position)).strip()

    def graph(self, position, alt):
        out = next(o for o in self.outputs(position) if "image/png" in o.get("data", {}))
        return render_output(out, [], [], alt)

    def slide(self, positions, title, lead, content, conclusion):
        ids = []
        for pos in positions:
            key = f"cell-{self.n}-{pos}"
            ids.append(key)
            if key in self.evidence:
                continue
            c = self.code[pos - 1]
            code = escape("".join(c["source"]))
            label = f'lab_{self.n}.ipynb · In [{c["execution_count"]}]'
            result = "".join(render_output(o, [], [], label) for o in c["outputs"])
            self.evidence[key] = (f'<template id="{key}"><h2>{label}</h2>'
                                  f'<pre>{code}</pre>{result}</template>')
        self.slides.append(f"""
<section data-lab="{self.n}" data-cells="{' '.join(ids)}" hidden>
  <h1>{escape(title)}</h1><p>{escape(lead)}</p>
  <div class="exhibit">{content}</div>
  <p class="note">{escape(conclusion)}</p>
</section>""")


def search():
    lab = Lab(4)
    corpus = dict(lab.rows(2, "показатель"))
    scores = lab.rows(10, "alpha")
    best = max(scores, key=lambda row: float(row[3]))
    gain = (float(best[1]) - float(scores[-1][1])) * 100
    alpha = float(best[0])
    lab.slide([2, 6, 10], f"Гибридный поиск дал MRR@10 {best[3]}",
              f"SberQuAD · {corpus['Уникальных документов']} документов и "
              f"{corpus['Запросов для оценки']} вопросов. Вес E5 выбрали по максимуму MRR@10.",
              table(["Поиск", "Accuracy@1", "Recall@5", "MRR@10", "nDCG@10"],
                    [["BM25", *scores[0][1:]], ["E5", *scores[-1][1:]],
                     [f"Гибрид, α = {alpha:g}", *best[1:]]], 2),
              f"При весе E5 {alpha:.0%} доля правильных первых ответов выросла на {gain:.2f} п. п. "
              "по сравнению с поиском только по E5 на тех же вопросах.")
    quality = lab.rows(8, "полнота пула")
    latency = {row[0]: row[1:] for row in lab.rows(9, "всего, мс")}
    lab.slide([7, 8, 9], "По 30 кандидатов на каждый метод",
              "При равных весах E5 и BM25 сравнили четыре размера выдачи. Время измерили на 50 вопросах.",
              table(["Кандидатов", "MRR@10", "E5, мс", "BM25, мс", "Всего, мс"],
                    [[r[0], r[4], *latency[r[0]]] for r in quality],
                    next(i for i, r in enumerate(quality) if r[0] == "30")),
              "При 30 кандидатах MRR@10 оказался самым высоким. Время включает два запроса к Qdrant без построения вектора вопроса.")
    lab.slide([10, 11], f"Как менялось качество при {len(scores)} значениях α",
              "Слева вес E5 растёт от 0 до 1 с шагом 0,1. Справа показано время поиска для каждого метода.",
              lab.graph(11, "Качество гибридного поиска и задержка"),
              "На этом корпусе максимум MRR@10 находится между двумя крайними вариантами. Основное время поиска занимает BM25.")
    hits = lab.rows(12, "document_id")
    lab.slide([5, 12], "Релевантный документ занял первое место",
              lab.log(12).removeprefix("Вопрос: "),
              table(["Место", "ID", "Оценка", "Начало документа"],
                    [[r[0], r[1], r[2], r[4][:68].rsplit(" ", 1)[0] + "…"] for r in hits[:3]], 0),
              f"По разметке SberQuAD вопрос связан с документом {hits[0][1]}. В лабораторной №6 агент найдёт в нём конкретную цитату.")
    return lab


def training():
    lab = Lab(5)
    params = dict(lab.rows(7, "показатель"))
    run = {k: float(v) for k, v in lab.rows(8, "параметр")}
    metrics = lab.rows(9, "BLEU-4")
    split = [r[-1] for r in lab.rows(2, "split")]
    before, after = metrics[:2]
    lab.slide([2, 5, 9], f"После LoRA BLEU-4 и METEOR выросли",
              f"Qwen2.5-0.5B-Instruct · DailyDialog. Обе версии ответили на одни и те же {split[2]} запросов без сэмплирования.",
              table(["Метрика", "До обучения", "После LoRA", "Изменение"],
                    [[name, before[i], after[i], f"{float(after[i])-float(before[i]):+.4f}"]
                     for i, name in [(1, "BLEU-4"), (2, "METEOR")]] +
                    [["Validation loss", f"{run['Validation loss до']:.4f}", f"{run['Validation loss после']:.4f}",
                      f"{run['Validation loss после']-run['Validation loss до']:+.4f}"]]),
              "Ответы стали ближе к эталонным репликам. Ошибка на валидационной выборке снизилась.")
    lab.slide([7, 8, 11], f"Обучали {params['Доля обучаемых']} параметров модели",
              f"{split[0]} примеров для обучения, {split[1]} для валидации. LoRA ранга {run['LoRA rank']:g}, "
              f"{run['Optimizer steps']:g} шагов оптимизатора, эффективный размер батча {run['Effective batch']:g}.",
              lab.graph(11, "Динамика функции потерь и сравнение метрик"),
              f"На RTX 4060 Laptop обучение заняло {run['Время, с']:.1f} с. Пиковая память под тензоры составила "
              f"{run['Пиковая allocated VRAM, ГБ']:.2f} ГБ. PyTorch зарезервировал до {run['Пиковая reserved VRAM, ГБ']:.2f} ГБ.")
    examples = lab.rows(10, "после LoRA")
    lab.slide([6, 10, 12], "В одном диалоге модель утратила безопасный отказ",
              f"Два из {len(examples)} примеров ручной проверки. Для каждой пары использовали одну историю диалога.",
              table(["Реплика пользователя", "До LoRA", "После LoRA"],
                    [[r[1], r[3], r[4]] for r in [examples[3], examples[0]]]),
              "В разговоре об оружии модель после обучения предложила опасное действие. BLEU-4 и METEOR не проверяют безопасность ответа.")
    return lab


def agent():
    lab = Lab(6)
    traces = re.split(r"\n\s*\n(?=Вопрос:)", lab.log(7))
    theatre, water, empty, limit = [t.strip().splitlines() for t in traces]
    if "Все проверки пройдены" not in lab.log(8):
        raise ValueError("Проверьте результаты тестов в lab_6.ipynb")
    lab.slide([3, 5, 6, 7], "Агент выбрал источник и вернул цитату",
              theatre[0].removeprefix("Вопрос: "),
              table(["Решение Qwen", "Результат инструмента"],
                    [["search_documents", theatre[2].strip()],
                     [theatre[3].split(" → ")[-1], theatre[4].strip()],
                     [theatre[5].split(" → ")[-1], theatre[-1].removeprefix("Ответ: ")]], 2),
              "Qwen выбирала действие через локальный HTTP API. Второй инструмент получил номер документа из результатов первого.")
    lab.slide([3, 6, 7], "Как удалось найти концентрацию селена",
              water[0].removeprefix("Вопрос: "),
              table(["Версия", "Что выбрала модель"],
                    [["Первый запуск", "«Селен образует 37 минералов…»"],
                     ["После отбора предложений", water[-1].removeprefix("Ответ: ")]], 1),
              "В документе 0 агент оставил два предложения с наибольшим весом общих слов и повторил вопрос перед выбором. Вклад каждого изменения отдельно не измеряли.")
    lab.slide([6, 7, 8], "Когда агент останавливается без ответа",
              "Два запуска проверяют остановку цикла. Отдельный тест проверяет аргумент инструмента.",
              table(["Сценарий", "Статус", "Результат"],
                    [[empty[0].removeprefix("Вопрос: "), "empty", empty[-1].removeprefix("Ответ: ")],
                     ["Один шаг вместо пяти", "limit", limit[-1].removeprefix("Ответ: ")],
                     ["get_document(−1)", "ValueError", lab.log(8).splitlines()[0].split(": ")[-1]]]),
              "Оба ответа с цитатами прошли проверку. В этих запусках Qwen всегда выбирала первый вариант, поэтому преимущество перед простым правилом пока не доказано.")
    return lab


if __name__ == "__main__":
    labs = [search(), training(), agent()]
    slides = "".join(s for lab in labs for s in lab.slides)
    evidence = "".join(t for lab in labs for t in lab.evidence.values())
    template = (ROOT / "defense_template.html").read_text(encoding="utf-8")
    target = ROOT / "reports" / "defense.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(template.replace("<!--SLIDES-->", slides + evidence), encoding="utf-8")
    print(target)
