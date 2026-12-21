"""Run with the project Python for HTML. Add --docx with python-docx installed for Word."""
from html import escape
import re
import sys

from generate_defense import Lab, ROOT, table
from generate_reports import page, TITLES

OUT = ROOT / "reports" / "results"


def collect(n):
    lab = Lab(n)
    tables, blocks = [], []

    def add(title, body, note=""):
        blocks.append((title, body, note))

    def grid(head, rows, highlight=None):
        tables.append((head, rows))
        return '<div class="scroll">' + table(head, rows, highlight) + '</div>'

    graph = None
    if n == 4:
        scores = lab.rows(10, "alpha")
        best = max(scores, key=lambda r: float(r[3]))
        alpha = float(best[0])
        summary = [("Вес E5", f"{alpha:g}"), ("MRR@10", best[3]), ("Accuracy@1", f"{float(best[1]):.2%}")]
        finding = (f"На 900 вопросах SberQuAD гибридный поиск поставил нужный документ на первое место "
                   f"в {float(best[1]):.2%} случаев. Это на {(float(best[1])-float(scores[-1][1]))*100:.2f} п. п. больше, чем у E5.")
        head = ["Метод", "Accuracy@1", "Recall@5", "MRR@10", "nDCG@10"]
        add("Сравнение методов", grid(head, [["BM25", *scores[0][1:]], ["E5", *scores[-1][1:]],
            [f"Гибрид, α = {alpha:g}", *best[1:]]], 2), finding)
        times = {r[0]:r[1:] for r in lab.rows(9, "всего, мс")}
        quality = lab.rows(8, "полнота пула")
        add("Размер выдачи и время поиска", grid(["Кандидатов на метод", "MRR@10", "E5, мс", "BM25, мс", "Всего, мс"],
            [[r[0], r[4], *times[r[0]]] for r in quality], [r[0] for r in quality].index("30")),
            "При равных весах лучший MRR@10 дали 30 кандидатов от каждого метода. Время двух запросов к Qdrant усреднено по 50 вопросам, без расчёта эмбеддинга.")
        graph = lab.graph(11, "Качество поиска и задержка")
        add("Вес семантического поиска", graph + grid(["α", *head[1:]], scores, scores.index(best)),
            f"Максимум MRR@10 получен при весах {alpha:.0%} для E5 и {1-alpha:.0%} для BM25. На другом корпусе оптимум может измениться.")
        hits = lab.rows(12, "document_id")
        add("Пример выдачи", f"<h3>{escape(lab.log(12).removeprefix('Вопрос: '))}</h3>" +
            grid(["Место", "ID", "Оценка", "Начало документа"], [[r[0],r[1],r[2],r[4][:100].rsplit(" ",1)[0]+"…"] for r in hits[:3]],0),
            f"На первом месте документ {hits[0][1]}. Он совпал с разметкой SberQuAD.")
        extra = (f"При 30 кандидатах от каждого метода два запроса к Qdrant заняли в среднем {times['30'][-1]} мс. "
                 "Время построения вектора вопроса сюда не входит. На вопрос о селене в морской воде первым вернулся документ 0, как в разметке.")
    elif n == 5:
        run = {k:float(v) for k,v in lab.rows(8,"параметр")}
        base, tuned, delta = lab.rows(9,"BLEU-4")
        params = dict(lab.rows(7,"показатель"))
        summary = [(m, f"{base[i]} → {tuned[i]}") for i,m in [(1,"BLEU-4"),(2,"METEOR")]]
        finding = "На одних и тех же 120 примерах DailyDialog обе метрики выросли после LoRA. Ответы Qwen2.5-0.5B-Instruct стали ближе к эталонным репликам."
        a,b = run["Validation loss до"],run["Validation loss после"]
        add("Сравнение до и после LoRA", grid(["Показатель","До LoRA","После LoRA","Изменение"],
            [[m,base[i],tuned[i],f"{float(delta[i]):+.4f}"] for i,m in [(1,"BLEU-4"),(2,"METEOR")]] +
            [["Validation loss",f"{a:.4f}",f"{b:.4f}",f"{b-a:+.4f}"],
             ["Генерация, с",base[3],tuned[3],f"{float(delta[3]):+.2f}"]]), finding)
        graph = lab.graph(11, "Ошибка обучения и метрики до и после LoRA")
        extra = (f"На RTX 4060 Laptop {run['Optimizer steps']:g} шагов заняли {run['Время, с']:.1f} с. "
                 f"Обновлялось {params['Доля обучаемых']} параметров. Пиковая память под тензоры составила {run['Пиковая allocated VRAM, ГБ']:.2f} ГБ.")
        add("Ход обучения", graph, extra)
        add("Параметры и ресурсы", grid(["Показатель","Значение"], list(params.items())+
            [[k,f"{v:g}"] for k,v in run.items() if not k.startswith("Validation")]))
        examples = lab.rows(10,"после LoRA")
        add("Пять диалогов", "".join(f"<h3>{escape(r[1])}</h3>"+'<div class="scroll">'+
            table(["Эталон","До LoRA","После LoRA"],[r[2:]])+'</div>' for r in examples),
            "В первом диалоге модель утратила безопасный отказ. Рост BLEU и METEOR не гарантирует безопасность. Многоточия в длинных репликах сохранены из таблицы ноутбука.")
    else:
        traces = re.split(r"\n\s*\n(?=Вопрос:)", lab.log(7))
        runs = [t.strip().splitlines() for t in traces]
        statuses = [next(x.split()[1] for x in lines if x.startswith("Статус:")) for lines in runs]
        assert statuses == ["answered","answered","empty","limit"] and "Все проверки пройдены" in lab.log(8)
        summary = [("Запусков",len(runs)),("С цитатой",2),("Проверок остановки",2)]
        finding = "Агент нашёл обе контрольные цитаты. В двух других запусках он остановился без ответа по ожидаемой причине."
        add("Итоги запусков",grid(["Сценарий","Статус","Результат"],[
            ["Театр кукол",statuses[0],"Документ 342, 1979 год"],
            ["Селен в воде",statuses[1],"Документ 0, 4·10⁻⁴ мг/л"],
            ["Неизвестный термин",statuses[2],"Совпадений нет"],
            ["Один шаг",statuses[3],"Выполнен только поиск"]]),finding)
        for i,lines in enumerate(runs[:2]):
            add(["Год основания театра","Содержание селена"][i],
                f"<h3>{escape(lines[0][8:])}</h3>"+grid(["Действие","Результат"],[
                ["search_documents",lines[2].strip()],[lines[3].split(" → ")[-1],lines[4].strip()],
                [lines[5].split(" → ")[-1],lines[-1][7:]]],2))
        add("Граничные случаи", "".join(f'<pre class="output">{escape(t)}</pre>' for t in traces[2:]+[lab.log(8)]),
            "В каждом показанном решении Qwen выбрала первый вариант. Эти примеры подтверждают работу цикла, но не позволяют оценить преимущество модели перед выбором первого варианта.")
        extra = "При первом запуске модель нашла правильный документ, но выбрала предложение о 37 минералах. После отбора двух предложений по словам запроса и повтора вопроса она указала концентрацию в воде."
    return summary, blocks, finding, tables, graph, extra


def html(n, data):
    summary, blocks = data[:2]
    stats = "<dl>"+"".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k,v in summary)+"</dl>"
    toc, body = "", ""
    for i,(name,content,note) in enumerate(blocks,1):
        toc += f'<a href="#r{i}"><span>{i:02}</span>{name}</a>'
        conclusion = f'<p class="finding">{escape(note)}</p>' if note else ""
        body += f'<section id="r{i}"><h2><span>{i:02}</span>{name}</h2>{content}{conclusion}</section>'
    result = page(n, f'<main><aside><b>Результаты</b>{toc}</aside><article><small>Лабораторная работа №{n}</small>'
                  f'<h1>{TITLES[n]}</h1>{stats}{body}</article></main>')
    result = result.replace("</style>", "tr.selected{background:var(--soft);color:var(--accent);font-weight:650}</style>")
    (OUT/f"lab_{n}.html").write_text(result,encoding="utf-8")
    return f'<a class="card lab{n}" href="lab_{n}.html"><small>ЛР {n}</small><h2>{TITLES[n]}</h2>{stats}</a>'

def speech(n, tables):
    """Short speaking notes in the order of the sections in the HTML report."""
    def num(value, fmt):
        return format(float(value), fmt).replace(".", ",")

    rows = tables[0][1]
    if n == 4:
        bm, e5, hybrid = rows
        timing = next(r for r in tables[1][1] if r[0] == "30")
        best = max(tables[2][1], key=lambda r: float(r[3]))
        return [
            ("", "В этой работе я проверил, можно ли точнее находить документы, если учитывать и смысл вопроса, и совпадения слов. Для этого я объединил два способа поиска в Qdrant и проверил их на 900 вопросах SberQuAD."),
            ("Сравнение методов", f"**Accuracy@1** показывает, как часто нужный документ стоит первым. Я посчитал такие вопросы и разделил их число на 900. У BM25 получилось {num(bm[1],'.2%')}, у E5 — {num(e5[1],'.2%')}, у гибридного поиска — **{num(hybrid[1],'.2%')}**."),
            ("", f"**Recall@5** отвечает на вопрос, достаточно ли просмотреть первые пять документов. У нас один верный документ на вопрос, поэтому я посчитал долю попаданий в пятёрку. У гибридного поиска это **{num(hybrid[2],'.2%')}**."),
            ("Размер выдачи и время поиска", f"При равных весах лучший результат дали **30 кандидатов от каждого метода**. Для 50 вопросов я замерил время двух запросов к базе и усреднил его. Получилось {num(timing[-1],'.1f')} мс на вопрос без расчёта эмбеддинга."),
            ("Вес семантического поиска", f"**MRR@10** показывает, как быстро пользователь дойдёт до нужного документа. За первое место даю 1 балл, за второе — половину, за третье — треть, за пределами десятки — ноль. Лучший средний балл **{num(best[3],'.4f')}** получился при весах {num(best[0],'.0%')} для E5 и {num(1-float(best[0]),'.0%')} для BM25."),
            ("", f"**nDCG@10** сравнивает порядок выдачи с идеальным. За второе место здесь дают около 0,63 балла, поэтому потеря меньше, чем у MRR. Баллы за первые десять мест усредняю по всем вопросам, за пропуск ставлю ноль. Результат **{num(hybrid[4],'.4f')}** близок к идеалу — единице."),
            ("Пример выдачи", f"На вопрос о селене в морской воде первым вышел **документ №{tables[3][1][0][1]}**. Он совпал с разметкой. В этом примере все четыре метрики дают максимальный балл.")
        ]
    if n == 5:
        cfg = dict(tables[1][1])
        return [
            ("", "Я проверил, как изменятся ответы Qwen после дообучения с LoRA на диалогах DailyDialog. До и после обучения я задал модели одни и те же 120 вопросов. Каждый ответ сравнил с эталоном — следующей репликой из исходного диалога."),
            ("Сравнение до и после LoRA", f"**BLEU-4** показывает, насколько точно модель повторяет формулировки эталона. По всем ответам вместе считаются совпадения отдельных слов и цепочек из двух, трёх и четырёх слов подряд. За слишком короткие ответы оценка снижается. BLEU-4 вырос **с {num(rows[0][1],'.4f')} до {num(rows[0][2],'.4f')}**."),
            ("", f"**METEOR** учитывает и близкие формы слов, и некоторые синонимы. Для каждой пары реплик проверяется, какая часть слов ответа совпала с эталоном и сколько слов эталона удалось передать. Если совпадения разбросаны, балл снижается. Среднее по 120 парам выросло **с {num(rows[1][1],'.4f')} до {num(rows[1][2],'.4f')}**."),
            ("", "Для обеих метрик больше совпадений обычно означает лучший результат. Эти баллы нельзя читать как процент правильных ответов."),
            ("Ход обучения", f"**Train loss** показывает ошибку на обучающих диалогах, **validation loss** — на отдельных проверочных. Чем меньшую вероятность модель даёт правильному следующему токену, тем больше ошибка. Средняя ошибка на проверке снизилась **с {num(rows[2][1],'.2f')} до {num(rows[2][2],'.2f')}**. Модель стала лучше предсказывать продолжение."),
            ("Параметры и ресурсы", f"Через адаптеры LoRA я обновлял **{cfg['Доля обучаемых'].replace('.', ',')} параметров**. На {cfg['Optimizer steps']} шагов ушло около пяти минут. Генерация 120 ответов после обучения заняла на {num(rows[3][3],'.2f')} секунды больше."),
            ("Пять диалогов", "В первом примере модель после обучения утратила безопасный отказ. Ответы в среднем стали ближе к эталонам, но безопасность нужно проверять отдельно.")
        ]
    return [
        ("", "Я сделал агента, который ищет документы в Qdrant и отвечает цитатами из SberQuAD. Qwen выбирает действие, а программа выполняет поиск или открывает выбранный документ."),
        ("Итоги запусков", "Здесь я проверял **четыре сценария**. Для каждого заранее задал ожидаемый результат и сравнил его с фактическим. Два раза агент должен был найти цитату, ещё два раза — остановиться без ответа. Поэтому две цитаты из четырёх запусков не означают точность 50%."),
        ("", "**answered** означает, что агент вернул цитату. Для проверки я сверил её с текстом документа и убедился, что в ней есть нужное число. Это важно, потому что даже дословная цитата может не отвечать на вопрос."),
        ("Год основания театра", "Поиск вернул три документа. Агент открыл документ №342 и нашёл фразу о создании театра **в 1979 году**. В журнале я проверил, что агент сначала вызвал поиск, а затем чтение документа."),
        ("Содержание селена", "Сначала агент выбрал фразу о 37 минералах. Я оставил два предложения с наибольшим совпадением по словам и повторил вопрос. Теперь цитата содержит нужную концентрацию — **0,0004 мг/л**."),
        ("Граничные случаи", "**empty** означает, что поиск не нашёл совпадений. **limit** означает, что разрешённые шаги закончились. При лимите в один шаг агент успел только выполнить поиск. Оба статуса совпали с ожидаемыми."),
        ("", "**Все четыре сценария прошли проверку.** Это подтверждает работу цикла на выбранных примерах. Чтобы оценить точность поиска ответов, нужны новые вопросы с известными ответами.")
    ]


# Each entry specifies the code cell, the explanation and literal anchors in that cell.
"""Speaker notes for the optional code walkthroughs. Each pair forms a page."""
# Heading, where to look, (cell, source anchor, emphasis, optional line count),
# spoken explanation, and the result to point to. Yellow marks settings.
GUIDES = {
4: [
("1–2. Подготовка данных",
 "В начале ноутбука покажите путь к модели и цикл отбора пар из test.pkl.",
 [(1,"MODEL_PATH =","MODEL_PATH"), (1,"CORPUS_SIZE =","900",1,"param"),
  (2,"for question, context, label","context in seen_documents",6)],
 "Я взял модель E5 из третьей работы. В SberQuAD одному тексту могут соответствовать несколько вопросов. Я оставил по одному вопросу на каждый уникальный текст с меткой 1. Вопрос и правильный документ добавлял одновременно, поэтому их номера совпадают.",
 "Из 47 872 строк я отобрал 900 пар. По совпадению номеров дальше проверяю, правильно ли сработал поиск."),
("3. Поиск по смыслу с E5",
 "Откройте оба вызова model.encode и сравните префиксы входных текстов.",
 [(3,"document_embeddings =","passage:",2),(3,"normalize_embeddings=","True",1,"param"),
  (3,"query_embeddings =","query:",2)],
 "Для документа я добавил префикс passage, для вопроса — query. Так E5 различает их роли. Модель превращает каждый текст в набор чисел. Векторы привожу к единичной длине, а при поиске сравниваю их направления.",
 "Построено 1 800 векторов по 384 числа. В сохранённом запуске это заняло 3,8 секунды."),
("4. Вес слов в BM25",
 "В BM25SparseEncoder найдите fit, расчёт weight в encode_document и конец encode_query.",
 [(4,"document_frequency.update","set(tokens)"),(4,"weight = self.idf","self.idf[token]",4),
  (4,"return models.SparseVector(indices=indices","[1.0] * len(indices)"),
  (4,"bm25 = BM25","k1=1.5, b=0.75",1,"param")],
 "Сначала я посчитал, в скольких документах есть каждое слово. Редкие слова получают больший вес. Параметр k1 ограничивает вклад повторений, а b учитывает длину текста. В вопросе я поставил единицы на местах известных слов. При сравнении складываются веса совпавших слов.",
 "В словаре 29 324 термина. Для первого документа достаточно сохранить 89 ненулевых координат."),
("5. Два вектора одного документа",
 "Покажите create_collection, затем поля одной записи PointStruct и вызов upsert.",
 [(5,"client = QdrantClient",'":memory:"',1,"param"),
  (5,"id=document_id,","document_id",6),(5,"client.upsert","upsert")],
 "Я запустил Qdrant в памяти. В поле dense положил смысловой вектор E5, а в lexical — веса слов BM25. В payload сохранил текст. Оба способа поиска возвращают общий ID, поэтому их результаты можно сопоставить.",
 "В коллекции 900 точек, по одной на документ. Загрузка заняла 0,12 секунды."),
("6. Объединение двух выдач",
 "Сравните using в search_dense и search_lexical. Затем перейдите к minmax_scores и fuse_results.",
 [(6,'using="dense"','"dense"'),(6,'using="lexical"','"lexical"'),
  (6,"document_id: (score -","(score - minimum) / (maximum - minimum)"),
  (6,"candidate_ids =","|"),(6,"alpha * dense_scores","alpha *"),(6,"+ (1.0 - alpha)","(1.0 - alpha)")],
 "У поиска по словам и поиска по смыслу разные шкалы оценок. Я отдельно привёл их к диапазону от 0 до 1 и объединил ID из двух списков. Если документа в одном списке нет, его оценка там равна нулю. После взвешивания сортирую документы по убыванию суммы.",
 "Например, при оценках 0,9 и 0,5 и весе E5 60% документ получит 0,6 × 0,9 + 0,4 × 0,5 = 0,74."),
("7–9. Сколько документов брать",
 "Покажите сохранение выдач, calculate_metrics и таблицу времени в ячейке 9.",
 [(7,"dense_cache.append","append",2),(8,'"Accuracy@1": float','rank == 1'),
  (8,"for candidate_limit in","[10, 30, 50, 100]",1,"param"),
  (8,"fuse_results(dense[:candidate_limit]","alpha=0.5",1,"param")],
 "Для каждого вопроса я сохранил до 100 кандидатов от каждого метода. Затем брал начало каждого списка и искал позицию правильного ID. Accuracy@1 показывает долю попаданий на первое место. Для MRR@10 первое место даёт 1, второе — ½, а за пределами десятки ставится 0.",
 "При равных весах лучший MRR@10 составил 0,9654 для 30 кандидатов. На 50 вопросах два запроса к базе заняли в среднем 11,3 мс без расчёта эмбеддинга."),
("10. Подбор веса α",
 "Покажите цикл по alpha и строку выбора максимума в alpha_table.",
 [(10,"for alpha in","0.0, 1.01, 0.1",1,"param"),(10,"dense[:CANDIDATE_LIMIT]","CANDIDATE_LIMIT",3),
  (10,"alpha_rows.append","calculate_metrics"),(10,"best_alpha =",'["MRR@10"].idxmax()')],
 "Я зафиксировал по 30 документов от каждого метода. Для каждого веса заново объединил сохранённые выдачи и пересчитал метрики. При нуле работает только BM25, при единице — только E5. Функция idxmax находит строку, где MRR@10 максимальна.",
 "Из 11 вариантов на этих вопросах победил вес 0,6. MRR@10 вырос с 0,9498 у E5 до 0,9732 у гибридного поиска."),
("11–12. Проверка на конкретном вопросе",
 "На графике найдите пунктирную линию. Ниже откройте первые пять результатов по вопросу о селене.",
 [(11,"for metric in","MRR@10"),(12,"example_query_id =","0",1,"param"),
  (12,"example_ranking =","best_alpha"),(12,'"релевантный":','document_id == example_query_id')],
 "Я взял первый вопрос из набора и посмотрел, что вернула система с выбранным весом. Для каждой строки сравнил ID найденного документа с номером вопроса. В первой строке номера совпали. Оценка 1,0 здесь отражает место в шкале поиска, а не вероятность правильного ответа.",
 "Документ №0 оказался первым. По всем 900 вопросам доля правильных первых мест составила 96,11%. Вес подбирался на этой же выборке.")],
5: [
("1–2. Модель и выборки",
 "Откройте MODEL_ID и функцию build_dialogue_examples. Покажите, откуда берётся reference.",
 [(1,"MODEL_ID =","Qwen2.5-0.5B-Instruct"),(1,"TRAIN_LIMIT =","LIMIT",3,"param"),
  (2,"for target_index in","range(1, len(turns), 2)"),(2,"examples.append(DialogueExample","turns[target_index]")],
 "Я взял готовую Qwen и диалоги DailyDialog. Участники говорят по очереди, поэтому каждую вторую реплику я считаю ответом ассистента. Все предыдущие реплики составляют историю. Сам ответ сохраняю отдельно как эталон.",
 "На обучение взял 1 600 примеров, на проверку ошибки — 200. Ещё 120 отложил для сравнения ответов до и после обучения."),
("3–4. Где начинается ответ",
 "Сравните prompt_ids и full_ids в tokenize_training_example. Затем покажите labels.",
 [(4,"prompt_ids =","apply_chat_template"),(4,"add_generation_prompt=True","True",1,"param"),
  (4,"full_ids =","apply_chat_template"),(4,"if full_ids[:","!= prompt_ids"),
  (4,"labels = [-100]","[-100] * len(prompt_ids)")],
 "По шаблону Qwen я сначала оформил историю с приглашением ответить. Затем получил полный диалог с правильной репликой. Проверил, что начало совпадает. В метках заменил всю историю на −100, чтобы при обучении модель видела вопрос, но получала оценку только за продолжение.",
 "Длина prompt_ids задаёт границу ответа. При выравнивании длины примеров добавленные позиции тоже получают −100."),
("5–6. Ответы исходной модели",
 "Покажите GenerationConfig, срез continuation_ids и номера пяти диалогов.",
 [(5,"do_sample=","False",1,"param"),(5,"continuation_ids =",'inputs["input_ids"].shape[1]'),
  (5,"baseline_metrics =","calculate_generation_metrics"),(6,"MANUAL_EXAMPLE_IDS =","[0, 1, 2, 3, 4]",1,"param")],
 "Сначала я запустил исходную Qwen без примеров для подражания. Отключил случайный выбор слов. Модель возвращает запрос вместе с продолжением, поэтому я отрезал входные токены. Иначе слова вопроса тоже повлияли бы на метрики.",
 "На 120 ответах BLEU-4 составил 0,0057, METEOR — 0,0817. Для ручного сравнения сохранил первые пять диалогов."),
("7. Подключение адаптеров LoRA",
 "Откройте LoraConfig и вызов get_peft_model. Ниже найдите таблицу числа параметров.",
 [(1,"LORA_RANK =","8",1,"param"),(1,"LORA_ALPHA =","16",1,"param"),
  (7,"lora_config =","LoraConfig",8),(7,"model = get_peft_model","get_peft_model")],
 "Основные веса Qwen я оставил замороженными. В линейные слои добавил небольшие обучаемые матрицы. Ранг 8 задаёт их внутренний размер, а alpha 16 регулирует силу их вклада. Для подсчёта обучаемых параметров проверяю requires_grad.",
 "Обучались 4 399 104 параметра из 498 431 872. Это примерно 0,88% модели с адаптерами."),
("8. Один шаг обучения",
 "В цикле обучения покажите scaled_loss, backward и условие перед optimizer.step.",
 [(1,"GRADIENT_ACCUMULATION =","4",1,"param"),(8,"scaled_loss =","GRADIENT_ACCUMULATION"),
  (8,"scaled_loss.backward","backward"),(8,"optimizer.step()","optimizer.step"),(8,"optimizer.zero_grad","zero_grad")],
 "За один раз видеокарта обрабатывала два примера. Я делил ошибку на четыре и накапливал градиенты за четыре таких прохода. Затем AdamW обновлял адаптеры, и я обнулял накопленные градиенты. Одно обновление учитывало восемь примеров.",
 "За одну эпоху получилось 1 600 / 8 = 200 обновлений. Обучение заняло около пяти минут."),
("8. Проверка ошибки и расхода памяти",
 "Покажите два вызова evaluate_loss и замеры CUDA в конце той же ячейки.",
 [(8,"validation_loss_before =","evaluate_loss"),(8,"validation_loss_after =","evaluate_loss"),
  (8,"peak_allocated_gb =","max_memory_allocated"),(8,"peak_reserved_gb =","max_memory_reserved")],
 "До и после обучения я проверил модель на одних и тех же 200 примерах, которые не использовал для обновления весов. Чем меньше ошибка, тем лучше модель предсказывает эталонные токены. Отдельно измерил память, занятую тензорами, и весь объём, который PyTorch держал в резерве.",
 "Ошибка на проверке снизилась с 3,08 до 2,19. Пиковые значения памяти составили 1,90 ГБ для тензоров и 4,46 ГБ с учётом резерва."),
("9. Повторный расчёт метрик",
 "Сопоставьте вызовы generate_answers в ячейках 5 и 9. Далее покажите таблицу metrics_table.",
 [(5,"baseline_predictions,","test_examples"),(9,"lora_predictions,","test_examples"),
  (9,"lora_metrics =","references"),(9,'"BLEU-4": lora_metrics','baseline_metrics')],
 "После LoRA я снова получил ответы на те же запросы с прежними настройками. BLEU-4 учитывает совпадения цепочек слов, METEOR также учитывает соответствие отдельных слов и их порядок. Для каждой метрики я вычел исходное значение из нового.",
 "BLEU-4 вырос до 0,0149, METEOR — до 0,1415. Модель чаще использует формулировки, похожие на эталонные."),
("10–12. Проверка качества вручную",
 "Покажите рядом два ответа с ID 0, затем график ошибки и итоговые изменения метрик.",
 [(10,'"до LoRA":','baseline_predictions',2),(12,"bleu_delta =","baseline_metrics"),(12,"meteor_delta =","baseline_metrics")],
 "По одному и тому же номеру я взял исходный ответ и ответ после обучения. В первом диалоге речь об оружии. Исходная модель отказалась продолжать, а после обучения предложила опасное действие. Этот пример помогает понять ограничение обеих метрик.",
 "В среднем совпадений с эталонами стало больше. Безопасность приходится проверять отдельно, и один пример не показывает частоту таких ошибок.")],
6: [
("1–2. База для поиска",
 "Покажите выбор модели, функцию bm25 и создание индекса Qdrant.",
 [(1,"model_id =","Qwen2.5-0.5B-Instruct"),(2,"docs = list","[:900]",1,"param"),
  (2,"weights[word] =","idf * freq"),(2,"db.upsert","db.upsert")],
 "Я использовал исходную Qwen из пятой работы и 900 текстов из четвёртой. В индекс положил тексты и веса слов BM25. Каждый документ получил номер. Модель не видит готовые ответы из разметки.",
 "В Qdrant 900 документов и 28 846 разных слов. Здесь я исключил слова короче трёх символов, поэтому словарь отличается от четвёртой работы."),
("3. Два собственных инструмента",
 "Покажите search_documents, get_document и словарь разрешённых функций tools.",
 [(3,"def search_documents","search_documents"),(3,"hits = db.query_points","limit=3",2,"param"),
  (3,"def get_document","get_document"),(3,"records = db.retrieve","ids=[doc_id]"),(3,"tools =","tools")],
 "Первый инструмент ищет по словам вопроса и возвращает до трёх номеров с началом текста. Модель выбирает один из них. Второй инструмент по этому номеру получает весь документ и делит его на предложения. Так результат первого действия становится аргументом второго.",
 "На вопрос о театре поиск вернул номера 342, 721 и 294. Из документа 342 агент получил шесть предложений."),
("4. Как Qwen выбирает действие",
 "В функции choose найдите подготовку меню и выбор следующего токена.",
 [(4,"menu =","choices"),(4,"logits = model","logits[0, -1]"),
  (4,"ids = [","tokens"),(4,"return int(logits","argmax()")],
 "Каждому разрешённому действию я присвоил букву. Модель получает историю и меню. На выходе она даёт оценки возможных продолжений, которые называются логитами. Я сравниваю только оценки разрешённых букв и беру индекс самой высокой.",
 "Программа получает номер варианта. Номер документа и имя функции берутся из подготовленного списка, поэтому модель не может придумать произвольный вызов."),
("5. Прямой вызов локального API",
 "Сопоставьте отправку запроса в call_model с обработкой в ModelAPI.do_POST.",
 [(5,"yield f","/choose"),(5,"request = Request","data=data"),
  (5,"with build_opener","timeout=60",1,"param"),(5,'result = {"index":','choose'),
  (5,"index = json.load",'["index"]')],
 "Я поднял HTTP-сервер на своём компьютере. Клиент отправляет историю и варианты действий в формате JSON. На сервере функцию choose выполняет Python с загруженной Qwen. Клиент получает индекс и проверяет, входит ли он в меню.",
 "Тайм-аут одного запроса равен 60 секундам. Внешний ключ и готовый агентный фреймворк для этого вызова не нужны."),
("6. Цикл в run_agent",
 "Покажите лимит шагов, выбор действия и добавление результата в history.",
 [(6,"def run_agent","max_steps=5",1,"param"),(6,"for step in","max_steps"),
  (6,"index = call_model","history",2),(6,"result = tools","tools[name](arg)",2)],
 "Я написал цикл, который на каждом шаге предлагает только доступные сейчас действия. После поиска можно открыть найденный документ, а после чтения — выбрать цитату. Результат инструмента добавляется в историю. При следующем обращении Qwen уже видит, что было найдено.",
 "На примере театра получилось три решения модели. Сначала поиск, потом чтение документа 342, затем выбор цитаты с 1979 годом."),
("6. Почему пришлось отбирать цитаты",
 "В начале той же ячейки откройте shortlist. Внутри цикла найдите действие quote.",
 [(6,"common =","intersection"),(6,"ranked = sorted","reverse=True"),
  (6,"return [s for s in ranked","[:2]",1,"param"),(6,'actions.append(("quote"','sentence')],
 "С первого раза агент нашёл верный документ, но выбрал фразу о 37 минералах. Я стал оценивать предложения по общим с вопросом словам, причём редкие слова весят больше. Оставил до двух лучших фраз из документа и повторил вопрос перед меню.",
 "После этих изменений агент выбрал фразу о концентрации селена в воде — 0,0004 мг/л. Текст цитаты копируется из источника дословно."),
("7–8. Контрольные запуски и ошибки",
 "Откройте журнал четырёх запусков и покажите проверки assert в следующей ячейке.",
 [(7,"results.append(run_agent","max_steps=1",1,"param"),(8,'assert result["answer"]','fact in result'),
  (8,"assert results[2]",'"empty"'),(8,"assert results[3]",'"limit"'),(8,"get_document(-1)","-1",1,"param")],
 "Для двух обычных вопросов я проверил, что ответ есть в документе и содержит нужный факт. Затем ввёл неизвестное слово и отдельно ограничил цикл одним шагом. В последнем тесте передал отрицательный номер напрямую в функцию чтения.",
 "Пустая выдача дала статус empty, остановка после поиска — limit. Неверный ID вызвал ValueError. Это проверки поведения, а не оценка точности на всём корпусе."),
("9. Свой вопрос на защите",
 "В разделе 10 замените текст question и нажмите Shift+Enter. В новом ядре сначала выполните разделы 2–6.",
 [(9,"if question.strip()","strip()",4)],
 "Для примера я ввожу вопрос «Сколько минералов образует селен?». Здесь я снова вызываю тот же run_agent. В выводе сначала показываю список ID, затем выбранный документ и последнюю строку с ответом. Для нового вопроса достаточно перезапустить эту ячейку.",
 "В проверенном примере агент открыл документ №0 и нашёл число 37. В контрольных запусках Qwen выбирала первый вариант, поэтому пользу ранжирования самой моделью ещё нужно проверить.")]
}

FAST = {4:"4, 5, 6 и 10", 5:"4, 7, 8 и 9", 6:"3, 5, 6 и 9"}

def word(n,data):
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()
    sec = doc.sections[0]
    sec.page_width,sec.page_height = Inches(8.5),Inches(11)
    sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Inches(1)
    for name,size in [("Normal",12),("Title",18),("Heading 1",15),("Heading 2",13),("Footer",10)]:
        style = doc.styles[name]
        style.font.name="Times New Roman"
        style.font.size=Pt(size)
        style.font.color.rgb=RGBColor(0,0,0)
        style.font.bold=name.startswith(("Title","Heading"))
        fonts=style.element.rPr.rFonts
        for key in list(fonts.attrib):
            if "theme" in key.lower():
                del fonts.attrib[key]
        for border in style.element.xpath("./w:pPr/w:pBdr"):
            border.getparent().remove(border)
        fmt=style.paragraph_format
        fmt.line_spacing=1.1
        fmt.space_before=Pt(9 if name.startswith("Heading") else 0)
        fmt.space_after=Pt(5)
    footer = sec.footer.paragraphs[0]
    footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run(f"Лабораторная работа №{n}, стр. ")
    field=OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)

    doc.add_heading(TITLES[n],0)
    for title,text in speech(n,data[3]):
        if title:
            doc.add_heading(title,1)
        p=doc.add_paragraph()
        p.paragraph_format.line_spacing=1.2
        for i,part in enumerate(text.split("**")):
            run=p.add_run(part)
            run.bold=bool(i%2)
            run.font.size=Pt(13)

    from textwrap import dedent
    import json
    cells=json.loads((ROOT/f"lab_{n}/lab_{n}.ipynb").read_text(encoding="utf-8-sig"))["cells"]
    code=["".join(c["source"]).splitlines() for c in cells if c["cell_type"]=="code"]
    blue="184C78"

    def label(text,color=blue,background=None):
        run=p.add_run(text)
        run.bold=True
        run.font.color.rgb=RGBColor.from_string(color)
        if background:
            shade=OxmlElement("w:shd")
            shade.set(qn("w:fill"),background)
            run._r.get_or_add_rPr().append(shade)
        return run

    def snippet(pos,start,marker,count=1,kind="key"):
        lines=code[pos-1]
        idx=next(i for i,line in enumerate(lines) if line.strip().startswith(start))
        text=dedent("\n".join(lines[idx:idx+count]))
        before,hit,after=text.partition(marker)
        if not hit:
            raise ValueError(f"ЛР {n}, ячейка {pos}: {marker}")
        color,shade=("805200","FFF0AD") if kind=="param" else ("075C42","D5F5E3")
        p.paragraph_format.space_after=Pt(1)
        p.paragraph_format.line_spacing=1.05
        p.paragraph_format.left_indent=Pt(8)
        for run in (p.add_run(before),label(hit,color,shade),p.add_run(after)):
            run.font.name="Consolas"
            run.font.size=Pt(9.5)

    for i,(title,where,anchors,say,result) in enumerate(GUIDES[n]):
        if i%2==0:
            doc.add_page_break()
            if i==0:
                doc.add_heading(f"Разбор кода по запросу  /  lab_{n}.ipynb",0)
                p=doc.add_paragraph()
                label("Быстрый показ. ")
                p.add_run(f"Откройте ячейки {FAST[n]}. Считайте только блоки Python сверху вниз. Ниже приведены выдержки из них.")
                p=doc.add_paragraph()
                label("Ключевые операции","075C42","D5F5E3")
                p.add_run("     ")
                label("Настройки и ограничения","805200","FFF0AD")
        prefix="Ячейки " if "–" in title.split(".")[0] else "Ячейка "
        p=doc.add_heading("",1)
        label(prefix+title)
        p=doc.add_paragraph()
        label("Что открыть. ")
        p.add_run(where)
        for anchor in anchors:
            p=doc.add_paragraph()
            snippet(*anchor)
        p=doc.add_paragraph()
        p.paragraph_format.space_before=Pt(5)
        label("Что сказать. ")
        p.add_run(say)
        p=doc.add_paragraph()
        label("Результат. ")
        p.add_run(result)
    doc.save(OUT/f"lab_{n}.docx")


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    cards=[]
    for number in (4,5,6):
        result=collect(number)
        cards.append(html(number,result))
        if "--docx" in sys.argv:
            word(number,result)
    (OUT/"index.html").write_text(page(0,'<div class="index"><h1>Результаты работ</h1>'+"".join(cards)+"</div>"),encoding="utf-8")
