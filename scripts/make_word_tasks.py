"""Поиск лишнего слова"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from src.paths import DATA
from src.topics.base import TopicResult
from src.topics.preprocess import STOP, WORD, lemma, strip_markup

FINAL = DATA / "generation" / "final"
TOKENS = DATA / "topics" / "tokens"
RUNS = DATA / "topics" / "runs"
OUT = DATA / "annotation" / "word_intrusion"
REGISTRY = OUT / "registry.csv"

MODELS = ["lda", "btm", "bertopic", "fastopic"]
CORPORA = ["yt", "tg", "rr"]
VERSIONS = ["orig", "level1", "level2", "level3"]
RUN_SEED = 42
SEED = 42
OWN_PER_ANNOTATOR = 64
TOP = 5
DF_RANGE = (0.4, 2.5)
STEPS = [(5, True), (10, True), (5, False), (10, False)]

ANSWER = ("Лишнее слово", [str(i) for i in range(1, TOP + 2)] + ["не могу определить"])


def cells_halves():
    a, b = [], []
    for i, model in enumerate(MODELS):
        for j, corpus in enumerate(CORPORA):
            for k, version in enumerate(VERSIONS):
                (a if (i + j) % 2 == k % 2 else b).append((model, corpus, version))
    return a, b


def surface_forms(corpus, version):
    texts = pd.read_parquet(FINAL / f"{corpus}.parquet")[version]
    pairs = Counter()
    for text in texts:
        for word in WORD.findall(strip_markup(text).lower().replace("ё", "е")):
            if word not in STOP:
                pairs[lemma(word), word] += 1
    best = {}
    for (lem, word), n in pairs.most_common():
        best.setdefault(lem, word)
    return best


class Cell:

    def __init__(self, model, corpus, version, tokens, forms):
        self.key = (model, corpus, version)
        self.result = TopicResult.load(RUNS / model / corpus / version / f"seed{RUN_SEED}")
        docs = tokens[corpus][version]
        self.df = Counter(w for t in docs for w in set(t.split()))
        self.forms = forms[corpus, version]
        self.top = [[w for w, _ in topic] for topic in self.result.topics]

    def show(self, word):
        return self.forms.get(word, word)

    def card(self, topic, rng):
        words = self.top[topic][:TOP]
        median = np.median([self.df[w] for w in words])
        shown = {self.show(w) for w in words}
        for step, (depth, by_df) in enumerate(STEPS):
            pool = []
            for other, other_words in enumerate(self.top):
                if other == topic:
                    continue
                for rank, w in enumerate(other_words[:depth], start=1):
                    if w in self.top[topic] or self.show(w) in shown:
                        continue
                    if by_df and not DF_RANGE[0] * median <= self.df[w] <= DF_RANGE[1] * median:
                        continue
                    pool.append((w, other, rank))
            pool = sorted(set(pool))
            if pool:
                intruder, source, rank = pool[rng.integers(len(pool))]
                break
        else:
            raise RuntimeError(f"нет нарушителя: {self.key}, тема {topic}")

        order = rng.permutation(TOP + 1)
        lemmas = (words + [intruder])
        lemmas = [lemmas[i] for i in order]
        model, corpus, version = self.key
        return {"model": model, "corpus": corpus, "version": version, "seed": RUN_SEED, "topic": topic,
                "position": int(np.where(order == TOP)[0][0]) + 1,
                "intruder": intruder, "intruder_topic": source, "intruder_rank": rank, "relaxed": step,
                "df_median": float(median), "df_intruder": self.df[intruder],
                "lemmas": " | ".join(lemmas), "shown": " | ".join(self.show(w) for w in lemmas)}


def draw(cells, keys, used, rng):
    rows = []
    for key in keys:
        free = [t for t in range(len(cells[key].top)) if (*key, t) not in used]
        if not free:
            raise RuntimeError(f"в сочетании {key} не осталось тем")
        topic = free[rng.integers(len(free))]
        used.add((*key, topic))
        rows.append(cells[key].card(topic, rng))
    return rows


def add(registry, rows, part, annotator):
    new = pd.DataFrame(rows)
    new.insert(0, "id", [f"{i:03d}" for i in range(len(registry) + 1, len(registry) + len(new) + 1)])
    new["part"] = part
    new["annotator"] = annotator
    return pd.concat([registry, new], ignore_index=True)


def write_excel(cards, path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Разметка"
    title, options = ANSWER
    ws.append(["id"] + [str(i) for i in range(1, TOP + 2)] + [title])
    for card in cards.itertuples():
        ws.append([card.id] + card.shown.split(" | ") + [None])

    font, bold = Font(name="Arial", size=11), Font(name="Arial", size=11, bold=True)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    answer_fill = PatternFill("solid", fgColor="FFF7E0")
    header_fill = PatternFill("solid", fgColor="E8EDF2")
    last, answer_col = ws.max_row, TOP + 3

    for col, width in enumerate([7] + [17] * (TOP + 1) + [20], start=1):
        ws.column_dimensions[get_column_letter(col)].width = width
    for row in ws.iter_rows():
        for cell in row:
            cell.font, cell.alignment = font, center
    for cell in ws[1]:
        cell.font, cell.fill = bold, header_fill
    for r in range(2, last + 1):
        ws.row_dimensions[r].height = 22

    letter = get_column_letter(answer_col)
    rule = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True,
                          showErrorMessage=True, errorTitle="Недопустимое значение",
                          error="Выберите значение из списка.")
    ws.add_data_validation(rule)
    rule.add(f"{letter}2:{letter}{last}")
    for r in range(2, last + 1):
        ws.cell(r, answer_col).protection = Protection(locked=False)
        ws.cell(r, answer_col).fill = answer_fill

    ws.freeze_panes = "B2"
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False
    wb.save(path)


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        sys.exit("укажите число разметчиков: python scripts/make_word_tasks.py 3")
    count = int(sys.argv[1])

    OUT.mkdir(parents=True, exist_ok=True)
    tokens = {c: pd.read_parquet(TOKENS / f"{c}.parquet") for c in CORPORA}
    for c in CORPORA:
        assert json.loads((RUNS / "uids" / f"{c}.json").read_text()) == tokens[c].uid.tolist(), f"порядок документов {c}"
    print("формы слов...")
    forms = {(c, v): surface_forms(c, v) for c in CORPORA for v in VERSIONS}
    cells = {(m, c, v): Cell(m, c, v, tokens, forms) for m in MODELS for c in CORPORA for v in VERSIONS}
    half_a, half_b = cells_halves()
    core_keys = half_a + half_b
    cycle = half_b + half_a

    registry = pd.read_csv(REGISTRY, dtype={"id": str}) if REGISTRY.exists() else pd.DataFrame()
    used = set(zip(registry.model, registry.corpus, registry.version, registry.topic)) if len(registry) else set()

    if registry.empty:
        core = draw(cells, core_keys, used, np.random.default_rng(SEED))
        registry = add(registry, core, "core", 0)
        registry.to_csv(REGISTRY, index=False)
        print(f"общее ядро: {len(core)} карточек")

    first = int(registry.annotator.max()) + 1
    for annotator in range(first, first + count):
        start = int((registry.part == "own").sum())
        keys = [cycle[p % len(cycle)] for p in range(start, start + OWN_PER_ANNOTATOR)]
        own = draw(cells, keys, used, np.random.default_rng(SEED + annotator))
        registry = add(registry, own, "own", annotator)
        registry.to_csv(REGISTRY, index=False)

        cards = registry[registry.annotator.isin([0, annotator])].sample(frac=1, random_state=SEED + annotator)
        path = OUT / f"words_{annotator:02d}.xlsx"
        write_excel(cards, path)
        print(f"разметчик {annotator:02d}: {len(cards)} карточек -> {path}")

    per_cell = registry.groupby(["model", "corpus", "version"]).size()
    print(f"всего карточек в {REGISTRY}: {len(registry)}; на сочетание от {per_cell.min()} до {per_cell.max()}")


if __name__ == "__main__":
    main()