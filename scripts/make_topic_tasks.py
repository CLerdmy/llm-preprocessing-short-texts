"""Поиск лишней темы"""

import json
import re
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
OUT = DATA / "annotation" / "topic_intrusion"
REGISTRY = OUT / "registry.csv"

MODELS = ["lda", "btm", "bertopic", "fastopic"]
CORPORA = ["yt", "tg", "rr"]
VERSIONS = ["orig", "level1", "level2", "level3"]
LENGTHS = ["короткий", "средний", "длинный"]
RUN_SEED = 42
SEED = 42
OWN_PER_ANNOTATOR = 64
SHOWN = 3
WORDS = 8
LOWEST = 5
SAME = 0.5

ANSWER = ("Лишняя тема", [str(i) for i in range(1, SHOWN + 2)] + ["не могу определить"])
LETTERS = re.compile(r"[А-Яа-яЁё]+")


def norm(text):
    return " ".join(str(text).split())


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


def load_texts(tokens):
    texts = {}
    for c in CORPORA:
        df = pd.read_parquet(FINAL / f"{c}.parquet").set_index("uid").loc[tokens[c].uid].reset_index()
        n_words = df.orig.map(lambda t: len(LETTERS.findall(str(t))))
        df["length"] = pd.qcut(n_words.rank(method="first"), 3, labels=LENGTHS).astype(str)
        texts[c] = df
    return texts


class Cell:

    def __init__(self, model, corpus, version, forms):
        self.key = (model, corpus, version)
        self.result = TopicResult.load(RUNS / model / corpus / version / f"seed{RUN_SEED}")
        self.forms = forms[corpus, version]
        self.top10 = [set(w for w, _ in topic[:10]) for topic in self.result.topics]
        self.has_topic = np.ptp(self.result.doc_topic, axis=1) >= 1e-6

    def words(self, topic):
        return ", ".join(self.forms.get(w, w) for w, _ in self.result.topics[topic][:WORDS])

    def card(self, row, doc, rng):
        weights = self.result.doc_topic[row]
        ranked = np.argsort(-weights, kind="stable")
        top = [int(t) for t in ranked[:SHOWN]]
        pool = [int(t) for t in ranked[::-1][:LOWEST]
                if all(len(self.top10[t] & self.top10[s]) / 10 < SAME for s in top)]
        if not pool:
            return None
        intruder = pool[rng.integers(len(pool))]
        topics = top + [intruder]
        order = rng.permutation(SHOWN + 1)
        topics = [topics[i] for i in order]
        model, corpus, version = self.key
        return {"model": model, "corpus": corpus, "version": version, "seed": RUN_SEED,
                "uid": doc.uid, "length": doc.length,
                "position": int(np.where(order == SHOWN)[0][0]) + 1, "intruder": intruder,
                "topics": " | ".join(map(str, topics)),
                "weights": " | ".join(f"{weights[t]:.6g}" for t in topics),
                "words": " | ".join(self.words(t) for t in topics),
                "text": norm(doc.orig), "version_text": norm(doc[version])}


def draw(cells, texts, keys, used, rng, shift):
    rows = []
    for i, key in enumerate(keys):
        cell, corpus = cells[key], key[1]
        length = LENGTHS[(shift + i) % len(LENGTHS)]
        df = texts[corpus]
        candidates = np.flatnonzero((df.length == length).values & cell.has_topic & ~df.uid.isin(used[corpus]).values)
        for row in rng.permutation(candidates):
            card = cell.card(row, df.iloc[row], rng)
            if card:
                break
        else:
            raise RuntimeError(f"нет документа: {key}, {length}")
        used[corpus].add(card["uid"])
        rows.append(card)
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
    ws.append(["id", "Текст"] + [f"Тема {i}" for i in range(1, SHOWN + 2)] + [title])
    for card in cards.itertuples():
        ws.append([card.id, card.text] + card.words.split(" | ") + [None])

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    wrap = Alignment(wrap_text=True, vertical="top")
    answer_fill = PatternFill("solid", fgColor="FFF7E0")
    header_fill = PatternFill("solid", fgColor="E8EDF2")
    last, answer_col = ws.max_row, SHOWN + 4
    widths = [7, 45] + [26] * (SHOWN + 1) + [18]

    for col, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col)].width = width
    for row in ws.iter_rows():
        for cell in row:
            cell.font, cell.alignment = font, wrap
    for cell in ws[1]:
        cell.font, cell.fill = bold, header_fill
    for r in range(2, last + 1):
        lines = max(len(str(ws.cell(r, col).value)) // int(widths[col - 1] * 1.1) + 1 for col in range(2, answer_col))
        ws.row_dimensions[r].height = 14 * lines + 4

    letter = get_column_letter(answer_col)
    rule = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True,
                          showErrorMessage=True, errorTitle="Недопустимое значение",
                          error="Выберите значение из списка.")
    ws.add_data_validation(rule)
    rule.add(f"{letter}2:{letter}{last}")
    for r in range(2, last + 1):
        ws.cell(r, answer_col).protection = Protection(locked=False)
        ws.cell(r, answer_col).fill = answer_fill

    ws.freeze_panes = "C2"
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False
    wb.save(path)


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        sys.exit("укажите число разметчиков: python scripts/make_topic_tasks.py 3")
    count = int(sys.argv[1])

    OUT.mkdir(parents=True, exist_ok=True)
    tokens = {c: pd.read_parquet(TOKENS / f"{c}.parquet") for c in CORPORA}
    for c in CORPORA:
        assert json.loads((RUNS / "uids" / f"{c}.json").read_text()) == tokens[c].uid.tolist(), f"порядок документов {c}"
    texts = load_texts(tokens)
    print("формы слов...")
    forms = {(c, v): surface_forms(c, v) for c in CORPORA for v in VERSIONS}
    cells = {(m, c, v): Cell(m, c, v, forms) for m in MODELS for c in CORPORA for v in VERSIONS}
    half_a, half_b = cells_halves()
    core_keys = half_a + half_b
    cycle = half_b + half_a

    registry = pd.read_csv(REGISTRY, dtype={"id": str, "uid": str}) if REGISTRY.exists() else pd.DataFrame()
    used = {c: set(registry.uid[registry.corpus == c]) if len(registry) else set() for c in CORPORA}

    if registry.empty:
        core = draw(cells, texts, core_keys, used, np.random.default_rng(SEED), shift=0)
        registry = add(registry, core, "core", 0)
        registry.to_csv(REGISTRY, index=False)
        print(f"общее ядро: {len(core)} карточек")

    first = int(registry.annotator.max()) + 1
    for annotator in range(first, first + count):
        start = int((registry.part == "own").sum())
        keys = [cycle[p % len(cycle)] for p in range(start, start + OWN_PER_ANNOTATOR)]
        own = draw(cells, texts, keys, used, np.random.default_rng(SEED + annotator), shift=start)
        registry = add(registry, own, "own", annotator)
        registry.to_csv(REGISTRY, index=False)

        cards = registry[registry.annotator.isin([0, annotator])].sample(frac=1, random_state=SEED + annotator)
        path = OUT / f"topics_{annotator:02d}.xlsx"
        write_excel(cards, path)
        print(f"разметчик {annotator:02d}: {len(cards)} карточек -> {path}")

    per_cell = registry.groupby(["model", "corpus", "version"]).size()
    print(f"всего карточек в {REGISTRY}: {len(registry)}; на сочетание от {per_cell.min()} до {per_cell.max()}")
    print("по длине: " + ", ".join(f"{k} {v}" for k, v in registry.length.value_counts().items()))


if __name__ == "__main__":
    main()