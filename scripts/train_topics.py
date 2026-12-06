"""Итоговая серия тематических моделей

    python scripts/train_topics.py --check     # калибровка
    python scripts/train_topics.py
    python scripts/train_topics.py --seeds 42  # только основной seed
"""

import argparse
import gc
import hashlib
import json
import pickle
import platform
import shutil
import sys
import time
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.paths import DATA
from src.topics import BERTopic, BTM, FASTopic, LDA, TopicResult
from src.topics.base import load_embeddings

TOKENS = DATA / "topics" / "tokens"
CALIBRATION = DATA / "topics" / "calibration"
RUNS = DATA / "topics" / "runs"
CODE = Path(__file__).resolve().parents[1] / "src" / "topics"

MODELS = {"lda": LDA, "btm": BTM, "bertopic": BERTopic, "fastopic": FASTopic}
WITH_VECTORS = {"bertopic", "fastopic"}
CORPORA = ["yt", "tg", "rr"]
VERSIONS = ["orig", "level1", "level2", "level3"]
SEEDS = [42, 43, 44, 45, 46]
MAIN_SEED = 42      
PACKAGES = ["numpy", "pandas", "scikit-learn", "gensim", "bitermplus", "bertopic", "umap-learn", "fastopic", "torch", "pymorphy3", "nltk", "spacy"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def make_manifest():
    return {
        "corpora": CORPORA, "versions": VERSIONS, "seeds": SEEDS, "main_seed": MAIN_SEED,
        "params": {name: json.loads(json.dumps({"k": cls().k, **cls().params})) for name, cls in MODELS.items()},
        "embeddings": json.loads((DATA / "embeddings" / "manifest.json").read_text()),
        "tokens": {p.name: sha256(p) for p in sorted(TOKENS.glob("*.parquet"))},
        "code": {p.name: sha256(p) for p in sorted(CODE.glob("*.py"))},
        "packages": {name: package_version(name) for name in PACKAGES},
        "python": platform.python_version(),
        "created": datetime.now().isoformat(timespec="seconds"),
    }


def check_manifest():
    current = make_manifest()
    path = RUNS / "manifest.json"
    if not path.exists():
        RUNS.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    blocking = [key for key in ["params", "embeddings", "tokens"] if saved[key] != current[key]]
    if blocking:
        sys.exit(f"{path}: отличаются {', '.join(blocking)} — серия начата с другими данными или параметрами.\n"
                 f"Перенесите {RUNS} в другое место или верните прежние значения.")
    changed = [name for name in current["code"] if saved["code"].get(name) != current["code"][name]]
    if changed:
        print(f"внимание: изменился код {', '.join(changed)} с начала серии")
    changed = [name for name in current["packages"] if saved["packages"].get(name) != current["packages"][name]]
    if changed:
        print(f"внимание: другие версии библиотек: {', '.join(changed)}")


def write_uids(tokens):
    folder = RUNS / "uids"
    folder.mkdir(parents=True, exist_ok=True)
    for corpus, table in tokens.items():
        uids = table.uid.tolist()
        path = folder / f"{corpus}.json"
        if path.exists():
            assert json.loads(path.read_text()) == uids, f"порядок документов {corpus} изменился"
        else:
            path.write_text(json.dumps(uids), encoding="utf-8")


def save_native(name, model, path):
    path.mkdir(parents=True, exist_ok=True)
    if name == "lda":
        model.save(str(path / "lda.model"))
    elif name == "btm":
        with open(path / "btm.pkl", "wb") as file:
            pickle.dump(model, file)
    elif name == "bertopic":
        model.save(str(path / "bertopic"), serialization="safetensors", save_ctfidf=True, save_embedding_model=False)
    elif name == "fastopic":
        import torch
        model.doc_embed_model = None
        torch.save(model, path / "fastopic.pt")


def run_dir(name, corpus, version, seed):
    return RUNS / name / corpus / version / f"seed{seed}"


def done(path):
    return all((path / f).exists() for f in ["topics.json", "doc_topic.npy", "topic_word.npy", "vocab.json"])


def log(row):
    path = RUNS / "log.csv"
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def train(name, corpus, version, seed, tokens):
    path = run_dir(name, corpus, version, seed)
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)

    docs = [t.split() for t in tokens[corpus][version]]
    vectors = load_embeddings(corpus, version, tokens[corpus].uid) if name in WITH_VECTORS else None
    model = MODELS[name](seed=seed)
    result = model.fit(docs, embeddings=vectors)
    assert result.doc_topic.shape == (len(docs), model.k)
    assert result.topic_word.shape == (model.k, len(result.vocab))
    result.save(tmp)

    native = ""
    if seed == MAIN_SEED:
        try:
            save_native(name, model.model, tmp / "model")
            native = "ok"
        except Exception as error:
            shutil.rmtree(tmp / "model", ignore_errors=True)
            native = f"ошибка: {type(error).__name__}: {error}"[:300]
            print(f"    модель не сохранена: {native}")

    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)
    empty = int((np.ptp(result.doc_topic, axis=1) < 1e-6).sum())
    log({"model": name, "corpus": corpus, "version": version, "seed": seed, "seconds": result.seconds,
         "vocab": len(result.vocab), "uniform_docs": empty, "native": native,
         "finished": datetime.now().isoformat(timespec="seconds")})
    del model, result, vectors
    gc.collect()


def check(tokens):
    saved = {"lda": CALIBRATION / "final" / "LDA" / "yt" / "seed1",
             "btm": CALIBRATION / "final" / "BTM" / "yt" / "seed1",
             "bertopic": CALIBRATION / "final" / "BERTopic" / "yt" / "seed1",
             "fastopic": CALIBRATION / "fastopic_final" / "200_0.008" / "yt" / "seed1"}
    docs = [t.split() for t in tokens["yt"].orig]
    ok = True
    for name, path in saved.items():
        if not (path / "topics.json").exists():
            print(f"{name}: нет сохраненного запуска {path}")
            continue
        old = TopicResult.load(path)
        vectors = load_embeddings("yt", "orig", tokens["yt"].uid) if name in WITH_VECTORS else None
        new = MODELS[name](seed=1).fit(docs, embeddings=vectors)
        same_words = old.words(10) == new.words(10)
        diff = float(np.abs(old.doc_topic - new.doc_topic).max())
        print(f"{name}: топ-10 слов {'совпадают' if same_words else 'НЕ совпадают'}, "
              f"наибольшее расхождение doc_topic {diff:.2e}, словарь {len(new.vocab)}, {new.seconds:.0f} с")
        ok &= same_words and diff < 1e-4
        del new, vectors
        gc.collect()
    print("калибровка воспроизводится" if ok else "есть расхождения — серию не запускать, разобраться")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--check", action="store_true", help="только проверка воспроизводимости калибровки")
    args = parser.parse_args()

    tokens = {c: pd.read_parquet(TOKENS / f"{c}.parquet") for c in CORPORA}
    if args.check:
        check(tokens)
        return

    check_manifest()
    write_uids(tokens)
    plan = [(seed, name, corpus, version) for seed in args.seeds for name in args.models
            for corpus in CORPORA for version in VERSIONS]
    todo = [p for p in plan if not done(run_dir(p[1], p[2], p[3], p[0]))]
    print(f"запусков: {len(plan)}, готово {len(plan) - len(todo)}, осталось {len(todo)}")

    start = time.time()
    for i, (seed, name, corpus, version) in enumerate(todo, 1):
        t = time.time()
        train(name, corpus, version, seed, tokens)
        elapsed = time.time() - start
        print(f"[{i}/{len(todo)}] seed {seed} {name} {corpus} {version}: {time.time() - t:.0f} с, "
              f"прошло {elapsed / 60:.0f} мин, осталось около {elapsed / i * (len(todo) - i) / 60:.0f} мин")
    print("готово")


if __name__ == "__main__":
    main()