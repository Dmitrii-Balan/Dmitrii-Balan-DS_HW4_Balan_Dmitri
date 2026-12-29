"""Загрузка данных, проверка ответов и единые метрики для ДЗ 4."""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
FILES = {"A": "a_translation.tsv", "B": "b_reviews.tsv"}
MODELS = {"A": ("search", "bpe100", "bpe400"), "B": ("word", "char", "frozen", "full")}
TARGET = {"A": "tgt", "B": "label"}
GROUP = {"A": "band", "B": "source"}


def _read(name):
    return pd.read_csv(ROOT / "data" / name, sep="\t", keep_default_na=False)


def _data(task):
    if task not in FILES:
        raise ValueError("Укажите вариант 'A' или 'B'.")
    return _read(FILES[task]).drop(columns=["credit"], errors="ignore")


def load_data(task):
    """Три выборки в порядке файла. Для test целевой столбец скрыт."""
    data = _data(task)
    train, valid, test = [
        data.loc[data.split == s].reset_index(drop=True) for s in ("train", "valid", "test")
    ]
    return train, valid, test.drop(columns=TARGET[task])


def load_pairs(task):
    """Восемь пар для финальной диагностики."""
    return _read(f"{task.lower()}_pairs.tsv")[["pair", "left", "right", "focus"]]


def _align(source, submitted, key, columns):
    if not isinstance(submitted, pd.DataFrame):
        raise TypeError("Передайте pandas.DataFrame.")
    if not submitted.columns.is_unique or set(submitted) != {key, *columns}:
        raise ValueError(f"Ожидаемые столбцы: {', '.join([key, *columns])}")
    if submitted[key].duplicated().any() or set(source[key]) != set(submitted[key]):
        raise ValueError(f"Каждый {key} из выборки должен присутствовать ровно один раз.")
    return source.merge(submitted, on=key, how="left", validate="one_to_one", sort=False)


def _check_answers(task, frame, columns):
    for col in columns:
        if task == "A":
            if not frame[col].map(lambda x: isinstance(x, str)).all():
                raise TypeError(f"{col}: ожидается текст. Для пустого перевода используйте ''.")
        else:
            p = pd.to_numeric(frame[col], errors="coerce")
            if p.isna().any() or not p.between(0, 1).all():
                raise ValueError(f"{col}: нужны конечные вероятности от 0 до 1.")
            frame[col] = p.astype(float)


def _clean(text):
    return re.sub(r"\s+([.,!?])", r"\1", " ".join(text.lower().split()))


def _metrics(task, actual, answer):
    if task == "A":
        hyp = answer.map(_clean).tolist()
        refs = [actual.map(_clean).tolist()]
        return {
            "chrF": CHRF(char_order=6, word_order=0, beta=2).corpus_score(hyp, refs).score,
            "BLEU": BLEU(tokenize="13a", smooth_method="exp").corpus_score(hyp, refs).score,
        }
    label = (answer >= 0.5).astype(int)
    return {
        "macro_f1": f1_score(actual, label, labels=[0, 1], average="macro", zero_division=0),
        "accuracy": accuracy_score(actual, label),
    }


def evaluate(task, predictions, split="valid"):
    """Возвращает сводку и ответы с эталонами. На valid можно передать часть моделей."""
    if split not in ("valid", "test"):
        raise ValueError("Выберите 'valid' или 'test'.")
    data = _data(task)
    required = MODELS[task]
    names = [name for name in required if split == "test" or name in predictions]
    if not names:
        raise ValueError(f"Добавьте колонку модели из {required}.")
    rows = _align(data.loc[data.split == split], predictions, "id", names)
    _check_answers(task, rows, names)
    summary = []
    for group, part in [("all", rows), *rows.groupby(GROUP[task])]:
        for model in names:
            scores = _metrics(task, part[TARGET[task]], part[model])
            summary.append(dict(split=split, model=model, group=group, n=len(part), **scores))
    return pd.DataFrame(summary), rows


def pair_report(task, chosen, answers):
    """Для A укажите ручную оценку ok, для B оценка вычисляется по двум меткам."""
    if chosen not in MODELS[task][-2:]:
        raise ValueError(f"Выберите нейросеть из {MODELS[task][-2:]}.")
    cols = ["pred_left", "pred_right"]
    extra = ["ok", "reason"] if task == "A" else []
    rows = _align(_read(f"{task.lower()}_pairs.tsv"), answers, "pair", cols + extra)
    _check_answers(task, rows, cols)
    rows.insert(1, "model", chosen)
    if task == "A":
        if not rows.ok.isin([0, 1]).all() or not rows.reason.map(
            lambda x: isinstance(x, str) and bool(x.strip())
        ).all():
            raise ValueError("В каждой строке задайте ok (0 или 1) и объяснение reason.")
        rows["ok"] = rows.ok.astype(int)
    else:
        for side in ("left", "right"):
            rows[f"class_{side}"] = (rows[f"pred_{side}"] >= 0.5).astype(int)
        rows["ok"] = (
            (rows.class_left == rows.left_label) & (rows.class_right == rows.right_label)
        ).astype(int)
    counts = rows.groupby("focus").ok.agg(passed="sum", total="size")
    counts.loc["all"] = [rows.ok.sum(), len(rows)]
    return counts, rows


def save_reports(task, chosen, predictions, pair_answers, folder=ROOT / "reports"):
    """Проверяет и сохраняет три таблицы без повторного запуска моделей."""
    scores, rows = evaluate(task, predictions, split="test")
    counts, pairs = pair_report(task, chosen, pair_answers)
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for name, frame in [("predictions", rows), ("pairs", pairs), ("metrics", scores)]:
        frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8")
    return scores, rows, counts, pairs
