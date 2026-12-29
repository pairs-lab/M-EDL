"""Prints Tables 1 to 5 of the article in Markdown, in percent, as the mean over the five training runs. The best
value of a column is bold, the second best is underlined.

usage: make_tables.py [--std]      --std adds the standard deviation over the training runs
"""

import sys

from summary import (
    BIN,
    DAC,
    ISO,
    ISP,
    LATES,
    NETS,
    ONE,
    PTS,
    THRESHOLDS,
    TS,
    M,
    O,
    clean,
    corrupted,
    gain,
    pick,
    ranking,
    runs,
)

METHODS = {
    O: "Re-EDL",
    TS: "Temperature scaling",
    ONE: "One tuned prior",
    ISO: "Isotonic regression",
    BIN: "Histogram binning",
    PTS: "PTS",
    ISP: "Isotonic prior",
    DAC: "DAC + ETS",
    LATES: "LATES",
    M: "M-EDL",
}
VARIANTS = {
    ("output layer alone", "0.5"): "Without intermediate opinions",
    ("one shared prior strength", "0.5"): "Without novelty",
    ("output layer alone, one shared prior strength", "0.5"): "Without both",
    (M, "0"): "Without perturbed copies",
    (M, "0.5"): "M-EDL",
}
SCORES = {"acc": "Accuracy", "ece": "ECE", "nll": "NLL", "brier": "Brier"}
PARTS = {"clean": clean, "corrupted": corrupted}
OOD = {"svhn": "SVHN", "c100": "CIFAR-100"}
STD = "--std" in sys.argv


def quality(scores, n="reedl"):
    """Columns with the quality of the probabilities on clean and on corrupted images."""
    column = lambda part, q: (lambda m, w="0.5": runs(lambda r: part(pick(r, m, w), q), n), q != "acc")
    return {f"{SCORES[q]}, {p}": column(part, q) for p, part in PARTS.items() for q in scores}


def aupr():
    """Columns with the AUPR of clean against out-of-distribution images."""
    column = lambda s: (lambda m, w="0.5": runs(lambda r: ranking(pick(r, m, w), s)), False)
    return {f"AUPR, {name}": column(s) for s, name in OOD.items()}


def benefit():
    """Columns with the net benefit of accepting every label above a threshold."""
    column = lambda part, t: (lambda m: runs(lambda r: gain(r["0.5"][m], part, t)), False)
    return {f"{t}, {p}": column(part, t) for p, part in PARTS.items() for t in THRESHOLDS}


def fusion():
    """Columns with the quality after the fusion of two, three, and five corrupted copies of one image."""
    column = lambda k, q: (lambda m: runs(lambda r: r["0.5"][m]["fused"][str(k)][q]), q != "acc")
    return {f"{SCORES[q]}, {k} copies": column(k, q) for k in (2, 3, 5) for q in ("acc", "ece", "brier")}


def table(title, names, columns):
    """Prints one table. columns maps a heading to a function (method -> values) and to True if lower is better."""
    cells = []
    for f, low in columns.values():
        values = [f(*m) if isinstance(m, tuple) else f(m) for m in names]
        text = [f"{v.mean():.2f}" for v in values]
        order = sorted({float(t) for t in text}, reverse=not low)
        second = order[1] if sum(float(t) == order[1] for t in text) < 4 else None
        mark = lambda t: (
            f"**{t}**" if float(t) == order[0] else f"<ins>{t}</ins>" if float(t) == second else t
        )
        cells.append([mark(t) + (f" ± {v.std():.2f}" if STD else "") for t, v in zip(text, values)])
    print(f"\n### {title}\n")
    print("| Method | " + " | ".join(columns) + " |\n|" + "---|" * (len(columns) + 1))
    for i, name in enumerate(names.values()):
        print(f"| {name} | " + " | ".join(column[i] for column in cells) + " |")


if __name__ == "__main__":
    table("Table 1. Re-EDL networks", METHODS, quality(SCORES) | aupr())
    table("Table 2. Net benefit at three thresholds", METHODS, benefit())
    table("Table 3. Fusion of corrupted copies of one image", METHODS, fusion())
    for n, name in zip(NETS[:3], ("EDL", "I-EDL", "R-EDL")):
        table(f"Table 4. {name} networks", METHODS | {O: name}, quality(("ece", "nll", "brier"), n))
    table("Table 5. Ablation study", VARIANTS, quality(("ece", "nll", "brier")) | aupr())
