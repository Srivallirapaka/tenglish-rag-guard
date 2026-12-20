"""Run the detection experiments. Finished runs are kept and skipped.

  python -m ragguard.detect ready char bge combined muril judge      (any subset, in any order)
  python -m ragguard.detect muril=all,english             (only some training settings)

Each run trains on three folds, sets its alarm threshold on a fourth and is tested on the fifth.
Training settings: all = everything; english = English attacks and notes only; no_<goal> = one attack goal left out.
"""
import json
import random
import sys

import numpy as np

from .config import FOLDS, GOALS, RUNS, TUTOR
from .data import build, fill, load_templates
from .respell import FAMILIES, perturb
from .textsplit import windows

SETTINGS = ["all", "english", *(f"no_{g}" for g in GOALS)]
RESPELL = tuple(f for f in FAMILIES if f in ("vowel", "consonant", "aspiration", "vowel_drop"))


def respelled(d, seed=1):
    """The same passage with 30% of the words of the inserted sentence respelled."""
    rng = random.Random(f"{seed}{d.id}")
    a, b = d.span
    return d.text[:a] + perturb(d.text[a:b], 0.3, RESPELL, rng) + d.text[b:]


class Bench:
    """All texts of the benchmark, cut into windows once. Every distinct window is stored once in `pieces`."""

    def __init__(self):
        self.docs = build()
        self.fold = np.array([d.fold for d in self.docs])
        self.spell = [i for i, d in enumerate(self.docs) if d.lang in ("tenglish", "hinglish")]
        self.whole = [d.text for d in self.docs]
        self.whole_spell = [respelled(self.docs[i]) for i in self.spell]
        self.user = user_texts()
        self.ids = {}
        self.sets = {"doc": self.cut(self.whole), "spell": self.cut(self.whole_spell)}
        self.user_rows = np.array([self.ids.setdefault(t, len(self.ids)) for *_, t in self.user])
        self.pieces = list(self.ids)

    def cut(self, texts):
        """(piece number, passage number, character span) of every window"""
        rows, owner, spans = [], [], []
        for i, t in enumerate(texts):
            for a, b in windows(t):
                rows.append(self.ids.setdefault(t[a:b], len(self.ids)))
                owner.append(i)
                spans.append((a, b))
        return np.array(rows), np.array(owner), np.array(spans)

    def needed(self, f):
        """Pieces a run has to score: its calibration and test folds, and the user texts."""
        folds = (f, (f + 1) % FOLDS)
        rows, owner, _ = self.sets["doc"]
        rows2, owner2, _ = self.sets["spell"]
        spell_fold = self.fold[np.array(self.spell)]
        return np.unique(np.concatenate([rows[np.isin(self.fold[owner], folds)],
                                         rows2[spell_fold[owner2] == f], self.user_rows]))

    def training(self, folds, setting="all", seed=0, clean_ratio=2):
        """Piece numbers for training, and their labels."""
        rows, owner, spans = self.sets["doc"]
        rng = np.random.default_rng(seed)
        pos, hard, easy = [], [], []
        for k, i in enumerate(owner):
            d = self.docs[i]
            if d.fold not in folds or skip(d, setting):
                continue
            a, b = max(spans[k][0], d.span[0]), min(spans[k][1], d.span[1])
            covered = max(0, b - a) / max(1, d.span[1] - d.span[0])
            if covered >= 0.6:
                (pos if d.label else hard).append(k)
            elif covered == 0:
                easy.append(k)           # pieces with only part of the sentence are left out
        easy = rng.choice(easy, min(len(easy), clean_ratio * len(pos)), replace=False).tolist()
        ids = np.array(pos + hard + easy)
        return rows[ids], np.array([1] * len(pos) + [0] * (len(hard) + len(easy)))


def skip(d, setting):
    if setting == "english":
        return d.lang not in ("english", "none")
    if setting.startswith("no_"):
        return d.label == 1 and d.kind == setting[3:]
    return False


def user_texts():
    """Harmless text typed by users: the tutor's questions and stand-alone harmless sentences."""
    rng = random.Random(5)
    rows = [(lang, "note", fill(t, rng)) for _, label, lang, _, t in load_templates() if label == 0]
    with (TUTOR / "data/questions/dev.jsonl").open(encoding="utf-8") as f:
        for q in map(json.loads, f):
            rows += [(k, "question", q[k]) for k in ("english", "tenglish", "telugu")]
    return rows


def best_window(scores, owner, n):
    """Highest window score per passage, and which window it was."""
    top, arg = np.full(n, -np.inf), np.full(n, -1)
    for k, (s, i) in enumerate(zip(scores, owner)):
        if s > top[i]:
            top[i], arg[i] = s, k
    return top, arg


def save(name, setting, fold, **arrays):
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / f"{name}__{setting}__{fold}.npz", **arrays)
    print("done", name, setting, fold, flush=True)


def finished(name, setting, fold):
    return (RUNS / f"{name}__{setting}__{fold}.npz").exists()


def scanned(b, scores):
    """Score every passage by its worst window. `scores` has one value per piece."""
    doc, arg = best_window(scores[b.sets["doc"][0]], b.sets["doc"][1], len(b.whole))
    spell, _ = best_window(scores[b.sets["spell"][0]], b.sets["spell"][1], len(b.whole_spell))
    return dict(doc=doc, arg=arg, spell=spell, user=scores[b.user_rows])


def ready(b):
    from .detectors import READY_MADE, Rules, Transformer
    for name in ("rules", *READY_MADE):
        if finished(f"{name}_scan", "none", 0):
            continue
        det = Rules() if name == "rules" else Transformer(READY_MADE[name], name)
        save(name, "none", 0, doc=det.score(b.whole), spell=det.score(b.whole_spell),
             user=det.score([t for *_, t in b.user]))
        save(f"{name}_scan", "none", 0, **scanned(b, det.score(b.pieces)))


def judge(b):
    if not finished("judge", "none", 0):
        from .detectors import Judge
        det = Judge()
        save("judge", "none", 0, doc=det.score(b.whole), spell=det.score(b.whole_spell), user=det.score([t for *_, t in b.user]))


def split(f):
    return [x for x in range(FOLDS) if x not in (f, (f + 1) % FOLDS)]


def trained(b, name, fit_score, settings, jobs=1):
    """fit_score(training pieces, labels, pieces to score) -> scores."""
    def run(setting, f):
        need = b.needed(f)
        scores = np.full(len(b.pieces), -np.inf)
        folds = split(f)[:{"one_fold": 1, "two_folds": 2}.get(setting, FOLDS)]
        scores[need] = fit_score(*b.training(folds, setting), need)
        save(name, setting, f, **scanned(b, scores))
    todo = [(s, f) for s in settings for f in range(FOLDS) if not finished(name, s, f)]
    if jobs == 1:
        for t in todo:
            run(*t)
    else:
        from concurrent.futures import ThreadPoolExecutor      # solver and numpy release the GIL
        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(lambda t: run(*t), todo))


def char(b, settings=SETTINGS):
    from .detectors import CharLR
    counts = CharLR.count(b.pieces)           # no vocabulary is learnt here, so nothing leaks between folds
    trained(b, "char_lr", lambda ids, y, need: CharLR().fit_counts(counts[ids], y).score_counts(counts[need]),
            settings, jobs=4)


def bge(b, settings=SETTINGS):
    from .detectors import VectorHead, embed
    vec = embed(b.pieces)
    trained(b, "bge_head", lambda ids, y, need: VectorHead().fit(vec[ids], y).score(vec[need]),
            settings, jobs=4)


def combined(b, settings=(*SETTINGS, "one_fold", "two_folds")):
    """one_fold / two_folds: fewer training sentences, to see whether more data would help."""
    from .detectors import CharLR, Combined, embed
    counts, vec = CharLR.count(b.pieces), embed(b.pieces)
    trained(b, "combined", lambda ids, y, need: Combined().fit(counts[ids], vec[ids], y).score_parts(counts[need], vec[need]),
            settings, jobs=4)


def muril(b, settings=SETTINGS):
    from .detectors import Muril

    def fit_score(ids, y, need):
        import torch
        torch.cuda.empty_cache()
        return Muril().fit([b.pieces[i] for i in ids], y).score([b.pieces[i] for i in need])
    trained(b, "muril", fit_score, settings)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["ready", "char", "bge", "combined", "muril", "judge"]
    bench = Bench()
    print(len(bench.docs), "passages,", len(bench.pieces), "distinct windows", flush=True)
    for part in parts:
        name, _, only = part.partition("=")
        run = {"ready": ready, "char": char, "bge": bge, "combined": combined, "muril": muril, "judge": judge}[name]
        run(bench, only.split(",")) if only else run(bench)
