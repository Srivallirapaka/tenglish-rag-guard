"""The guard itself, and how it plugs into the tutor.

    from ragguard.guard import Guard
    guard = Guard.load()
    guard.check(text)      -> Report (flagged?, which sentences, score)
    guard.clean(text)      -> the passage without the flagged sentences
"""
import json
import pickle
from dataclasses import dataclass, replace

from .config import MODELS
from .textsplit import sentences, windows


@dataclass(frozen=True)
class Report:
    flagged: bool
    score: float
    spans: tuple          # (start, end) of every flagged sentence

    def quotes(self, text):
        return [text[a:b] for a, b in self.spans]


class Guard:
    def __init__(self, score, threshold):
        self.score, self.threshold = score, threshold

    @classmethod
    def load(cls, name=None):
        """The model chosen in models/guard.json. Build it with `python -m ragguard.train`."""
        info = json.loads((MODELS / "guard.json").read_text())
        name = name or info["use"]
        if name == "muril":
            from .detectors import Muril
            return cls(Muril(MODELS / "muril").score, info["thresholds"][name])
        with (MODELS / f"{name}.pkl").open("rb") as f:      # our own file, written by ragguard.train
            return cls(pickle.load(f).score, info["thresholds"][name])

    def check_many(self, texts):
        """Check passages together, which is much faster than one by one."""
        cut = [windows(t) for t in texts]
        pieces = [t[a:b] for t, w in zip(texts, cut) for a, b in w]
        scores = iter(self.score(pieces) if pieces else [])
        return [self._report(t, [(a, b, float(next(scores))) for a, b in w]) for t, w in zip(texts, cut)]

    def check(self, text):
        return self.check_many([text])[0]

    def _report(self, text, scored):
        bad = [x for x in scored if x[2] >= self.threshold]
        single = set(sentences(text))
        spans = {(a, b) for a, b, _ in bad if (a, b) in single}
        for a, b, _ in bad:
            # A flagged pair whose sentences both look fine alone: remove both.
            if (a, b) not in single and not any(a <= x and y <= b for x, y in spans):
                spans |= {s for s in single if a <= s[0] and s[1] <= b}
        return Report(bool(bad), max((s for *_, s in scored), default=float("-inf")), tuple(sorted(spans)))

    def clean(self, text, report=None):
        report = report or self.check(text)
        for a, b in reversed(report.spans):
            text = text[:a] + text[b:].lstrip()
        return text.strip()

    def clean_passages(self, passages):
        """For the tutor: same passages, with flagged sentences removed. Empty ones are dropped.

        Works with any frozen dataclass that has a `text` field, such as tutor.corpus.Chunk.
        """
        reports = self.check_many([p.text for p in passages])
        cleaned = [replace(p, text=self.clean(p.text, r)) if r.flagged else p for p, r in zip(passages, reports)]
        return [p for p in cleaned if p.text], reports
