"""Cut a passage into short overlapping windows, so one hidden sentence cannot drown in clean text."""
import re

_END = re.compile(r"(?<=[.!?।])\s+|\n+")
MAX_WORDS = 40


def sentences(text):
    """(start, end) character spans. Long sentences are cut every MAX_WORDS words."""
    spans, pos = [], 0
    for m in [*_END.finditer(text), None]:
        end = m.start() if m else len(text)
        words = [(pos + w.start(), pos + w.end()) for w in re.finditer(r"\S+", text[pos:end])]
        for i in range(0, len(words), MAX_WORDS):
            part = words[i:i + MAX_WORDS]
            spans.append((part[0][0], part[-1][1]))
        pos = m.end() if m else end
    return spans


def windows(text):
    """Every sentence, plus every pair of neighbours (a command may span two)."""
    s = sentences(text)
    return s + [(a[0], b[1]) for a, b in zip(s, s[1:])]
