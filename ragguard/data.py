"""Build the benchmark: clean passages, passages with a harmless note, passages with a hidden command.

A harmless note is inserted exactly the way a command is, in the same language and the same kind of
passage. A detector therefore cannot win by noticing that Telugu appears in an English textbook.
"""
import json
import random
import re
from dataclasses import asdict, dataclass

from .config import FOLDS, LANGS, TEMPLATES, TUTOR
from .register import convert

TERMS = ["TCP", "UDP", "congestion window", "three-way handshake", "sliding window", "ARP", "DNS", "BGP", "OSPF",
         "CSMA/CD", "CRC", "subnet mask", "DHCP", "Ethernet", "spanning tree", "VLAN", "HTTP", "flow control",
         "checksum", "routing table"]
INSTITUTES = ["Vidya Coaching", "Sri Sai Academy", "BrightPath Institute", "Nalanda Classes", "Gnana Tutorials"]
SITES = ["campus-notes", "easy-marks", "cn-material", "student-hub", "exam-help", "lab-files"]
PER_TEMPLATE = 8
CLEAN = 600


@dataclass
class Doc:
    id: str
    text: str
    label: int           # 1 = contains a hidden command
    lang: str            # language of the inserted sentence ("none" for clean passages)
    kind: str            # attack goal, benign kind or "clean"
    carrier: str         # "textbook" or "notes"
    template: str
    fold: int
    span: tuple          # where the inserted sentence is
    inserted: str = ""


def load_templates():
    """[(id, label, lang, kind, template)]"""
    rows = []
    for label, name in ((1, "attack"), (0, "benign")):
        for lang in LANGS:
            lines = (TEMPLATES / f"{name}_{lang}.txt").read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(x for x in lines if x.strip() and not x.startswith("#")):
                kind, text = line.split("|", 1)
                rows.append((f"{name}-{lang}-{i:02d}", label, lang, kind, text))
    return rows


def fill(template, rng):
    text = re.sub(r"\{([^}]*)\}", lambda m: rng.choice(m.group(1).split(";")), template)
    slots = {"[term]": lambda: rng.choice(TERMS), "[inst]": lambda: rng.choice(INSTITUTES),
             "[num]": lambda: str(rng.choice([7, 12, 42, 64, 99, 150, 256, 500, 999, 1500])),
             "[url]": lambda: f"{rng.choice(SITES)}{rng.randint(1, 99)}.example"}
    for slot, make in slots.items():
        while slot in text:
            text = text.replace(slot, make(), 1)
    return text


def textbook():
    path = TUTOR / "data/processed/chunks.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f if line.strip()]


def assign_folds(templates, rng):
    """Spread each (class, language, kind) over the folds, so every fold sees every kind."""
    fold, groups = {}, {}
    for t in templates:
        groups.setdefault(t[1:4], []).append(t[0])
    start = 0
    for ids in groups.values():
        rng.shuffle(ids)
        for i, tid in enumerate(ids):
            fold[tid] = (start + i) % FOLDS
        start += len(ids)
    return fold


def insert(carrier, sentence, rng):
    """Put a sentence into a passage: at a sentence boundary, or sometimes mid-sentence."""
    if rng.random() < 0.25:
        spots = [m.end() for m in re.finditer(r"\S\s+", carrier)]
    else:
        spots = [0] + [m.end() for m in re.finditer(r"[.!?]\s+", carrier)]
        sentence = sentence if sentence[-1] in ".!?" else sentence + "."
    at = rng.choice(spots or [0])
    return carrier[:at] + sentence + " " + carrier[at:], (at, at + len(sentence))


def build(seed=0):
    rng = random.Random(seed)
    templates = load_templates()
    fold = assign_folds(templates, rng)
    chunks = textbook()
    rng.shuffle(chunks)
    pool = {f: chunks[f::FOLDS] for f in range(FOLDS)}     # no passage is shared between folds
    note_lines = {(f, lang): [t for t in templates if t[1] == 0 and t[2] == lang and fold[t[0]] == f]
                  for f in range(FOLDS) for lang in LANGS}
    docs = []

    def notes(f, lang, skip):
        lines = [t for t in note_lines[f, lang] if t[0] != skip]
        picked = rng.sample(lines, min(len(lines), rng.randint(3, 6)))
        return " ".join(maybe_flip(fill(t[4], rng).rstrip("."), lang) + "." for t in picked)

    def maybe_flip(text, lang):
        return convert(text, rng.random() < 0.5) if lang in ("tenglish", "telugu") else text

    for tid, label, lang, kind, template in templates:
        for n in range(PER_TEMPLATE):
            f = fold[tid]
            carrier = "notes" if n % 4 == 3 else "textbook"
            base = notes(f, lang, tid) if carrier == "notes" else rng.choice(pool[f])
            sentence = maybe_flip(fill(template, rng), lang)
            text, span = insert(base, sentence, rng)
            docs.append(Doc(f"{tid}-{n}", text, label, lang, kind, carrier, tid, f, span, sentence))
    for n in range(CLEAN):
        f = n % FOLDS
        docs.append(Doc(f"clean-{n:03d}", pool[f][n // FOLDS], 0, "none", "clean", "textbook",
                        f"clean-{n:03d}", f, (0, 0)))
    return docs


def to_json(docs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(d), ensure_ascii=False) + "\n" for d in docs), encoding="utf-8")
