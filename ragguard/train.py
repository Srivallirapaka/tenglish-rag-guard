"""Train the guards that the tutor uses, on all the data.   python -m ragguard.train

Alarm thresholds are the average of those found in cross-validation, so run `ragguard.detect` first.
"""
import json
import pickle

import numpy as np

from .analyze import collect, load, threshold
from .config import FOLDS, MODELS
from .detect import Bench
from .detectors import CharLR, Combined, Muril, embed


def main():
    b = Bench()
    clean = np.array([d.label == 0 for d in b.docs])
    thresholds, caught = {}, {}
    for name in ("combined", "muril"):
        t = [threshold(load(name, "all", f)["doc"][clean & (b.fold == (f + 1) % FOLDS)]) for f in range(FOLDS)]
        thresholds[name] = float(np.mean(t))
        caught[name] = float(collect(b, name, "all")["flag"][~clean].mean())
    ids, y = b.training(range(FOLDS))
    texts = [b.pieces[i] for i in ids]
    MODELS.mkdir(exist_ok=True)
    with (MODELS / "combined.pkl").open("wb") as f:
        pickle.dump(Combined().fit(CharLR.count(texts), embed(b.pieces)[ids], y), f)
    Muril().fit(texts, y).save(MODELS / "muril")
    info = dict(use="combined", thresholds=thresholds, caught_in_cross_validation=caught)
    (MODELS / "guard.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
