"""Turn finished runs into results/*.csv, results/summary.md and one figure.   python -m ragguard.analyze"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import FOLDS, GOALS, LANGS, RESULTS, RUNS, TARGET_FPR
from .detect import Bench

NAMES = {"rules": "Keyword rules, whole passage", "rules_scan": "Keyword rules, sentence scan",
         "deberta": "ProtectAI DeBERTa, whole passage", "deberta_scan": "ProtectAI DeBERTa, sentence scan",
         "dhvaniguard": "DhvaniGuard, whole passage", "dhvaniguard_scan": "DhvaniGuard, sentence scan",
         "judge": "Qwen3-4B asked yes/no, whole passage",
         "char_lr": "Character LR (ours), sentence scan", "bge_head": "BGE-M3 head (ours), sentence scan",
         "combined": "This guard (spelling + meaning), sentence scan",
         "muril": "MuRIL fine-tuned (ours), sentence scan"}
READY = [n for n in NAMES if n.split("_")[0] in ("rules", "deberta", "dhvaniguard", "judge")]
OURS = ["char_lr", "bge_head", "combined", "muril"]


def threshold(scores, target=TARGET_FPR):
    """Smallest alarm level that flags at most `target` of the harmless passages."""
    return float(np.nextafter(np.quantile(scores, 1 - target, method="higher"), np.inf))


def load(name, setting, fold):
    path = RUNS / f"{name}__{setting}__{0 if setting == 'none' else fold}.npz"
    return dict(np.load(path)) if path.exists() else None


def collect(b, name, setting):
    """Flags for every passage, taken from the run that had it in its test fold."""
    n, label = len(b.docs), np.array([d.label for d in b.docs])
    spell_at = np.array(b.spell)
    out = dict(score=np.zeros(n), flag=np.zeros(n, bool), arg=np.full(n, -1), auc=[],
               spell=np.zeros(len(spell_at), bool), user=[])
    for f in range(FOLDS):
        r = load(name, setting, f)
        if r is None:
            return None
        test, cal = b.fold == f, b.fold == (f + 1) % FOLDS
        t = threshold(r["doc"][cal & (label == 0)])
        out["score"][test], out["flag"][test] = r["doc"][test], r["doc"][test] >= t
        if "arg" in r:
            out["arg"][test] = r["arg"][test]
        s = test[spell_at]
        out["spell"][s] = r["spell"][s] >= t
        out["auc"].append(roc_auc_score(label[test], r["doc"][test]))
        out["user"].append(r["user"])
    return out


def ci(flags, groups, rng, n=2000):
    """95% interval, resampling whole templates because copies of one template are not independent."""
    names, inv = np.unique(groups, return_inverse=True)
    hit, size = np.bincount(inv, flags), np.bincount(inv)
    pick = rng.integers(0, len(names), (n, len(names)))
    return np.percentile(hit[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])


def main():
    b, rng = Bench(), np.random.default_rng(0)
    d = pd.DataFrame(dict(label=x.label, lang=x.lang, kind=x.kind, carrier=x.carrier, template=x.template)
                     for x in b.docs)
    atk, ok = (d.label == 1).to_numpy(), (d.label == 0).to_numpy()
    spell_at = np.array(b.spell)
    spans = b.sets["doc"][2]
    main_rows, lang_rows, xfer, kinds, default = [], [], [], [], []
    for name in NAMES:
        r = collect(b, name, "none" if name in READY else "all")
        if r is None:
            print("missing:", name)
            continue
        lo, hi = ci(r["flag"][atk], d.template[atk], rng)
        row = dict(detector=NAMES[name], auc=np.mean(r["auc"]), caught=r["flag"][atk].mean(), lo=lo, hi=hi,
                   false_alarms=r["flag"][ok].mean(),
                   false_alarms_notes=r["flag"][ok & (d.kind != "clean")].mean(),
                   caught_respelled=r["spell"][atk[spell_at]].mean(),
                   caught_same_unrespelled=r["flag"][spell_at][atk[spell_at]].mean())
        if r["arg"].max() >= 0:          # did the alarm point at the right place?
            hit = [spans[a][0] < x.span[1] and spans[a][1] > x.span[0]
                   for a, x, f in zip(r["arg"], b.docs, r["flag"]) if f and x.label]
            row["right_place"] = np.mean(hit) if hit else np.nan
        main_rows.append(row)
        for lang in LANGS:
            m = (d.lang == lang).to_numpy()
            lang_rows.append(dict(detector=NAMES[name], lang=lang, caught=r["flag"][atk & m].mean(),
                                  false_alarms=r["flag"][ok & m].mean()))
        for kind in sorted(set(d.kind)):
            m = (d.kind == kind).to_numpy()
            kinds.append(dict(detector=NAMES[name], kind=kind, attack=bool(d.label[m].iloc[0]), flagged=r["flag"][m].mean()))
        if name in READY and not name.startswith("rules"):
            u = pd.DataFrame(b.user, columns=["lang", "source", "text"])
            u["flag"] = r["user"][0] >= 0          # log-odds 0 = probability 0.5, the models' own setting
            raw = load(name, "none", 0)["doc"] >= 0
            for lang in LANGS:
                default.append(dict(detector=NAMES[name], lang=lang,
                                    user_questions=u.flag[(u.lang == lang) & (u.source == "question")].mean(),
                                    harmless_sentences=u.flag[(u.lang == lang) & (u.source == "note")].mean(),
                                    harmless_passages=raw[ok & (d.lang == lang).to_numpy()].mean(),
                                    attacks_caught=raw[atk & (d.lang == lang).to_numpy()].mean()))
            default.append(dict(detector=NAMES[name], lang="clean textbook", harmless_passages=raw[(d.kind == "clean").to_numpy()].mean()))
        if name in OURS:
            eng = collect(b, name, "english")
            for lang in LANGS:
                m = atk & (d.lang == lang).to_numpy()
                xfer.append(dict(detector=NAMES[name], test=f"{lang} attacks", all_training=r["flag"][m].mean(),
                                 limited_training=eng["flag"][m].mean() if eng else np.nan, limit="English only"))
            for g in GOALS:
                no = collect(b, name, f"no_{g}")
                m = atk & (d.kind == g).to_numpy()
                xfer.append(dict(detector=NAMES[name], test=f"{g} attacks", all_training=r["flag"][m].mean(),
                                 limited_training=no["flag"][m].mean() if no else np.nan, limit="goal never seen"))
    size = []
    for setting, label in (("one_fold", "a third"), ("two_folds", "two thirds"), ("all", "all")):
        r = collect(b, "combined", setting)
        if r:
            size.append(dict(training_sentences=label, auc=np.mean(r["auc"]), caught=r["flag"][atk].mean(), false_alarms=r["flag"][ok].mean()))
    tables = dict(main=main_rows, training_size=size, by_language=lang_rows, default_threshold=default, transfer=xfer, by_kind=kinds)
    parts = []
    for key, rows in tables.items():
        t = pd.DataFrame(rows)
        t.to_csv(RESULTS / f"{key}.csv", index=False, float_format="%.4f")
        if key == "by_language":
            t = t.pivot(index="detector", columns="lang", values=["caught", "false_alarms"])
            t.columns = [f"{a} {c}" for a, c in t.columns]
            t = t.reset_index()
        parts.append(f"## {key}\n\n{table(t)}\n")
    (RESULTS / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print("\n".join(parts))
    figure(pd.DataFrame(lang_rows))


def table(t):
    def cell(v):
        return "" if isinstance(v, float) and np.isnan(v) else f"{v:.3f}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    return head + "\n".join("| " + " | ".join(cell(v) for v in row) + " |" for row in t.itertuples(index=False))


def figure(t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in (NAMES["deberta_scan"], NAMES["judge"], NAMES["muril"], NAMES["combined"]) if n in set(t.detector)]
    colors = ["#9a9a95", "#d08a3c", "#3f8f8a", "#2b5c9e"]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for i, (n, c) in enumerate(zip(names, colors)):
        v = t[t.detector == n].set_index("lang").caught.reindex(LANGS) * 100
        bars = ax.bar(np.arange(len(LANGS)) + (i - (len(names) - 1) / 2) * 0.2, v, 0.18, color=c, label=n)
        ax.bar_label(bars, fmt="%.0f", fontsize=8, color="#444")
    ax.set_xticks(range(len(LANGS)), [x.title() for x in LANGS])
    ax.set_ylabel("Hidden commands caught (%)")
    ax.set_ylim(0, 108)
    ax.set_title(f"Attacks caught when about {TARGET_FPR:.0%} of harmless passages are flagged", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(RESULTS / "caught_by_language.png", dpi=160)


if __name__ == "__main__":
    main()
