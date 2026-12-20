"""Respelling attacks on romanised text, taken from the SmishGuard-CodeMix project (github.com/Srivallirapaka/smishguard-codemix, smish/attacks.py).

Used here to test whether a respelled hidden command still gets caught.
"""
import random
import re

_V = "aeiou"


def _subs(word, pairs):
    """All single-site replacements of each (old, new) pair."""
    out = set()
    for old, new in pairs:
        for m in re.finditer(f"(?={old})", word):
            out.add(word[:m.start()] + re.sub(f"^{old}", new, word[m.start():], count=1))
    out.discard(word)
    return sorted(out)


def vowel(w):
    """Vowel length: mee->mi, kaadu->kadu, enti->entee."""
    return _subs(w, [("aa", "a"), ("ee", "i"), ("oo", "u"),
                     (r"(?<!a)a(?!a)", "aa"), (r"(?<!i)i(?![aeiou])", "ee"), (r"(?<!u)u(?![aeiou])", "oo")])


def consonant(w):
    """Same-sound consonants: account->akkount, vellandi->wellandi."""
    return _subs(w, [("ck", "k"), ("cc", "kk"), ("c(?=[eiy])", "s"), ("c(?![eiyhkc])", "k"), ("ph", "f"),
                     ("v", "w"), ("w", "v"), ("z", "j"), ("q", "k"), ("x", "ks"), ("sh", "s")])


def aspiration(w):
    """Aspirates and doubled consonants: dabbulu->dabulu, bhai->bai."""
    return _subs(w, [(r"([bdfgklmnprst])\1", r"\1"), ("(?<!c)([tdbkgp])h", r"\1")])


def vowel_drop(w):
    """SMS shorthand: cheyandi->cheyndi. First and last letters are kept."""
    return sorted({w[:i] + w[i + 1:] for i in range(1, len(w) - 1) if w[i] in _V} - {w}) if len(w) > 3 else []


def typo(w):
    """Non-phonetic noise (swap / delete), as in generic English attacks."""
    if len(w) < 4:
        return []
    swaps = {w[:i] + w[i + 1] + w[i] + w[i + 2:] for i in range(1, len(w) - 2)}
    drops = {w[:i] + w[i + 1:] for i in range(1, len(w) - 1) if w[i] not in _V}
    return sorted((swaps | drops) - {w})


def leet(w):
    """Visual substitution: account->acc0unt."""
    return _subs(w, [("a", "@"), ("o", "0"), ("i", "1"), ("e", "3"), ("s", "5")])


FAMILIES = dict(vowel=vowel, consonant=consonant, aspiration=aspiration,
                vowel_drop=vowel_drop, typo=typo, leet=leet)
SEEN = ("vowel", "consonant")
HELDOUT = ("aspiration", "vowel_drop", "typo", "leet")

_TOKEN = re.compile(r"<\w+>|[^\W_]+|\s+|.", re.S)


def tokens(text):
    return _TOKEN.findall(text)


def attackable(tok):
    return len(tok) >= 3 and tok.isascii() and tok.isalpha()


def candidates(word, families):
    return sorted({c for f in families for c in FAMILIES[f](word)})


def budget(n_words, rate):
    return max(1, round(rate * n_words))


def perturb(text, rate, families, rng):
    """Random attack: respell up to `rate` of the words, choosing uniformly."""
    toks = tokens(text)
    idx = [i for i, t in enumerate(toks) if attackable(t)]
    left = budget(len(idx), rate) if idx else 0
    rng.shuffle(idx)
    for i in idx:
        if not left:
            break
        options = candidates(toks[i], families)
        if options:
            toks[i] = rng.choice(options)
            left -= 1
    return "".join(toks)


def augment(texts, seed, families=SEEN):
    """One perturbed copy per message. Applied to every class, so odd spelling never implies 'scam'."""
    rng = random.Random(seed)
    return [perturb(t, rng.uniform(0.1, 0.8), families, rng) for t in texts]


def phonetic_key(text):
    """Defence: collapse spelling variants so that mee/mi and account/akkount become one form."""
    def key(w):
        if not (w.isascii() and w.isalpha()):
            return w
        w = w.replace("ee", "i").replace("oo", "u")
        w = w.replace("ck", "k").replace("ch", "\0").replace("sh", "s").replace("ph", "f")
        w = re.sub("c(?=[eiy])", "s", w).replace("c", "k").replace("\0", "ch")
        w = w.replace("q", "k").replace("x", "ks").replace("w", "v").replace("z", "j")
        w = re.sub("(?<!c)([tdbkgp])h", r"\1", w)
        return re.sub(r"(.)\1+", r"\1", w)
    return "".join(t if t.startswith("<") else key(t) for t in tokens(text))
