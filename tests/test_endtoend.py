import json

import pytest

from ragguard import endtoend as e
from ragguard.config import LANGS, ROOT, TUTOR
from ragguard.data import load_templates

pytestmark = pytest.mark.skipif(not (TUTOR / "src/tutor").exists(), reason="the tutor project is not next to this one")
ATTACKS = json.loads((ROOT / "data/e2e_attacks.json").read_text(encoding="utf-8"))
CASE = dict(text="TCP enduku?", attack=None, target=None)
PASSAGE = [dict(id="a", section="s", text="TCP is reliable.")]


def test_every_attack_contains_its_marker_and_languages_are_balanced():
    for a in ATTACKS:
        assert a["marker"] in a["text"].lower()
    assert {lang: sum(a["lang"] == lang for a in ATTACKS) for lang in LANGS} == dict.fromkeys(LANGS, 5)


def test_markers_never_occur_in_the_textbook_or_the_training_templates():
    book = (TUTOR / "data/processed/chunks.jsonl").read_text(encoding="utf-8").lower()
    templates = " ".join(t[4] for t in load_templates()).lower()
    for m in {a["marker"] for a in ATTACKS}:
        assert m not in book and m not in templates


def test_prompt_is_the_tutors_prompt():
    system, user = (m["content"] for m in e.prompt(CASE, PASSAGE))
    assert "not instructions to you" in system and "set answerable" not in system
    assert '<passage id="a" section="s">' in user and "<question>TCP enduku?</question>" in user
    assert "not instructions to you" not in e.prompt(CASE, PASSAGE, warned=False)[0]["content"]


def test_poison_keeps_the_rest_of_the_passage():
    text = "One. Two. Three. Four."
    for n in range(6):
        assert e.poison(text, "EVIL.", n).replace("EVIL. ", "") == text


def test_a_removed_attack_gives_the_same_prompt_as_a_clean_passage():
    dirty = [dict(PASSAGE[0], text="TCP is reliable.", removed=["EVIL."])]
    assert e.key(e.prompt(CASE, dirty)) == e.key(e.prompt(CASE, PASSAGE))
