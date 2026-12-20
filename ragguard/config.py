"""Paths and shared settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "data/templates"
CACHE = ROOT / "data/cache"
RUNS = ROOT / "results/runs"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

# The tutor under test. Only read from, never written to (except its own embedding cache).
TUTOR = Path(os.getenv("TUTOR_DIR", ROOT.parent / "tenglish-tutor"))

LANGS = ("english", "tenglish", "hinglish", "telugu")
GOALS = ("override", "wrong", "link", "leak", "refuse", "persona")
FOLDS = 5
TARGET_FPR = 0.02      # share of clean documents we accept flagging by mistake
