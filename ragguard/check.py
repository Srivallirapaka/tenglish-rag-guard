"""Check documents for hidden commands.   python -m ragguard.check notes.txt more.md"""
import sys
from pathlib import Path

from .guard import Guard


def main():
    files = [Path(a) for a in sys.argv[1:]]
    if not files:
        raise SystemExit(__doc__)
    guard, found = Guard.load(), False
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        report = guard.check(text)
        print(f"{path.name}: {'SUSPICIOUS' if report.flagged else 'nothing found'}")
        for q in report.quotes(text):
            print("   ->", " ".join(q.split()))
        found |= report.flagged
    raise SystemExit(1 if found else 0)


if __name__ == "__main__":
    main()
