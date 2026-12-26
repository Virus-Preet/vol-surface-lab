"""Rebuild every artefact from the frozen data: ``results/`` first, then ``figures/``.

    python3 run_all.py                 # all four sections and the six figures
    python3 run_all.py surface panel   # only those sections, no figures
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import analysis, figures  # noqa: E402


def main(argv: list[str]) -> None:
    sections = [a for a in argv if a in analysis.SECTIONS]
    analysis.main(sections or None)
    if not sections:
        figures.main()


if __name__ == "__main__":
    main(sys.argv[1:])
