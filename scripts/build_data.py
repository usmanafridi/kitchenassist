"""Build synthetic data v1 and the answer-key review sheet.

    python scripts/build_data.py            # writes data/v1/
    python scripts/build_data.py --all      # also writes every strength x seed world to data/worlds/
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kitchenassist.config import FLAW_STRENGTHS, SEEDS, V1_SEED, V1_STRENGTH  # noqa: E402
from kitchenassist.export import write_review_sheet, write_world  # noqa: E402
from kitchenassist.world import build_world  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also export every strength x seed world")
    ap.add_argument("--force-review", action="store_true",
                    help="overwrite answer_key_REVIEW.csv even if reviewers have started filling it in")
    args = ap.parse_args()

    v1 = ROOT / "data" / "v1"
    write_world(build_world(V1_STRENGTH, V1_SEED), v1)
    write_review_sheet(v1 / "answer_key.csv", v1 / "answer_key_REVIEW.csv", force=args.force_review)
    print(f"wrote {v1}")
    if args.all:
        for s in FLAW_STRENGTHS:
            for seed in SEEDS:
                write_world(build_world(s, seed), ROOT / "data" / "worlds" / f"{s}_seed{seed}")
        print("wrote data/worlds/")


if __name__ == "__main__":
    main()
