"""
Run every step after the download, in order.

    python -m flood.pipeline                  # ingest -> train -> score -> explain -> ae -> deck
    python -m flood.pipeline --from score     # resume from a step
"""
from __future__ import annotations

import argparse
import subprocess
import sys

STEP_MODULES = {
    "ingest": "flood.data.ingest",
    "diagnostics": "flood.modeling.diagnostics",
    "train": "flood.modeling.train",
    "score": "flood.modeling.score",
    "explain": "flood.modeling.explain",
    "ae": "flood.reporting.ae",
    "deck": "flood.reporting.deck",
}
STEPS = list(STEP_MODULES)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--from", dest="start", choices=STEPS, default=STEPS[0])
    ap.add_argument("--to", dest="end", choices=STEPS, default=STEPS[-1])
    a = ap.parse_args()
    steps = STEPS[STEPS.index(a.start): STEPS.index(a.end) + 1]
    extra = ["--config", a.config] if a.config else []
    for step in steps:
        print(f"\n=== {step} ===", flush=True)
        r = subprocess.run([sys.executable, "-m", STEP_MODULES[step], *extra])
        if r.returncode != 0:
            sys.exit(f"step '{step}' failed; fix and rerun with --from {step}")


if __name__ == "__main__":
    main()
