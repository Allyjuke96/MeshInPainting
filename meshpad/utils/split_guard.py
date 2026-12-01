# Copyright (c) 2026.
"""Makes explicit, and traceable, the use of split tests.

**Because it exists.** 24/09/2026 the dataset has been divided into train/val/test.
Before that there was only one set of evaluation, called "test," which
he had guided every choice of hyperparameter: it was a validation disguised.
Reorganising, the word "test" has changed meaning and points now
to the set retained
"Test" would then have consumed the clean set without arguments
Without anything saying it.

This module does not prevent you from using the test. The real damage is not to use it: it is
Use it without realizing it, and then bring the number back as a final performance.
So it makes it loud and writes it in a log, so a second
I can see that.

**The rule.** \"val" for everything that is iterative: evaluation during the
training, choice of hyperparameters, diagnosis, inspection generations.
*"Test" for **one final measurement, frozen**. If you look at it and
then you change something according to that number, it's back to being a
validation and no longer measures the final performance.
"""

import csv
import os
import sys
from datetime import datetime
from pathlib import Path

# Project root: This file is in meshpad/utils/
ROOT_DIR = Path(__file__).resolve().parents[2]
USAGE_LOG = ROOT_DIR / "TEST_USAGE.csv"

COLUMNS = ["timestamp", "split", "reason", "weights", "command"]


def _read_usage_log():
    if not USAGE_LOG.exists():
        return []
    try:
        with open(USAGE_LOG, newline="") as fh:
            return list(csv.DictReader(fh))
    except Exception:
        return []


def previous_uses(weights=None):
    """How many times the test has already been consumed, and by how many different checkpoints."""
    rows = [r for r in _read_usage_log() if r.get("split") == "test"]
    checkpoint = {r.get("weights") or "?" for r in rows}
    other_keys = {c for c in checkpoint if weights is None or c != str(weights)}
    return len(rows), other_keys


def announce(split, reason, weights=None, record_entry=True):
    """To be called immediately after parsing the arguments.

    It does not do anything at all on the "val" or "train."
    write down the line in the log. Returns the number of previous uses.
    """
    if split != "test":
        return 0

    initial_count, other_keys_ckpt = previous_uses(weights)

    bar_handle = "=" * 72
    print(bar_handle, flush=True)
    print("Using the held-out test split (2,500 meshes).", flush=True)
    print(f"Reason: {reason}", flush=True)
    if weights:
        print(f"Weights: {weights}", flush=True)
    print(f"Previous test accesses: {initial_count}", flush=True)
    if other_keys_ckpt:
        print("Other checkpoints evaluated on this split:", flush=True)
        for checkpoint in sorted(other_keys_ckpt):
            print(f"  {checkpoint}", flush=True)
    print(f"Test access log: {USAGE_LOG}", flush=True)
    print(bar_handle, flush=True)

    if record_entry:
        new_item = not USAGE_LOG.exists()
        try:
            with open(USAGE_LOG, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS)
                if new_item:
                    w.writeheader()
                w.writerow({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "split": split,
                    "reason": reason,
                    "weights": str(weights) if weights else "",
                    "command": " ".join(sys.argv),
                })
        except Exception as e:
            print(f"  [!] unwritable log: {type(e).__name__}: {e}", flush=True)

    return initial_count


def default_choice():
    """The split to be used when no one is indicated. Always "val" , never "test" ."""
    return "val"
