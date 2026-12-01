"""Select class-balanced OBJ meshes using the same ordering as the training loader."""

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path


def at_most_faces(path, limit):
    """Count OBJ face records, stopping as soon as the mesh exceeds the limit."""
    count = 0
    with path.open("rb") as mesh:
        for line in mesh:
            if line.lstrip().split(None, 1)[:1] == [b"f"]:
                count += 1
                if count > limit:
                    return False
    return True


def balance_by_class(paths, split_root, cap, minimum, seed):
    groups = defaultdict(list)
    for path in sorted(paths):
        groups[path.relative_to(split_root).parts[0]].append(path)
    rng = random.Random(seed)
    selected = []
    for class_id in sorted(groups):
        group = groups[class_id]
        if len(group) >= minimum:
            rng.shuffle(group)
            selected.extend(group[:cap])
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--max_faces", type=int, default=300)
    parser.add_argument("--max_per_class", type=int, default=60)
    parser.add_argument("--min_per_class", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.max_faces, args.max_per_class, args.min_per_class) < 1:
        parser.error("Face and class limits must be positive.")
    root = args.data_root / args.split
    if not root.is_dir():
        parser.error(f"Missing dataset split: {root}")
    paths = (p for p in root.rglob("*.obj") if at_most_faces(p, args.max_faces))
    selected = balance_by_class(paths, root, args.max_per_class, args.min_per_class, args.seed)
    if not selected:
        parser.error(f"No eligible meshes in {root}")
    for path in selected:
        print(path.relative_to(args.data_root).as_posix())
    print(f"{len(selected)} meshes selected from {root}", file=sys.stderr)


if __name__ == "__main__":
    main()
