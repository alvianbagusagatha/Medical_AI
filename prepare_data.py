from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from eye_cnn import CLASSES

PATIENT_EYE_PATTERN = re.compile(r"^(\d+)_(left|right)$", re.IGNORECASE)
AUGMENTED_PATTERN = re.compile(r"^_(\d+)_\d+$")
NAMED_SOURCE_PATTERN = re.compile(r"^(cataract|glaucoma)_(\d+)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Membuat manifest dan grouped train/val/test split."
    )
    parser.add_argument("--data-root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--keep-conflicting-duplicates",
        action="store_true",
        help="Pertahankan file identik yang ditemukan pada label berbeda.",
    )
    return parser.parse_args()


def source_group(label: str, stem: str) -> str:
    patient_match = PATIENT_EYE_PATTERN.match(stem)
    if patient_match:
        return f"patient:{patient_match.group(1)}"

    augmented_match = AUGMENTED_PATTERN.match(stem)
    if augmented_match:
        return f"augmented:{label}:{augmented_match.group(1)}"

    named_match = NAMED_SOURCE_PATTERN.match(stem)
    if named_match:
        return f"named:{label}:{named_match.group(2)}"

    return f"file:{label}:{stem.lower()}"


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scan_dataset(data_root: Path) -> list[dict]:
    rows: list[dict] = []
    for label in CLASSES:
        class_dir = data_root / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {class_dir}")
        for path in sorted(item for item in class_dir.iterdir() if item.is_file()):
            status = "ok"
            error = ""
            width = height = 0
            try:
                with Image.open(path) as image:
                    width, height = image.size
                    image.verify()
            except Exception as exc:  # corrupted images must remain visible in manifest
                status = "corrupt"
                error = f"{type(exc).__name__}: {exc}"
            rows.append(
                {
                    "path": path.relative_to(data_root).as_posix(),
                    "label": label,
                    "group_id": source_group(label, path.stem),
                    "width": width,
                    "height": height,
                    "extension": path.suffix.lower(),
                    "sha256": file_digest(path),
                    "status": status,
                    "error": error,
                    "split": "excluded" if status != "ok" else "",
                }
            )
    return rows


def exclude_conflicting_duplicates(rows: list[dict]) -> list[dict]:
    by_digest: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["status"] == "ok":
            by_digest[row["sha256"]].append(row)

    conflicts: list[dict] = []
    for digest, duplicate_rows in by_digest.items():
        labels = sorted({row["label"] for row in duplicate_rows})
        if len(labels) <= 1:
            continue
        conflicts.append(
            {
                "sha256": digest,
                "labels": labels,
                "paths": [row["path"] for row in duplicate_rows],
            }
        )
        for row in duplicate_rows:
            row["status"] = "label_conflict"
            row["error"] = "File identik memiliki label berbeda"
            row["split"] = "excluded"
    return conflicts


def split_groups(
    rows: list[dict],
    ratios: dict[str, float],
    seed: int,
) -> None:
    eligible = [row for row in rows if row["status"] == "ok"]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in eligible:
        groups[row["group_id"]].append(row)

    class_totals = Counter(row["label"] for row in eligible)
    targets = {
        split: {
            label: class_totals[label] * ratio for label in CLASSES
        }
        for split, ratio in ratios.items()
    }
    assigned = {
        split: Counter({label: 0 for label in CLASSES}) for split in ratios
    }
    split_group_counts = Counter({split: 0 for split in ratios})

    rng = random.Random(seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(
        key=lambda item: (
            len(item[1]),
            len({row["label"] for row in item[1]}),
        ),
        reverse=True,
    )

    for _, group_rows in group_items:
        group_counts = Counter(row["label"] for row in group_rows)
        scores: dict[str, float] = {}
        for split in ratios:
            class_error = 0.0
            for label in CLASSES:
                target = max(targets[split][label], 1.0)
                before = (assigned[split][label] - target) / target
                after = (
                    assigned[split][label] + group_counts[label] - target
                ) / target
                class_error += after * after - before * before
            target_groups = max(len(groups) * ratios[split], 1.0)
            group_fill = split_group_counts[split] / target_groups
            scores[split] = class_error + 0.02 * group_fill

        chosen_split = min(
            scores,
            key=lambda split: (
                scores[split],
                split_group_counts[split],
                split,
            ),
        )
        for row in group_rows:
            row["split"] = chosen_split
        assigned[chosen_split].update(group_counts)
        split_group_counts[chosen_split] += 1


def build_summary(
    rows: list[dict],
    conflicts: list[dict],
    ratios: dict[str, float],
    seed: int,
) -> dict:
    split_counts: dict[str, dict[str, int]] = {}
    for split in (*ratios.keys(), "excluded"):
        counts = Counter(
            row["label"] for row in rows if row["split"] == split
        )
        split_counts[split] = {label: counts[label] for label in CLASSES}

    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["status"] == "ok":
            group_splits[row["group_id"]].add(row["split"])
    leakage_groups = {
        group_id: sorted(splits)
        for group_id, splits in group_splits.items()
        if len(splits) > 1
    }

    return {
        "seed": seed,
        "requested_ratios": ratios,
        "total_files": len(rows),
        "usable_files": sum(row["status"] == "ok" for row in rows),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "split_class_counts": split_counts,
        "unique_groups": len(group_splits),
        "group_leakage_count": len(leakage_groups),
        "group_leakage": leakage_groups,
        "conflicting_duplicate_groups": conflicts,
    }


def main() -> None:
    args = parse_args()
    ratios = {
        "train": args.train_ratio,
        "val": args.val_ratio,
        "test": args.test_ratio,
    }
    if any(ratio <= 0 for ratio in ratios.values()):
        raise ValueError("Semua rasio split harus lebih besar dari 0")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("Jumlah train/val/test ratio harus tepat 1.0")

    data_root = args.data_root.resolve()
    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else data_root / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = scan_dataset(data_root)
    conflicts: list[dict] = []
    if not args.keep_conflicting_duplicates:
        conflicts = exclude_conflicting_duplicates(rows)
    split_groups(rows, ratios=ratios, seed=args.seed)

    fieldnames = [
        "path",
        "label",
        "group_id",
        "width",
        "height",
        "extension",
        "sha256",
        "status",
        "error",
        "split",
    ]
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = build_summary(rows, conflicts, ratios, args.seed)
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Manifest: {manifest_path}")
    print(f"Ringkasan: {summary_path}")
    print(json.dumps(summary["split_class_counts"], indent=2))
    print(f"Group leakage: {summary['group_leakage_count']}")


if __name__ == "__main__":
    main()

