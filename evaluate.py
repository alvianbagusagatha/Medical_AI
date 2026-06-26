from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from eye_cnn import CLASSES
from eye_cnn.data import FundusDataset
from eye_cnn.metrics import confusion_matrix
from eye_cnn.models import build_model
from train import choose_device, run_epoch, save_confusion_matrix, save_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi checkpoint pada test set.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=Path("artifacts/manifest.csv")
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise SystemExit(
            "PyTorch belum terpasang. Jalankan: pip install -r requirements.txt"
        ) from exc

    args = parse_args()
    device = choose_device(args.device)
    checkpoint = torch.load(
        args.checkpoint, map_location=device, weights_only=False
    )
    if tuple(checkpoint["classes"]) != CLASSES:
        raise ValueError("Urutan kelas checkpoint tidak cocok dengan pipeline.")

    dataset = FundusDataset(
        args.manifest,
        "test",
        image_size=checkpoint["image_size"],
        train=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = build_model(
        checkpoint["model_name"],
        num_classes=len(CLASSES),
        dropout=checkpoint.get("dropout", 0.35),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    criterion = nn.CrossEntropyLoss()
    _, metrics, rows = run_epoch(model, loader, criterion, device)

    output_dir = args.output_dir or args.checkpoint.parent / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = [CLASSES.index(row["target"]) for row in rows]
    predictions = [CLASSES.index(row["prediction"]) for row in rows]
    matrix = confusion_matrix(targets, predictions, len(CLASSES))
    save_predictions(rows, output_dir / "test_predictions.csv")
    save_confusion_matrix(matrix, output_dir / "confusion_matrix.csv")
    (output_dir / "test_metrics.json").write_text(
        json.dumps({**metrics, "classes": list(CLASSES)}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    print(f"Hasil evaluasi: {output_dir}")


if __name__ == "__main__":
    main()

