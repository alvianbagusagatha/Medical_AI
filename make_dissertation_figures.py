from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("runs/eyecnn")
EVAL_DIR = ROOT / "evaluation"
OUT_DIR = ROOT / "dissertation_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]


def save_pipeline_figure():
    labels = [
        "Dataset\nCitra Fundus",
        "Preprocessing\nResize, Crop,\nNormalisasi",
        "Grouped Split\nTrain, Validation,\nTest",
        "Training CNN\nModel eyecnn",
        "Evaluasi\nAccuracy, F1,\nConfusion Matrix",
        "Prediksi\nLocalhost\nStreamlit",
    ]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis("off")

    xs = np.linspace(0.08, 0.92, len(labels))
    y = 0.55

    for i, (x, label) in enumerate(zip(xs, labels)):
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", linewidth=1),
        )

        if i < len(labels) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.065, y),
                xytext=(x + 0.065, y),
                arrowprops=dict(arrowstyle="->", linewidth=1.5),
            )

    ax.set_title("Alur Sistem Klasifikasi Penyakit Mata Menggunakan CNN", fontsize=14)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "gambar1_alur_sistem_cnn.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_architecture_figure():
    labels = [
        "Input\nCitra Fundus Retina",
        "Preprocessing\nResize, Crop Border,\nNormalisasi",
        "Convolution Block 1\nConv2D + ReLU + Pooling",
        "Convolution Block 2\nConv2D + ReLU + Pooling",
        "Convolution Block 3\nConv2D + ReLU + Pooling",
        "Feature Representation\nFlatten / Pooling",
        "Fully Connected Layer\nKlasifikasi",
        "Output Softmax\ncataract | diabetic_retinopathy | glaucoma | normal",
    ]

    fig, ax = plt.subplots(figsize=(8, 10))
    ax.axis("off")

    ys = np.linspace(0.92, 0.08, len(labels))
    x = 0.5

    for i, (y, label) in enumerate(zip(ys, labels)):
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.6", linewidth=1),
        )

        if i < len(labels) - 1:
            ax.annotate(
                "",
                xy=(x, ys[i + 1] + 0.05),
                xytext=(x, y - 0.05),
                arrowprops=dict(arrowstyle="->", linewidth=1.5),
            )

    ax.set_title("Arsitektur Umum CNN pada Klasifikasi Penyakit Mata", fontsize=14)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "gambar2_arsitektur_cnn.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def load_confusion_matrix():
    csv_path = EVAL_DIR / "confusion_matrix.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {csv_path}")

    for header in [None, 0]:
        try:
            df = pd.read_csv(csv_path, header=header)
            numeric_df = df.apply(pd.to_numeric, errors="coerce")
            numeric_df = numeric_df.dropna(axis=0, how="all").dropna(axis=1, how="all")
            arr = numeric_df.to_numpy()

            if arr.shape[0] >= 4 and arr.shape[1] >= 4:
                return arr[-4:, -4:].astype(int)
        except Exception:
            pass

    raise ValueError("Confusion matrix tidak bisa dibaca dari CSV.")


def save_confusion_matrix_figure():
    cm = load_confusion_matrix()

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm)

    ax.set_title("Confusion Matrix Hasil Pengujian Model CNN")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticklabels(CLASS_NAMES)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=10)

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "gambar3_confusion_matrix.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_f1_score_figure():
    metrics_path = EVAL_DIR / "test_metrics.json"

    if not metrics_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {metrics_path}")

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    f1_scores = (
        metrics.get("per_class_f1")
        or metrics.get("f1_per_class")
        or metrics.get("class_f1")
    )

    if f1_scores is None:
        raise KeyError("Data F1-score per kelas tidak ditemukan di test_metrics.json")

    f1_scores = np.array(f1_scores, dtype=float)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(CLASS_NAMES))

    bars = ax.bar(x, f1_scores)

    ax.set_title("F1-Score Tiap Kelas pada Model CNN")
    ax.set_xlabel("Kelas Penyakit Mata")
    ax.set_ylabel("F1-Score")
    ax.set_ylim(0, 1)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right")

    for bar, value in zip(bars, f1_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    macro_f1 = metrics.get("macro_f1")
    if macro_f1 is not None:
        ax.axhline(float(macro_f1), linestyle="--", linewidth=1)
        ax.text(
            0,
            float(macro_f1) + 0.02,
            f"Macro F1 = {float(macro_f1):.3f}",
            fontsize=9,
        )

    plt.tight_layout()
    fig.savefig(OUT_DIR / "gambar4_f1_score_per_kelas.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    save_pipeline_figure()
    save_architecture_figure()
    save_confusion_matrix_figure()
    save_f1_score_figure()

    print("Empat gambar otomatis berhasil dibuat di:")
    print(OUT_DIR)
    print()
    print("Daftar file:")
    for path in sorted(OUT_DIR.glob("*.png")):
        print("-", path)


if __name__ == "__main__":
    main()