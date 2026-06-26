from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

csv_path = Path("runs/eyecnn/evaluation/confusion_matrix.csv")
out_path = Path("runs/eyecnn/evaluation/confusion_matrix.png")

class_names = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]

if not csv_path.exists():
    raise FileNotFoundError(f"File tidak ditemukan: {csv_path}")

try:
    cm = np.loadtxt(csv_path, delimiter=",", dtype=int)
except Exception:
    df = pd.read_csv(csv_path)
    cm = df.select_dtypes(include=["number"]).to_numpy()

fig, ax = plt.subplots(figsize=(8, 6))

im = ax.imshow(cm)

ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")

ax.set_xticks(np.arange(len(class_names)))
ax.set_yticks(np.arange(len(class_names)))

ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, int(cm[i, j]), ha="center", va="center")

fig.colorbar(im, ax=ax)
plt.tight_layout()

out_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_path, dpi=200, bbox_inches="tight")
plt.close()

print(f"Confusion matrix berhasil disimpan di: {out_path}")