
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "outputs" / "mammography_model_comparison.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "graphs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC"
]

for metric in metrics:

    pivot_df = df.pivot(
        index="Model",
        columns="Dataset",
        values=metric
    )

    ax = pivot_df.plot(
        kind="bar",
        figsize=(10, 6),
        ylim=(0, 1),
        width=0.75
    )

    ax.set_title(
        f"MASS vs CALC - {metric} Comparison",
        fontsize=14
    )

    ax.set_xlabel("Machine Learning Models")
    ax.set_ylabel(metric)
    ax.legend(title="Dataset")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    filename = metric.lower().replace(" ", "_") + ".png"

    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()

    print(f"Saved: {filename}")

print("\nAll comparison graphs created successfully!")
