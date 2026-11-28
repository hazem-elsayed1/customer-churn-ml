"""Chart precision and recall across decision thresholds from training-only out-of-fold predictions.

The curve reuses the training procedure exactly. The dataset is split with the same stratified
train/test split as training, and the held-out test rows are excluded from the threshold sweep:
only the training split is used. The saved pipeline is cloned (unfitted, same hyperparameters) and
passed to ``select_threshold``, which fits a fresh clone in each fold of the same stratified 5-fold
cross-validation of the training data. The saved model is only read; it is never refit or written.

Run from the repository root:

    python -m src.threshold_chart
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402

from src.train import (  # noqa: E402
    BASE_DIR,
    MODEL_PATH,
    build_cv,
    load_data,
    prepare_features,
    select_threshold,
    split_data,
)

CHART_PATH = BASE_DIR / "reports" / "figures" / "threshold_precision_recall.png"

# Reference categorical slots 1-2 and chart chrome (light surface).
PRECISION_COLOR = "#2a78d6"
RECALL_COLOR = "#eb6834"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS = "#c3c2b7"


def out_of_fold_threshold_table():
    """Return (selected threshold, metrics table) from training-only OOF predictions."""

    bundle = joblib.load(MODEL_PATH)
    X, y = prepare_features(load_data())
    # The held-out test rows are discarded here; only the training split reaches the sweep.
    X_train, _, y_train, _ = split_data(X, y)

    selected, _, table = select_threshold(
        clone(bundle["model"]),
        X_train,
        y_train,
        build_cv(),
    )

    if selected != bundle["threshold"]:
        raise ValueError(
            f"Reproduced threshold {selected} does not match the saved threshold "
            f"{bundle['threshold']}."
        )

    return selected, table, len(X_train)


def plot_threshold_curve(
    table: pd.DataFrame,
    selected: float,
    path: Path,
    training_rows: int,
) -> Path:
    """Draw precision and recall against threshold, marking the selected threshold."""

    rows = table.loc[table["Threshold"].round(2) == round(selected, 2)]
    if rows.empty:
        raise ValueError(f"Threshold {selected} is not in the table.")
    at_selected = rows.iloc[0]

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    x = table["Threshold"]
    ax.plot(x, table["Precision"], color=PRECISION_COLOR, linewidth=1.3,
            solid_capstyle="round", solid_joinstyle="round", label="Precision")
    ax.plot(x, table["Recall"], color=RECALL_COLOR, linewidth=1.3,
            solid_capstyle="round", solid_joinstyle="round", label="Recall")

    # Selected threshold: a solid reference line and ringed markers on both curves.
    ax.axvline(selected, color=SECONDARY_INK, linewidth=0.8, zorder=1)
    for metric, color in (("Precision", PRECISION_COLOR), ("Recall", RECALL_COLOR)):
        ax.plot(selected, at_selected[metric], marker="o", markersize=5.5,
                markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=4)
    ax.annotate(
        f"Selected threshold {selected:.2f}\n"
        f"precision {at_selected['Precision']:.3f} · recall {at_selected['Recall']:.3f}",
        xy=(selected, 0.04), xytext=(8, 0), textcoords="offset points",
        ha="left", va="bottom", fontsize=8.5, color=INK,
    )

    # Direct labels at the line ends, in ink rather than the series color.
    end = table.iloc[-1]
    for metric in ("Precision", "Recall"):
        ax.annotate(metric, xy=(end["Threshold"], end[metric]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)

    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(0, 1)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.2f}")
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=8, length=0, pad=6)
    ax.set_xlabel("Decision threshold (predict churn when probability ≥ threshold)",
                  color=SECONDARY_INK, fontsize=8.5, labelpad=8)

    legend = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
                       fontsize=8.5, handlelength=1.6, borderaxespad=0.2)
    for text in legend.get_texts():
        text.set_color(INK)

    fig.suptitle("Precision and recall across decision thresholds", x=0.07, y=0.98,
                 ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.text(0.07, 0.905,
             f"Out-of-fold predictions on the training split only ({training_rows:,} customers, "
             "5-fold stratified CV). Not the held-out test set.",
             ha="left", fontsize=8.5, color=SECONDARY_INK)
    fig.subplots_adjust(left=0.07, right=0.89, top=0.80, bottom=0.14)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    selected, table, training_rows = out_of_fold_threshold_table()
    path = plot_threshold_curve(table, selected, CHART_PATH, training_rows)
    at_selected = table.loc[table["Threshold"].round(2) == round(selected, 2)].iloc[0]
    print("Selected threshold:", selected)
    print("OOF precision:", round(float(at_selected["Precision"]), 4))
    print("OOF recall:", round(float(at_selected["Recall"]), 4))
    print("Chart saved to:", path.relative_to(BASE_DIR).as_posix())


if __name__ == "__main__":
    main()
