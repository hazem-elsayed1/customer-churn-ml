import numpy as np
import pandas as pd
import pytest

from src.threshold_chart import plot_threshold_curve


def synthetic_table():
    thresholds = np.round(np.arange(0.20, 0.81, 0.01), 2)
    return pd.DataFrame(
        {
            "Threshold": thresholds,
            "Precision": np.linspace(0.40, 0.75, len(thresholds)),
            "Recall": np.linspace(0.95, 0.35, len(thresholds)),
        }
    )


def test_plot_threshold_curve_writes_png(tmp_path):
    path = plot_threshold_curve(synthetic_table(), 0.54, tmp_path / "figures" / "chart.png", 100)

    assert path.exists()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_threshold_curve_rejects_threshold_outside_table(tmp_path):
    with pytest.raises(ValueError, match="not in the table"):
        plot_threshold_curve(synthetic_table(), 0.95, tmp_path / "chart.png", 100)
