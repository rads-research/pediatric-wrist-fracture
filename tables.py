"""Rebuild manuscript tables from counts."""

import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest, fisher_exact
from scipy.stats.contingency import odds_ratio

parser = argparse.ArgumentParser()
parser.add_argument("--results", type=Path, required=True)
source = parser.parse_args().results
target = source / "tables"
target.mkdir(exist_ok=True, parents=True)


def interval(k, n):
    lo, hi = binomtest(int(k), int(n)).proportion_ci()
    return f"{100*k/n:.1f} ({100*lo:.1f}–{100*hi:.1f})"


def entries(group):
    r = group.loc["graz"]
    e = group.loc["china"]
    return [
        interval(r.TP, r.TP + r.FN),
        interval(r.TN, r.TN + r.FP),
        interval(e.TP, e.TP + e.FN),
    ]


metrics = pd.read_csv(source / "all_metrics.csv").rename(
    columns={"model": "Model", "site": "Site", "arm": "View", "threshold": "Threshold"}
)
a = metrics[
    (metrics.Threshold == "binary")
    & metrics.View.isin(["front", "side", "pair"])
    & metrics.Site.isin(["graz", "china"])
]
b = metrics[pd.to_numeric(metrics.Threshold, errors="coerce") == 0.50]
f = pd.read_csv(source / "5_direction_rates.csv").rename(
    columns={
        "model": "Model",
        "index_view": "Initial view",
        "annotation": "Annotation",
        "event": "Event",
        "n": "Eligible",
        "events": "Events",
    }
)
names = {
    "anthropic/claude-haiku-5.5": "Claude",
    "google/gemini-3.5-flash-lite": "Gemini",
    "openai/gpt-6-luna": "GPT",
}
assert set(a.Model) == set(names)
names.update(densenet121="DenseNet-121", convnext_tiny="ConvNeXt-Tiny")
first = []
second = []
for m, label in names.items():
    data = a[a.Model == m] if "/" in m else b[b.Model == m]
    assert len(data) == (6 if "/" in m else 8)
    for arm, view in zip(
        ["front", "side", "pair", "mean", "maximum"],
        ["Frontal", "Lateral", "Paired", "Mean", "Maximum"],
    ):
        sub = data[data.View == arm].set_index("Site")
        if len(sub):
            first.append([label, view, *entries(sub)])
    method = m if "/" in m else m + " mean"
    z = f[
        (f.Model == method) & (f["Initial view"] == "side") & (f.Event == "loss")
    ].set_index("Annotation")
    cells = []
    vals = []
    for group in ["side_only", "both"]:
        k, n = int(z.at[group, "Events"]), int(z.at[group, "Eligible"])
        cells.append([k, n - k])
        vals.append(f"{k}/{n} ({100*k/n:.1f})" if n else "Not estimable")
    if any(sum(row) == 0 for row in cells) or any(sum(col) == 0 for col in zip(*cells)):
        second.append(
            [
                label if "/" in m else label + " mean",
                *vals,
                "Not estimable",
                "Not estimable",
            ]
        )
        continue
    o = odds_ratio(cells, kind="conditional")
    lo, hi = o.confidence_interval()
    p = min(1, 40 * fisher_exact(cells).pvalue)
    second.append(
        [
            label if "/" in m else label + " mean",
            *vals,
            f"{o.statistic:.2f} ({lo:.2f}–{hi:.2f})",
            "<0.001" if p < 0.001 else f"{p:.3f}",
        ]
    )
pd.DataFrame(
    first,
    columns=[
        "Model",
        "View or rule",
        "Internal sensitivity",
        "Internal specificity",
        "External sensitivity",
    ],
).to_csv(target / "Table1.csv", index=False)
pd.DataFrame(
    second,
    columns=[
        "Model",
        "Lateral only",
        "Both views",
        "Odds ratio (95% CI)",
        "Adjusted P",
    ],
).to_csv(target / "Table2.csv", index=False)
