"""Draw study figures from a fresh analysis directory."""

import argparse
import io
import os
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image

arg = argparse.ArgumentParser()
arg.add_argument("--results", type=Path, required=True)
arg.add_argument("--radiographs", action="store_true")
args = arg.parse_args()
root = Path(os.environ.get("WRIST_WORK", "work"))
out = args.results / "figures"
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
    }
)
blue = "#184898"
gold = "#ffc300"
edge = "#af7500"


def save(fig, i):
    fig.savefig(out / f"Fig{i}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(
        out / f"Fig{i}.tif",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.06,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


t = pd.read_csv(args.results / "single_to_pair.csv")
t = t[t.group.str.endswith(" side")].copy()
t["Site"] = t.group.str.split().str[0]
t = t.rename(
    columns={
        "model": "Model",
        "n": "N",
        "one_to_zero": "Lost",
        "zero_to_one": "Gained",
    }
)
q = pd.read_csv(args.results / "all_metrics.csv")
q = q.rename(columns={k: k.capitalize() for k in q}).rename(columns={"Arm": "View"})
fig, axes = plt.subplots(2, 1, figsize=(7, 5.8), layout="constrained")
for ax, site, letter in zip(axes, ["graz", "china"], "ab"):
    z = t[t.Site == site].sort_values("Model")
    assert len(z) == 3
    ax.axvline(0, color="black", lw=0.9)
    for y, (_, r) in zip([2, 1, 0], z.iterrows()):
        for sign, n in [(-1, r.Lost), (1, r.Gained)]:
            x = sign * n * 100 / r.N
            ax.barh(
                y,
                x,
                0.5,
                color=gold if sign < 0 else blue,
                hatch="///" if sign < 0 else None,
                edgecolor=edge if sign < 0 else blue,
            )
            ax.text(
                x + 0.65 * sign,
                y,
                str(int(n)),
                ha="left" if sign > 0 else "right",
                va="center",
            )
        ax.text(
            32, y, f"{int(r.Gained-r.Lost):+}", weight="bold", ha="right", va="center"
        )
    ax.text(32, 2.55, "Net", ha="right")
    ax.set(
        xlim=(-24, 34),
        ylim=(-0.55, 2.9),
        yticks=[2, 1, 0],
        yticklabels=["Claude", "Gemini", "GPT"],
    )
    ax.set_xticks([-20, -10, 0, 10, 20], ["20%", "10%", "0", "10%", "20%"])
    ax.spines.left.set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Detections lost             Detections gained", weight="bold")
    ax.text(-0.12, 1, letter, transform=ax.transAxes, weight="bold")
save(fig, 1)
fig, axes = plt.subplots(2, 2, figsize=(7, 6.2), sharex=True, sharey=True)
fig.subplots_adjust(
    top=0.89, left=0.12, right=0.98, bottom=0.11, hspace=0.18, wspace=0.08
)
q["Threshold"] = pd.to_numeric(q.Threshold, errors="coerce")
for i, ax in enumerate(axes.flat):
    model = ["densenet121", "convnext_tiny"][i % 2]
    metric = ["Sensitivity", "Specificity"][i // 2]
    for view, style, color in [("mean", "o-", blue), ("maximum", "s--", edge)]:
        z = q[
            (q.Site == "graz")
            & (q.Model == model)
            & (q.View == view)
            & q.Threshold.notna()
        ].sort_values("Threshold")
        assert len(z) == 5
        ax.plot(
            z.Threshold,
            z[metric],
            style,
            color=color,
            mfc=gold if view == "maximum" else color,
            lw=2,
            label=view.capitalize() + " score",
        )
    ax.set(ylim=(65, 103), yticks=[70, 80, 90, 100])
    ax.set_xticks([0.1, 0.25, 0.5, 0.75, 0.9], ["0.10", "0.25", "0.50", "0.75", "0.90"])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="y", color=".78", lw=0.7)
    ax.text(0.02, 1.035, "abcd"[i], transform=ax.transAxes, weight="bold")
    if i % 2 == 0:
        ax.set_ylabel(metric)
    if i >= 2:
        ax.set_xlabel("Decision threshold")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False
)
save(fig, 2)
if args.radiographs:
    table = pd.read_csv(root / "cnn_study_v1/graz.csv")
    row = table.set_index("case", verify_integrity=True).loc["G1"]
    assert row.group == "side_only"
    files = {}
    for path in root.glob("images_part*.zip"):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if Path(name).name in (row.front, row.side) and "__MACOSX" not in name:
                    im = Image.open(io.BytesIO(z.read(name)))
                    if im.mode.startswith("I"):
                        v = np.asarray(im, dtype=float)
                        im = Image.fromarray(
                            ((v - v.min()) * 255 / np.ptp(v)).round().astype("uint8")
                        )
                    files[Path(name).name] = im.convert("L")
    pair = [files[row.front], files[row.side]]
    assert [im.size for im in pair] == [(494, 727), (536, 836)]
    fig = plt.figure(figsize=(1050 / 300, 898 / 300), dpi=300)
    for im, x, w, label in zip(pair, [0, 514], [494, 536], "ab"):
        ax = fig.add_axes([x / 1050, 0, w / 1050, 836 / 898])
        a = np.zeros((836, w), np.uint8)
        a[: im.height, :] = np.asarray(im)
        ax.imshow(a, cmap="gray", vmin=0, vmax=255, interpolation="none")
        ax.axis("off")
        fig.text(x / 1050, 0.95, label, weight="bold")
    fig.savefig(out / "Fig3.tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
print(out)
