"""Render main-report figures from authenticated scalar tables."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
PROFILES = ("KR_R5", "ML_A00", "ML_7R")
SEEDS = tuple(range(2022, 2027))
CELLS = tuple(f"d{d}t{t}_auc" for d in range(3) for t in range(2))
AGGREGATES = ("macro_auc", "sample_weighted_cell_auc")
T95_DF4 = 2.7764451051977987
SUBTITLE = "fixed_BASE  ·  A5 − A2  ·  Fast EMA  ·  5 个配对种子（2022–2026）"
POSITIVE = "#176B94"
NEGATIVE = "#B65317"
INK = "#253442"
MUTED = "#52606B"

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
fontManager.addfont(FONT)
plt.rcParams.update({
    "font.family": FontProperties(fname=FONT).get_name(),
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "axes.unicode_minus": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def check_close(value, expected):
    if not math.isclose(float(value), float(expected), rel_tol=1e-11, abs_tol=2e-14):
        raise ValueError(f"Numeric mismatch: {value} != {expected}")


def read_csv(filename):
    with (TABLES / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def select_rows(rows):
    return [
        row for row in rows
        if row["profile"] in PROFILES
        and row["arm_variant"] == "A5_BASE"
        and row["reference_arm_variant"] == "A2_BASE"
        and row["readout"] == row["reference_readout"] == "ema_fast"
        and row["comparison_kind"] == "fixed_BASE"
        and row["endpoint_rule"] == "selected"
        and (
            (row["split"] == "validation" and row["metric"] == "macro_auc")
            or (row["split"] == "test" and row["metric"] in CELLS + AGGREGATES)
        )
    ]


def load_verified():
    manifest = json.loads((TABLES / "TABLE_MANIFEST.json").read_text())
    table_hashes = {entry["filename"]: entry["sha256"] for entry in manifest["tables"]}
    for filename in ("paired_summary.csv", "paired_seed.csv", "domain_attributes.csv"):
        digest = hashlib.sha256((TABLES / filename).read_bytes()).hexdigest()
        if digest != table_hashes[filename]:
            raise ValueError(f"Manifest hash mismatch: {filename}")

    keys = {
        (profile, split, metric)
        for profile in PROFILES
        for split, metrics in (
            ("validation", ("macro_auc",)),
            ("test", CELLS + AGGREGATES),
        )
        for metric in metrics
    }
    summary_rows = select_rows(read_csv("paired_summary.csv"))
    seed_rows = select_rows(read_csv("paired_seed.csv"))
    key_of = lambda row: (row["profile"], row["split"], row["metric"])
    indexed = {key_of(row): row for row in summary_rows}
    if len(summary_rows) != len(indexed) or set(indexed) != keys:
        raise ValueError("Unexpected coverage of summary rows")
    samples = {key: {} for key in keys}
    for row in seed_rows:
        key = key_of(row)
        seed = int(row["seed"])
        if seed in samples[key]:
            raise ValueError(f"Duplicate seed: {key}, {seed}")
        check_close(row["delta"], float(row["candidate"]) - float(row["reference"]))
        samples[key][seed] = float(row["delta"])

    verified = {}
    for key, row in indexed.items():
        paired = samples[key]
        if sorted(paired) != list(SEEDS) or int(row["n"]) != len(SEEDS):
            raise ValueError(f"Incomplete seed pairing: {key}")
        values = list(paired.values())
        mean = statistics.mean(values)
        sd = statistics.stdev(values)
        half_width = T95_DF4 * sd / math.sqrt(len(values))
        check_close(row["mean"], mean)
        check_close(row["sd"], sd)
        check_close(row["ci95_low"], mean - half_width)
        check_close(row["ci95_high"], mean + half_width)
        for field, count in (
            ("positive", sum(value > 0 for value in values)),
            ("negative", sum(value < 0 for value in values)),
            ("ties", sum(value == 0 for value in values)),
        ):
            if int(row[field]) != count:
                raise ValueError(f"Sign count mismatch: {key}, {field}")
        verified[key] = (
            1000 * float(row["mean"]),
            1000 * float(row["ci95_low"]),
            1000 * float(row["ci95_high"]),
        )

    # Confirm the two Test aggregate metrics directly from the six paired cell deltas.
    attrs = read_csv("domain_attributes.csv")
    for profile in PROFILES:
        dataset = "kuairand" if profile == "KR_R5" else "movielens"
        weights = {
            f"d{row['d']}t{row['t']}_auc": float(row["traffic_weight"])
            for row in attrs
            if row["dataset"] == dataset and row["split"] == "test" and not row["profile"]
        }
        if set(weights) != set(CELLS):
            raise ValueError(f"Unexpected traffic weight coverage: {profile}")
        check_close(sum(weights.values()), 1)
        for seed in SEEDS:
            cell_deltas = [samples[profile, "test", cell][seed] for cell in CELLS]
            check_close(samples[profile, "test", "macro_auc"][seed], statistics.mean(cell_deltas))
            check_close(
                samples[profile, "test", "sample_weighted_cell_auc"][seed],
                sum(weights[cell] * delta for cell, delta in zip(CELLS, cell_deltas)),
            )
    print(f"Verified {len(keys)} paired summary rows, {len(seed_rows)} seed rows, "
          "three source hashes, and all 30 per-seed Test aggregates.")
    return verified


def heading(fig, title):
    fig.text(0.035, 0.94, title, fontsize=17, weight="bold", va="top")
    fig.text(0.035, 0.86, SUBTITLE, fontsize=11, color=MUTED, va="top")


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def draw_macro(stats):
    fig = plt.figure(figsize=(10.5, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=(2.00, 4.55, 2.9), wspace=0.04,
                          left=0.035, right=0.975, bottom=0.15, top=0.75)
    left = fig.add_subplot(gs[0])
    plot = fig.add_subplot(gs[1])
    right = fig.add_subplot(gs[2])
    heading(fig, "Validation 与冻结 Test 的 Macro AUC 差值")
    for axis in (left, plot, right):
        axis.set_ylim(-0.52, 6.38)
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    for axis in (left, right):
        axis.set_xlim(0, 1)
        axis.set_xticks([])

    plot.set_xlim(-9.1, 11.1)
    plot.set_xticks([-8, -4, 0, 4, 8])
    plot.set_axisbelow(True)
    plot.grid(axis="x", color="#E4E8EB", linewidth=0.8)
    plot.axvline(0, color="#697782", linewidth=1.2)
    plot.tick_params(axis="x", length=0, pad=5)
    plot.set_xlabel(r"$\Delta$ Macro AUC ($10^{-3}$)", labelpad=8)
    right.text(0.16, 6.15, "均值", ha="center", va="center", weight="bold", fontsize=10)
    right.text(0.67, 6.15, "95% CI", ha="center", va="center", weight="bold", fontsize=10)
    for group, profile in enumerate(PROFILES):
        y_top = 5.25 - 2.17 * group
        y_bottom = y_top - 0.82
        left.text(0.0, (y_top + y_bottom) / 2, profile, ha="left", va="center",
                  weight="bold", fontsize=12)
        for split, y, marker in (("validation", y_top, "o"), ("test", y_bottom, "D")):
            split_label = split.capitalize()
            mean, low, high = stats[profile, split, "macro_auc"]
            color = POSITIVE if mean >= 0 else NEGATIVE
            left.text(0.98, y, split_label, ha="right", va="center", fontsize=10, color=MUTED)
            plot.errorbar(
                mean, y, xerr=[[mean - low], [high - mean]],
                fmt=marker, markersize=7.0, markeredgewidth=1.6,
                markeredgecolor=color, markerfacecolor="white" if split == "validation" else color,
                ecolor=color, elinewidth=1.7, capsize=3.2, zorder=3,
            )
            right.text(0.16, y, signed(mean), ha="center", va="center", color=color,
                       weight="bold", fontsize=11)
            right.text(0.67, y, f"[{signed(low)}, {signed(high)}]", ha="center", va="center",
                       color=INK, fontsize=10.5)
        if group < len(PROFILES) - 1:
            separator = y_bottom - 0.68
            for axis in (left, plot, right):
                axis.axhline(separator, linewidth=0.7, color="#E4E8EB")

    fig.text(0.035, 0.045, "点为配对均值，横线为双侧 95% t 置信区间（df = 4）。",
             fontsize=10, color=MUTED, va="center")
    fig.savefig(HERE / "main_macro_validation_test.png", dpi=240)
    plt.close(fig)


def draw_cells(stats):
    fig = plt.figure(figsize=(10.5, 3.85))
    heading(fig, "冻结 Test 的六格与汇总 AUC 差值")
    gs = fig.add_gridspec(1, 2, width_ratios=(6, 2), wspace=0.06,
                          left=0.143, right=0.967, bottom=0.31, top=0.67)
    axes = [fig.add_subplot(gs[part]) for part in range(2)]
    color_map = LinearSegmentedColormap.from_list("signed_auc", [NEGATIVE, "#FAFAFA", POSITIVE])
    norm = Normalize(vmin=-10, vmax=10)
    for i, (axis, metrics) in enumerate(zip(axes, (CELLS, AGGREGATES))):
        values = np.array([[stats[profile, "test", metric][0] for metric in metrics]
                           for profile in PROFILES])
        image = axis.imshow(values, cmap=color_map, norm=norm, aspect="auto", interpolation="none")
        labels = [metric.removesuffix("_auc") for metric in metrics] if i == 0 else ["Macro", "Traffic"]
        axis.set_xticks(range(len(metrics)), labels=labels, fontsize=11)
        axis.xaxis.tick_top()
        axis.tick_params(axis="both", length=0, pad=6)
        axis.set_yticks(range(len(PROFILES)), labels=PROFILES if i == 0 else [""] * len(PROFILES),
                        fontsize=12, fontweight="bold")
        axis.set_xticks(np.arange(-0.5, len(metrics), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(PROFILES), 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.5)
        axis.tick_params(which="minor", top=False, bottom=False, left=False)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for row, col in np.ndindex(values.shape):
            value = values[row, col]
            sign_color = "#125572" if value >= 0 else "#873804"
            axis.text(col, row, signed(value), ha="center", va="center", fontsize=12,
                      fontweight="bold", color="white" if abs(value) > 6 else sign_color)

    # The outline groups the two KR_R5 aggregate values for direct comparison.
    axes[1].add_patch(Rectangle((-0.49, -0.49), 1.98, 0.98, fill=False,
                                edgecolor=INK, linewidth=1.6, clip_on=False))
    cax = fig.add_axes([0.29, 0.225, 0.37, 0.026])
    colorbar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[-10, -5, 0, 5, 10])
    colorbar.ax.set_xticklabels(["−10", "−5", "0", "+5", "+10"])
    colorbar.ax.tick_params(length=3, labelsize=10, pad=2)
    colorbar.outline.set_visible(False)
    colorbar.set_label(r"配对平均 $\Delta$AUC ($10^{-3}$)", fontsize=10.5, labelpad=2)
    fig.text(0.035, 0.035,
             "Macro 六格等权平均  ·  Traffic 按自然域流量加权  ·  方框标出 KR_R5 汇总差值的符号变化",
             fontsize=10, color=MUTED, va="bottom")
    fig.savefig(HERE / "main_test_cell_traffic.png", dpi=240)
    plt.close(fig)


def main():
    stats = load_verified()
    draw_macro(stats)
    draw_cells(stats)
    for profile in PROFILES:
        for split, metrics in (
            ("validation", ("macro_auc",)),
            ("test", CELLS + AGGREGATES),
        ):
            for metric in metrics:
                mean, low, high = stats[profile, split, metric]
                print(profile, split, metric, signed(mean), signed(low), signed(high))


if __name__ == "__main__":
    main()
