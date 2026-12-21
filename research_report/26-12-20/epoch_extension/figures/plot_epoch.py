"""Render the epoch-budget stage figure from the frozen Validation scalar records."""
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
fontManager.addfont(FONT)

INK = "#253442"
MUTED = "#52606B"
GRID = "#E4E8EB"
BUDGET = "#A8B2BA"
BEST = "#176B94"
LAST = "#B65317"
DATASET = {"movielens": "ML", "kuairand": "KR"}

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


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_verified():
    manifest_bytes = (ROOT / "trigger_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    frozen = json.loads((ROOT / "VALIDATION_SELECTION_FROZEN.json").read_text())
    attempts = json.loads((ROOT / "runs" / "extension_path.json").read_text())

    require(frozen["manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest(),
            "Frozen manifest digest mismatch")
    require(manifest["policy"] == frozen["policy"] == "P", "Expected policy P")
    require(frozen["status"] == "VALIDATION_SELECTION_FROZEN", "Expected frozen selections")
    require(len(attempts) == 35 and all(a["status"] == "complete" for a in attempts),
            "Expected 35 complete attempts")
    require(sum(a["accepted_final"] for a in attempts) == 24, "Expected 24 accepted attempts")
    jobs = {job["key"]: job for job in manifest["jobs"]}
    selections = frozen["selections"]
    require(len(jobs) == len(manifest["jobs"]) == 24, "Expected 24 unique triggered keys")
    require(set(jobs) == set(selections) == {a["key"] for a in attempts},
            "Trigger, attempt and frozen key coverage differ")
    require(Counter(job["role"] for job in jobs.values()) ==
            {"primary": 13, "domain": 8, "screen": 3}, "Unexpected role counts")

    by_key = defaultdict(list)
    for attempt in attempts:
        by_key[attempt["key"]].append(attempt)

    records = []
    for key, job in jobs.items():
        steps = sorted(by_key[key], key=lambda a: a["cap"])
        final = steps[-1]
        selected = selections[key]
        receipt = selected["receipt"]
        original = job["original_cap"]
        caps = [original] + [a["cap"] for a in steps]
        require(caps == sorted(set(caps)), f"Non-increasing cap path: {key}")
        require(job["selected_epoch"] == job["last_epoch"] == original ==
                receipt["original_cap"], f"Original boundary mismatch: {key}")
        require(final["accepted_final"] and
                all(not step["accepted_final"] and
                    step["selected_epoch"] == step["last_epoch"] == step["cap"]
                    for step in steps[:-1]), f"Unexpected acceptance path: {key}")
        for field in ("key", "cap", "selected_epoch", "last_epoch", "stop_reason"):
            require(final[field] == receipt[field], f"Frozen {field} mismatch: {key}")
        for field in ("path", "receipt_sha256", "events_sha256", "prefix_parity_sha256"):
            require(final[field] == selected[field], f"Frozen {field} mismatch: {key}")
        require(0 < final["selected_epoch"] < final["last_epoch"] <= final["cap"],
                f"Expected interior selection: {key}")
        records.append({
            "key": key,
            "role": job["role"],
            "model": job["model"],
            "dataset": job["dataset"],
            "seed": job["seed"],
            "config": job["aliases"][0]["config"],
            "reuse": job["reuse"],
            "caps": caps,
            "b": final["selected_epoch"],
            "L": final["last_epoch"],
        })

    reuses = [record["key"] for record in records if record["reuse"]]
    require(reuses == ["EXP093-domain-kuairand-S-MMoE-2023-d2"],
            "Unexpected historical reuse")
    keyed = {record["key"]: record for record in records}
    for dataset, expected in (("movielens", (365, 368, 410)),
                              ("kuairand", (158, 160, 160))):
        record = keyed[f"EXP088-MPT-Rec-{dataset}-2022-0.0001"]
        require((record["b"], record["L"], record["caps"][-1]) == expected,
                f"Unexpected low-LR frozen endpoint: {dataset}")
    print("Verified 24 frozen keys, 35 complete attempts, role counts and frozen scalar identities.")
    return records


def ordered(records, role, groups):
    rows = [r for r in records if r["role"] == role]
    order = {group: i for i, group in enumerate(groups)}
    return sorted(rows, key=lambda r: (order[r["model"], r["dataset"]], r["seed"]))


def draw_panel(fig, panel, rows, max_epoch, ticks, title_y):
    left = fig.add_subplot(panel[0])
    plot = fig.add_subplot(panel[1])
    right = fig.add_subplot(panel[2])
    n = len(rows)
    for axis in (left, plot, right):
        axis.set_ylim(n - 0.5, -0.5)
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    for axis in (left, right):
        axis.set_xlim(0, 1)
        axis.set_xticks([])

    plot.set_xlim(-2, max_epoch)
    plot.set_xticks(ticks)
    plot.set_axisbelow(True)
    plot.grid(axis="x", color=GRID, linewidth=0.8)
    plot.tick_params(axis="x", length=0, pad=3, labelsize=10)

    left.text(0.00, title_y, "模型 · 数据集", transform=left.transAxes, fontsize=10, color=MUTED)
    left.text(0.98, title_y, "Seed", transform=left.transAxes, fontsize=10,
              ha="right", color=MUTED)
    for x, label, color in ((0.105, "原 cap", MUTED), (0.37, "b", BEST),
                            (0.59, "L", LAST), (0.855, "末次 cap", MUTED)):
        right.text(x, title_y, label, transform=right.transAxes, ha="center",
                   fontsize=10, color=color, weight="bold")

    groups = groupby(enumerate(rows), key=lambda item: (item[1]["model"], item[1]["dataset"]))
    for (model, dataset), group in groups:
        items = list(group)
        first, last = items[0][0], items[-1][0]
        label = f"{model} · {DATASET[dataset]}"
        left.text(0.00, (first + last) / 2, label, fontsize=11, weight="bold",
                  va="center")
        if first:
            for axis in (left, plot, right):
                axis.axhline(first - 0.5, linewidth=0.65, color=GRID, zorder=0)

    for y, row in enumerate(rows):
        left.text(0.98, y, f"{row['seed']}{'＊' if row['reuse'] else ''}",
                  ha="right", va="center", fontsize=11)

        # The budget path and the two observed epochs use separate vertical offsets.
        caps = row["caps"]
        cap_y = y + 0.30
        plot.plot(caps, [cap_y] * len(caps), color=BUDGET, lw=1.15, zorder=2)
        plot.plot(caps[1:], [cap_y] * (len(caps) - 1), linestyle="none",
                  marker="s", markersize=3.8, markerfacecolor="white",
                  markeredgecolor=BUDGET, markeredgewidth=0.95, zorder=3)
        plot.plot(caps[0], cap_y, linestyle="none", marker="D", markersize=4.2,
                  color=MUTED, zorder=4)
        plot.plot([row["b"], row["L"]], [y - 0.30, y],
                  color="#C6CDD2", lw=1.2, zorder=2)
        plot.plot(row["b"], y - 0.30, linestyle="none", marker="o",
                  markersize=5.1, color=BEST, zorder=4)
        plot.plot(row["L"], y, linestyle="none", marker="|",
                  markersize=5.5, markeredgewidth=1.8, color=LAST, zorder=4)
        for x, value, color in ((0.105, caps[0], MUTED), (0.37, row["b"], BEST),
                                (0.59, row["L"], LAST), (0.855, caps[-1], MUTED)):
            right.text(x, y, str(value), color=color, ha="center", va="center",
                       fontsize=11, weight="bold" if color in (BEST, LAST) else "normal")


def draw(records):
    primary = ordered(records, "primary", [
        ("MPT-Rec", "movielens"), ("MPT-Rec", "kuairand"),
        ("SDSP", "kuairand"), ("AREAD", "kuairand"),
    ])
    domain = ordered(records, "domain", [("PLE", "kuairand"), ("MMoE", "kuairand")])
    screen = ordered(records, "screen", [
        ("MPT-Rec", "movielens"), ("MPT-Rec", "kuairand"), ("HiNet", "kuairand"),
    ])

    fig = plt.figure(figsize=(10.5, 11.5))
    fig.text(0.035, 0.974, "延长预算后的 Validation 选点与实际训练末轮",
             fontsize=17, weight="bold", va="top")
    fig.text(0.035, 0.936, "P 方案  ·  24 个触发键  ·  35 条完成记录（＊为历史完整曲线精确复用）",
             fontsize=11, color=MUTED, va="top")
    handles = [
        Line2D([], [], marker="D", linestyle="none", markersize=5,
               color=MUTED, label="原 cap"),
        Line2D([], [], marker="s", markersize=4, markerfacecolor="white",
               color=BUDGET, lw=1.2, label="延长 cap 路径"),
        Line2D([], [], marker="o", linestyle="none", markersize=6,
               color=BEST, label="冻结最佳点 b"),
        Line2D([], [], marker="|", linestyle="none", markersize=8,
               markeredgewidth=2, color=LAST, label="实际末轮 L"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.035, 0.906),
               borderaxespad=0, frameon=False, ncol=4, handlelength=1.6,
               columnspacing=1.8, fontsize=11)

    specifications = [
        (primary, 118, list(range(0, 111, 10)), 0.850, 0.802, 0.492,
         "A   正式主端点（13） · EXP088"),
        (domain, 118, list(range(0, 111, 10)), 0.445, 0.397, 0.206,
         "B   逐域诊断（8） · EXP093 · KR / S / d2 · Validation-only"),
        (screen, 425, list(range(0, 401, 50)), 0.161, 0.113, 0.041,
         "C   探索配置（3） · EXP088 · lr = 0.0001 · Validation-only"),
    ]

    # Panels use comparable row heights; each axis labels its own epoch scale.
    # The last panel uses a longer epoch scale to include the completed cap=410.
    for rows, limit, ticks, title, top, bottom, heading in specifications:
        fig.text(0.035, title, heading, fontsize=12, weight="bold", va="top")
        height = top - bottom
        panel = fig.add_gridspec(1, 3, left=0.035, right=0.975,
                                 top=top, bottom=bottom, wspace=0.07,
                                 width_ratios=(2.12, 5.65, 2.13))
        draw_panel(fig, panel, rows, limit, ticks, 1 + 0.014 / height)

    fig.text(0.96, 0.848, "Epoch", fontsize=10, color=MUTED, ha="right", va="top")
    fig.text(0.96, 0.443, "Epoch", fontsize=10, color=MUTED, ha="right", va="top")
    fig.text(0.96, 0.159, "Epoch（扩展尺度）", fontsize=10, color=MUTED, ha="right", va="top")

    fig.savefig(HERE / "epoch_selection.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    draw(load_verified())
