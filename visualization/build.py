"""Build the offline data bundle and overview figures from aggregate CSVs."""

import base64, csv, json
from pathlib import Path
import numpy as np
from otd import Forecast
from otd.synthetic import journeys
from otd.coordinates import CITIES
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("Xi’an", "Santiago", "Salvador")
COLORS = ["#f4f8f6", "#a3d8ce", "#3baca0", "#146b80", "#173560", "#c85b38", "#ffb544", "#fff4ba"]
NAVY = "#132e43"
TEAL = "#007e78"
ORANGE = "#c5492f"


def rows(name):
    with (ROOT / "results/tables" / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def dataset():
    charts = {c: {} for c in CITIES}
    for name, key, fields in [
        ("fig05_distance", "length", "length_km observed_km observed_out"),
        ("fig06_radial", "radial", "t discrepancy gain_change predicted_change"),
        ("fig07_mixes", "mixes", "path_magnitude discrepancy plus_change minus_change"),
        ("fig09_updates", "updates", "n U3 U3_sd U3_wins G23 G23_sd G23_win_share"),
    ]:
        for r in rows(name):
            charts[r["city"]].setdefault(key, []).append([float(r[i]) for i in fields.split()])
    for r in rows("fig06_07_effects"):
        charts[r["city"]]["base"] = float(r["G23"])
    for r in rows("fig08_training"):
        if r["fit"] in ("outside", "inside"):
            charts[r["city"]].setdefault(r["fit"], []).append(
                [int(r["training_total"]), float(r["mean"]), float(r["training_sd"])]
            )
    grid = rows("fig04_density")
    peak = max(float(r["density"]) for r in grid)
    surfaces = []
    for c, v in charts.items():
        a = np.array([float(r["density"]) for r in grid if r["city"] == c]).reshape(200, 176).T[::-1]
        surfaces.append(a)
        v["density"] = base64.b64encode(
            np.rint(255 * np.sqrt(a / peak)).astype("uint8").tobytes()
        ).decode()
        assert [q[0] for q in v["updates"]] == list(range(5001))
        assert [q[0] for q in v["inside"]] == [50, 200, 1000, 5000]
        assert len(v["length"]) == 381 and len(v["mixes"]) == 301
        v["turn"] = 1 + max(i for i, x, *_ in v["updates"] if x <= 0)
    # Only the generated journeys enter this demonstration fit.
    fitted = Forecast.fit(journeys(42, 800), journeys(43, 800, 0.04), model="M3", k=4)
    bank = [{k: v.tolist() for k, v in vars(g).items()} for g in fitted.bank]
    return dict(cities=charts, palette=COLORS, peak=peak, synthetic=bank), surfaces


def figures(data, surfaces):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": "#bdcbc9",
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
        }
    )
    folder = ROOT / "results/figures"
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for ax, name, a in zip(axes, NAMES, surfaces):
        im = ax.imshow(
            np.sqrt(a),
            extent=(-1.25, 1.25, -1.1, 1.1),
            origin="upper",
            vmin=0,
            vmax=np.sqrt(data["peak"]),
            cmap=LinearSegmentedColormap.from_list("density", COLORS),
        )
        ax.set(title=name, xlabel="Along OD, ξ", xticks=[-1, -0.5, 0, 0.5, 1])
        ax.plot([-0.5, 0.5], [0, 0], "w--", lw=1)
        ax.scatter([-0.5, 0.5], [0, 0], s=20, color=NAVY, edgecolor="white")
        for x, label in [(-0.5, "O"), (0.5, "D")]:
            ax.text(
                x,
                0.16,
                label,
                color=NAVY,
                ha="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
            )
    axes[0].set_ylabel("Cross OD, y")
    ticks = np.linspace(0, data["peak"], 5)
    bar = fig.colorbar(im, ax=axes, shrink=0.7, ticks=np.sqrt(ticks))
    bar.ax.set_yticklabels([f"{t:.1f}" for t in ticks])
    bar.set_label("Density")
    fig.savefig(folder / "transfer-density.png", dpi=165)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    for c, name, color in zip(CITIES, NAMES, [TEAL, ORANGE, "#485ca6"]):
        n, u, us, _, g, gs, _ = np.array(data["cities"][c]["updates"]).T
        for ax, y, sd in zip(axes, [u, g], [us, gs]):
            ax.fill_between(np.log1p(n), y - sd, y + sd, color=color, alpha=0.12, lw=0)
            ax.plot(np.log1p(n), y, color=color, label=name, lw=1.7)
    for ax, title in zip(axes, ["Calibration gain over initial M3", "Alignment gain over revised M2"]):
        ax.set(title=title, xlabel="Local observations, n", ylabel="Mean gain (nats / journey)")
        ax.axhline(0, color=NAVY, lw=0.65)
        ticks = [0, 5, 25, 100, 500, 5000]
        ax.set_xticks(np.log1p(ticks), [str(x) for x in ticks])
        ax.grid(axis="y", alpha=0.15)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(folder / "local-calibration.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    data, surfaces = dataset()
    (ROOT / "docs/data/series.js").write_text(
        "window.OTD=" + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n", encoding="utf8"
    )
    figures(data, surfaces)
