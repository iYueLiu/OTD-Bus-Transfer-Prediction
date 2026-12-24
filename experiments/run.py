"""Run a small example by default, or use the study windows with --data."""

import argparse, csv, json
from pathlib import Path
from datetime import date, timedelta
import numpy as np
from otd import prepare, select
from otd.coordinates import CITIES, MODELS, history_indices, evaluation_indices
from otd.synthetic import journeys
from otd.paths import losses
from otd.bearing import composition, predict_change
from otd import kernel


def read(root, city):
    with (Path(__file__).resolve().parents[1] / "results/tables/table01_samples.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["city"] == city)
    weeks = []
    for k in (1, 2, 3):
        start = date.fromisoformat(row[f"start{k}"])
        days = [root / city / f"{start+timedelta(days=i)}.npy" for i in range(7)]
        weeks.append(np.vstack([np.load(p, allow_pickle=False) for p in days]))
    history = np.vstack(weeks[:2])
    if (len(history), len(weeks[2])) != (int(row["pool"]), int(row["test"])):
        raise ValueError(f"Check the history and evaluation counts for {city}")
    return history, weeks[2]


def run(args):
    real = args.data is not None
    target = args.target
    donors = [c for c in CITIES if c != target]
    if real:
        histories = {c: read(args.data, c) for c in CITIES}
    else:
        histories = {
            c: (journeys(42 + i, 800, 0.03 * i), journeys(52 + i, 480, 0.03 * i))
            for i, c in enumerate(CITIES)
        }
    a, b = [histories[c][0] for c in donors]
    local, test = histories[target]
    size = 5000 if real else 200
    ev = prepare(test)
    evaluation = ev[evaluation_indices(len(ev), target, 16384 if real else 256)]
    sources = [prepare(a), prepare(b)]
    runs = args.draws or (50 if real else 2)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        synthetic=not real,
        target=target,
        donors=donors,
        draws=runs if args.experiment in ("calibration", "kernel") else 1,
        seed_start=42,
        evaluation_size=len(evaluation) if args.experiment in ("calibration", "kernel") else len(test),
        week_size=len(test),
        experiment=args.experiment,
    )

    def write(name, rows):
        with (out / (name + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def sample(c, seed):
        pool = histories[c][0]
        return pool[history_indices(len(pool), c, seed, size)]

    def selected(m, budget="matched"):
        if real:
            return select(a, b, m, budget=budget)
        orders = (1, 2) if budget == "common" or m in ("M2", "M5") else (2, 4)
        return select(a, b, m, budget=budget, orders=orders, powers=(0, 1, 4))

    (out / "run.json").write_text(json.dumps(meta, indent=2))
    if args.experiment == "models":
        results = []
        for rule, names in [("matched", MODELS), ("common", MODELS), ("circular", ("M2c", "M5c"))]:
            for m in names:
                fit, grid = selected(m, "matched" if rule == "matched" else "common")
                write(rule + "_" + m, grid)
                results.append(
                    dict(
                        rule=rule,
                        model=m,
                        k=len(fit.bank[0].weight),
                        p=fit.power,
                        mean_loss=-fit.log_density(test).mean(),
                    )
                )
        write("models", results)
    elif args.experiment == "mixes":
        two, three = [selected(m)[0] for m in ("M2", "M3")]

        def gain(rows):
            return three.log_density(rows) - two.log_density(rows)

        g = gain(test)
        gap, radius, radial, rho, tangent = composition(ev, sources)
        weeks = [histories[c][1] for c in donors]
        predicted = predict_change(ev, [prepare(x) for x in weeks], [gain(x) for x in weeks], radial)
        write(
            "mixes",
            [
                dict(
                    baseline=g.mean(),
                    gap=gap,
                    radial_range=radius,
                    radial_slope=radial @ g / len(g),
                    predicted_slope=predicted,
                    rho=rho,
                    tangent_slope=tangent @ g / len(g),
                )
            ],
        )
    elif args.experiment == "calibration":
        initial = [selected(m)[0].tune(*(sample(c, 42) for c in donors)) for m in ("M2", "M3")]
        write(
            "settings",
            [dict(model=f.model, k=len(f.bank[0].weight), **vars(f.settings)) for f in initial],
        )
        paths = []
        for seed in range(42, 42 + runs):
            rows = prepare(sample(target, seed))
            two, three = [losses(f, rows, evaluation) for f in initial]
            paths.append([three[0] - three, two - three])
        u, g = np.stack(paths).transpose(1, 0, 2)
        write(
            "updates",
            [
                dict(
                    n=i,
                    U3=x.mean(),
                    U3_sd=x.std(ddof=1),
                    U3_wins=(x > 0).sum(),
                    draws=runs if i else 1,
                    G23=y.mean(),
                    G23_sd=y.std(ddof=1),
                    G23_win_share=(y > 0).mean(),
                )
                for i, (x, y) in enumerate(zip(u.T, g.T))
            ],
        )
    else:
        rows = []
        for seed in range(42, 42 + runs):
            aa, bb, ll = [prepare(sample(c, seed)) for c in [*donors, target]]
            for n in (50, 200, 1000, 5000) if real else (50, 200):
                h = n // 2
                for origin, x, y in [("outside", aa[:h], bb[:h]), ("inside", ll[:n:2], ll[1:n:2])]:
                    pars, _, _ = kernel.tune(x, y)
                    if origin == "outside":
                        fixed = pars
                    else:
                        pars = np.vstack((pars, fixed))
                    value = kernel.predict(evaluation, x, y, pars).mean(0)
                    for i, v in enumerate(value):
                        rows.append(
                            dict(
                                seed=seed,
                                total=n,
                                fit=origin if i < 5 else "inside_frozen",
                                model=MODELS[i % 5],
                                loss=v,
                            )
                        )
        write("kernel", rows)
    print("Synthetic" if not real else "Study windows", target, args.experiment, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=("models", "mixes", "calibration", "kernel"))
    p.add_argument("--target", choices=CITIES, default="salvador")
    p.add_argument("--data", type=Path)
    p.add_argument("--draws", type=int, choices=range(2, 51), metavar="2..50")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
