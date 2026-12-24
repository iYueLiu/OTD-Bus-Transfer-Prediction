# Running the comparisons

Run from the repository root after installing the package. Each command creates a new output directory and writes `run.json` plus small CSVs. Existing output directories are protected.

## Software checks without real data

```bash
python -m experiments.run models --out runs/example-models
python -m experiments.run mixes --out runs/example-mixes
python -m experiments.run calibration --out runs/example-calibration
python -m experiments.run kernel --out runs/example-kernel
```

The examples use 800 synthetic history rows and 480 independent evaluation rows per group, generated with seeds 42–44 and 52–54. The default target label selects the third artificial group. The synthetic mode uses smaller candidate grids, two draws, 256 fixed evaluation rows for repeated comparisons, and at most 200 local records. The synthetic group names only index random streams.

## Study mode

Follow the [data guide](../data/README.md) first. Add `--data private` and a target to each command. Each fold needs all three cities. For example,

```bash
python -m experiments.run models --target xian --data private --out runs/xian-models
python -m experiments.run mixes --target xian --data private --out runs/xian-mixes
python -m experiments.run calibration --target xian --data private --out runs/xian-calibration
python -m experiments.run kernel --target xian --data private --out runs/xian-kernel
```

Repeat with `santiago` and `salvador`, changing the output paths. Full fitting can be expensive. Each command fits its own models, so the earlier commands are optional. Start with synthetic checks. For a shorter training-sample check set `--draws 2` on `kernel` or `calibration`. This leaves the study’s mixture search intact.

| Command | Computation | Main output |
|---|---|---|
| `models` | Reciprocal source selection and full-week scoring, including common limits and circular gates | `models.csv` and candidate scores by model and rule |
| `mixes` | Fixed M2 and M3 predictions, observed and source-projected radial changes, paired bearing shifts | `mixes.csv` |
| `calibration` | Sequential tuning on donors and a common target prefix for both models | `settings.csv` and `updates.csv` |
| `kernel` | Equal-sized Cauchy fits outside and inside the target, including local fits with source settings | `kernel.csv` |

### Numerical design

- Each mixture is fitted with full covariances, eigenvalue floor 0.0001, mean likelihood tolerance 0.0001 and at most 300 EM iterations. K-means starts use 42, 43 and 44. A single component uses moments. Candidate orders are powers of two. Matched grids use 2–64 for M1, M3 and M4 and 1–32 for M2 and M5. Common grids use 1–64. M2c and M5c also search powers p = 0, 1, 2, 4, 8, 16, 32, 64 and 128.
- Select the lowest average reciprocal source loss, with smaller orders winning ties. Average the two source conditional densities before scoring. Geographic loss includes the two-dimensional Jacobian. Subtract the M3 mean loss from M2 to obtain the alignment gain.
- For `mixes`, a radial shift t changes the baseline discrepancy by the factor `1 + radial_range * t` and the gain by `radial_slope * t`. The projected slope uses equally weighted held-out source weeks. For s from 0 to 1, paired discrepancy is `gap * sqrt(1 + (rho*s)^2)`. Add and subtract `s * tangent_slope` from the baseline gain for A and B. All changes use nats per journey.
- Use PCG64 and city indices 0, 1 and 2 for Xi’an, Santiago and Salvador. A history permutation uses `[seed, city_index, 0, 0]`. Seeds 42–91 define 50 paired draws. Source tuning uses the first 5,000 records from the seed-42 permutations. The fixed evaluation sample uses `[42, city_index, 7301, 0]` and contains 16,384 records drawn without replacement. Uncertainty across draws describes changes in training data.
- For the kernel fits, take half the training total from each source, or split one equally long target prefix into odd and even positions. Compare totals of 50, 200, 1,000 and 5,000. Compute each paired difference before summarising over draws.

Study outputs are estimates from newly fitted models. Software versions, floating-point libraries, input revisions and row order can affect results. The compact runner omits the extended-distance refits, leave-one-day-out sensitivity checks, full-history local mixture comparison and several ancillary geometry diagnostics. The archived aggregate results are kept separate from new runs.
