# OTD Bus Transfer Prediction

**When does aligning journeys by bearing improve cross-city prediction of bus transfer locations?**

Yue Liu, Yu Li, Yajuan Deng, and Guohua Liang<sup>*</sup>  
School of Transportation Engineering, Chang’an University, Xi’an 710064, China  
<sup>*</sup>Corresponding author · [Guohua Liang](mailto:lgh@chd.edu.cn)

**[arXiv:2612.40609](https://arxiv.org/abs/2612.40609)** · **[Open the interactive explorer](https://iyueliu.github.io/OTD-Bus-Transfer-Prediction/)** · [Quick start](#quick-start) · [Data access](data/README.md) · [Results](#results) · [Experiments](experiments/README.md) · [Citation](#citation)

A bus agency knows where passengers start and end a journey involving one transfer. Where are they likely to board the second bus? This project predicts a **distribution of locations** using journeys from two other cities. It studies when turning each journey to a common bearing helps, and when a city has enough local observations to improve the transferred forecast.

[![Two rotating forecast ellipses and an angle map showing when alignment improves expected log loss](assets/alignment-demo.gif)](https://iyueliu.github.io/OTD-Bus-Transfer-Prediction/#orientation)

*Move the two axes in the explorer. In the Gaussian illustration, the forecast whose long axis lies closer to the target axis has lower expected log loss.*

## Interactive explorer

[Run all four experiments in your browser](https://iyueliu.github.io/OTD-Bus-Transfer-Prediction/) or select a module below. For offline use, download the repository, keep the `docs` folder intact, and open `docs/index.html` in a browser.

| Experiment | Try this | Evidence |
|---|---|---|
| [01 · Transfer geometry](https://iyueliu.github.io/OTD-Bus-Transfer-Prediction/#geometry) | Pick a city. Change distance and bearing, then click a candidate boarding point T. | Figs. 2, 4–5. Observed city distributions and a separate synthetic M3 forecast |
| [02 · Axis alignment](https://iyueliu.github.io/OTD-Bus-Transfer-Prediction/#orientation) | Drag across a dashed boundary, then set the target to isotropic. | Fig. 3. A closed-form Gaussian comparison |
| [03 · Bearing mix](https://iyueliu.github.io/OTD-Bus-Transfer-Prediction/#composition) | Choose Santiago and move the paired shift from 0 to 1. | Figs. 6–7. Two reweighted target populations at the same bearing discrepancy |
| [04 · Local calibration](https://iyueliu.github.io/OTD-Bus-Transfer-Prediction/#calibration) | Choose Salvador and compare 25, 100 and 500 journeys. | Figs. 8–9. Kernel benchmarks and 5,001 observed sample sizes per city |

The browser evaluates the orientation formula and the synthetic conditional density. City curves come from [aggregate study results](results/tables). Changing a control never trains on passenger records.

## Quick start

Python 3.11 or 3.12. Run these commands from the repository root, preferably in a fresh virtual environment.

```bash
python -m pip install ".[test,data]"
python -m pytest -q
python examples/predict.py
```

The example generates two source samples, 500 local observations and an independent evaluation sample. It reports M2 and M3 losses at four sample sizes, then evaluates the final M3 density at three candidate locations. The first call compiles numerical kernels. Synthetic losses illustrate the API. For the core Python API alone, use `python -m pip install .`.

```python
from otd import Forecast
from otd.synthetic import journeys

a, b = journeys(42, 800), journeys(43, 800, shift=0.04)
local = journeys(44, 100, shift=0.09)

initial = Forecast.fit(a, b, model="M3", k=4)
tuned = initial.tune(a[:250], b[:250])
revised = tuned.calibrate(local)
density = revised.density_at([0, 0], [6, 2], [[1, 0], [3, 1], [5, 2]])
print(density)  # density per square kilometre
```

Each historical row holds `[Ox, Oy, Tx, Ty, Dx, Dy]` in projected kilometres. For prediction, supply the endpoints and candidate positions. `log_density(test)` evaluates recorded transfers. `calibrate` takes the full observed prefix and returns a new forecast. The example fixes the component count for speed. Use `otd.select` for reciprocal source selection.

## Method

For a single-transfer journey, let $O$ and $D$ be the endpoints and $T$ the second boarding. Subtract the OD midpoint from $T$ to obtain $\mathbf V$. Rotate $\mathbf V$ into the directed OD frame to obtain $\mathbf H$, with positive lateral displacement to the left. Let $L$ be the endpoint distance, $L_0=\sqrt{20}$ km and $r=\log(L/L_0)$.

| Model | Response | How bearing enters |
|---|---|---|
| M1 | $\mathbf V/L_0$ | Geographic axes, conditioned on length alone |
| M2 | $\mathbf V/L_0$ | Geographic axes, with sine and cosine of bearing as predictors |
| M3 | $\mathbf H/L_0$ | Rotate with OD, then pool across bearings |
| M4 | $\mathbf H/L$ | Rotate and divide by each journey’s length |
| M5 | $\mathbf H/L_0$ | Rotate and retain bearing predictors |
| M2c / M5c | M1 / M3 response | Adjust length-specific mixture weights by angular similarity |

All models condition on log distance. M2 and M3 use the same endpoint information. M3 shares a shape across bearings, which can reduce estimation and transfer errors while discarding information that bearing retains about the aligned location. The paper derives the condition under which the savings exceed this information loss.

```mermaid
flowchart LR
  A[Two source histories] --> B[Fit one mixture per city]
  B --> C[Select order by reciprocal prediction]
  C --> D[Average conditional densities]
  D --> E[Initial forecast]
  E --> F[Conditional probability ranks]
  L[Observed local transfers] --> F
  F --> G[Reflected rank calibration]
  E --> H[Geographic log loss]
  G --> H
```

For each model, the two source densities receive equal weight before taking logs. M2 and M3 are calibrated separately. Each correction smooths the two sequential conditional ranks using a reflected Poisson kernel, giving more weight to records of similar length. Source-to-source sequential predictions determine the smoothing parameters. See [coordinates](src/otd/coordinates.py), [mixtures](src/otd/mixture.py), [forecasts](src/otd/models.py) and [calibration](src/otd/calibration.py).

## Results

The study includes 3,942,562 journeys with $1\le L<20$ km. The first two seven-day windows in each city supply historical journeys. The final week supplies 1,294,233 evaluation journeys across the three cities. Each city serves once as the target.

![Observed second boarding densities in directed OTD coordinates, using the same colour scale across all cities](results/figures/transfer-density.png)

*Smoothed observed densities from Fig. 4. The origin and destination lie at −0.5 and +0.5. The displayed window covers part of the plane. At a fixed bearing, doubling OD distance increased fitted mean perpendicular distance by 24–29% in the manuscript analysis.*

### Alignment on the full evaluation weeks

Each entry is mean log loss of the comparator minus that of M3, in nats per journey. Positive values favour M3. [Table 3 data](results/tables/table03_bearing.csv)

| Target | M2, matched parameter budgets | M2, common component limit | M2c, circular weights |
|---|---:|---:|---:|
| Xi’an | **0.09081** | 0.04906 | 0.03899 |
| Santiago | **0.64371** | 0.21999 | 0.11597 |
| Salvador | **0.26293** | 0.17764 | 0.26325 |

The gain in Santiago shrank when the geographic forecast gave more weight to similar bearings. Dividing the rotated response by journey length further reduced loss only in Santiago under separate order selection. In Salvador the scaling comparison reversed when component counts were held fixed. [Table 2 data](results/tables/table02_geometry.csv)

The direction of the change in gain predicted from the source cities was wrong in all three targets when the bearing mix shifted along the original discrepancy. In Santiago, two mixes equally far from the sources gave gains of 0.61519 and 0.67224. [Bearing composition data](results/tables/fig06_07_effects.csv)

### Local calibration

[![Salvador calibration gains and alignment gains as the local sample grows](assets/calibration-demo.gif)](https://iyueliu.github.io/OTD-Bus-Transfer-Prediction/#calibration)

**Two decisions, two comparisons.** $U_3(n)=\mathcal L_3(0)-\mathcal L_3(n)$ measures the benefit of revising M3. $G_{23}(n)=\mathcal L_2(n)-\mathcal L_3(n)$ compares the two forecasts after both see the same local data. In Salvador at $n=100$, revised M3 beat revised M2 by 0.21006 nats per journey, yet lost 0.03639 against initial M3.

| Target | $U_3(25)$ | $U_3(100)$ | $U_3(500)$ | First sustained positive mean | Draws improving there |
|---|---:|---:|---:|---:|---:|
| Xi’an | −0.01400 | +0.00456 | +0.05712 | 84 | 25 / 50 |
| Santiago | −0.01377 | +0.00054 | +0.06555 | 97 | 26 / 50 |
| Salvador | −0.03302 | −0.03639 | +0.02292 | 272 | 25 / 50 |

These crossings describe the observed mean through 5,000 journeys. At 500, all 50 draws improved in every city. The repeated comparisons use 16,384 fixed evaluation journeys per city, so $G_{23}(0)$ differs from the full-week value. [Figure 9 data](results/tables/fig09_updates.csv) · [Learning curves](results/figures/local-calibration.png)

In a separate equal-size kernel comparison, alignment helped more with external training records than with the same number of local records at every tested size. At 5,000 local journeys, the geographic kernel beat its aligned counterpart on average in Santiago and Salvador. [Figure 8 data](results/tables/fig08_training.csv)

## Data and reproducibility

| City | Journeys | Access |
|---|---:|---|
| Xi’an, China | 1,961,882 | Confidential. Contact the [original study authors](https://doi.org/10.1016/j.tranpol.2026.104511) to enquire about permission. |
| Santiago, Chile | 1,256,951 | [DTPM journey and stage tables](https://www.dtpm.cl/index.php/documentos/matrices-de-viaje) |
| Salvador, Brazil | 723,729 | [SUNT daily records](https://huggingface.co/datasets/labiaufba/PublicTransportationSunt/tree/main) and [stop files](https://github.com/LabIA-UFBA/SUNT) |

See [data access, exact dates and preprocessing](data/README.md). The repository includes no individual trip records or fitted coefficients from real travellers. The explorer’s fitted coefficients come solely from generated data.

| Task | Location | Requirements |
|---|---|---|
| Run the four small examples or fit selected manuscript comparisons | [experiments](experiments/README.md) | Synthetic examples run with the core package. Study fits require all three cities. |
| Create daily six-column arrays | [preprocessing](preprocessing/prepare.py) | Authorised inputs and the `data` extra |
| Inspect study aggregates | [results](results/README.md) | CSV reader |
| Regenerate the offline bundle, figures and GIFs | [visualization](visualization/README.md) | Figure dependencies, plus a browser for GIFs |
| Run regression checks | [tests](tests) | `test` extra. Add `data` to exercise the adapters. |

This compact implementation covers the primary forecast comparisons, bearing shifts, calibration paths and equal-size kernel benchmarks. The manuscript also reports sensitivity analyses, derivations and day-omission checks beyond these entry points. The figures use saved study aggregates. Rebuilding them alone does not refit a model.

## Citation

Yue Liu, Yu Li, Yajuan Deng, and Guohua Liang (2026). *When does aligning journeys by bearing improve cross-city prediction of bus transfer locations?* [arXiv:2612.40609](https://arxiv.org/abs/2612.40609). [https://doi.org/10.48550/arXiv.2612.40609](https://doi.org/10.48550/arXiv.2612.40609)

[BibTeX on arXiv](https://arxiv.org/bibtex/2612.40609) · [CITATION.cff](CITATION.cff)

```bibtex
@misc{liu2026doesaligningjourneysbearing,
  title         = {When does aligning journeys by bearing improve cross-city prediction of bus transfer locations?},
  author        = {Yue Liu and Yu Li and Yajuan Deng and Guohua Liang},
  year          = {2026},
  eprint        = {2612.40609},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2612.40609},
  url           = {https://arxiv.org/abs/2612.40609}
}
```

## Licence and contact

No public software licence has been selected. See [rights and attribution](NOTICE.md) for the separate terms covering fonts and external datasets.

| Author | Email |
|---|---|
| Yue Liu | [liuyue@chd.edu.cn](mailto:liuyue@chd.edu.cn) |
| Yu Li | [ly17685456531@163.com](mailto:ly17685456531@163.com) |
| Yajuan Deng | [yjdeng@chd.edu.cn](mailto:yjdeng@chd.edu.cn) |
| Guohua Liang (corresponding author) | [lgh@chd.edu.cn](mailto:lgh@chd.edu.cn) |
