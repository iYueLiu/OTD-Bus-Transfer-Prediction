# Aggregate results

All CSVs contain study summaries. The explorer, animations and two overview figures use these summaries. The browser’s synthetic surface is generated separately from `otd.synthetic.journeys`.

| Manuscript | Source table | Contents |
|---|---|---|
| Table 1 | [Samples](tables/table01_samples.csv) | Windows, historical and evaluation counts |
| Table 2 | [Geometry](tables/table02_geometry.csv) | M3 loss, alignment, marginal, scaling and ellipse comparisons |
| Table 3 | [Bearing](tables/table03_bearing.csv) | Matched budgets, common limits and circular comparisons |
| Fig. 4 | [Density](tables/fig04_density.csv) | Smoothed density on the displayed OTD grid |
| Fig. 5 | [Distance](tables/fig05_distance.csv) | Smoothed observed perpendicular distance and endpoint exceedance |
| Figs. 6–7 | [Effects](tables/fig06_07_effects.csv) | Original gains, reweighting slopes, discrepancies and contrasts |
| Fig. 6 | [Radial path](tables/fig06_radial.csv) | Changes in observed and projected gains |
| Fig. 7 | [Paired paths](tables/fig07_mixes.csv) | Two mixes at each common discrepancy |
| Fig. 8 | [Training](tables/fig08_training.csv) | Paired kernel results, including fixed settings |
| Fig. 9 | [Updates](tables/fig09_updates.csv) | Every n from 0 to 5,000, means, standard deviations and wins |

Loss differences use nats per journey. The Fig. 6 and 7 charts multiply changes by 1,000. Fig. 8 uses `training_total = 2m`. Fig. 9 uses the complete prefix length n. At n = 0, variability across draws is zero by construction. The figures below are redrawn summaries, with layout adapted for a repository page.

![City densities](figures/transfer-density.png)

![Calibration and alignment means with one standard deviation](figures/local-calibration.png)
