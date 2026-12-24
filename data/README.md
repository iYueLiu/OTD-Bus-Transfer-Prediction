# Obtaining and preparing the journey records

The explorer and synthetic examples run without these downloads. To fit the three-city experiments, obtain the inputs directly from each provider and keep them outside the tracked files. Every evaluation fold uses two source histories, so omitting one city changes the design.

## Study windows

Dates are inclusive, in local service time. The first two windows supply the history. Only the final window supplies the target evaluation sample.

| City | History I | History II | Evaluation | History rows | Evaluation rows |
|---|---|---|---|---:|---:|
| Xi’an | 7–13 May 2023 | 15–21 May 2023 | 22–28 May 2023 | 1,306,683 | 655,199 |
| Santiago | 21–27 Apr 2025 | 8–14 Nov 2025 | 11–17 Apr 2026 | 852,858 | 404,093 |
| Salvador | 15–21 Jun 2024 | 15–21 Jan 2025 | 24–30 Jan 2025 | 488,788 | 234,941 |

[Machine-readable dates and counts](../results/tables/table01_samples.csv) · [Input schema](schema.md)

Install the adapters with `python -m pip install ".[data]"`. The following commands use example local filenames relative to the repository root. Substitute the downloaded paths as needed. The default destination is `private/<city>/YYYY-MM-DD.npy`. Use `python -m preprocessing.prepare --out NEW_DIRECTORY ...` to select a fresh destination. Existing days are protected against replacement.

## Xi’an · China

The single-transfer bus journeys were prepared for [Li et al. (2027), *Transport Policy*, 190, 104511](https://doi.org/10.1016/j.tranpol.2026.104511). The original study identifies the data as confidential. Researchers may contact the authors of that study to enquire about access. Release is subject to permission and applicable confidentiality conditions. This repository cannot grant access.

The adapter expects the authorised analysis CSV with boarding time `上车时间` and the three longitude/latitude pairs `起点经度X1` / `起点纬度Y1`, `换乘点经度X2` / `换乘点纬度Y2` and `终点经度X3` / `终点纬度Y3`. It projects these points to EPSG:32649 and preserves the original single-transfer eligibility. The supplied analysis fields do not support an independent reconstruction of the first alighting location and second boarding time.

```bash
python -m preprocessing.prepare xian raw/xian/analysis.csv
```

## Santiago · Chile

Use the [Directorio de Transporte Público Metropolitano (DTPM) portal](https://www.dtpm.cl/index.php/documentos/matrices-de-viaje). For **each** of April 2025, November 2025 and April 2026, obtain both *Tabla de Viajes* and *Tabla de Etapas*. Keep the ZIP files intact. The adapter expects daily `YYYY-MM-DD.viajes.csv.gz` and `YYYY-MM-DD.etapas.csv.gz` members. DTPM also publishes the field dictionary. Use the provided UTM coordinates in metres without assigning a new zone.

```bash
python -m preprocessing.prepare santiago raw/santiago/Tabla-de-viajes-011025.zip raw/santiago/Tabla-de-etapas-011025.zip
python -m preprocessing.prepare santiago raw/santiago/Tablas_viajes_NOV_2025.zip raw/santiago/Etapas_Nov_2025.zip
python -m preprocessing.prepare santiago raw/santiago/Viajes_2026-04.zip raw/santiago/Etapas-2026-04.zip
```

The [adapter](../preprocessing/dtpm.py) joins journeys to two ordered bus stages by the provider’s keys. It uses the reconstructed boardings and inferred alightings after checks on stops, coordinates and time order.

## Salvador · Brazil

Use [SUNT on Mendeley Data, version 1](https://doi.org/10.17632/85fdtx3kr5.1) and [Ferreira et al. (2025), *Scientific Data*](https://doi.org/10.1038/s41597-025-05674-6) for attribution and background. The files needed here are the **Boarding** and **Alighting** daily Parquet pairs from the [SUNT processed dataset](https://huggingface.co/datasets/labiaufba/PublicTransportationSunt/tree/main). Obtain the two bus stop references from the [SUNT project](https://github.com/LabIA-UFBA/SUNT) under `data/raw/gtfs_bus_topique_02_2024.parquet` and `data/raw/GTFS_INTEGRA_SALVADOR2/stops.txt`.

Run once for each of the 21 dates. Keep the provider’s daily filenames. For example,

```bash
python -m preprocessing.prepare salvador raw/salvador/boarding-2024-06-15.parquet raw/salvador/alighting-2024-06-15.parquet raw/salvador/gtfs_bus_topique_02_2024.parquet raw/salvador/GTFS_INTEGRA_SALVADOR2/stops.txt
```

The [adapter](../preprocessing/sunt.py) checks adjacent records, isolated fare integration and the provider’s next-boarding fields. Stop locations are projected to EPSG:31984.

## Eligibility and verification

In Santiago and Salvador, both stages must be by bus. Keep transfers with a straight-line separation of at most 500 m between the first alighting and the second boarding, and a nonnegative gap of at most 15 minutes at the same stop or 30 minutes at different stops. All three cities use the second boarding as T and retain straight-line OD distances from 1 km inclusive to 20 km exclusive. The loaders retain ordering within each day, which affects seeded samples.

Compare counts with the table above before running the [experiments](../experiments/README.md). The study runner rejects mismatched historical or evaluation counts. Equal counts alone cannot establish that two releases contain identical rows. Do not commit downloaded files, daily arrays, or local model fits.
