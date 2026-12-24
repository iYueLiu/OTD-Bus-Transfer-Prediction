# Six-column interface

Each row represents one journey with exactly one transfer. All positions are in the same projected plane within a city, in kilometres. Use one row per journey and preserve order. Origin and destination must differ.

| Zero-based columns | Fields | Definition |
|---|---|---|
| 0, 1 | Ox, Oy | First boarding, easting and northing |
| 2, 3 | Tx, Ty | Second boarding, easting and northing |
| 4, 5 | Dx, Dy | Final alighting, easting and northing |

For the API, pass a finite numeric array of shape `(n, 6)`. The study runner reads daily `.npy` files containing these columns without headers or object arrays. The standard adapters convert metres to kilometres exactly once. No card IDs, route identifiers, passenger identifiers or timestamps are required by the fitted models.

The first two windows are concatenated chronologically. Within a local draw, each larger sample contains every earlier observation from the same draw. Reserve evaluation journeys for scoring. For a new city with different dates or counts, use the [Python API](../examples/predict.py) directly.

`density_at(origin, destination, xy)` takes two pairs of coordinates and a list of candidate points. The values are densities per square kilometre. A probability for a neighbourhood requires integration over its area.
