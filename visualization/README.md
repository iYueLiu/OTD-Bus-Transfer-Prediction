# Rebuilding the visuals

The [interactive explorer](https://iyueliu.github.io/OTD-Bus-Transfer-Prediction/) uses relative paths and self-contained scripts. For offline use, open `docs/index.html` in a browser. All commands below run from the repository root.

## Data bundle and static figures

```bash
python -m pip install ".[figures]"
python visualization/build.py
```

This regenerates `docs/data/series.js` and the two PNGs in `results/figures`. The build packs a square-root colour index for each observed density cell and preserves numerical values for the curves. It fits two four-component M3 mixtures on generated journeys, seeds 42 and 43. The browser conditions on length, rotates the response into the displayed frame and reports T density per square kilometre. The grid peak depends on the current raster. Coordinates for T are measured in the directed OTD frame.

## README animations

These optional steps use Playwright for Python and an installed Chromium browser. Supply your executable path or omit the argument if Playwright already manages a Chromium installation.

```bash
python -m pip install playwright
python visualization/animate.py --browser "/path/to/chromium"
```

The script drives the actual page and regenerates the two looping GIFs in `assets`. The orientation sequence varies both angles. The calibration sequence uses the Salvador curve and pauses at selected sample sizes. Font files and their [licence](../docs/fonts/OFL.txt) are included for offline use.

## Site files

GitHub Pages serves the `docs/` directory on the `main` branch. The site needs no server-side computations or API credentials.
