"""Render two looping README previews by driving the actual offline explorer."""

import argparse
import io
import math
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def settings(name):
    if name == "orientation":
        for i in range(72):
            phase = 2 * math.pi * i / 72
            yield {
                "omega": round(80 - 55 * math.cos(phase)),
                "gamma": round(52 + 18 * math.sin(phase)),
            }, 100
    else:
        for a, b in zip([0, 25, 100, 272, 500, 5000], [25, 100, 272, 500, 5000, 0]):
            count = 15 if a == 5000 else 10
            for i in range(count):
                n = round(math.expm1(math.log1p(a) + (math.log1p(b) - math.log1p(a)) * i / count))
                yield {"n": n}, (920 if i == 0 else 100)


def capture(page, name, filename):
    page.locator('nav a[href="#' + name + '"]').click()
    if name == "calibration":
        page.locator('[data-city="salvador"]').click()
    page.mouse.move(0, 0)
    page.evaluate("window.scrollTo(0,0)")
    frames = []
    times = []
    for values, ms in settings(name):
        page.evaluate("""v=>{for(const [id,n] of Object.entries(v))by(id).value=n; draw()}""", values)
        if not frames:
            section = page.locator("#stage").bounding_box()
            bottom = page.locator("#" + name + " .summary").bounding_box()
            clip = dict(
                x=round(section["x"] - 14),
                y=round(section["y"]),
                width=round(section["width"] + 28),
                height=round(bottom["y"] + bottom["height"] - section["y"] + 8),
            )
        im = Image.open(io.BytesIO(page.screenshot(clip=clip))).convert("RGB")
        if not frames:
            palette = im.quantize(colors=248, method=Image.Quantize.MEDIANCUT)
        frames.append(im.quantize(palette=palette, dither=Image.Dither.NONE))
        times.append(ms)
    file = ROOT / "assets" / filename
    frames[0].save(
        file, save_all=True, append_images=frames[1:], duration=times, loop=0, disposal=1, optimize=False
    )
    with Image.open(file) as gif:
        assert gif.n_frames >= 50 and gif.info["loop"] == 0
        print(file.name, gif.n_frames, gif.size, file.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", help="Path to an installed Chrome or Chromium executable")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.browser, headless=True)
        page = browser.new_page(viewport=dict(width=1120, height=1200), device_scale_factor=1)
        page.goto((ROOT / "docs/index.html").as_uri(), wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.add_style_tag(
            content="""
            #stage #reset, #stage details, #stage .note, #cases{display:none}
            #stage .summary{height:90px;margin-top:15px;padding:6px 0}
            #stage .summary div{width:148px}
            #stage .summary p{font-size:16px}
            #stage .key{font-size:14px}
            #stage .plot{font-size:17px}
        """
        )
        capture(page, "orientation", "alignment-demo.gif")
        capture(page, "calibration", "calibration-demo.gif")
        browser.close()
