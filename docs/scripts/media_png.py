"""Add ready-to-post PNGs to a built media pack using the browser's SVG renderer."""

from base64 import b64decode, b64encode
from io import BytesIO
from pathlib import Path
from sys import argv
from zipfile import ZipFile, ZipInfo

from playwright.sync_api import sync_playwright

SIZES = {"wide": (1200, 630), "square": (1080, 1080), "portrait": (1080, 1350)}
PAPER = {"light": [255, 255, 255], "dark": [30, 33, 41]}

RASTERIZE = """
async ([url, width, height]) => {
  const img = new Image();
  img.src = url;
  await img.decode();
  const canvas = document.createElement('canvas');
  if (img.naturalWidth * height !== img.naturalHeight * width)
    throw new Error("The SVG and the PNG have different aspect ratios");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, width, height);
  const color = Array.from(ctx.getImageData(1, 1, 1, 1).data);
  return [canvas.width, canvas.height, color, canvas.toDataURL().split(",")[1]];
}
"""


def layouts(source: ZipFile):
    """Keep the five method slides in guide order, separate from the study plots."""
    number = 0
    for name in source.namelist():
        if "/" not in name and name.endswith("-wide.svg"):
            key = name.removesuffix("-wide.svg")
            for layout, size in SIZES.items():
                yield f"{key}-{layout}.svg", f"{layout}/{key}.png", size
        elif (
            name.startswith("methods/")
            and name.count("/") == 1
            and name.endswith(".svg")
        ):
            number += 1
            yield name, f"methods/{number:02}-{Path(name).stem}.png", (1200, 1200)


def render(pack: Path) -> None:
    """Replace the archive only once all sizes and both palettes are verified."""
    data = BytesIO()
    with ZipFile(pack) as source, ZipFile(data, "w") as out, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        for name in source.namelist():
            if not name.endswith(".png"):
                out.writestr(source.getinfo(name), source.read(name))
        jobs = list(layouts(source))
        if not jobs:
            raise ValueError(f"{pack} contains no shareable figures")
        for name, output, size in jobs:
            svg = source.read(name)
            url = "data:image/svg+xml;base64," + b64encode(svg).decode("ascii")
            for theme, rgb in PAPER.items():
                dest = f"{theme}/{output}"
                w, h, color, png = page.evaluate(
                    RASTERIZE, [url + "#only-" + theme, *size]
                )
                if (w, h) != size or color != [*rgb, 255]:
                    raise ValueError(f"{dest} rendered at {w}×{h} on {color}")
                out.writestr(ZipInfo(dest), b64decode(png))
        browser.close()
    pack.write_bytes(data.getvalue())
    print(f"Added {len(jobs) * len(PAPER)} PNGs to {pack}")


if __name__ == "__main__":
    render(Path(argv[1]))
