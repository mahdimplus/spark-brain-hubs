from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Iterable


def normalized_formats(formats: Iterable[str] | None) -> tuple[str, ...]:
    if formats is None:
        return ("png", "svg")
    out = []
    for fmt in formats:
        fmt = str(fmt).lower().lstrip(".")
        if fmt not in out:
            out.append(fmt)
    return tuple(out)


def save_matplotlib_figure(fig, output_path, *, formats=("png", "svg"), dpi=300, **savefig_kwargs):
    """Save one Matplotlib figure to every requested format."""
    base = Path(output_path).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    for fmt in normalized_formats(formats):
        target = base.with_suffix(f".{fmt}")
        kwargs = dict(savefig_kwargs)
        if fmt == "png":
            kwargs["dpi"] = dpi
        fig.savefig(target, format=fmt, **kwargs)
        saved.append(target)
    return saved


def raster_to_single_layer_svg(raster_path, svg_path):
    """Embed a raster montage as one image element in an SVG container."""
    raster_path = Path(raster_path)
    svg_path = Path(svg_path)
    svg_path.parent.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    with Image.open(raster_path) as im:
        width_px, height_px = im.size

    mime = mimetypes.guess_type(raster_path.name)[0] or "image/png"
    payload = base64.b64encode(raster_path.read_bytes()).decode("ascii")
    svg = (
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">\n'
        '  <g id="brain_surface_montage">\n'
        f'    <image id="brain_surface_raster" x="0" y="0" width="{width_px}" height="{height_px}" '
        f'preserveAspectRatio="xMidYMid meet" xlink:href="data:{mime};base64,{payload}"/>\n'
        '  </g>\n'
        '</svg>\n'
    )
    svg_path.write_text(svg, encoding="utf-8")
    return svg_path
