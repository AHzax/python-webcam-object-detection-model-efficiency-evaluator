"""Pillow rendering for a camera workspace with translucent glass controls."""

from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps


TEXT = (246, 248, 255)
MUTED = (201, 211, 229)
BLUE = (127, 166, 255)


@lru_cache(maxsize=32)
def _font(size: int, bold: bool = False):
    suffix = " Bold" if bold else ""
    candidates = [
        f"/System/Library/Fonts/Supplemental/Arial{suffix}.ttf",
        "/System/Library/Fonts/SFNS.ttf",
        f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=24)
def _rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius, fill=255)
    return mask


def _ellipsize(text: object, font, width: int) -> str:
    text = str(text)
    if font.getlength(text) <= width:
        return text
    while text and font.getlength(text + "…") > width:
        text = text[:-1]
    return text + "…"


def _rounded_rectangle(canvas, rectangle, radius, fill=None, outline=None, width=1):
    x1, y1, x2, y2 = rectangle
    overlay = Image.new("RGBA", (x2 - x1 + 1, y2 - y1 + 1))
    ImageDraw.Draw(overlay).rounded_rectangle(
        (0, 0, x2 - x1, y2 - y1), radius, fill=fill, outline=outline, width=width,
    )
    canvas.alpha_composite(overlay, (x1, y1))


@lru_cache(maxsize=16)
def _shadow(size: tuple[int, int], radius: int):
    width, height = size
    padding = 16
    shadow = Image.new("RGBA", (width + padding * 2, height + padding * 2))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (padding, padding + 4, padding + width, padding + height + 4),
        radius=radius, fill=(12, 27, 54, 55),
    )
    return shadow.filter(ImageFilter.GaussianBlur(11))


def _glass(canvas, blurred, rectangle, opacity=165, radius=24):
    x1, y1, x2, y2 = rectangle
    canvas.alpha_composite(_shadow((x2 - x1, y2 - y1), radius), (x1 - 16, y1 - 16))
    panel = blurred.crop(rectangle).convert("RGBA")
    panel = Image.alpha_composite(panel, Image.new("RGBA", panel.size, (15, 23, 42, opacity)))
    panel.putalpha(_rounded_mask(panel.size, radius))
    canvas.alpha_composite(panel, (x1, y1))
    _rounded_rectangle(canvas, (x1, y1, x2 - 1, y2 - 1), radius, outline=(255, 255, 255, 72))


@lru_cache(maxsize=8)
def _button_fill(size, enabled):
    image = Image.new("RGBA", size)
    draw = ImageDraw.Draw(image)
    start, end = ((38, 116, 249), (132, 83, 231)) if enabled else ((144, 157, 181), (139, 147, 171))
    for x in range(size[0]):
        fraction = x / max(1, size[0] - 1)
        color = tuple(round(a + (b - a) * fraction) for a, b in zip(start, end))
        draw.line((x, 0, x, size[1]), fill=color)
    image.putalpha(_rounded_mask(size, size[1] // 2))
    return image


def _button(canvas, rectangle, label, primary=False, enabled=True):
    x1, y1, x2, y2 = rectangle
    draw = ImageDraw.Draw(canvas)
    if primary:
        canvas.alpha_composite(_button_fill((x2 - x1, y2 - y1), enabled), (x1, y1))
        foreground = "white"
    else:
        _rounded_rectangle(canvas, rectangle, 16, fill=(255, 255, 255, 22), outline=(255, 255, 255, 65))
        foreground = TEXT
    center_x = (x1 + x2) // 2
    if primary:
        center_y = (y1 + y2) // 2
        draw.rounded_rectangle((x1 + 20, center_y - 8, x1 + 42, center_y + 8), radius=4, outline="white", width=2)
        draw.rectangle((x1 + 25, center_y - 11, x1 + 35, center_y - 8), fill="white")
        draw.ellipse((x1 + 27, center_y - 4, x1 + 35, center_y + 4), outline="white", width=2)
        center_x += 15
    draw.text((center_x, (y1 + y2) // 2), label, font=_font(13, True), fill=foreground, anchor="mm")


def _wrapped(draw, text, position, width, font, fill, max_lines=2, line_height=16):
    words = str(text).replace("\n", " · ").split()
    lines = []
    current = ""
    for word in words:
        candidate = (current + " " + word).strip()
        if current and font.getlength(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    lines = lines[:max_lines]
    for index, line in enumerate(lines):
        if index == max_lines - 1:
            line = _ellipsize(line, font, width)
        draw.text((position[0], position[1] + index * line_height), line, font=font, fill=fill)


def _gallery(canvas, blurred, state, rectangle):
    _glass(canvas, blurred, rectangle, opacity=155)
    draw = ImageDraw.Draw(canvas)
    x1, y1, x2, y2 = rectangle
    gallery = state.get("gallery", [])
    visible_count = max(1, (y2 - y1 - 72) // 120)
    offset = max(0, min(state.get("gallery_offset", 0), max(0, len(gallery) - visible_count)))
    draw.text((x1 + 16, y1 + 17), "Captures", font=_font(16, True), fill=TEXT)
    draw.text((x2 - 16, y1 + 19), str(len(gallery)), font=_font(12), fill=MUTED, anchor="ra")
    regions = []
    for index, (path, thumbnail, caption) in enumerate(gallery[offset:offset + visible_count]):
        top = y1 + 53 + index * 120
        card = (x1 + 8, top - 6, x2 - 8, top + 108)
        selected = str(path) == str(state.get("selected"))
        if selected:
            _rounded_rectangle(canvas, card, 16, fill=(255, 255, 255, 30), outline=(*BLUE, 210), width=2)
        image = ImageOps.fit(thumbnail.convert("RGB"), (158, 89), method=Image.Resampling.LANCZOS)
        canvas.paste(image, (x1 + 16, top), _rounded_mask(image.size, 11))
        draw.text((x1 + 18, top + 96), _ellipsize(caption, _font(11), 150), font=_font(11), fill=TEXT)
        regions.append((path, card))
    if not gallery:
        _wrapped(draw, "Saved images appear here", (x1 + 18, y1 + 61), 150, _font(12), MUTED)
    if len(gallery) > visible_count:
        hint = f"{offset + 1}–{min(offset + visible_count, len(gallery))} of {len(gallery)} · scroll"
        draw.text(((x1 + x2) // 2, y2 - 19), hint, font=_font(10), fill=MUTED, anchor="mm")
    return regions, visible_count


def _analysis(canvas, blurred, state, rectangle):
    _glass(canvas, blurred, rectangle, opacity=185)
    draw = ImageDraw.Draw(canvas)
    x1, y1, x2, y2 = rectangle
    benchmark = (x2 - 116, y1 + 13, x2 - 16, y1 + 43)
    title = state.get("chart_title") or "Capture analysis"
    draw.text((x1 + 18, y1 + 18), _ellipsize(title, _font(15, True), x2 - x1 - 150), font=_font(15, True), fill=TEXT)
    _button(canvas, benchmark, "Benchmark")
    summary = str(state.get("summary", "")).replace("\n", " · ")
    draw.text((x1 + 18, y1 + 49), _ellipsize(summary, _font(11), x2 - x1 - 36), font=_font(11), fill=MUTED)
    chart = state.get("chart")
    if chart is not None:
        chart = ImageOps.contain(chart.convert("RGB"), (x2 - x1 - 28, 147), method=Image.Resampling.LANCZOS)
        neutral = ImageChops.invert(chart.convert("L")).convert("RGB")
        hsv = chart.convert("HSV")
        colored = ImageChops.multiply(
            hsv.getchannel("S").point(lambda value: 255 if value > 100 else 0),
            hsv.getchannel("V").point(lambda value: 255 if value > 120 else 0),
        )
        transparent = Image.composite(chart, neutral, colored).convert("RGBA")
        ink = ImageChops.invert(chart.convert("L")).point(lambda value: min(255, value * 4))
        transparent.putalpha(ink)
        canvas.alpha_composite(transparent, (x1 + (x2 - x1 - chart.width) // 2, y1 + 69))
    else:
        draw.text(((x1 + x2) // 2, y1 + 133), "Save a frame to see its chart", font=_font(14), fill=MUTED, anchor="mm")
    _wrapped(draw, state.get("note", ""), (x1 + 18, y2 - 29), x2 - x1 - 36, _font(10), MUTED, max_lines=1)
    return benchmark


def render_workspace(
    background: Image.Image | None, size: tuple[int, int], state: dict
) -> tuple[Image.Image, dict]:
    """Render one full-camera frame and return clickable control rectangles."""
    width, height = size
    if background is None:
        canvas = Image.new("RGBA", size, (20, 34, 57, 255))
    else:
        canvas = ImageOps.fit(background.convert("RGB"), size, method=Image.Resampling.LANCZOS).convert("RGBA")
    blurred = canvas.resize((max(1, width // 4), max(1, height // 4)), Image.Resampling.BILINEAR)
    blurred = blurred.filter(ImageFilter.GaussianBlur(5)).resize(size, Image.Resampling.BILINEAR)

    header = (20, 18, width - 20, 94)
    _glass(canvas, blurred, header, opacity=150)
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 30), state.get("title", "Object Detection Evaluator"), font=_font(22, True), fill=TEXT)
    subtitle = f"{Path(str(state.get('model', 'YOLO'))).name}  ·  {str(state.get('device', 'cpu')).upper()}"
    draw.text((41, 62), subtitle, font=_font(11), fill=MUTED)
    save_center = (210 + width - 600) // 2
    save = (save_center - 110, height - 98, save_center + 110, height - 42)
    enabled = bool(state.get("can_save")) and not state.get("busy")
    _button(canvas, save, "Processing…" if state.get("busy") else "Save & process", primary=True, enabled=enabled)
    live = None
    status_right = width - 42
    if state.get("selected") is not None:
        live = (width - 184, 38, width - 40, 74)
        _button(canvas, live, "Return to live")
        status_right = live[0] - 16
    status_width = max(0, status_right - 435)
    if status_width > 60:
        status = _ellipsize(state.get("status", ""), _font(11), status_width)
        draw.text((status_right, 57), status, font=_font(11), fill=MUTED, anchor="rm")

    gallery_rect = (20, 110, 210, height - 30)
    captures, visible_count = _gallery(canvas, blurred, state, gallery_rect)
    chart_width = min(560, width - 260)
    chart_rect = (width - chart_width - 20, height - 270, width - 20, height - 20)
    benchmark = _analysis(canvas, blurred, state, chart_rect)
    if background is None or state.get("camera_failed"):
        message = "Camera unavailable" if state.get("camera_failed") else "Starting camera…"
        position = ((width + 210) // 2, max(160, (height - 270) // 2))
        draw.text(position, message, font=_font(23, True), fill="white", anchor="mm", stroke_width=1, stroke_fill=(22, 34, 52))
    regions = {
        "save": save, "live": live, "benchmark": benchmark,
        "captures": captures, "gallery": gallery_rect, "visible_count": visible_count,
    }
    return canvas.convert("RGB"), regions
