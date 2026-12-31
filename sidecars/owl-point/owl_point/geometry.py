"""Refine a model proposal using only the supplied frame. No input events."""

import base64
import math
import re
from io import BytesIO

from PIL import Image

CHECK = re.compile(r"\b(?:checkbox|check box|флажок|чекбокс)\b", re.IGNORECASE)


def _components(todo):
    while todo:
        cells = [todo.pop()]
        for x, y in cells:
            for p in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if p in todo:
                    todo.remove(p)
                    cells.append(p)
        yield zip(*cells)


def _square(xs, ys):
    left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
    w, h = right + 1 - left, bottom + 1 - top
    if min(w, h) < 7 or max(w, h) > 26 or abs(w - h) > 2:
        return None
    if (
        min(xs.count(left), xs.count(right), ys.count(top), ys.count(bottom))
        < min(w, h) * 0.45
    ):
        return None
    return (left + w / 2, top + h / 2), min(w, h)


def _checkbox(image, x, y):
    a, b = round(x), round(y)
    if min(a, b, image.width - 1 - a, image.height - 1 - b) < 22:
        return None
    roi = image.crop((a - 22, b - 22, a + 23, b + 23)).convert("L")
    lo, hi = roi.getextrema()
    if hi - lo < 40:
        return None
    cut = (hi + lo) / 2
    dark = sum(roi.histogram()[: math.ceil(cut)]) < 45 * 45 / 2
    mask = {
        (i + a - 22, j + b - 22)
        for i in range(45)
        for j in range(45)
        if (roi.getpixel((i, j)) < cut) == dark
    }
    candidates = []
    for xs, ys in _components(mask):
        square = _square(xs, ys)
        if square and math.dist(square[0], (x, y)) < square[1]:
            candidates.append(square[0])
    return candidates[0] if len(candidates) == 1 else None


def _spans(values, gap):
    spans = []
    for i, on in enumerate(values):
        if on:
            if not spans or i - spans[-1][1] > gap:
                spans.append([i, i])
            else:
                spans[-1][1] = i
    return spans


def _rows(image, y):
    # A two-column form must have repeated aligned fields, not just a blank gap.
    top = max(0, round(y) - 110)
    strip = image.crop(
        (0, top, image.width, min(round(y) + 111, image.height))
    ).convert("L")
    hist = strip.histogram()
    bg = max(range(256), key=hist.__getitem__)
    if hist[bg] < strip.width * strip.height * 0.5:
        return
    mask = strip.point([255 if abs(i - bg) >= 55 else 0 for i in range(256)])
    for a, b in _spans(mask.getprojection()[1], 3):
        h = b + 1 - a
        if not 7 <= h <= 55 or a == 0 or b + 1 == strip.height:
            continue
        xs = mask.crop((0, a, image.width, b + 1)).getprojection()[0]
        parts = _spans(xs, max(12, round(h * 1.35)))
        if len(parts) == 2 and parts[1][0] - parts[0][1] > h * 2:
            yield (top + a, top + b, *parts[0], *parts[1])


def _field(image, x, y):
    rows = list(_rows(image, y))
    matches = [r for r in rows if r[0] - 3 <= y <= r[1] + 3 and r[3] + 3 < x < r[4] - 3]
    if len(matches) != 1:
        return None
    line = matches[0]
    if any(
        other != line
        and abs(other[2] - line[2]) < 10
        and (abs(other[5] - line[5]) < 10 or abs(other[4] - line[4]) < 10)
        for other in rows
    ):
        return line
    return None


def refine(raw, target, point, label_lookup):
    checkbox = CHECK.search(target)
    value = re.fullmatch(r"(.+?)\s+value", target, re.IGNORECASE)
    if not point or not (checkbox or value):
        return point, None
    try:
        data = base64.b64decode(raw, validate=True)
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            w, h = image.size
            x, y = point[0] * w / 1000, point[1] * h / 1000
            center = _checkbox(image, x, y) if checkbox else None
            line = _field(image, x, y) if value and not checkbox else None
    except (ValueError, OSError):
        return point, None
    if line:
        t, b, start, end, left, right = line
        anchor = label_lookup(value[1])
        if not anchor or not (
            start - 3 <= anchor[0] * w / 1000 <= end + 3
            and t - 3 <= anchor[1] * h / 1000 <= b + 3
        ):
            return None, "unconfirmed_row"
        center = ((left + right + 1) / 2, (t + b + 1) / 2)
    if center:
        return [
            round(center[0] * 1000 / w),
            round(center[1] * 1000 / h),
        ], "field" if line else "checkbox"
    return point, None
