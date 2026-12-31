from base64 import b64encode
from io import BytesIO
from unittest.mock import patch

from PIL import Image, ImageDraw

from owl_point.point import propose


def shot(*boxes, bg="white", fg="black"):
    image = Image.new("RGB", (500, 300), bg)
    draw = ImageDraw.Draw(image)
    for box in boxes:
        draw.rectangle(box, outline=fg)
    stream = BytesIO()
    image.save(stream, format="PNG")
    return b64encode(stream.getvalue()).decode()


def run(frame, target, *points):
    with patch("owl_point.point.locate", side_effect=[(p, 0) for p in points]):
        return propose(frame, 500, 300, target, None, False)


def test_center_only_unique_near_checkbox():
    frame = shot((100, 100, 112, 112))
    result = run(frame, "checkbox in row xyz", [196, 354])
    assert result["point_2d"] == [213, 355]
    assert result["raw_point_2d"] == [196, 354] and result["requires_review"]
    assert run(frame, "button", [196, 354])["point_2d"] == [196, 354]
    assert run(frame, "checkbox", [150, 354])["point_2d"] == [150, 354]
    assert run(frame, "checkbox", None)["point_2d"] is None
    double = shot((100, 100, 112, 112), (116, 100, 128, 112))
    assert run(double, "checkbox", [229, 354])["point_2d"] != [213, 355]


def test_setting_value_needs_a_label_and_repeated_layout():
    boxes = [(40, y, 128, y + 12) for y in [40, 80, 120]]
    values = [(352, y, 422, y + 12) for y in [40, 80, 120]]
    frame = shot(*boxes, *values, bg="#122034", fg="#fefefe")
    result = run(frame, "Fan mode value", [452, 290], [160, 290])
    assert result["point_2d"] == [775, 288]
    assert result["raw_point_2d"] == [452, 290]
    assert run(frame, "Fan mode value", [452, 290], None)["point_2d"] is None
    assert run(frame, "Fan mode value", [452, 290], [160, 155])["point_2d"] is None
    assert run(frame, "Fan mode value", [760, 290])["point_2d"] == [760, 290]
    assert run(frame, "Fan mode", [452, 290])["point_2d"] == [452, 290]


def test_no_move_on_ambiguous_or_empty_controls():
    frame = shot((100, 100, 112, 112), (116, 100, 128, 112))
    assert run(frame, "checkbox", [229, 354])["point_2d"] == [229, 354]
    assert run(shot(), "флажок", [229, 354])["point_2d"] == [229, 354]
    assert run(shot((40, 80, 128, 92), (352, 80, 422, 92)), "Mode value", [452, 290])[
        "point_2d"
    ] == [452, 290]


def test_rejected_check_stays_rejected():
    with (
        patch("owl_point.point.locate", return_value=([196, 354], 0)),
        patch("owl_point.point.ask", return_value=("no", 0)),
    ):
        result = propose(shot((100, 100, 112, 112)), 500, 300, "checkbox", None, True)
    assert result["point_2d"] is result["xy"] is None


def _fixture(*boxes, bg=220, fg=45):
    im = Image.new("L", (500, 300), bg)
    canvas = ImageDraw.Draw(im)
    for box in boxes:
        canvas.rectangle(box, outline=fg)
    return im


def test_square_contrast_edges_and_rejected_shapes():
    from owl_point.geometry import _checkbox, _square

    for side in [7, 26]:
        im = _fixture((100, 100, 99 + side, 99 + side))
        center = 100 + side / 2
        assert _checkbox(im, center, center) == (center, center)
    for w, h in [(6, 6), (15, 12), (27, 27), (8, 15)]:
        assert _checkbox(_fixture((100, 100, 99 + w, 99 + h)), 109, 109) is None
    assert _checkbox(_fixture((100, 100, 111, 113)), 105, 105) == (106, 107)
    assert _square(list(range(14)), list(range(14))) is None
    for bg, fg in [(15, 55), (55, 15), (200, 240), (240, 200)]:
        im = _fixture((100, 100, 111, 111), bg=bg, fg=fg)
        assert _checkbox(im, 106, 106) == (106, 106)
        assert _checkbox(im, 118, 106) is None
    assert _checkbox(_fixture((100, 100, 111, 111), bg=210, fg=171), 106, 106) is None
    for x, y in [(477, 277), (22, 22), (478, 277), (477, 278), (21, 21)]:
        found = _checkbox(_fixture((x - 5, y - 5, x + 5, y + 5)), x, y)
        assert bool(found) == (22 <= x <= 477 and 22 <= y <= 277)


def test_rows_and_columns_require_real_alignment():
    from owl_point.geometry import _field, _rows, _spans

    assert _spans([1, 0, 0, 1, 0, 0, 0, 1], 3) == [[0, 3], [7, 7]]
    for height in [6, 7, 55, 56]:
        im = _fixture(
            (20, 12, 120, 11 + height), (300, 12, 450, 11 + height), bg=100, fg=155
        )
        assert bool(list(_rows(im, 30))) == (7 <= height <= 55)
    for y in [0, 287]:
        assert not list(_rows(_fixture((20, y, 120, y + 12), (300, y, 450, y + 12)), y))
    im = _fixture((10, 20, 50, 31), (70, 20, 110, 31))
    assert not list(_rows(im, 30))
    im = _fixture((10, 20, 50, 31), (74, 20, 110, 31))
    assert not list(_rows(im, 30))
    im = _fixture((10, 20, 50, 31), (80, 20, 110, 31), (150, 20, 220, 31))
    assert not list(_rows(im, 30))
    gradient = Image.linear_gradient("L").resize((100, 100))
    assert not list(_rows(gradient, 50))
    row = [(30, 80, 100, 92), (310, 80, 400, 92)]

    def check(left, u, v):
        return _field(
            _fixture(*row, (left, 30, left + 60, 42), (u, 30, v, 42)), 200, 85
        )

    assert check(39, 290, 391) and check(39, 319, 420)
    assert not check(40, 310, 400)
    assert not check(30, 320, 410)
    im = _fixture(*row, (30, 30, 90, 42), (310, 30, 400, 42))
    for x, y, ok in [
        (200, 77, True),
        (200, 95, True),
        (103, 85, False),
        (307, 85, False),
        (104, 85, True),
        (306, 85, True),
    ]:
        assert bool(_field(im, x, y)) == ok


def test_confirmed_anchor_edges_and_null():
    from owl_point.geometry import refine

    im = shot(
        (43, 93, 122, 105), (280, 93, 361, 105), (43, 53, 122, 65), (280, 53, 361, 65)
    )
    for anchor in ([80, 300], [250, 360]):
        seen = []
        p, why = refine(
            im,
            "Fan mode value",
            [400, 330],
            lambda name, seen=seen, anchor=anchor: seen.append(name) or anchor,
        )
        assert why == "field" and p and seen == ["Fan mode"]
    for bad in ([79, 300], [251, 360], [250, 361], [80, 299], None):
        assert refine(im, "Fan mode value", [400, 330], lambda _, bad=bad: bad) == (
            None,
            "unconfirmed_row",
        )
    assert refine(im, "checkbox", None, None) == (None, None)
    assert refine(im + "%", "Fan mode value", [400, 330], None) == ([400, 330], None)


def test_partial_edges_midtones_and_dark_mode():
    from owl_point.geometry import _checkbox, _square

    # A border with 9 dark pixels out of 20 is just visible enough.
    edge = [(i, 0) for i in range(9)] + [(i, 19) for i in range(20)]
    edge.extend((x, y) for x in (0, 19) for y in range(1, 19))
    assert _square(*zip(*edge)) == ((10, 10), 20)
    im = _fixture((100, 100, 111, 111), bg=15, fg=235)
    ImageDraw.Draw(im).rectangle((112, 104, 121, 105), fill=125)
    # Midtone connected to the bright contour makes its shape ambiguous.
    assert _checkbox(im, 105, 105) is None
    im = _fixture((100, 100, 111, 111), bg=235, fg=15)
    ImageDraw.Draw(im).rectangle((112, 104, 121, 105), fill=125)
    assert _checkbox(im, 105, 105) == (106, 106)


def test_partial_columns_and_clipped_lines():
    from owl_point.geometry import _rows, refine

    # A row one pixel from the top is still complete.
    assert list(_rows(_fixture((20, 1, 80, 10), (120, 1, 180, 10)), 40)) == [
        (1, 10, 20, 80, 120, 180)
    ]
    im = Image.new("L", (200, 100), 255)
    pen = ImageDraw.Draw(im)
    pen.line((10, 20, 10, 40), fill=0)
    pen.line((30, 20, 30, 40), fill=0)
    pen.line((120, 20, 120, 40), fill=0)
    pen.line((120, 40, 130, 40), fill=0)
    assert list(_rows(im, 30)) == [(20, 40, 10, 30, 120, 130)]
    # A repeated form in a textured background must have a dominant plane.
    for height, valid in [(50, True), (49, False)]:
        im = Image.new("L", (200, 100), 220)
        p = ImageDraw.Draw(im)
        p.rectangle((0, 0, 199, 99 - height), fill=10)
        p.rectangle((0, 0, 199, 24), fill=100)
        p.rectangle((20, 61, 60, 71), outline=30)
        p.rectangle((132, 61, 166, 71), outline=30)
        # Balance pixels removed by the two outlines.
        im.putdata(
            [
                220 if i < 2 * (40 + 10 + 34 + 10) else v
                for i, v in enumerate(im.tobytes())
            ]
        )
        assert bool(list(_rows(im, 60))) == valid
    img = shot(
        (43, 93, 122, 105), (280, 93, 361, 105), (43, 53, 122, 65), (280, 53, 361, 65)
    )
    assert refine(img, "checkbox value", [400, 330], lambda _: [80, 300]) == (
        [400, 330],
        None,
    )
