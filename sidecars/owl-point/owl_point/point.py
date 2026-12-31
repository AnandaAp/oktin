"""One screenshot, one requested point. This module has no input driver."""

import base64
import json
import os
import time
from io import BytesIO
from urllib.request import Request, urlopen

from PIL import Image

from .geometry import refine


def configuration():
    return (
        os.getenv("OWL_BACKEND", "http://127.0.0.1:8080").rstrip("/"),
        os.getenv("OWL_MODEL", "gui-owl-1.5-8b"),
    )


BACKEND, MODEL = configuration()
GRAMMAR = r"""root ::= ws "{" ws "\"point_2d\"" ws ":" ws ("[" ws num ws "," ws num ws "]" | "null") ws "}" ws
num ::= "1000" | [1-9] [0-9]? [0-9]? | "0"
ws ::= [ \t\n]{0,3}"""


def next_click(steps, completed):
    """Only explicit sequential plans with confirmed completions are eligible."""
    if not isinstance(steps, (list, tuple)) or not isinstance(completed, (list, tuple)):
        raise TypeError("expected ordered lists")
    if not all(isinstance(s, str) and s.strip() for s in steps):
        raise ValueError("empty step")
    if len(completed) >= len(steps) or list(steps[: len(completed)]) != list(completed):
        raise ValueError("plan is complete or history diverges")
    return steps[len(completed)]


def parse_point(text):
    def single(pairs):
        if len(pairs) != 1 or pairs[0][0] != "point_2d":
            raise ValueError("invalid keys")
        return dict(pairs)

    obj = json.loads(text, object_pairs_hook=single)
    if not isinstance(obj, dict):
        raise TypeError("expected object")
    q = obj["point_2d"]
    if q is None:
        return None
    if (
        not isinstance(q, list)
        or len(q) != 2
        or not all(type(v) is int and 0 <= v <= 1000 for v in q)
    ):
        raise ValueError("invalid point")
    return q


def request_point(payload):
    """Validate the request before occupying the GPU."""
    if not isinstance(payload, dict) or type(payload.get("verify", False)) is not bool:
        raise ValueError("invalid request")
    fields = set(payload) - {"png", "verify"}
    row = None
    if fields == {"target"}:
        target = payload["target"]
    elif fields == {"steps", "confirmed"}:
        try:
            target = next_click(payload["steps"], payload["confirmed"])
        except TypeError as exc:
            raise ValueError("invalid step lists") from exc
    elif fields == {"control", "row"}:
        row = payload["row"]
        if not all(isinstance(s, str) and s.strip() for s in (row, payload["control"])):
            raise ValueError("invalid table request")
        target = f"{payload['control']} in the row {row}"
    else:
        raise ValueError("expected target, steps and confirmed, or control and row")
    if not isinstance(target, str) or not target.strip() or len(target) > 512:
        raise ValueError("invalid target")
    raw = payload.get("png")
    if not isinstance(raw, str) or not raw:
        raise ValueError("expected base64 PNG")
    try:
        png = base64.b64decode(raw, validate=True)
        with Image.open(BytesIO(png), formats=["PNG"]) as im:
            w, h = im.size
            if min(w, h) < 32 or w * h > 16777216 or im.is_animated:
                raise ValueError("invalid frame")
            im.verify()
    except (ValueError, SyntaxError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid PNG") from exc
    return raw, w, h, target.strip(), row, payload.get("verify", False)


def ask(raw, prompt, grammar, limit):
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + raw}},
        {"type": "text", "text": prompt},
    ]
    data = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "grammar": grammar,
        "max_tokens": limit,
        "cache_prompt": True,
    }
    req = Request(
        BACKEND + "/v1/chat/completions",
        json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=45) as f:
        answer = json.load(f)
    c = answer["choices"][0]
    if c["finish_reason"] != "stop":
        raise ValueError("incomplete response")
    return c["message"]["content"], answer.get("timings", {}).get("cache_n")


def locate(raw, target):
    text = (
        "Locate: "
        + target
        + '. Output only JSON {"point_2d":[x,y]} with coordinates normalized to 0-1000.'
    )
    content, cache = ask(raw, text, GRAMMAR, 36)
    return parse_point(content), cache


def propose(raw, w, h, target, row, verify):
    start = time.monotonic()
    p, cache = locate(raw, target)
    result = {
        "requires_review": True,
        "width": w,
        "height": h,
        "cache_n": cache,
        "visible": None,
    }
    if p and verify:
        prompt = (
            "Is this exact UI element visible in the screenshot: "
            + target
            + "? Verify the exact text, row identifier and icon. A different row does not count. Answer only yes or no."
        )
        text, _ = ask(raw, prompt, 'root ::= "yes" | "no"', 5)
        result["visible"] = text.strip() == "yes"
        if not result["visible"]:
            p = None
    if row and p:
        label, _ = locate(raw, "the text " + json.dumps(row, ensure_ascii=False))
        result.update(control_point=p, label_point=label)
        p = [p[0], label[1]] if label else None
    if p:
        result["raw_point_2d"] = p
        p, result["refinement"] = refine(
            raw,
            target,
            p,
            lambda name: locate(
                raw, "the text " + json.dumps(name, ensure_ascii=False)
            )[0],
        )
    xy = [min(w - 1, p[0] * w / 1000), min(h - 1, p[1] * h / 1000)] if p else None
    return dict(
        result, point_2d=p, xy=xy, ms=round(1000 * (time.monotonic() - start), 1)
    )
