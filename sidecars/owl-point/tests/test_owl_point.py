"""Exercise the same package as the CPU-only image without requiring a GPU."""

import json
import runpy
import sys
import unittest
from base64 import b64encode
from io import BytesIO
from unittest.mock import Mock, patch

from PIL import Image

from owl_point import point, server
from owl_point.point import next_click, parse_point


class Check(unittest.TestCase):
    def test_point(self):
        self.assertEqual(parse_point('{"point_2d":[0,1000]}'), [0, 1000])
        self.assertIsNone(parse_point('{"point_2d":null}'))
        for text in [
            "{}",
            "null",
            "[1,2]",
            '{"point_2d":[false,1]}',
            '{"point_2d":[1.5,2]}',
            '{"point_2d":[1,2,3]}',
            '{"point_2d":[-1,2]}',
            '{"point_2d":[1,1001]}',
            '{"point_2d":[1,2],"x":true}',
            '{"point_2d":[1,2],"point_2d":[3,4]}',
            '{"point_2d":[100,900]} invalid',
        ]:
            with self.assertRaises((ValueError, TypeError)):
                parse_point(text)

    def test_steps(self):
        self.assertEqual(next_click(["A", "A", "B"], ["A"]), "A")
        self.assertEqual(next_click(["A", "B"], ["A"]), "B")
        for done in (["X"], ["B"], ["A", "B"], "A"):
            with self.assertRaises((ValueError, TypeError)):
                next_click(["A", "B"], done)

    def test_request(self):
        from base64 import b64encode
        from io import BytesIO

        from PIL import Image

        request_point = point.request_point

        im = BytesIO()
        Image.new("RGB", (128, 96)).save(im, format="PNG")
        png = b64encode(im.getvalue()).decode()
        self.assertEqual(
            request_point({"png": png, "steps": ["a", "b"], "confirmed": ["a"]})[1:],
            (128, 96, "b", None, False),
        )
        for d in [
            {"target": "a", "verify": 1},
            {"target": ""},
            {"target": "a", "row": "b"},
            {"confirmed": ["a"], "steps": ["a"]},
            {"steps": "a", "confirmed": []},
        ]:
            with self.assertRaises(ValueError):
                request_point(dict(png=png, **d))
        with self.assertRaises(ValueError):
            request_point({"png": "bogus", "target": "ok"})

    def test_row_and_rejection(self):
        from unittest.mock import patch

        propose = point.propose

        with patch(
            "owl_point.point.ask",
            side_effect=[
                ('{"point_2d":[410,510]}', 0),
                ('{"point_2d":[90,475]}', 2082),
            ],
        ):
            q = propose("raw", 1000, 500, "checkbox in the row a", "a", False)
            self.assertEqual(q["xy"], [410, 237.5])
            self.assertTrue(q["requires_review"])
        with patch(
            "owl_point.point.ask",
            side_effect=[('{"point_2d":[42,18]}', 0), ("no", 2082)],
        ):
            q = propose("raw", 1000, 500, "missing", None, True)
            self.assertIsNone(q["xy"])
            self.assertIsNone(q["point_2d"])

    def test_bad_fields(self):
        for bad in [
            None,
            {"control": "x", "row": ""},
            {"target": "T"},
            {"steps": [""], "confirmed": []},
        ]:
            with self.assertRaises(ValueError):
                point.request_point(bad)
        self.assertEqual(
            point.request_point({"control": "gear", "row": "alpha", "png": png()})[3:5],
            ("gear in the row alpha", "alpha"),
        )
        with self.assertRaises(ValueError):
            point.request_point({"target": "gear", "png": png(12)})

    def test_backend(self):
        for finish in ["stop", "length"]:
            obj = {
                "choices": [
                    {
                        "message": {"content": '{"point_2d":[1000,0]}'},
                        "finish_reason": finish,
                    }
                ]
            }
            with patch.object(
                point, "urlopen", return_value=BytesIO(json.dumps(obj).encode())
            ) as post:
                if finish == "stop":
                    r = point.propose(png(), 128, 96, "T", None, False)
                    self.assertEqual(r["xy"], [127, 0])
                    self.assertTrue(r["requires_review"])
                    data = json.loads(post.call_args.args[0].data)
                    self.assertEqual(
                        data["messages"][0]["content"][0]["type"], "image_url"
                    )
                    self.assertTrue(data["cache_prompt"])
                else:
                    with self.assertRaises(ValueError):
                        point.locate(png(), "T")
        with patch.object(
            point, "ask", side_effect=[('{"point_2d":[20,30]}', 4), ("yes", 2082)]
        ):
            self.assertTrue(point.propose(png(), 128, 96, "T", None, True)["visible"])


def png(size=128):
    im = BytesIO()
    Image.new("RGB", (size, 96)).save(im, format="PNG")
    return b64encode(im.getvalue()).decode()


def exchange(path="/v1/point", method="POST", payload=None, ctype="application/json"):
    body = json.dumps(payload).encode() if payload is not None else b""
    req = (
        f"{method} {path} HTTP/1.0\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode()
    conn = Mock()
    conn.makefile.return_value = BytesIO(req + body)
    server.Handler(conn, ("127.0.0.1", 1), Mock())
    wire = b"".join(c.args[0] for c in conn.sendall.call_args_list)
    return int(wire.split()[1]), json.loads(wire.split(b"\r\n\r\n", 1)[1])


def test_http():
    assert exchange("/bad")[0] == 404
    assert exchange("/bad", "GET")[0] == 404
    assert exchange(ctype="text/plain")[0] == 415
    assert exchange()[0] == 413
    assert exchange(payload={})[0] == 400
    assert exchange(payload={"png": 123, "target": "OK"})[0] == 400
    with server.slot:
        assert exchange()[0] == 429
    for status, expected in [("ok", 200), ("stopped", 503)]:
        with patch.object(
            server,
            "urlopen",
            return_value=BytesIO(json.dumps({"status": status}).encode()),
        ):
            assert exchange("/health", "GET")[0] == expected
    data = {"png": png(), "target": "Settings"}
    with patch.object(server, "propose", side_effect=TimeoutError()):
        assert exchange(payload=data)[0] == 502
    with patch.object(server, "propose", return_value={"xy": [3, 8]}):
        assert exchange(payload=data) == (200, {"xy": [3, 8]})


def test_backend_configuration():
    with patch.dict(
        "os.environ",
        {"OWL_BACKEND": "http://127.0.0.1:8081/", "OWL_MODEL": "local-vision"},
    ):
        backend, model = point.configuration()
        assert (backend, model) == ("http://127.0.0.1:8081", "local-vision")


def test_entrypoint():
    with patch("http.server.ThreadingHTTPServer") as host, patch.dict(sys.modules):
        sys.modules.pop("owl_point.server")
        runpy.run_module("owl_point.server", run_name="__main__")
        host.return_value.serve_forever.assert_called_once()
