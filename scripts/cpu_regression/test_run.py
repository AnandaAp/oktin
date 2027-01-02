import io
import json
import unittest
from types import SimpleNamespace

import run


def trace(times, ids):
    return f"test worker ... REG 1500 {json.dumps(times)} {json.dumps(ids)}\n"


class RegressionTests(unittest.TestCase):
    def test_balanced(self):
        orders = run.schedule(12, 133)
        self.assertEqual(orders, run.schedule(12, 133))
        self.assertEqual(sorted(orders), ["AB"] * 6 + ["BA"] * 6)
        for n in [0, 10, 13]:
            with self.assertRaises(ValueError):
                run.schedule(n, 133)

    def test_order_statistics(self):
        pairs = [(1, i) for i in range(1, 13)]
        self.assertEqual(run.summarize(pairs, 0.05, 1)["interval"], [3, 10])
        self.assertEqual(run.summarize(pairs, 0.05, 12)["interval"], [1, 12])

    def test_gate(self):
        for times, expected in [
            ([105] * 12, "within_budget"),
            ([106] * 12, "regression"),
            ([100] * 6 + [110] * 6, "inconclusive"),
            ([100] * 11 + [500], "within_budget"),
        ]:
            pairs = [(100, x) for x in times]
            self.assertEqual(run.summarize(pairs, 0.05, 1)["verdict"], expected)

    def test_paired_ratio(self):
        pairs = [(1, 2), (3, 3), (10, 20)] * 4
        self.assertEqual(run.summarize(pairs, 0.05, 1)["ratio"], 2)

    def test_decode_interval(self):
        times = [10_000_000 + 2_000_000 * i for i in range(16)]
        metrics, _ = run.decode(trace(times, [3] * 16), "medium")
        self.assertEqual(metrics, {"ttft": 10, "decode": 2})

    def test_kernel(self):
        metrics, _ = run.decode("REG 1 [512000000] " + json.dumps([1] * 896), "mv")
        self.assertEqual(metrics, {"matmul": 1})

    def test_malformed(self):
        for line in [
            trace([1] * 16, [1] * 16),
            trace(list(range(1, 17)), [1]),
            "REG 40 [1] [1]",
            "REG 1 [1] []",
        ]:
            with self.assertRaises(ValueError):
                run.decode(line, "medium")

    def test_parity_and_exit(self):
        ref = {}

        def check(ids):
            worker = SimpleNamespace(
                stdin=io.StringIO(),
                stdout=io.StringIO(trace(list(range(1, 17)), ids) if ids else ""),
            )
            run.measure(worker, "medium", ref)

        check([3] * 16)
        with self.assertRaisesRegex(ValueError, "parity"):
            check([3] * 15 + [4])
        with self.assertRaises(RuntimeError):
            check([])

    def test_fixtures(self):
        for size, count in [(40, 9), (1500, 222), (3000, 444), (6524, 963)]:
            ids = (run.HERE / f"{size}.ids").read_text().split()
            self.assertEqual(len(ids), count)
            self.assertTrue(all(0 <= int(x) < 151000 for x in ids))

    def test_workload_labels(self):
        for case, count in [("short", 9), ("medium", 222), ("long", 444),
                            ("very_long", 963), ("warm", 222)]:
            spec = run.workload(case)
            self.assertEqual(spec["prompt_tokens"], count)
            self.assertEqual(spec["cached_tokens"], 221 if case == "warm" else 0)
            self.assertEqual(spec["generated_tokens"], 64 if case == "short" else 16)
            self.assertIn(f"{count} prompt tokens", run.case_label(case, spec))
        self.assertEqual(run.workload("warm")["fixture"], "1500.ids")
        for case, batch in [("mv", 1), ("mm", 64)]:
            self.assertEqual(run.workload(case), {"batch_vectors": batch})

    def test_labels_follow_fixture_contents(self):
        from unittest.mock import patch

        with patch("pathlib.Path.read_text", return_value="5 9 42"):
            self.assertEqual(run.workload("warm")["cached_tokens"], 2)
        for bad in ["", "4 -2", "4294967296"]:
            with patch("pathlib.Path.read_text", return_value=bad):
                with self.assertRaises(ValueError):
                    run.workload("short")

    def test_worker_pairing(self):
        import sys
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "shared"
            worker.write_text(
                f"#!{sys.executable}\n"
                "import os, sys\n"
                "width = os.getenv('OKTIN_DECODE_THREADS')\n"
                "duration = {None: 512000000, 'auto': 640000000}[width]\n"
                "for line in sys.stdin:\n"
                "    print('REG', int(line), [duration], [1]*896, flush=True)\n"
            )
            worker.chmod(0o700)
            orders = run.schedule(12, 133)
            rows, hashes = run.collect(
                dict.fromkeys("AB", worker),
                {},
                ["mv"],
                orders,
                {"B": run.decode_setting("auto", 4)},
            )
        self.assertEqual([r["order"] for r in rows], orders)
        self.assertTrue(all(r["batch_vectors"] == 1 for r in rows))
        self.assertEqual(set(hashes), {"mv"})
        result = run.report(rows, 0.05)["mv.matmul"]
        self.assertEqual(result["base_ms"], 1)
        self.assertEqual(result["candidate_ms"], 1.25)
        self.assertEqual(result["verdict"], "regression")

    def test_decode_setting(self):
        self.assertEqual(run.decode_setting("main", 1), {})
        for value in ("auto", "workload", "2"):
            self.assertEqual(
                run.decode_setting(value, 4), {"OKTIN_DECODE_THREADS": value}
            )
        for value in ("0", "4", "5", "-1", "abc", " 2", "٢"):
            with self.assertRaises(ValueError):
                run.decode_setting(value, 4)
        with self.assertRaises(ValueError):
            run.decode_setting("auto", 1)

    def test_order_diagnostics(self):
        rows = [
            {
                "case": "short",
                "order": order,
                "A": {"decode": 2},
                "B": {"decode": 1 if order == "AB" else 3},
            }
            for order in run.schedule(12, 133)
        ]
        result = run.report(rows, 0.05)["short.decode"]
        self.assertEqual(result["ratio_by_order"], {"AB": 0.5, "BA": 1.5})
        self.assertEqual(result["verdict"], "inconclusive")
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            run.report(rows[1:], 0.05)
