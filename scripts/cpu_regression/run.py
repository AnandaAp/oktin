"""Paired Linux CPU benchmarks, using only the Python standard library."""

import argparse
import hashlib
import json
import math
import os
import random
import signal
import statistics
import subprocess as sp
import tempfile
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Worker protocol codes. Fixture names count characters, not tokens.
CASES = {
    "mv": 1,
    "mm": 64,
    "short": 40,
    "medium": 1500,
    "long": 3000,
    "very_long": 6524,
    "warm": 0,
}


def output_count(case):
    return 64 if case == "short" else 16


def workload(case):
    code = CASES[case]
    if case in ("mv", "mm"):
        return {"batch_vectors": code}
    fixture = f"{code or CASES['medium']}.ids"
    tokens = (HERE / fixture).read_text(encoding="ascii").split()
    if not tokens or any(not t.isdecimal() or int(t) >= 2**32 for t in tokens):
        raise ValueError(f"invalid token IDs in {fixture}")
    return {
        "fixture": fixture,
        "prompt_tokens": len(tokens),
        "cached_tokens": len(tokens) - 1 if case == "warm" else 0,
        "generated_tokens": output_count(case),
    }


def case_label(case, spec):
    if "batch_vectors" in spec:
        return f"{case} (batch size {spec['batch_vectors']})"
    return (
        f"{case} ({spec['prompt_tokens']} prompt tokens, "
        f"{spec['cached_tokens']} cached, {spec['generated_tokens']} generated)"
    )


def schedule(n, seed):
    if n < 12 or n % 2:
        raise ValueError("need an even number of pairs >= 12")
    orders = ["AB", "BA"] * (n // 2)
    random.Random(seed).shuffle(orders)
    return orders


def summarize(pairs, threshold, metrics):
    # Exact two-sided sign interval for the median, Bonferroni across metrics.
    ratios = sorted(b / a for a, b in pairs)
    n = len(ratios)
    if n < 12 or n % 2 or metrics < 1:
        raise ValueError("invalid paired sample size or metric count")
    tail = 0
    for i in range(n):
        tail += math.comb(n, i)
        if 40 * metrics * tail > 2**n:
            break
    if not i:
        raise ValueError("too few pairs for simultaneous intervals")
    lo, hi = ratios[i - 1], ratios[-i]
    return {
        "base_ms": statistics.median(a for a, b in pairs),
        "candidate_ms": statistics.median(b for a, b in pairs),
        "ratio": statistics.median(ratios),
        "interval": [lo, hi],
        "verdict": "regression"
        if lo > 1 + threshold
        else "within_budget"
        if hi <= 1 + threshold
        else "inconclusive",
    }


def decode(line, case):
    code, payload = line.split("REG ", 1)[1].split(" ", 1)
    times, values = payload.split("] ", 1)
    times = json.loads(times + "]")
    values = json.loads(values)
    n = CASES[case]
    kernel = n in (1, 64)
    count = 1 if kernel else output_count(case)
    if (
        int(code) != n
        or len(times) != count
        or len(values) != (896 * n if kernel else count)
        or any(type(t) != int or t <= last for last, t in zip([0] + times, times))
        or any(type(v) != int or not 0 <= v < 2**32 for v in values)
    ):
        raise ValueError(f"invalid trace for {case}")
    if kernel:
        return {"matmul": times[0] / (512 // n) / 1e6}, values
    return {
        "ttft": times[0] / 1e6,
        "decode": (times[-1] - times[0]) / (count - 1) / 1e6,
    }, values


def measure(worker, case, reference):
    signal.alarm(600)
    try:
        print(CASES[case], file=worker.stdin, flush=True)
        for line in worker.stdout:
            if "REG " in line:
                metrics, values = decode(line, case)
                if reference.setdefault(case, values) != values:
                    raise ValueError(f"parity failure for {case}")
                return metrics
        raise RuntimeError(f"worker stopped during {case}")
    finally:
        signal.alarm(0)


def decode_setting(value, threads):
    if value == "main":
        return {}
    if threads < 2 or (
        value not in ("auto", "workload")
        and (
            not value.isascii() or not value.isdecimal() or not 0 < int(value) < threads
        )
    ):
        raise ValueError(
            "decode must be main, auto, workload or a positive width below --threads"
        )
    return {"OKTIN_DECODE_THREADS": value}


def collect(binaries, env, cases, orders, overrides=None):
    workloads = {case: workload(case) for case in cases}
    reference = {}
    rows = []
    with ExitStack() as stack:
        workers = {}
        for key, binary in binaries.items():
            p = stack.enter_context(
                sp.Popen(
                    [
                        binary,
                        "cpu_regression_worker",
                        "--nocapture",
                        "--test-threads=1",
                    ],
                    cwd=HERE,
                    env={**env, **(overrides or {}).get(key, {})},
                    stdin=sp.PIPE,
                    stdout=sp.PIPE,
                    text=True,
                )
            )
            stack.callback(p.kill)
            workers[key] = p
            for case in cases:
                measure(p, case, reference)
        for i, order in enumerate(orders):
            for case in cases[:: 1 if i % 2 == 0 else -1]:
                row = {k: measure(workers[k], case, reference) for k in order}
                rows.append(dict(pair=i, order=order, case=case, **workloads[case], **row))
            print(f"pair {i + 1}/{len(orders)}", flush=True)
    return rows, {
        k: hashlib.sha256(json.dumps(v).encode()).hexdigest()
        for k, v in reference.items()
    }


def report(rows, threshold):
    grouped = {}
    for row in rows:
        for metric, a in row["A"].items():
            by_order = grouped.setdefault(
                row["case"] + "." + metric, {"AB": [], "BA": []}
            )
            by_order[row["order"]].append((a, row["B"][metric]))
    results = {}
    for name, groups in grouped.items():
        if len(groups["AB"]) != len(groups["BA"]):
            raise ValueError("unbalanced execution order")
        result = summarize(groups["AB"] + groups["BA"], threshold, len(grouped))
        result["ratio_by_order"] = {
            order: statistics.median(b / a for a, b in pairs)
            for order, pairs in groups.items()
        }
        results[name] = result
    return results


def command(*args):
    return sp.check_output(args, cwd=ROOT, text=True).strip()


def timeout(signum, frame):
    raise TimeoutError("CPU benchmark worker timed out")


def machine():
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        os.uname().machine,
    )
    quota = Path("/sys/fs/cgroup/cpu.max")
    return {
        "cpu": cpu,
        "kernel": os.uname().release,
        "cpu_max": quota.read_text().strip() if quota.exists() else None,
    }


def main():
    signal.signal(signal.SIGALRM, timeout)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="upstream/dev")
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=133)
    parser.add_argument("--baseline-decode", default="main")
    parser.add_argument("--candidate-decode", default="main")
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = args.cases or (list(CASES) if args.model else ["mv", "mm"])
    if len(set(cases)) != len(cases) or (not args.model and set(cases) - {"mv", "mm"}):
        parser.error("use unique cases and supply --model for generation")
    cpus = sorted(os.sched_getaffinity(0))
    if not 1 <= args.threads <= len(cpus) or not 0 <= args.budget < 1:
        parser.error("invalid affinity size or budget")
    if args.output.exists():
        parser.error("output already exists")
    try:
        settings = {
            k: decode_setting(v, args.threads)
            for k, v in zip("AB", (args.baseline_decode, args.candidate_decode))
        }
        orders = schedule(args.pairs, args.seed)
    except ValueError as error:
        parser.error(str(error))
    if any(settings.values()) and not set(cases) - {"mv", "mm"}:
        parser.error("decode overrides require generation cases")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("OKTIN_") and k != "MODEL"
    }
    env["OKTIN_THREADS"] = str(args.threads)
    if args.model:
        env["MODEL"] = str(args.model.resolve(strict=True))
    revisions = {
        k: command(
            "git", "rev-parse", "--verify", "--end-of-options", rev + "^{commit}"
        )
        for k, rev in zip("AB", (args.baseline, args.candidate))
    }
    for key, rev in revisions.items():
        if (
            settings[key]
            and sp.run(
                [
                    "git",
                    "grep",
                    "-q",
                    "DecodeMode::Workload"
                    if settings[key].get("OKTIN_DECODE_THREADS") == "workload"
                    else "OKTIN_DECODE_THREADS",
                    rev,
                    "--",
                    "crates/oktin-core/src",
                ],
                cwd=ROOT,
                check=False,
            ).returncode
        ):
            parser.error(f"{key} lacks OKTIN_DECODE_THREADS support")
    workloads = {case: workload(case) for case in cases}
    cpus = cpus[: args.threads]
    with tempfile.TemporaryDirectory() as temp:
        binaries = {}
        for k, rev in revisions.items():
            if k == "B" and rev == revisions["A"]:
                binaries[k] = binaries["A"]
                continue
            binaries[k] = str(Path(temp) / k)
            sp.run(["sh", HERE / "build.sh", rev, binaries[k]], cwd=ROOT, check=True)
        os.sched_setaffinity(0, cpus)
        if set(cpus) != os.sched_getaffinity(0):
            raise RuntimeError("affinity changed")
        rows, hashes = collect(binaries, env, cases, orders, settings)
    summary = report(rows, args.budget)
    data = {
        "machine": machine(),
        "revisions": revisions,
        "model": env.get("MODEL"),
        "cpus": cpus,
        "rustc": command("rustc", "-Vv"),
        "seed": args.seed,
        "budget": args.budget,
        "worker_overrides": settings,
        "workloads": workloads,
        "output_sha256": hashes,
        "rows": rows,
        "summary": summary,
    }
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=2)
    for name, result in summary.items():
        case, metric = name.split(".")
        label = case_label(case, workloads[case])
        lo, hi = result["interval"]
        print(
            f"{label} {metric} {result['ratio'] - 1:+.2%} [{lo - 1:+.2%}, {hi - 1:+.2%}] {result['verdict']}"
        )
    return int(any(r["verdict"] == "regression" for r in summary.values()))


if __name__ == "__main__":
    raise SystemExit(main())
