import csv
import gzip
import json
import sys
import time
from bisect import bisect_right
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "profiling"))
from fleet_metrics import WINDOW, render_client

RUN = ROOT / "results/fleet/20261216t040839z-fleet"
VALIDATION = ROOT / "results/fleet/20261218t231605z-fleet/summary_strict.csv"
GAUGES = ("vllm:num_requests_waiting", "vllm:kv_cache_usage_perc", "vllm:num_requests_running")
DURATION = 180
LOOP_GAP = 5


def load():
    traces = {}
    initial_preemptions = {}
    for policy in ("prefix", "lp_p2c"):
        stem = f"r95.22_{policy}"
        meta = json.loads((RUN / f"{stem}_meta.json").read_text())
        pools = dict(item.split(":") for item in meta["backends"])
        with (RUN / f"{stem}_metrics.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                elapsed = float(row["t"]) - meta["t0_epoch"]
                if elapsed >= DURATION:
                    continue
                backend = row["backend"]
                labels = f'policy="{policy}",gpu="{pools[backend]}",backend="{int(backend)}"'
                times, samples = traces.setdefault(labels, ([], []))
                times.append(elapsed)
                point = "".join(f"{key}{{{labels}}} {float(row[key])}\n"
                                for key in GAUGES if row[key])
                if row["vllm:num_preemptions_total"]:
                    count = float(row["vllm:num_preemptions_total"])
                    delta = count - initial_preemptions.setdefault(labels, count)
                    point += f"vllm:num_preemptions_total{{{labels}}} {delta}\n"
                samples.append(point)
    return traces


def render(traces, elapsed):
    lines = []
    for times, samples in traces.values():
        index = bisect_right(times, elapsed) - 1
        if index >= 0 and elapsed < DURATION:
            lines.append(samples[index])
    return "".join(lines).encode()


def load_clients():
    clients = {}
    for policy in ("prefix", "lp_p2c"):
        stem = f"r95.22_{policy}"
        start = json.loads((RUN / f"{stem}_meta.json").read_text())["t0_epoch"]
        routes, completions = [], []
        with gzip.open(RUN / f"{stem}.csv.gz", "rt") as file:
            for row in csv.DictReader(file):
                at = float(row["start_ts"]) - start
                bucket = int(row["in_len"])
                routes.append((at, bucket, row["gpu_type"]))
                if row["ok"] == "1":
                    completions.append((at + float(row["e2e_s"]), bucket,
                                        float(row["ttft_s"]), float(row["tpot_s"])))
        clients[policy] = sorted(routes), sorted(completions)
    return clients


def render_clients(clients, elapsed):
    if elapsed >= DURATION:
        return b""

    def window(rows):
        lo = bisect_right(rows, elapsed - WINDOW, key=lambda row: row[0])
        hi = bisect_right(rows, elapsed, key=lambda row: row[0])
        return rows[lo:hi]

    return "".join(render_client(policy, elapsed, window(routes), window(done))
                   for policy, (routes, done) in clients.items()).encode()


def evidence():
    with VALIDATION.open() as file:
        return "".join(
            f'heteroserve_recorded_b4_ttft_seconds{{policy="{row["policy"]}",seed="{int(row["seed"])}"}} '
            f'{float(row["p95ttft_3072"])}\n'
            for row in csv.DictReader(file) if row["rate"] == "68.48"
        ).encode()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        elapsed = (time.monotonic() - start) % (DURATION + LOOP_GAP)
        if self.path == "/metrics":
            body = render(recording, elapsed)
        elif self.path == "/client":
            body = render_clients(clients, elapsed) + reference
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    recording = load()
    clients = load_clients()
    reference = evidence()
    start = time.monotonic()
    HTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
