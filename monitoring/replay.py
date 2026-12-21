import csv
import json
import time
from bisect import bisect_right
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

RUN = Path(__file__).resolve().parents[1] / "results/fleet/20261216t040839z-fleet"
GAUGES = ("vllm:num_requests_waiting", "vllm:kv_cache_usage_perc", "vllm:num_requests_running")
DURATION = 180
LOOP_GAP = 5


def load():
    traces = {}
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
                samples.append("".join(f"{key}{{{labels}}} {float(row[key])}\n"
                                       for key in GAUGES if row[key]))
    return traces


def render(traces, elapsed):
    lines = []
    for times, samples in traces.values():
        index = bisect_right(times, elapsed) - 1
        if index >= 0 and elapsed < DURATION:
            lines.append(samples[index])
    return "".join(lines).encode()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            return self.send_error(404)
        body = render(recording, (time.monotonic() - start) % (DURATION + LOOP_GAP))
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    recording = load()
    start = time.monotonic()
    HTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
