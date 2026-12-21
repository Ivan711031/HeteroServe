import ipaddress
import statistics
import time
from collections import Counter, defaultdict, deque

WINDOW = 30


def private_address(value):
    address = ipaddress.IPv4Address(value)
    if not address.is_private or address.is_unspecified or address.is_link_local or address.is_reserved:
        raise ValueError("Use a loopback or private IPv4 address")
    return str(address)


def render_client(policy, elapsed, routes, completions):
    if elapsed <= 0:
        return ""
    seconds = min(WINDOW, elapsed)
    lines = []

    def emit(metric, value, labels=""):
        lines.append(f'heteroserve_{metric}{{policy="{policy}"{labels}}} {value:g}\n')

    sent = Counter((bucket, gpu) for _, bucket, gpu in routes)
    emit("dispatched_per_second", len(routes) / seconds)
    for bucket in sorted({b for b, _ in sent}):
        total = sum(n for (b, _), n in sent.items() if b == bucket)
        emit("share_4090", sent[bucket, "rtx4090"] / total, f',bucket="{bucket}"')

    samples = defaultdict(list)
    good = 0
    for _, bucket, ttft, tpot in completions:
        samples["ttft", bucket].append(ttft)
        samples["tpot", bucket].append(tpot)
        good += ttft <= 0.5 and tpot <= 0.05
    emit("completed_per_second", len(completions) / seconds)
    emit("slo_met_per_second", good / seconds)
    for (metric, bucket), values in samples.items():
        p95 = statistics.quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else values[0]
        emit(f"{metric}_p95_seconds", p95, f',bucket="{bucket}"')
    return "".join(lines)


class ClientMetrics:
    def __init__(self, policy):
        self.policy = policy
        self.routes = deque()
        self.completions = deque()
        self.started = None

    @staticmethod
    def record(queue, *data):
        now = time.perf_counter()
        queue.append((now, *data))
        while queue[0][0] <= now - WINDOW:
            queue.popleft()

    def snapshot(self):
        if self.started is None:
            return ""
        now = time.perf_counter()
        for queue in (self.routes, self.completions):
            while queue and queue[0][0] <= now - WINDOW:
                queue.popleft()
        return render_client(self.policy, now - self.started, self.routes, self.completions)

    async def serve(self, host, stack):
        from aiohttp import web

        async def metrics(request):
            return web.Response(body=self.snapshot().encode(),
                                headers={"Content-Type": "text/plain; version=0.0.4"})

        app = web.Application()
        app.router.add_get("/metrics", metrics)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        stack.push_async_callback(runner.cleanup)
        await web.TCPSite(runner, host, 9408).start()
