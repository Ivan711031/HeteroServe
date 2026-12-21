import unittest
from unittest.mock import patch

from replay import DURATION, GAUGES, evidence, load, load_clients, render, render_clients
from fleet_metrics import ClientMetrics, WINDOW, private_address


class RecordingTest(unittest.TestCase):
    def test_real_comparison(self):
        traces = load()
        self.assertEqual(len(traces), 18)
        self.assertEqual(render(traces, 0), b"")
        self.assertEqual(render(traces, DURATION), b"")
        for metric in (*GAUGES, "vllm:num_preemptions_total"):
            self.assertEqual(render(traces, 1).count(metric.encode()), 18)
        self.assertIn(b'vllm:num_requests_waiting{policy="prefix",gpu="rtx5060",backend="2"} 115.0',
                      render(traces, 163))
        self.assertIn(b'vllm:num_requests_waiting{policy="lp_p2c",gpu="rtx5060",backend="1"} 2.0',
                      render(traces, 131))
        for labels, (times, samples) in traces.items():
            self.assertEqual(times, sorted(times))
            if "" in samples:
                self.assertNotIn(labels.encode(), render(traces, times[samples.index("")]))

    def test_recorded_client(self):
        clients = load_clients()
        self.assertEqual([len(rows) for rows in clients["prefix"]], [17135, 13158])
        self.assertEqual([len(rows) for rows in clients["lp_p2c"]], [17135, 17135])
        self.assertEqual(render_clients(clients, 0), b"")
        self.assertEqual(render_clients(clients, DURATION), b"")
        data = render_clients(clients, 120)
        self.assertIn(b'heteroserve_dispatched_per_second{policy="prefix"} 95.1\n', data)
        self.assertIn(b'heteroserve_share_4090{policy="lp_p2c",bucket="3072"} 1\n', data)
        self.assertNotIn(b"recorded_b4", data)
        self.assertEqual(len(evidence().splitlines()), 6)
        self.assertIn(b'{policy="lp_p2c",seed="2"} 0.482\n', evidence())
        self.assertIn(b'{policy="prefix",seed="0"} 4.0059\n', evidence())


class ClientTest(unittest.TestCase):
    @patch("fleet_metrics.time.perf_counter")
    def test_window(self, clock):
        metrics = ClientMetrics("lp")
        self.assertEqual(metrics.snapshot(), "")
        metrics.started = 0
        clock.return_value = 1
        metrics.record(metrics.routes, 256, "rtx4090")
        metrics.record(metrics.routes, 256, "rtx5060")
        metrics.record(metrics.completions, 256, 0.5, 0.05)
        metrics.record(metrics.completions, 256, 0.6, 0.05)
        clock.return_value = 2
        data = metrics.snapshot()
        self.assertIn('heteroserve_slo_met_per_second{policy="lp"} 0.5\n', data)
        self.assertIn('heteroserve_share_4090{policy="lp",bucket="256"} 0.5\n', data)
        self.assertIn('heteroserve_ttft_p95_seconds{policy="lp",bucket="256"} 0.595\n', data)
        clock.return_value = 1 + WINDOW
        data = metrics.snapshot()
        self.assertIn('heteroserve_completed_per_second{policy="lp"} 0\n', data)
        self.assertNotIn("bucket", data)

    def test_bind_address(self):
        self.assertEqual(private_address("127.0.0.1"), "127.0.0.1")
        for invalid in ("0.0.0.0", str(2 ** 32), "localhost", "127.0.0.1;exit"):
            with self.assertRaises(ValueError):
                private_address(invalid)


if __name__ == "__main__":
    unittest.main()
