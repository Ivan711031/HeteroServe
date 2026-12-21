import unittest

from replay import DURATION, load, render


class RecordingTest(unittest.TestCase):
    def test_real_comparison(self):
        traces = load()
        self.assertEqual(len(traces), 18)
        self.assertEqual(render(traces, 0), b"")
        self.assertEqual(render(traces, DURATION), b"")
        self.assertEqual(len(render(traces, 1).splitlines()), 18 * 3)
        self.assertIn(b'vllm:num_requests_waiting{policy="prefix",gpu="rtx5060",backend="2"} 115.0',
                      render(traces, 163))
        self.assertIn(b'vllm:num_requests_waiting{policy="lp_p2c",gpu="rtx5060",backend="1"} 2.0',
                      render(traces, 131))
        for labels, (times, samples) in traces.items():
            self.assertEqual(times, sorted(times))
            if "" in samples:
                self.assertNotIn(labels.encode(), render(traces, times[samples.index("")]))


if __name__ == "__main__":
    unittest.main()
