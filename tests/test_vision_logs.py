import io
import unittest

from vision_logs import summarize


class VisionLogs(unittest.TestCase):
    def test_timestamped_errors_never_include_raw_input(self):
        lines = (
            b'2026-01-02T12:34:56.123Z "POST /SECRET HTTP/1.1" 400 maximum context length PRIVATE\n'
            b'2026-01-02T12:34:56Z {"status_code":400,"message":"SECRET too many pixels"}\n'
            b"2026-01-02T12:34:57Z HTTP 422 too many images\n"
            b"2026-01-02T12:35:01Z status=413 client intended to send too large body\n"
        )
        counts = summarize(io.BytesIO(lines))
        self.assertEqual(counts["2026-01-02T12:34:56Z", "HTTP 400"], 2)
        self.assertEqual(
            set(label for _, label in counts),
            {
                "HTTP 400",
                "HTTP 422",
                "HTTP 413",
                "context length",
                "image dimensions",
                "image count",
                "request size",
            },
        )

    def test_podman_time_offsets_match_utc_chat_time(self):
        lines = b"2026-12-19T02:39:00.304240000-07:00 HTTP 400\n2026-12-19T09:39:00Z HTTP 400\n"
        self.assertEqual(
            summarize(io.BytesIO(lines)), {("2026-12-19T09:39:00Z", "HTTP 400"): 2}
        )

    def test_skip_long_payloads_and_unrelated_traffic(self):
        lines = (
            b'HTTP/1.1" 200 private data 400\n'
            + b"x" * 150000
            + b"HTTP 422\npermission denied\n"
        )
        self.assertEqual(
            summarize(io.BytesIO(lines)), {("time unavailable", "log access failed"): 1}
        )
