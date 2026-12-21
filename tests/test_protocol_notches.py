"""Notch contracts runnable offline with unittest and collectable by pytest."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy import signal

from imindbench.preprocessors.time_domain_filter_preprocessor import (
    TimeDomainFilterPreprocessor,
)


def make_filter(**kwargs):
    return TimeDomainFilterPreprocessor(
        OmegaConf.create({"sampling_rate": 1000, "notch_q": 30, **kwargs})
    )


class NotchContractTests(unittest.TestCase):
    def test_default_matches_historical_filter_output(self):
        x = np.random.default_rng(42).normal(size=(2, 6000)).astype(np.float32)
        expected = x
        for freq in (60, 120, 180, 240, 300, 360):
            b, a = signal.iirnotch(freq / 500, 30)
            expected = signal.lfilter(b, a, expected, axis=-1)
        np.testing.assert_array_equal(
            make_filter().filter_array(x), expected.astype(np.float32)
        )

    def test_invalid_frequency_container(self):
        for value in ("50,100", 50, None, {"frequency": 50}):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(TypeError, "notch_freqs"),
            ):
                make_filter(notch_freqs=value)

    def test_invalid_frequency_values(self):
        for value in ([True], ["50"], [0], [-1], [np.nan], [np.inf], [50, 50]):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "notch_freqs"),
            ):
                make_filter(notch_freqs=value)

    def test_invalid_sampling_rate(self):
        for rate in (0, -1, np.nan, np.inf):
            with (
                self.subTest(rate=rate),
                self.assertRaisesRegex(ValueError, "sampling_rate"),
            ):
                make_filter(sampling_rate=rate)

    def test_nyquist_policy_and_empty_list(self):
        filt = make_filter(sampling_rate=500, notch_freqs=[50, 250, 300])
        self.assertEqual(filt.resolved_notch_freqs, (50,))
        self.assertEqual(filt.filter_identity["resolved_notch_freqs"], [50])
        self.assertEqual(make_filter(notch_freqs=[]).resolved_notch_freqs, ())
        with self.assertRaisesRegex(ValueError, "below Nyquist"):
            make_filter(notch_freqs=[500, 600])

    def test_changed_frequency_cache_separation(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            cfg = {"filter_cache_enabled": True, "filter_cache_dir": cache_dir}
            old = make_filter(**cfg)
            new = make_filter(notch_freqs=[50, 100, 150, 200, 250], **cfg)
            x = np.zeros((1, 2000), dtype=np.float32)
            self.assertNotEqual(old._filter_cache_path(x), new._filter_cache_path(x))
            expected = new.filter_array(x)
            actual = new.transform_samples([{"x": x}])[0]["x"]
            np.testing.assert_array_equal(actual, expected)
            self.assertTrue(any(Path(cache_dir).rglob("*.npy")))
            np.testing.assert_array_equal(
                new.transform_samples([{"x": x}])[0]["x"], expected
            )

    def test_attenuates_selected_line_and_preserves_other_line(self):
        rate = 1000
        t = np.arange(rate * 12) / rate
        x = (np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 60 * t))[None, :]
        y = make_filter(notch_freqs=[50]).filter_array(x.astype(np.float32))[0, 4000:]
        t = t[4000:]
        amplitude_50 = abs(2 * np.mean(y * np.exp(-2j * np.pi * 50 * t)))
        amplitude_60 = abs(2 * np.mean(y * np.exp(-2j * np.pi * 60 * t)))
        self.assertLess(amplitude_50, 0.02)
        self.assertGreater(amplitude_60, 0.95)


if __name__ == "__main__":
    unittest.main()
