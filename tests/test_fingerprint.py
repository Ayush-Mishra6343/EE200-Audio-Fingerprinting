"""Tests for fingerprint.py. They use made-up tone sequences, never real songs.

Run from the repository root:  python -m unittest discover tests -v
"""

import os
import sys
import tempfile
import time
import unittest
from unittest import mock

import librosa
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fingerprint as fp  # noqa: E402

SR = fp.ANALYSIS_SR


def synthetic_song(seed, seconds=20.0, sr=SR):
    """A made-up "song": a random melody of short plucked tones with one overtone, over quiet noise."""
    rng = np.random.default_rng(seed)
    total = int(seconds * sr)
    y = 0.003 * rng.standard_normal(total)
    pos = 0
    while pos < total:
        n = min(int(rng.uniform(0.08, 0.3) * sr), total - pos)
        t = np.arange(n) / sr
        tones = rng.uniform(150, 4000, size=rng.integers(1, 4))
        note = sum(np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t) for f in tones)
        y[pos:pos + n] += 0.2 * np.exp(-t * rng.uniform(3, 12)) * note
        pos += n
    return (0.8 * y / np.abs(y).max()).astype(np.float32)


class MatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.songs = {f"Song {name}": synthetic_song(seed) for name, seed in (("A", 1), ("B", 2), ("C", 3))}
        cls.index = fp.FingerprintIndex()
        for title, audio in cls.songs.items():
            cls.index.add_song(title, audio, SR)
        # A 5 s clip of song B that starts exactly 600 frames (6.4 s) in.
        cls.start_frame = 600
        start = cls.start_frame * fp.HOP
        cls.clip = cls.songs["Song B"][start:start + 5 * SR]

    def test_clip_is_found_at_the_right_place(self):
        match = self.index.identify(self.clip, SR)
        self.assertEqual(match.title, "Song B")
        self.assertTrue(match.accepted)
        self.assertEqual(match.offset_frames, self.start_frame)
        self.assertAlmostEqual(match.offset_seconds, 6.4)
        self.assertGreater(match.score, 5 * match.runner_up_score)

    def test_clips_at_other_sample_rates_still_match(self):
        for rate in (44_100, 22_050):
            with self.subTest(rate=rate):
                resampled = librosa.resample(self.clip, orig_sr=SR, target_sr=rate)
                match = self.index.identify(resampled, rate)
                self.assertEqual(match.title, "Song B")
                self.assertTrue(match.accepted)
                self.assertLessEqual(abs(match.offset_frames - self.start_frame), 1)

    def test_songs_at_another_rate_are_indexed_on_the_same_grid(self):
        index = fp.FingerprintIndex()
        index.add_song("Song B at 44.1 kHz", librosa.resample(self.songs["Song B"], orig_sr=SR, target_sr=44_100), 44_100)
        match = index.identify(self.clip, SR)
        self.assertEqual(match.title, "Song B at 44.1 kHz")
        self.assertTrue(match.accepted)

    def test_unknown_audio_is_rejected(self):
        rng = np.random.default_rng(0)
        unknown = {"another song": synthetic_song(99, seconds=5),
                   "white noise": (0.1 * rng.standard_normal(5 * SR)).astype(np.float32)}
        for name, audio in unknown.items():
            with self.subTest(name):
                self.assertFalse(self.index.identify(audio, SR).accepted)

    def test_silence_gives_no_match(self):
        match = self.index.identify(np.zeros(3 * SR, dtype=np.float32), SR)
        self.assertIsNone(match.title)
        self.assertEqual(match.score, 0)
        self.assertFalse(match.accepted)

    def test_each_stage_runs_once_and_is_timed(self):
        with mock.patch.object(fp, "find_peaks", wraps=fp.find_peaks) as peaks, \
                mock.patch.object(fp, "spectrogram_db", wraps=fp.spectrogram_db) as spec:
            began = time.perf_counter()
            match = self.index.identify(self.clip, SR)
            wall_ms = (time.perf_counter() - began) * 1000
        self.assertEqual(peaks.call_count, 1)
        self.assertEqual(spec.call_count, 1)
        self.assertEqual(set(match.timings_ms), {"resample", "spectrogram", "peaks", "hashing", "lookup", "scoring"})
        self.assertTrue(all(ms >= 0 for ms in match.timings_ms.values()))
        self.assertLessEqual(sum(match.timings_ms.values()), wall_ms)

    def test_save_and_load_keep_the_library(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "library.pkl")
            self.index.save(path)
            loaded = fp.FingerprintIndex.load(path)
        self.assertEqual(loaded.titles, self.index.titles)
        self.assertEqual(loaded.hash_counts(), self.index.hash_counts())
        self.assertEqual(loaded.identify(self.clip, SR).offset_frames, self.start_frame)

    def test_duplicate_titles_are_refused(self):
        with self.assertRaises(ValueError):
            self.index.add_song("Song A", self.songs["Song A"], SR)


class BuildingBlockTests(unittest.TestCase):
    def test_song_titles_keep_dots_and_apostrophes(self):
        cases = {
            "Sgt. Pepper_s Lonely Hearts Club Band.mp3": "Sgt. Pepper's Lonely Hearts Club Band",
            "Back In The U.S.S.R..mp3": "Back In The U.S.S.R.",
            "songs/Don_t Stop Me Now.mp3": "Don't Stop Me Now",
            "I_ll Follow The Sun.mp3": "I'll Follow The Sun",
            "my_song_2.wav": "my_song_2",
        }
        for filename, title in cases.items():
            with self.subTest(filename):
                self.assertEqual(fp.song_title(filename), title)

    def test_pairs_use_fan_out_and_time_gap(self):
        hashes = fp.pair_hashes(np.array([0, 1, 2, 50]), np.array([10, 20, 30, 40]))
        # Peak 4 is more than MAX_DT frames after the others, so it pairs with nothing.
        self.assertEqual(sorted(map(tuple, hashes.tolist())), [(10, 20, 1, 0), (10, 30, 2, 0), (20, 30, 1, 1)])

    def test_score_counts_hashes_that_agree_on_one_offset(self):
        self.assertEqual(fp.best_offset(np.array([5, 5, 6])), (2, 5))
        self.assertEqual(fp.best_offset(np.array([7])), (1, 7))

    def test_libraries_built_with_other_settings_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "old.pkl")
            with open(path, "wb") as fh:  # the old format: no settings recorded
                import pickle
                pickle.dump({"database": {}, "song_constellations": {}}, fh)
            with self.assertRaises(ValueError):
                fp.FingerprintIndex.load(path)


class ShippedLibraryTests(unittest.TestCase):
    PATH = os.path.join(os.path.dirname(__file__), "..", "database_cache.pkl")

    @unittest.skipUnless(os.path.exists(PATH), "database_cache.pkl not present")
    def test_shipped_library_uses_current_settings_and_full_titles(self):
        index = fp.FingerprintIndex.load(self.PATH)
        self.assertEqual(len(index.titles), 50)
        for title in ("Sgt. Pepper's Lonely Hearts Club Band", "Back In The U.S.S.R.", "Don't Stop Me Now"):
            self.assertIn(title, index.titles)


if __name__ == "__main__":
    unittest.main()
