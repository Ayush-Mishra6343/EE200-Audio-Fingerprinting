"""Audio fingerprinting core: turn audio into landmark hashes and match a clip against a song library.

How it works (the idea behind Shazam), in four steps:
1. Resample every clip to one analysis rate, so all audio lands on the same time-frequency grid.
2. Take a spectrogram and keep only its loudest local peaks: the "constellation".
3. Pair each peak with the next few peaks. Each pair becomes a hash (f1, f2, dt), stored with the
   frame of its first peak.
4. Look the clip's hashes up in the library. For the right song, many hashes agree on one time
   offset (song frame minus clip frame). The size of that agreement is the match score.

The app (app.py), the library builder (build_database.py), the benchmark (evaluate.py) and the
tests all import from this file, so every step has a single definition.
"""

from __future__ import annotations

import os
import pickle
import re
import time
from collections import defaultdict
from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import spectrogram

# ---- Parameters. The library must be rebuilt (build_database.py) after changing any of them. ----
ANALYSIS_SR = 48_000  # Hz. 48 of the 50 library songs are 48 kHz already; the other 2 are resampled.
WINDOW = 1024  # samples per spectrogram frame (21 ms at 48 kHz)
HOP = 512  # frames overlap by half, so one frame step is 512 samples (10.7 ms)
NEIGHBORHOOD = 15  # a peak must be the loudest point in a 15 x 15 (bins x frames) square
MIN_FREQ_HZ = 90  # ignore DC offset and rumble below 90 Hz
MIN_DB = -70  # ignore near-silent points
PEAKS_PER_SECOND = 40  # keep the loudest 40 peaks per second of audio
FAN_OUT = 3  # pair each peak with the next 3 peaks...
MAX_DT = 35  # ...that are at most 35 frames (0.37 s) later

# Accept a match only when at least this many hashes agree on one offset. Chosen from data: on
# 2,020 tuning clips no wrong song scored above 10, so 12 leaves two points of margin
# (results/threshold.json, made by: python evaluate.py --split tune).
MIN_SCORE = 12

PARAMS = {
    "analysis_sr": ANALYSIS_SR, "window": WINDOW, "hop": HOP, "neighborhood": NEIGHBORHOOD,
    "min_freq_hz": MIN_FREQ_HZ, "min_db": MIN_DB, "peaks_per_second": PEAKS_PER_SECOND,
    "fan_out": FAN_OUT, "max_dt": MAX_DT,
}


def song_title(filename: str) -> str:
    """Turn a file name into a song title.

    Only the extension is dropped, because titles can contain dots ("Sgt. Pepper..."), and an
    underscore that stands in for an apostrophe ("Don_t") becomes an apostrophe again.
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    return re.sub(r"(?<=[A-Za-z])_(?=(?:s|t|ll|ve|re|d|m)\b)", "'", stem)


def decode_audio(source) -> tuple[np.ndarray, int]:
    """Read a file path or an uploaded file as mono float32 audio at its own sample rate."""
    audio, sr = librosa.load(source, sr=None, mono=True)
    return audio, int(sr)


def to_analysis_rate(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample to ANALYSIS_SR. Without this, a 44.1 kHz clip of a 48 kHz song gets different
    frequency bins and frame times, so none of its hashes match."""
    audio = np.asarray(audio, dtype=np.float32)
    if sr == ANALYSIS_SR:
        return audio
    return librosa.resample(audio, orig_sr=sr, target_sr=ANALYSIS_SR)


def spectrogram_db(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Power spectrogram in dB. Returns (frequencies in Hz, frame times in s, dB array [freq, time])."""
    freqs, times, power = spectrogram(audio, fs=ANALYSIS_SR, nperseg=WINDOW, noverlap=WINDOW - HOP)
    return freqs, times, 10 * np.log10(power + 1e-10)


def find_peaks(freqs: np.ndarray, s_db: np.ndarray, duration_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Pick the constellation: local maxima above MIN_FREQ_HZ and MIN_DB, loudest first, capped at
    PEAKS_PER_SECOND. Returns (frame indices, frequency-bin indices), sorted by time, then frequency."""
    is_local_max = s_db == maximum_filter(s_db, size=NEIGHBORHOOD)
    keep = is_local_max & (freqs[:, None] > MIN_FREQ_HZ) & (s_db > MIN_DB)
    freq_idx, time_idx = np.where(keep)
    loudest = np.argsort(s_db[freq_idx, time_idx])[::-1][: int(PEAKS_PER_SECOND * duration_s)]
    freq_idx, time_idx = freq_idx[loudest], time_idx[loudest]
    order = np.lexsort((freq_idx, time_idx))
    return time_idx[order], freq_idx[order]


def pair_hashes(time_idx: np.ndarray, freq_idx: np.ndarray) -> np.ndarray:
    """Pair each peak with each of the next FAN_OUT peaks that is at most MAX_DT frames later.

    Returns an int array with one row per pair: f1, f2, dt (frames between the peaks), t1 (frame
    of the first peak). (f1, f2, dt) does not depend on where the clip starts, so it can be looked up.
    """
    t = np.asarray(time_idx, dtype=np.int64)
    f = np.asarray(freq_idx, dtype=np.int64)
    pairs = []
    for step in range(1, FAN_OUT + 1):
        if len(t) <= step:
            break
        dt = t[step:] - t[:-step]
        close = dt <= MAX_DT
        pairs.append(np.stack([f[:-step][close], f[step:][close], dt[close], t[:-step][close]], axis=1))
    return np.concatenate(pairs) if pairs else np.empty((0, 4), dtype=np.int64)


def fingerprint(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps 1-3 for a whole song: returns (peak frames, peak bins, hashes)."""
    audio = to_analysis_rate(audio, sr)
    freqs, _, s_db = spectrogram_db(audio)
    time_idx, freq_idx = find_peaks(freqs, s_db, len(audio) / ANALYSIS_SR)
    return time_idx, freq_idx, pair_hashes(time_idx, freq_idx)


def best_offset(offsets: np.ndarray) -> tuple[int, int]:
    """Return (count, offset) for the most common offset: how many hashes agree on one alignment."""
    values, counts = np.unique(np.asarray(offsets), return_counts=True)
    i = int(np.argmax(counts))
    return int(counts[i]), int(values[i])


@dataclass
class Match:
    """Everything identify() found out about one clip."""

    title: str | None  # best-scoring song, or None if no hash matched any song
    score: int  # hashes that agree on the best song's most common offset
    accepted: bool  # score >= MIN_SCORE: confident enough to name the song
    offset_frames: int  # where the clip starts in the song, in frames
    ranking: list[tuple[str, int]]  # every song that matched any hash, with its score, best first
    offsets: np.ndarray  # song frame - clip frame, for every hash hit on the best song
    freqs: np.ndarray  # spectrogram of the clip at ANALYSIS_SR, kept for the app's plots
    times: np.ndarray
    s_db: np.ndarray
    time_idx: np.ndarray  # the clip's peaks
    freq_idx: np.ndarray
    n_hashes: int
    timings_ms: dict[str, float]  # measured time of each stage

    @property
    def runner_up_score(self) -> int:
        return self.ranking[1][1] if len(self.ranking) > 1 else 0

    @property
    def offset_seconds(self) -> float:
        return self.offset_frames * HOP / ANALYSIS_SR


class FingerprintIndex:
    """The song library: maps each hash (f1, f2, dt) to the songs and frames where it occurs."""

    def __init__(self):
        self.table: dict[tuple[int, int, int], list[tuple[str, int]]] = defaultdict(list)
        self.constellations: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # title -> (frames, bins)

    @property
    def titles(self) -> list[str]:
        return sorted(self.constellations)

    def add_fingerprint(self, title: str, time_idx, freq_idx, hashes: np.ndarray) -> None:
        """Store one song's fingerprint. Titles must be unique, or two songs would merge."""
        if title in self.constellations:
            raise ValueError(f"'{title}' is already in the library")
        for f1, f2, dt, t1 in hashes.tolist():
            self.table[(f1, f2, dt)].append((title, t1))
        self.constellations[title] = (np.asarray(time_idx), np.asarray(freq_idx))

    def add_song(self, title: str, audio: np.ndarray, sr: int) -> int:
        """Fingerprint a song and add it. Returns the number of hashes stored."""
        time_idx, freq_idx, hashes = fingerprint(audio, sr)
        self.add_fingerprint(title, time_idx, freq_idx, hashes)
        return len(hashes)

    def hash_counts(self) -> dict[str, int]:
        """Number of stored hashes per song."""
        counts: dict[str, int] = defaultdict(int)
        for entries in self.table.values():
            for title, _ in entries:
                counts[title] += 1
        return dict(counts)

    def identify(self, audio: np.ndarray, sr: int) -> Match:
        """Run all four steps on a clip, timing each stage, and return the best match."""
        timings: dict[str, float] = {}
        clock = time.perf_counter

        start = clock()
        audio = to_analysis_rate(audio, sr)
        timings["resample"] = (clock() - start) * 1000

        start = clock()
        freqs, times, s_db = spectrogram_db(audio)
        timings["spectrogram"] = (clock() - start) * 1000

        start = clock()
        time_idx, freq_idx = find_peaks(freqs, s_db, len(audio) / ANALYSIS_SR)
        timings["peaks"] = (clock() - start) * 1000

        start = clock()
        hashes = pair_hashes(time_idx, freq_idx)
        timings["hashing"] = (clock() - start) * 1000

        # Every stored copy of a clip hash votes for (song, song frame - clip frame).
        start = clock()
        hits: dict[str, list[int]] = defaultdict(list)
        for f1, f2, dt, t1 in hashes.tolist():
            for title, song_frame in self.table.get((f1, f2, dt), ()):
                hits[title].append(song_frame - t1)
        timings["lookup"] = (clock() - start) * 1000

        # A song's score is its biggest group of votes for one offset; scattered votes are chance.
        start = clock()
        best = {title: best_offset(offsets) for title, offsets in hits.items()}
        ranking = sorted(((title, count) for title, (count, _) in best.items()), key=lambda r: (-r[1], r[0]))
        timings["scoring"] = (clock() - start) * 1000

        if ranking:
            title, score = ranking[0]
            offset, offsets = best[title][1], np.asarray(hits[title])
        else:
            title, score, offset, offsets = None, 0, 0, np.empty(0, dtype=np.int64)
        return Match(title=title, score=score, accepted=score >= MIN_SCORE, offset_frames=offset,
                     ranking=ranking, offsets=offsets, freqs=freqs, times=times, s_db=s_db,
                     time_idx=time_idx, freq_idx=freq_idx, n_hashes=len(hashes), timings_ms=timings)

    def save(self, path: str) -> None:
        """Write the library. The keys "database" and "song_constellations" match the older file."""
        payload = {"format": 2, "params": PARAMS, "analysis_sr": ANALYSIS_SR,
                   "database": dict(self.table), "song_constellations": self.constellations}
        with open(path, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str) -> "FingerprintIndex":
        """Read a library written by save(). Refuses files built with other parameters, because
        their hashes would silently fail to match. (Only load files you trust: this uses pickle.)"""
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        if payload.get("params") != PARAMS:
            raise ValueError(f"{path} was built with different settings (or at each song's own sample "
                             "rate). Rebuild it with: python build_database.py")
        index = cls()
        index.table.update(payload["database"])
        index.constellations.update(payload["song_constellations"])
        return index
