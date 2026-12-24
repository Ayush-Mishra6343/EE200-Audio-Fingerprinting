"""Measure how often the matcher names the right song, and how often it names a wrong one.

Clips are cut from the songs in songs/ (not in the repository; you need your own copy), then
distorted in ten ways: noise, other sample rates, pitch and tempo changes, and a simulated
speaker-to-microphone recording.

  python evaluate.py --split tune   ->  results/threshold.json   (picks MIN_SCORE)
  python evaluate.py --split test --baseline-commit 3bebf03   ->  results/benchmark.json

Tuning clips come from the first half of each song and test clips from the second half, so no test
clip overlaps a clip that was used to pick the threshold.

A wrong song's score is measured by leaving the right song out: the best score among the other 49
songs is what the app would report if the clip's song were not in the library.
"""

import argparse
import ast
import json
import os
import pickle
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import butter, fftconvolve, sosfiltfilt, spectrogram

import fingerprint as fp

SEEDS = {"tune": 1, "test": 2}
CLIP_SECONDS = (5, 15)
CLIPS_PER_LENGTH = 2  # per song, per clip length, per split
NOISE_CLIPS = 10  # synthetic white and pink noise clips per clip length (no song at all)
CONDITIONS = ["clean", "noise 10 dB", "noise 0 dB", "44.1 kHz", "22.05 kHz", "16 kHz", "8 kHz",
              "pitch +0.3 semitone", "tempo x1.03", "speaker + room + noise (simulated)"]


# ---------------------------------------------------------------- distortions
def add_noise(y, snr_db, rng):
    """White noise at the given signal-to-noise ratio."""
    noise_power = np.mean(y ** 2) / 10 ** (snr_db / 10)
    return (y + rng.normal(0, np.sqrt(noise_power), len(y))).astype(np.float32)


def speaker_room_mic(y, sr, rng):
    """Rough stand-in for playing a song on a laptop speaker and recording it across a room:
    a 200 Hz - 8 kHz band, a 0.4 s reverb tail, then noise at 15 dB SNR."""
    y = sosfiltfilt(butter(2, [200, 8000], btype="bandpass", fs=sr, output="sos"), y)
    n = int(0.4 * sr)
    tail = rng.normal(0, 1, n) * np.exp(-6.91 * np.arange(n) / n)  # decays by 60 dB over 0.4 s
    impulse = np.concatenate([[1.0], 0.5 * tail / np.sqrt(np.sum(tail ** 2))])
    return add_noise(fftconvolve(y, impulse)[: len(y)].astype(np.float32), 15, rng)


def distort(name, y, sr, rng):
    if name == "clean":
        return y, sr
    if name.startswith("noise"):
        return add_noise(y, float(name.split()[1]), rng), sr
    if name.endswith("kHz"):
        target = int(float(name.split()[0]) * 1000)
        return librosa.resample(y, orig_sr=sr, target_sr=target), target
    if name.startswith("pitch"):
        return librosa.effects.pitch_shift(y, sr=sr, n_steps=0.3), sr
    if name.startswith("tempo"):
        return librosa.effects.time_stretch(y, rate=1.03), sr
    if name.startswith("speaker"):
        return speaker_room_mic(y, sr, rng), sr
    raise ValueError(name)


# ---------------------------------------------------------------- the two matchers
class Current:
    """This version: fingerprint.py and the 48 kHz library."""

    name = "after"

    def __init__(self, db_path):
        self.index = fp.FingerprintIndex.load(db_path)
        self.threshold = fp.MIN_SCORE

    @staticmethod
    def label(filename):
        return fp.song_title(filename)

    def run(self, y, sr):
        match = self.index.identify(y, sr)
        return match.title, match.score, dict(match.ranking)


class Baseline:
    """The app as it was at an earlier commit, with that commit's library."""

    name = "before"
    threshold = 30  # the old fixed threshold

    def __init__(self, commit):
        source = subprocess.run(["git", "show", f"{commit}:app.py"], capture_output=True, check=True).stdout.decode("utf-8")
        keep = [node for node in ast.parse(source).body if getattr(node, "name", "") in
                ("extract_constellation_for_app", "AdvancedAudioFingerprintSystem")]
        namespace = {"np": np, "spectrogram": spectrogram, "maximum_filter": maximum_filter, "defaultdict": defaultdict}
        exec(compile(ast.Module(keep, []), f"{commit}:app.py", "exec"), namespace)
        cache = pickle.loads(subprocess.run(["git", "show", f"{commit}:database_cache.pkl"], capture_output=True, check=True).stdout)
        self.engine = namespace["AdvancedAudioFingerprintSystem"]()
        self.engine.database.update(cache["database"])

    @staticmethod
    def label(filename):
        return filename.split(".")[0]  # how the old library named songs

    def run(self, y, sr):
        title, score, *_, scores = self.engine.identify_query(y, sr)
        return title, int(score), {k: int(v) for k, v in scores.items()}


# ---------------------------------------------------------------- clips
def clip_plan(split, song_number, song_seconds):
    """Start times (s) for this split: tuning clips end before the song's midpoint, test clips start after it."""
    rng = np.random.default_rng([SEEDS[split], song_number])
    middle = song_seconds / 2
    plan = []
    for length in CLIP_SECONDS:
        low, high = (10, middle - length) if split == "tune" else (middle, song_seconds - 10 - length)
        plan += [(float(rng.uniform(low, high)), length) for _ in range(CLIPS_PER_LENGTH)]
    return plan


def noise_clips(split):
    """Clips with no song in them: white noise and pink (1/f) noise."""
    rng = np.random.default_rng([SEEDS[split], 999])
    clips = []
    for length in CLIP_SECONDS:
        n = length * fp.ANALYSIS_SR
        for i in range(NOISE_CLIPS):
            white = rng.normal(0, 0.1, n)
            if i % 2:  # shape white noise to 1/f
                spectrum = np.fft.rfft(white)
                spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
                white = np.fft.irfft(spectrum, n)
                white *= 0.1 / white.std()
            clips.append((f"{'pink' if i % 2 else 'white'} noise", length, white.astype(np.float32)))
    return clips


# ---------------------------------------------------------------- worker processes
SYSTEMS = []


def start_worker(db_path, baseline_commit):
    SYSTEMS.append(Current(db_path))
    if baseline_commit:
        SYSTEMS.append(Baseline(baseline_commit))


def evaluate_song(job):
    split, song_number, path = job
    filename = os.path.basename(path)
    audio, sr = fp.decode_audio(path)
    records = []
    for clip_number, (start, length) in enumerate(clip_plan(split, song_number, len(audio) / sr)):
        clip = audio[int(start * sr): int(start * sr) + length * sr]
        for condition_number, condition in enumerate(CONDITIONS):
            rng = np.random.default_rng([SEEDS[split], song_number, clip_number, condition_number])
            y, y_sr = distort(condition, clip, sr, rng)
            for system in SYSTEMS:
                truth = system.label(filename)
                began = time.perf_counter()
                top, top_score, scores = system.run(y, y_sr)
                ms = round((time.perf_counter() - began) * 1000, 1)
                wrong_song, wrong_score = max(((t, s) for t, s in scores.items() if t != truth),
                                              key=lambda ts: ts[1], default=(None, 0))
                records.append({
                    "system": system.name, "song": fp.song_title(filename), "start_s": round(start, 2),
                    "seconds": length, "condition": condition, "correct": top == truth, "top_score": top_score,
                    "true_score": scores.get(truth, 0), "wrong_song": wrong_song, "wrong_song_score": wrong_score,
                    "ms": ms})
    return records


def evaluate_noise(split):
    records = []
    for kind, length, y in noise_clips(split):
        for system in SYSTEMS:
            began = time.perf_counter()
            top, top_score, _ = system.run(y, fp.ANALYSIS_SR)
            records.append({"system": system.name, "song": None, "seconds": length, "condition": kind,
                            "correct": False, "top_score": top_score, "true_score": 0, "wrong_song": top,
                            "wrong_song_score": top_score, "ms": round((time.perf_counter() - began) * 1000, 1)})
    return records


# ---------------------------------------------------------------- summaries
def summarize(records, threshold):
    """Per clip length and condition: right song on top, accepted when right, accepted when wrong."""
    groups = defaultdict(list)
    for r in records:
        if r["song"] is not None:
            groups[(r["seconds"], r["condition"])].append(r)
    table = []
    for (length, condition), rs in sorted(groups.items(), key=lambda g: (g[0][0], CONDITIONS.index(g[0][1]))):
        table.append({
            "seconds": length, "condition": condition, "clips": len(rs),
            "right_song_on_top": sum(r["correct"] for r in rs),
            "accepted_right_song": sum(r["correct"] and r["top_score"] >= threshold for r in rs),
            "accepted_wrong_song": sum((not r["correct"]) and r["top_score"] >= threshold for r in rs),
            "song_left_out_accepted": sum(r["wrong_song_score"] >= threshold for r in rs),
            "median_ms": float(np.median([r["ms"] for r in rs]))})
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=SEEDS, required=True)
    parser.add_argument("--db", default="database_cache.pkl")
    parser.add_argument("--songs", default="songs")
    parser.add_argument("--baseline-commit", help="also run the app.py and library from this commit")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out")
    args = parser.parse_args()
    out = args.out or ("results/threshold.json" if args.split == "tune" else "results/benchmark.json")

    files = sorted(f for f in os.listdir(args.songs) if f.lower().endswith((".mp3", ".wav", ".flac")))
    jobs = [(args.split, i, os.path.join(args.songs, f)) for i, f in enumerate(files)]
    began = time.perf_counter()
    records = []
    with ProcessPoolExecutor(args.workers, initializer=start_worker, initargs=(args.db, args.baseline_commit)) as pool:
        for song_records in pool.map(evaluate_song, jobs):
            records += song_records
    start_worker(args.db, args.baseline_commit)
    records += evaluate_noise(args.split)
    thresholds = {system.name: system.threshold for system in SYSTEMS}

    result = {"split": args.split, "songs": len(files), "clip_seconds": CLIP_SECONDS,
              "clips_per_song": CLIPS_PER_LENGTH * len(CLIP_SECONDS), "conditions": CONDITIONS,
              "baseline_commit": args.baseline_commit, "thresholds": thresholds,
              "summary": {name: summarize([r for r in records if r["system"] == name], t) for name, t in thresholds.items()}}
    if args.split == "tune":
        wrong = [r["wrong_song_score"] for r in records if r["system"] == "after"]
        right = [r["true_score"] for r in records if r["system"] == "after" and r["song"] is not None]
        result["wrong_song_scores"] = {str(s): wrong.count(s) for s in sorted(set(wrong))}
        result["right_song_scores"] = {str(s): right.count(s) for s in sorted(set(right))}
        result["highest_wrong_song_score"] = max(wrong)
        # The highest wrong-song score comes from rare chance alignments, so unseen clips can score
        # a little higher than any tuning clip did. Two points of margin covers that.
        result["threshold_rule"] = "MIN_SCORE = highest wrong-song score on the tuning clips + 2"
        result["recommended_min_score"] = max(wrong) + 2
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:  # summary first, then one line per clip result
        fh.write(json.dumps(result, indent=1)[:-2] + ',\n "clips": [\n')
        fh.write(",\n".join(json.dumps(r) for r in records) + "\n ]\n}\n")
    print(f"{len(records)} results -> {out} ({time.perf_counter() - began:.0f} s)")
    for name, rows in result["summary"].items():
        print(f"\n{name} (accept at score >= {thresholds[name]})")
        for row in rows:
            print(f"  {row['seconds']:>2} s  {row['condition']:36s} top {row['right_song_on_top']:>3}/{row['clips']}"
                  f"  accepted {row['accepted_right_song']:>3}  wrong accepted {row['accepted_wrong_song']}"
                  f"  left-out accepted {row['song_left_out_accepted']}  {row['median_ms']:.0f} ms")
    if args.split == "tune":
        print(f"\nhighest wrong-song score: {result['highest_wrong_song_score']}; "
              f"recommended MIN_SCORE: {result['recommended_min_score']} (fingerprint.py has {fp.MIN_SCORE})")


if __name__ == "__main__":
    main()
