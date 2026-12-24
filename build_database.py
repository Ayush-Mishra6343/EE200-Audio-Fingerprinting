"""Rebuild the song library (database_cache.pkl) from the audio files in songs/.

The songs are not in this repository (they are copyrighted), so this needs your own copy of them.
Every song is resampled to the 48 kHz analysis rate first, so all fingerprints share one grid.

Usage:  python build_database.py [--songs songs] [--out database_cache.pkl] [--workers 4]
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import fingerprint as fp

AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".ogg")


def fingerprint_file(path):
    """Decode one song and fingerprint it (runs in a worker process)."""
    audio, sr = fp.decode_audio(path)
    time_idx, freq_idx, hashes = fp.fingerprint(audio, sr)
    return time_idx, freq_idx, hashes, sr, len(audio) / sr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--songs", default="songs", help="folder with the song files")
    parser.add_argument("--out", default="database_cache.pkl", help="where to write the library")
    parser.add_argument("--workers", type=int, default=4, help="songs fingerprinted in parallel")
    args = parser.parse_args()

    files = sorted(f for f in os.listdir(args.songs) if f.lower().endswith(AUDIO_EXTENSIONS))
    if not files:
        raise SystemExit(f"No audio files in {args.songs}/")
    start = time.perf_counter()
    index = fp.FingerprintIndex()
    paths = [os.path.join(args.songs, f) for f in files]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # map() returns results in file order, so the library is the same on every run.
        for name, (time_idx, freq_idx, hashes, sr, seconds) in zip(files, pool.map(fingerprint_file, paths)):
            title = fp.song_title(name)
            index.add_fingerprint(title, time_idx, freq_idx, hashes)
            print(f"{title:45s} {sr / 1000:4.1f} kHz {seconds / 60:4.1f} min {len(time_idx):6,} peaks {len(hashes):7,} hashes")
    index.save(args.out)
    print(f"{len(files)} songs, {len(index.table):,} distinct hashes -> {args.out} "
          f"({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
