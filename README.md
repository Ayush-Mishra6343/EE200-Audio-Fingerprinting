# Audio fingerprinting

A Streamlit app that names which of 50 songs a short clip comes from, and where in the song it starts, by matching pairs of spectrogram peaks: the idea behind Shazam.

Course project for EE200 Signals, Systems & Networks, IIT Kanpur.
**Live demo:** <https://ee200-audio-fingerprinting-nnzthh9subkmfzubkog5og.streamlit.app/>

![The app identifying a 30-second demo clip of A Day In The Life: per-stage timing cards adding up to 96 ms, a match score of 757 against 6 for the next song, and the clip's spectrogram and peaks](docs/app.png)

## Results

Measured on 2,000 held-out clips: 5- and 15-second clips cut from the second half of each song, under ten conditions (clean, noise, other sample rates, pitch and tempo changes, and a simulated speaker-to-microphone path). The threshold was picked on separate clips from the first half of each song. "Before" is the previous version of the code (commit `3bebf03`); "after" is this version.

1. **Clips at another sample rate are now recognized.** A clip at 44.1, 22.05, 16 or 8 kHz used to be named in 0–4% of cases, because its spectrogram bins and frames did not line up with the library's 48 kHz songs. Every clip is now resampled to 48 kHz first, and 94–99% are named.
2. **No wrong answers, with a threshold chosen from data.** A wrong song was named 0 times in 2,000 clips. It was also named 0 times when each clip's own song was removed from the library, the hardest case for a false match, and 20 noise-only clips were all rejected. The threshold of 12 agreeing hashes comes from the tuning clips, where no wrong song scored above 10; the old fixed threshold of 30 turned away many right answers. Across all 2,000 held-out clips, the right song is now named 1,601 times, against 660 before.
3. **Better in noise, and faster.** With noise as loud as the music, 72% of 5-second clips are named (was 32%); through a simulated speaker, room and microphone, 92% (was 52%). Matching a 5-second clip takes 14 ms (median; was 35 ms), not counting reading the file.

Evidence: [`results/benchmark.json`](results/benchmark.json) and [`results/threshold.json`](results/threshold.json) (summary tables, then one line per clip), both written by [`evaluate.py`](evaluate.py).

## How it works

![How a clip is matched, in four panels: the waveform of a 10-second clip; its spectrogram with 400 peaks; a close-up of peaks joined into hashes; and the number of hashes per time offset, with one spike of 39 at 22.0 s](docs/how-it-works.png)

1. **Sound.** Decode the clip and resample it to 48 kHz, so it lands on the same time-frequency grid as the library.
2. **Peaks.** Take a spectrogram (1,024-sample frames, 10.7 ms apart) and keep its loudest local maxima: points that are the loudest in a 15 × 15 square of bins and frames around them, above 90 Hz and −70 dB, at most 40 per second. Strong peaks are the part of a spectrogram most likely to survive noise and compression.
3. **Hashes.** Pair each peak with the next 3 peaks up to 0.37 s later. Each pair gives a hash (f1, f2, time gap) that does not depend on where the clip starts. The library stores the hashes of all 50 songs, each with the frame where it occurs.
4. **Match.** Every clip hash found in the library votes for a song and an offset: song frame minus clip frame. For the right song, many votes agree on one offset and form a spike; for other songs they scatter. The score is the height of the spike, and a song is named only if it reaches 12.

All four steps live in [`fingerprint.py`](fingerprint.py). The app, the library builder, the benchmark and the tests all import them from there.

## Worked example

The clip in the figure above is `demo_queries/stress_sample4.wav`: 10 seconds of *Killer Queen*, starting 22 s into the song, with *You Really Got A Hold On Me* (also in the library) mixed in 5 dB quieter.

| Step | Result |
|---|---|
| Sound | 480,000 samples at 48 kHz, so no resampling is needed |
| Spectrogram | 513 frequency bins × 936 frames = 480,168 points |
| Peaks | 400 (40 per second) |
| Hashes | 1,194 |
| Best song | *Killer Queen*: 39 hashes agree on frame 2,063, which is 22.0 s into the song |
| Next best | *You Really Got A Hold On Me*: 23. Every other song: 3 or less |
| Decision | 39 is at least 12, so the app names *Killer Queen* |
| Time in the app | 40 ms: load 8.9, spectrogram 14, peaks 13, hashing 0.1, lookup 2.4, scoring 1.2 (ms) |

The quieter song comes second with a spike of its own: the method hears both songs and names the louder one.

## Charts

### Before and after, condition by condition

![Held-out clips named correctly, before and after, for 5- and 15-second clips under ten conditions. Resampled clips rise from 0–4% to 94–99%; pitch changes stay at 0%; a 3% tempo change rises to 27% and 45%](docs/results.png)

What still fails:

- **Pitch up 0.3 semitone: 0%.** Every peak moves to another frequency bin, so the hashes change. This is a known limit of this kind of fingerprint.
- **Tempo 3% faster: 27% of 5-second clips, 45% of 15-second ones.** The time gaps between peaks shrink by 3%, which breaks most hashes.
- **Short clips in loud noise:** 72% of 5-second clips are named when the noise is as loud as the music, against 98% of 15-second clips.

<details>
<summary>The numbers behind the chart (percent of 100 clips per cell)</summary>

| Condition | 5 s before | 5 s after | 15 s before | 15 s after |
|---|--:|--:|--:|--:|
| clean | 96% | 96% | 99% | 99% |
| noise at 10 dB SNR | 86% | 96% | 99% | 99% |
| noise as loud as the music (0 dB SNR) | 32% | 72% | 87% | 98% |
| resampled to 44.1 kHz | 4% | 96% | 4% | 99% |
| resampled to 22.05 kHz | 0% | 96% | 0% | 99% |
| resampled to 16 kHz | 0% | 96% | 0% | 99% |
| resampled to 8 kHz | 0% | 94% | 0% | 99% |
| pitch up 0.3 semitone | 0% | 0% | 0% | 0% |
| tempo 3% faster | 2% | 27% | 2% | 45% |
| speaker, room and mic (simulated) | 52% | 92% | 97% | 99% |

</details>

### Why the threshold is 12

![Two histograms of match scores on the tuning clips. Wrong songs never score above 10; most right songs score between 12 and 1,000. A dashed line at 12 separates them](docs/threshold.png)

For each tuning clip, the benchmark also records the best score among the *other* 49 songs: what the app would report if the clip's song were missing from the library. On 2,020 tuning clips that score never went above 10, so the app asks for 12. On the held-out clips, the highest such score was 7.

## Run it

```
pip install -r requirements.txt
python -m streamlit run app.py
```

The fingerprint library (`database_cache.pkl`) and the demo clips are in the repository, so the app runs as is. The 50 songs are not, because they are copyrighted; the library holds only their fingerprints.

Without the songs:

```
python -m unittest discover tests -v    # 13 tests on synthetic audio
python make_figures.py                  # redraw the three charts in docs/ from results/
```

With your own copies of the 50 songs in `songs/`:

```
python build_database.py                                    # rebuild database_cache.pkl
python evaluate.py --split tune                             # pick the threshold -> results/threshold.json
python evaluate.py --split test --baseline-commit 3bebf03   # before vs after -> results/benchmark.json
```

| File | What it is |
|---|---|
| [`fingerprint.py`](fingerprint.py) | The matcher: resampling, spectrogram, peaks, hashes, lookup and scoring |
| [`app.py`](app.py) | The Streamlit app: library view, identify a clip (upload, record or try a sample), and batch mode with `results.csv` export |
| [`build_database.py`](build_database.py) | Builds `database_cache.pkl` from `songs/` |
| [`evaluate.py`](evaluate.py) | The benchmark behind every number in this README |
| [`make_figures.py`](make_figures.py) | Draws the figures in `docs/` |
| [`tests/`](tests/) | Unit tests on synthetic audio |
| [`EE200 Q3.ipynb`](EE200%20Q3.ipynb) | The original course notebook |

## Limitations

- **Pitch and tempo changes** break the hashes (see the chart above). Handling them needs a different fingerprint design.
- **Not yet tested with a real microphone.** The speaker, room and mic condition is simulated: a 200 Hz–8 kHz band, a 0.4 s reverb tail and noise at 15 dB SNR. The app's record button works, but its accuracy has not been measured.
- **50 songs.** A bigger library makes chance agreements more likely, so the threshold should be picked again with `evaluate.py --split tune`.
- **The library is a pickle file.** Loading a pickle can run code, so only load libraries you built or trust.

## What I built

- **The method, in the course notebook** ([`EE200 Q3.ipynb`](EE200%20Q3.ipynb)): spectrogram peak picking, pair hashing and offset voting, tried on a 50-song library, plus the demo and stress-test clips that the app offers.
- **The app:** the library view, single-clip identification with timings and plots, batch mode with `results.csv` export, and the deployment on Streamlit Community Cloud.
- **A later revision:** the matcher moved into one tested module, the sample-rate fix, a threshold chosen on tuning clips, and the held-out benchmark above.
