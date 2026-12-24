"""Draw the README figures from the library, one demo clip and the saved benchmark results.

Usage:  python make_figures.py      (writes docs/how-it-works.png, docs/results.png, docs/threshold.png)
Needs only files in this repository: database_cache.pkl, demo_queries/ and results/*.json.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import fingerprint as fp  # noqa: E402

OUT = "docs"
EXAMPLE = "demo_queries/stress_sample4.wav"  # Killer Queen with another song mixed in, 5 dB quieter

for name in ("segoeui.ttf", "segoeuib.ttf"):
    path = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", name)
    if os.path.exists(path):
        font_manager.fontManager.addfont(path)
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10})

# Colors: the reference data-viz palette, light mode. Blue is the system after the fix (and the
# right song); gray is the old system (and wrong songs); orange marks spectrogram peaks.
SURFACE, INK, INK2, GRID, AXIS, FRAME = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#dedede"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a8a8a8"
LOUDNESS = LinearSegmentedColormap.from_list(
    "loudness", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

LABELS = {  # plain-language names for the benchmark conditions
    "clean": "clean", "noise 10 dB": "noise at 10 dB SNR", "noise 0 dB": "noise as loud as the music",
    "44.1 kHz": "resampled to 44.1 kHz", "22.05 kHz": "resampled to 22.05 kHz", "16 kHz": "resampled to 16 kHz",
    "8 kHz": "resampled to 8 kHz", "pitch +0.3 semitone": "pitch up 0.3 semitone", "tempo x1.03": "tempo 3% faster",
    "speaker + room + noise (simulated)": "speaker, room and mic (simulated)",
}


def new_figure(width, height):
    """A white card with a hairline rounded frame, so figures read as one set."""
    fig = plt.figure(figsize=(width, height), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    fig.add_artist(FancyBboxPatch((0.004, 0.006), 0.992, 0.988, boxstyle="round,pad=0,rounding_size=0.012",
                                  transform=fig.transFigure, facecolor="none", edgecolor=FRAME, linewidth=1.2))
    return fig


def heading(fig, title, subtitle, top=0.92):
    fig.text(0.025, top, title, fontsize=14.5, fontweight="bold", color=INK, va="top")
    fig.text(0.025, top - 0.085, subtitle, fontsize=9.5, color=INK2, va="top", linespacing=1.55)


def style(ax, grid_axis=None):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(which="both", colors=INK2, length=0, labelsize=8.5, pad=4)
    if grid_axis:
        getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)


def step_title(ax, number, title):
    """Panel title with a numbered badge: white number on a blue disc."""
    ax.text(0.0, 1.13, str(number), transform=ax.transAxes, ha="center", va="center", color=SURFACE,
            fontsize=9.5, fontweight="bold", bbox=dict(boxstyle="circle,pad=0.32", facecolor=BLUE, edgecolor="none"))
    ax.text(0.065, 1.13, title, transform=ax.transAxes, ha="left", va="center", color=INK, fontsize=11.5,
            fontweight="bold")


# ------------------------------------------------------------------ figure 1: how it works
def how_it_works(index):
    audio, sr = fp.decode_audio(EXAMPLE)
    match = index.identify(audio, sr)
    y = fp.to_analysis_rate(audio, sr)
    seconds = len(y) / fp.ANALYSIS_SR
    times, freqs, t_idx, f_idx = match.times, match.freqs, match.time_idx, match.freq_idx
    hashes = fp.pair_hashes(t_idx, f_idx)
    runner_up, runner_score = match.ranking[1]
    others = match.ranking[2][1] if len(match.ranking) > 2 else 0

    fig = new_figure(14, 4.6)
    heading(fig, "How a clip is matched",
            f"A {seconds:.0f}-second demo clip from the app: Killer Queen with a second song mixed in 5 dB quieter. "
            "Every number below is measured on this clip.")
    axes = fig.subplots(1, 4, gridspec_kw={"wspace": 0.3})
    fig.subplots_adjust(left=0.035, right=0.985, top=0.66, bottom=0.30)
    captions = [
        f"Decoded and resampled to {fp.ANALYSIS_SR // 1000} kHz, so\nevery clip lands on the same grid.",
        f"Spectrogram: {match.s_db.size:,} points. Keep\nthe {len(t_idx)} loudest local peaks (orange).",
        f"Pair each peak with the next {fp.FAN_OUT}: {len(hashes):,}\nhashes of (f1, f2, time gap).",
        f"{match.score} hashes agree: {match.title}, from\n{match.offset_seconds:.1f} s in. The quieter song scores {runner_score};\n"
        f"every other song {others} or less.",
    ]
    for number, (ax, title, caption) in enumerate(zip(axes, ["Sound", "Peaks", "Hashes", "Match"], captions), 1):
        step_title(ax, number, title)
        ax.text(0, -0.25, caption, transform=ax.transAxes, fontsize=8.8, color=INK2, va="top", linespacing=1.5)

    # 1: waveform, drawn as its min/max envelope per 20 ms
    ax = axes[0]
    style(ax)
    step = fp.ANALYSIS_SR // 50
    chunks = y[: len(y) // step * step].reshape(-1, step)
    t = np.arange(len(chunks)) * step / fp.ANALYSIS_SR
    ax.fill_between(t, chunks.min(axis=1), chunks.max(axis=1), color=BLUE, linewidth=0)
    ax.set_xlim(0, seconds)
    ax.set_xlabel("time (s)", color=INK2, fontsize=8.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)

    # 2: spectrogram up to 4 kHz, with the chosen peaks
    ax = axes[1]
    style(ax)
    shown = freqs <= 4000
    loud = match.s_db[shown]
    ax.pcolormesh(times, freqs[shown] / 1000, loud, cmap=LOUDNESS, vmin=np.percentile(loud, 35),
                  vmax=np.percentile(loud, 99.7), shading="auto", rasterized=True)
    ax.scatter(times[t_idx], freqs[f_idx] / 1000, s=10, color=ORANGE, edgecolors=SURFACE, linewidths=0.6, zorder=3)
    ax.set_ylim(0, 4)
    ax.set_xlim(0, seconds)
    ax.set_xlabel("time (s)", color=INK2, fontsize=8.5)
    ax.set_ylabel("kHz", color=INK2, fontsize=8.5)

    # 3: close-up of the constellation; three peaks show their pairs
    ax = axes[2]
    style(ax)
    lo, hi, top_khz = 4.0, 5.4, 4.0
    pt, pf = times[t_idx], freqs[f_idx] / 1000
    inside = (pt >= lo) & (pt <= hi) & (pf <= top_khz)
    complete = [a for a in np.flatnonzero(inside)
                if a + fp.FAN_OUT < len(t_idx) and all(inside[a + 1: a + 1 + fp.FAN_OUT])
                and t_idx[a + fp.FAN_OUT] - t_idx[a] <= fp.MAX_DT]
    anchors = [complete[int(i)] for i in np.linspace(0, len(complete) - 1, 3)] if complete else []
    ax.scatter(pt[inside], pf[inside], s=24, color=ORANGE, edgecolors=SURFACE, linewidths=1, zorder=3)
    for a in anchors:
        for b in range(a + 1, a + 1 + fp.FAN_OUT):
            ax.plot([pt[a], pt[b]], [pf[a], pf[b]], color=BLUE, linewidth=1.5, solid_capstyle="round", zorder=2)
        ax.scatter([pt[a]], [pf[a]], s=52, color=BLUE, edgecolors=SURFACE, linewidths=1.5, zorder=4)
    if anchors:
        a = anchors[0]
        ax.annotate("one hash:\n(f1, f2, gap)", xy=((pt[a] + pt[a + 1]) / 2, (pf[a] + pf[a + 1]) / 2),
                    xytext=(pt[a] + 0.02, top_khz * 0.93), fontsize=8.5, color=INK, va="top",
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, top_khz)
    ax.set_xlabel("time (s), close-up", color=INK2, fontsize=8.5)
    ax.set_ylabel("kHz", color=INK2, fontsize=8.5)

    # 4: votes per time offset for the winning song
    ax = axes[3]
    style(ax, "y")
    values, counts = np.unique(match.offsets, return_counts=True)
    offset_s = values * fp.HOP / fp.ANALYSIS_SR
    ax.vlines(offset_s, 0, counts, color=GRAY, linewidth=0.8)
    ax.vlines([match.offset_seconds], 0, [match.score], color=BLUE, linewidth=2.4, zorder=3)
    span = (offset_s.min(), offset_s.max())
    ax.text(match.offset_seconds + 0.04 * (span[1] - span[0]), match.score * 0.97,
            f"{match.score} hashes at {match.offset_seconds:.1f} s", fontsize=8.8, color=INK, va="top")
    ax.text(span[1], match.score * 0.16, "chance votes", fontsize=8.5, color=INK2, ha="right", va="bottom")
    ax.set_xlim(span[0] - 2, span[1] + 2)
    ax.set_ylim(0, match.score * 1.12)
    ax.set_xlabel("song time \u2212 clip time (s)", color=INK2, fontsize=8.5)
    ax.set_ylabel("hashes", color=INK2, fontsize=8.5)

    fig.savefig(os.path.join(OUT, "how-it-works.png"), facecolor=SURFACE)
    plt.close(fig)
    return match


# ------------------------------------------------------------------ figure 2: results before vs after
def results():
    bench = json.load(open("results/benchmark.json", encoding="utf-8"))
    conditions = bench["conditions"]
    rows = {(name, r["seconds"], r["condition"]): r for name, table in bench["summary"].items() for r in table}
    after = [r for (name, *_), r in rows.items() if name == "after"]
    n_clips = after[0]["clips"]
    fig = new_figure(12, 6.2)
    heading(fig, "Held-out clips: how often the app names the right song",
            f"{n_clips} test clips per row, cut from the second half of each of the 50 songs (the threshold was "
            "picked on clips from the first halves).\n"
            f"Wrong songs accepted after the fix: {sum(r['accepted_wrong_song'] for r in after)} of "
            f"{sum(r['clips'] for r in after):,} clips. A lone blue dot means before and after are equal.")
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8.5, markerfacecolor=c, markeredgecolor=SURFACE)
               for c in (GRAY, BLUE)]
    fig.legend(handles, [f"Before: each song at its own sample rate, accept at {bench['thresholds']['before']}",
                         f"After: one 48 kHz grid, accept at {bench['thresholds']['after']} (value on the right)"],
               loc="upper left", bbox_to_anchor=(0.02, 0.755), ncol=2, frameon=False, fontsize=9.2,
               labelcolor=INK, handletextpad=0.35, columnspacing=2.2)
    axes = fig.subplots(1, 2, sharey=True, gridspec_kw={"wspace": 0.1})
    fig.subplots_adjust(left=0.205, right=0.975, top=0.625, bottom=0.095)
    ys = np.arange(len(conditions))[::-1]
    for ax, seconds in zip(axes, bench["clip_seconds"]):
        style(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{seconds}-second clips", loc="left", fontsize=11, fontweight="bold", color=INK, pad=8)
        for y, condition in zip(ys, conditions):
            before = 100 * rows[("before", seconds, condition)]["accepted_right_song"] / n_clips
            now = 100 * rows[("after", seconds, condition)]["accepted_right_song"] / n_clips
            ax.plot([before, now], [y, y], color=GRID, linewidth=3, solid_capstyle="round", zorder=1)
            ax.scatter([before], [y], s=70, color=GRAY, edgecolors=SURFACE, linewidths=2, zorder=3)
            ax.scatter([now], [y], s=70, color=BLUE, edgecolors=SURFACE, linewidths=2, zorder=4)
            ax.text(104, y, f"{now:.0f}%", va="center", ha="left", fontsize=9, color=INK)
        ax.set_xlim(-3, 113)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("clips where the right song was named", color=INK2, fontsize=8.5)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([LABELS[c] for c in conditions], color=INK, fontsize=9.5)
    axes[0].set_ylim(-0.6, len(conditions) - 0.4)
    fig.savefig(os.path.join(OUT, "results.png"), facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------ figure 3: why the threshold is 12
def threshold():
    tune = json.load(open("results/threshold.json", encoding="utf-8"))
    clips = [c for c in tune["clips"] if c["system"] == "after"]
    wrong = np.array([c["wrong_song_score"] for c in clips])
    right = np.array([c["true_score"] for c in clips if c["song"] is not None])
    cut, top_wrong = tune["recommended_min_score"], tune["highest_wrong_song_score"]
    songs = [c for c in clips if c["song"] is not None]
    hard = sum(c["true_score"] < cut and c["condition"] in ("pitch +0.3 semitone", "tempo x1.03") for c in songs)
    # Bins: one per score at the low end, then widening; the threshold is always a bin edge.
    edges = np.unique(np.concatenate([[e for e in (1, 2, 3, 4, 5, 6, 8, 10) if e < cut],
                                      np.round(np.geomspace(cut, 2000, 24))])).astype(int)
    fig = new_figure(10, 5.4)
    heading(fig, "Picking the acceptance threshold from data",
            f"Tuning clips: the first half of each song under all ten test conditions, plus {len(wrong) - len(right)} "
            "noise-only clips. A wrong song's score is\nthe best among the other 49 songs, as if the clip's song were "
            f"missing. None scored above {top_wrong}, so a match needs {cut}: two points of margin.")
    axes = fig.subplots(2, 1, sharex=True, gridspec_kw={"hspace": 0.5})
    fig.subplots_adjust(left=0.085, right=0.975, top=0.69, bottom=0.115)
    panels = [(wrong, GRAY, f"Wrong song: best score among the other 49 songs ({len(wrong):,} clips)"),
              (right, BLUE, f"Right song: its own score ({len(right):,} clips)")]
    notes = ["", f"\nof the {int(np.sum(right < cut))} below it, {hard} are pitch- or tempo-changed clips"]
    for ax, (data, color, title), note in zip(axes, panels, notes):
        style(ax, "y")
        counts, _ = np.histogram(data, bins=edges)
        ax.bar(edges[:-1], counts, width=np.diff(edges) * 0.82, align="edge", color=color, linewidth=0, zorder=2)
        ax.axvline(cut, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=3)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=6)
        ax.set_ylabel("clips", color=INK2, fontsize=8.5)
        ax.set_ylim(0, counts.max() * (1.6 if note else 1.1))
        ax.text(cut * 1.07, ax.get_ylim()[1] * 0.97, f"accept at {cut}: {int(np.sum(data >= cut)):,} of "
                f"{len(data):,} reach it{note}", color=INK2, fontsize=8.8, va="top", linespacing=1.5)
    n_top = int(np.sum(wrong == top_wrong))
    axes[0].annotate(f"highest: {top_wrong} ({n_top} clips)", xy=(top_wrong + 0.6, n_top + 8),
                     xytext=(17, axes[0].get_ylim()[1] * 0.3), fontsize=8.8, color=INK, va="center",
                     arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8, shrinkA=2, shrinkB=1))
    axes[1].set_xscale("log")
    axes[1].set_xlim(1, 2000)
    axes[1].set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    axes[1].set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "500", "1,000"])
    axes[1].set_xlabel("match score: hashes that agree on one time offset (log scale)", color=INK2, fontsize=8.5)
    fig.savefig(os.path.join(OUT, "threshold.png"), facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    example = how_it_works(fp.FingerprintIndex.load("database_cache.pkl"))
    results()
    threshold()
    print(f"figures written to {OUT}/; example clip -> {example.title} ({example.score}), "
          f"next {example.ranking[1]}, at {example.offset_seconds:.1f} s")
