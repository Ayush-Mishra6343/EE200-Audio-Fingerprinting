# EE200 COURSE PROJECT: Q3B
# The Streamlit front end. The fingerprinting itself lives in fingerprint.py.
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from fingerprint import ANALYSIS_SR, MIN_SCORE, FingerprintIndex, decode_audio

# Set high-fidelity dark mode container styling rules matching the video interface
st.set_page_config(page_title="EE200: Audio Fingerprinting", layout="wide", initial_sidebar_state="collapsed")

# Inject Custom CSS to replicate the exact visual theme and font weights of the demo video
st.markdown("""
    <style>
    body, .main, .block-container {
        background-color: #0e1117 !important;
        color: #e0e0e0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent !important;
        border: none !important;
        color: #888888 !important;
        font-weight: bold;
        font-size: 16px;
    }
    .stTabs [aria-selected="true"] {
        color: #00ffcc !important;
        border-bottom: 2px solid #00ffcc !important;
    }
    .metric-card {
        border: 1px solid #2d3748;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
        background-color: #1a202c;
    }
    .metric-title {
        font-size: 11px;
        color: #a0aec0;
        text-transform: uppercase;
        font-weight: bold;
    }
    .metric-value {
        font-size: 18px;
        color: #00ffcc;
        font-weight: bold;
    }
    .metric-sub {
        font-size: 11px;
        color: #718096;
    }

    /* 🌟 FORCE HIGH CONTRAST COLORS FOR CANDIDATE TABLES 🌟 */
    div[data-testid="stTable"] th {
        color: #00ffcc !important; /* Vivid teal for table headers */
        font-weight: bold !important;
    }
    div[data-testid="stTable"] td {
        color: #ffffff !important; /* Crisp white for song rows */
    }
    </style>
""", unsafe_allow_html=True)


# Main Dashboard Typography Header
st.title("🔬 EE200: Audio Fingerprinting")
st.caption("SIGNALS, SYSTEMS & NETWORKS • PROJECT DEMO")
st.markdown("Index a library of songs as spectrogram fingerprints, then identify any short clip against it.")

CACHE_PATH = "database_cache.pkl"


@st.cache_resource
def load_library():
    """Load the song library once per server, not on every click (Streamlit reruns this script)."""
    if not os.path.exists(CACHE_PATH):
        return None, {}
    index = FingerprintIndex.load(CACHE_PATH)
    return index, index.hash_counts()


def format_ms(ms):
    return f"{ms:.1f} ms" if ms < 10 else f"{ms:.0f} ms"


try:
    index, hash_counts = load_library()
except ValueError as error:  # a library built with other settings: say how to rebuild it
    st.error(str(error))
    index, hash_counts = None, {}

# Initialize master state handle trackers
if "selected_sample" not in st.session_state:
    st.session_state.selected_sample = None
if "run_trigger" not in st.session_state:
    st.session_state.run_trigger = False

# RENDER MAIN INTERACTIVE TAB BAR COMPONENT MATRIX

tab_lib, tab_ident, tab_batch = st.tabs(["▪ LIBRARY", "▪ IDENTIFY", "▪ BATCH"])

# --- TAB 1: REFERENCE LIBRARY CATALOG SHOWCASE ---
with tab_lib:
    st.caption("Song indexing is managed by the admin. Drop a clip in the Identify tab to test the library.")
    st.subheader("IN THE DATABASE")

    if index is not None:
        cols = st.columns(4)
        for idx, track_title in enumerate(index.titles):
            with cols[idx % 4]:
                t_coords, f_coords = index.constellations[track_title]

                fig, ax = plt.subplots(figsize=(3, 1.8))
                fig.patch.set_facecolor('#111622')
                ax.set_facecolor('#111622')
                ax.scatter(t_coords[:1500], f_coords[:1500], color='turquoise', s=0.4, alpha=0.6)
                ax.axis('off')
                st.pyplot(fig)
                plt.close(fig)

                st.markdown(f"**{track_title}**")
                st.markdown(f"<p style='color:#a0aec0;font-size:12px;margin-top:-10px;'>{hash_counts.get(track_title, 0):,} hashes</p>",
                            unsafe_allow_html=True)
    else:
        st.error("Master database dictionary asset file missing from directory root.")

# --- TAB 2: SINGLE CLIP FORENSIC IDENTIFIER ---
with tab_ident:
    st.subheader("Identify a clip")

    uploaded_file = st.file_uploader("Upload query asset file...", type=["wav", "mp3", "m4a", "flac"],
                                     label_visibility="collapsed")

    st.write("### OR RECORD A CLIP")
    st.caption("Play a song from the library near your microphone for 5 to 15 seconds, then press Identify.")
    recording = st.audio_input("Record a clip", sample_rate=ANALYSIS_SR, label_visibility="collapsed")

    st.write("### OR TRY A SAMPLE")

    # Elegant toggle selector for report stress-tests vs video matches
    sample_mode = st.selectbox(
        "Choose sample type:",
        ["Standard songs", "Distorted songs (Stress tests)"]
    )

    samples_dir = "demo_queries"
    file_prefix = "audio_sample" if "Standard" in sample_mode else "stress_sample"

    for i in range(1, 6):
        s_file = f"{file_prefix}{i}.wav"
        s_path = os.path.join(samples_dir, s_file)

        if os.path.exists(s_path):
            r_col1, r_col2, r_col3 = st.columns([2, 8, 2])
            with r_col1:
                st.markdown(f"<p style='margin-top:10px;font-weight:bold;'>sample{i}</p>", unsafe_allow_html=True)
            with r_col2:
                st.audio(s_path, format="audio/wav")
            with r_col3:
                if st.button("Try", key=f"btn_{s_file}"):
                    st.session_state.selected_sample = s_path
                    st.session_state.run_trigger = True

    st.write("")
    exec_trigger = st.button("Identify", type="primary")

    # A "Try" click runs that sample; the Identify button runs the recording, else the upload.
    active_query_path = None
    if st.session_state.run_trigger and st.session_state.selected_sample:
        active_query_path = st.session_state.selected_sample
    elif exec_trigger:
        active_query_path = recording if recording is not None else uploaded_file

    if (exec_trigger or st.session_state.run_trigger) and active_query_path is not None and index is not None:
        with st.spinner("Analyzing signal arrays..."):
            t_start = time.perf_counter()
            y, sr = decode_audio(active_query_path)
            t_decode = (time.perf_counter() - t_start) * 1000

            match = index.identify(y, sr)  # every stage is timed inside identify()
            ms = match.timings_ms
            total_latency = t_decode + sum(ms.values())

            # --- LATENCY METRICS DASHBOARD ROW (each value is a separate measurement) ---
            cards = [
                ("Load", t_decode + ms["resample"], f"{sr / 1000:g} kHz → {ANALYSIS_SR // 1000} kHz"),
                ("Spectrogram", ms["spectrogram"], f"{match.s_db.shape[0]}x{match.s_db.shape[1]}"),
                ("Constellation", ms["peaks"], f"{len(match.time_idx)} peaks"),
                ("Hashing", ms["hashing"], f"{match.n_hashes:,} hashes"),
                ("DB Lookup", ms["lookup"], f"{len(index.titles)} tracks"),
                ("Scoring", ms["scoring"], f"offset {match.offset_frames}"),
            ]
            m_cols = st.columns(len(cards) + 1)
            for col, (title, value, sub) in zip(m_cols, cards):
                with col:
                    st.markdown(
                        f"<div class='metric-card'><div class='metric-title'>{title}</div><div class='metric-value'>{format_ms(value)}</div><div class='metric-sub'>{sub}</div></div>",
                        unsafe_allow_html=True)
            with m_cols[-1]:
                st.markdown(
                    f"<div style='margin-top:15px; text-align:right; font-weight:bold; color:#718096;'>total {format_ms(total_latency)}</div>",
                    unsafe_allow_html=True)

            st.write("")

            # --- MATCH FOUND HERO HERO BOX ---
            runner_up_ratio = match.score / match.runner_up_score if match.runner_up_score > 0 else match.score

            # Threshold validation to eliminate false positives (MIN_SCORE is chosen from data; see fingerprint.py)
            if not match.accepted:
                st.markdown(f"""
                                    <div style='background-color:#111622; border-left:5px solid #ff4b4b; padding:20px; border-radius:4px;'>
                                        <p style='color:#a0aec0; font-size:12px; font-weight:bold; margin:0;'>IDENTIFICATION FAILED</p>
                                        <h1 style='color:#ffffff; margin:5px 0;'>Signal Confidence Too Low</h1>
                                        <p style='color:#ff4b4b; font-size:13px; margin:0;'><b>Cluster Score:</b> {match.score} &nbsp;|&nbsp; At least {MIN_SCORE} matching hashes must agree on one time offset to name a song.</p>
                                    </div>
                                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                                    <div style='background-color:#111622; border-left:5px solid #00ffcc; padding:20px; border-radius:4px;'>
                                        <p style='color:#a0aec0; font-size:12px; font-weight:bold; margin:0;'>MATCH FOUND</p>
                                        <h1 style='color:#ffffff; margin:5px 0;'>{match.title}</h1>
                                        <p style='color:#00ffcc; font-size:13px; margin:0;'><b>Cluster Score:</b> {match.score:,} &nbsp;|&nbsp; <b>{runner_up_ratio:.1f}x</b> the runner-up</p>
                                    </div>
                                """, unsafe_allow_html=True)

            # --- CANDIDATE RANKINGS ---
            st.write("")
            st.write("**CANDIDATE SCORES**")
            scores_list = [{"Track Name Summary": c_name, "Alignment Strength Metrics": c_score}
                           for c_name, c_score in match.ranking[:5]]
            st.table(pd.DataFrame(scores_list))

            # --- STEP 1: VISUALIZATIONS ---
            p_times, p_freqs = match.times[match.time_idx], match.freqs[match.freq_idx]
            st.markdown("### **STEP 1** • FEATURE EXTRACTION")
            st.markdown("#### From spectrogram to constellation")
            st.caption(
                f"The clip was converted into a time-frequency map. From that rich image, only the {len(p_times)} most prominent peaks were kept.")

            col_g1, col_g2 = st.columns(2)
            with col_g1:
                fig1, ax1 = plt.subplots(figsize=(6, 3))
                fig1.patch.set_facecolor('#0e1117')
                ax1.set_facecolor('#0e1117')
                ax1.pcolormesh(match.times, match.freqs, match.s_db, shading='gouraud', cmap='magma', vmin=-80, vmax=0)
                ax1.set_ylim(0, 3500)
                ax1.set_ylabel("frequency (Hz)", color='gray')
                ax1.set_xlabel("time (s)", color='gray')
                ax1.tick_params(colors='gray')
                st.pyplot(fig1)
                plt.close(fig1)
            with col_g2:
                fig2, ax2 = plt.subplots(figsize=(6, 3))
                fig2.patch.set_facecolor('#0e1117')
                ax2.set_facecolor('black')
                ax2.scatter(p_times, p_freqs, color='turquoise', s=4, alpha=0.8)
                ax2.set_ylim(0, 3500)
                ax2.set_ylabel("frequency (Hz)", color='gray')
                ax2.set_xlabel("time (s)", color='gray')
                ax2.tick_params(colors='gray')
                st.pyplot(fig2)
                plt.close(fig2)

            # --- STEP 2: SEARCH WINDOW ---
            st.markdown("### **STEP 2** • DATABASE SEARCH")
            st.markdown("#### Where in the song?")

            full_t, full_f = index.constellations.get(match.title, (np.array([]), np.array([])))
            if len(full_t) > 0:
                fig3, ax3 = plt.subplots(figsize=(12, 3.5))
                fig3.patch.set_facecolor('#0e1117')
                ax3.set_facecolor('#0e1117')
                ax3.scatter(full_t, full_f, color='turquoise', s=1, alpha=0.3)
                rect = plt.Rectangle((match.offset_frames, 0), match.s_db.shape[1], max(full_f), edgecolor='#00ffcc',
                                     facecolor='#00ffcc', alpha=0.15, linewidth=1.5, linestyle='-')
                ax3.add_patch(rect)
                ax3.set_ylabel("freq bin", color='gray')
                ax3.set_xlabel("time (frames)", color='gray')
                ax3.set_xlim(0, max(full_t) + 50)
                ax3.tick_params(colors='gray')
                st.pyplot(fig3)
                plt.close(fig3)

                # --- STEP 3: HIGH FIDELITY UNIT INT HISTOGRAM ---
                st.markdown("### **STEP 3** • THE PROOF")
                st.markdown("#### The alignment spike")

                # 📊 Displays the explicit numeric score above the chart
                st.metric(label="Final Alignment Match Score", value=f"{match.score:,} Hashes")

                if len(match.offsets) > 0:
                    fig4, ax4 = plt.subplots(figsize=(12, 4))
                    fig4.patch.set_facecolor('#0e1117')
                    ax4.set_facecolor('#111622')
                    ax4.hist(match.offsets, bins=100, color='darkorange', edgecolor='black', linewidth=0.3, alpha=0.9)
                    ax4.text(0.75, 0.25, "chance matches\n(noise floor)", color='#718096', transform=ax4.transAxes,
                             ha='center', fontsize=9)
                    ax4.set_xlabel("time offset (database frame - query frame)", color='gray')
                    ax4.set_ylabel("hashes", color='gray')
                    ax4.tick_params(colors='gray')
                    ax4.grid(True, color='gray', linestyle=':', alpha=0.2)
                    st.pyplot(fig4)
                    plt.close(fig4)

            st.session_state.run_trigger = False

# --- TAB 3: MASS BATCH EVALUATOR ENGINE ---
with tab_batch:
    st.subheader("Identify many clips at once")
    st.caption(
        "Upload multiple query clips to execute a batch evaluation. Output matches a standardized results.csv configuration format.")

    uploaded_batch_files = st.file_uploader("Upload continuous files...", type=["wav", "mp3", "m4a"],
                                            accept_multiple_files=True, label_visibility="collapsed")
    run_batch_trigger = st.button("Run batch", type="secondary")

    if uploaded_batch_files and run_batch_trigger and index is not None:
        st.write("---")
        batch_records = []
        progress_text = st.empty()

        for idx, file_asset in enumerate(uploaded_batch_files):
            progress_text.markdown(f"**Identifying... {idx + 1} / {len(uploaded_batch_files)}**")
            y_b, sr_b = decode_audio(file_asset)
            match_b = index.identify(y_b, sr_b)

            batch_records.append({
                "FILE": file_asset.name,
                "PREDICTION": match_b.title if match_b.accepted else "None"
            })

        progress_text.success("🎉 Batch processing routine finalized.")

        st.write("### RESULTS")
        df_batch = pd.DataFrame(batch_records)
        st.dataframe(df_batch, use_container_width=True, hide_index=True)

        csv_buffer = df_batch.rename(columns={"FILE": "filename", "PREDICTION": "prediction"}).to_csv(
            index=False).encode('utf-8')
        st.write("")
        st.download_button(label="📥 Download results.csv", data=csv_buffer, file_name="results.csv", mime="text/csv")
