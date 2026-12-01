import io
import re

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ADS W11 - Speech Analysis",
    page_icon="🎙️",
    layout="wide",
)


# ============================================================
# PROJECT INFORMATION
# ============================================================

N_AUDIO = 3000
N_DIGITS = 10
N_SPEAKERS = 6

SPEAKERS = [
    "george",
    "jackson",
    "lucas",
    "nicolas",
    "theo",
    "yweweler",
]


# ============================================================
# MODEL RESULTS
# Hasil agregat dari notebook
# ============================================================

MODEL_RESULTS = pd.DataFrame(
    {
        "Method": [
            "DTW + 1NN",
            "DTW + 3NN",
            "DTW + 5NN",
            "SVM RBF",
        ],
        "Accuracy": [
            0.6538,
            0.7728,
            0.7838,
            0.6867,
        ],
        "Macro F1": [
            0.6425,
            0.7627,
            0.7733,
            0.6741,
        ],
    }
)


# ============================================================
# SVM RESULTS PER SPEAKER
# ============================================================

SVM_SPEAKER_RESULTS = pd.DataFrame(
    {
        "Speaker": [
            "george",
            "jackson",
            "lucas",
            "nicolas",
            "theo",
            "yweweler",
        ],
        "Accuracy": [
            0.4360,
            0.9020,
            0.7340,
            0.5520,
            0.8840,
            0.6160,
        ],
    }
)


# ============================================================
# DTW + 5NN ACCURACY PER DIGIT
# ============================================================

DIGIT_ACCURACY = pd.DataFrame(
    {
        "Digit": list(range(10)),
        "Accuracy": [
            58.0,
            96.0,
            67.0,
            72.0,
            69.0,
            70.0,
            55.7,
            88.0,
            74.0,
            56.3,
        ],
    }
)


# ============================================================
# DURATION PER DIGIT
# ============================================================

DIGIT_DURATION = pd.DataFrame(
    {
        "Digit": list(range(10)),
        "Mean Duration": [
            0.493,
            0.414,
            0.371,
            0.402,
            0.416,
            0.405,
            0.414,
            0.425,
            0.421,
            0.487,
        ],
    }
)


# ============================================================
# STATISTICAL TEST RESULTS
# ============================================================

ANOVA_RESULTS = pd.DataFrame(
    {
        "Variabel": [
            "Durasi",
            "Median F0",
            "F0 Minimum",
            "F0 Maximum",
            "Perubahan Pitch",
        ],
        "F": [
            46.554513,
            17.599784,
            23.742735,
            9.393329,
            7.635802,
        ],
        "p_ANOVA": [
            5.266634e-79,
            1.443162e-28,
            2.537820e-39,
            3.633649e-14,
            3.959945e-11,
        ],
        "H_Kruskal": [
            380.082782,
            140.699416,
            203.581056,
            83.551438,
            90.689404,
        ],
        "p_Kruskal": [
            2.423409e-76,
            7.398041e-26,
            5.879068e-39,
            3.174270e-14,
            1.183873e-15,
        ],
        "Eta Squared": [
            0.122908,
            0.059629,
            0.078801,
            0.032735,
            0.027059,
        ],
    }
)


# ============================================================
# PITCH PARAMETERS
# Mengikuti notebook
# ============================================================

FMIN = 60
FMAX = 400

FRAME_LENGTH = 512
HOP_LENGTH = 128

MIN_VOICED = 8


# ============================================================
# HELPER: BEST MODEL
# ============================================================

best_model_row = MODEL_RESULTS.loc[
    MODEL_RESULTS["Accuracy"].idxmax()
]

BEST_MODEL = best_model_row["Method"]
BEST_ACCURACY = best_model_row["Accuracy"]
BEST_F1 = best_model_row["Macro F1"]


# ============================================================
# AUDIO FUNCTIONS
# ============================================================

def load_audio(uploaded_file):
    """
    Membaca file audio yang di-upload.
    """

    audio_bytes = uploaded_file.getvalue()

    y, sr = librosa.load(
        io.BytesIO(audio_bytes),
        sr=None,
        mono=True,
    )

    return y, sr


def preprocess_audio(y):
    """
    Preprocessing:
    1. Silence removal
    2. Amplitude normalization
    """

    y_trimmed, _ = librosa.effects.trim(
        y,
        top_db=30,
    )

    max_amp = np.max(
        np.abs(y_trimmed)
    )

    if max_amp > 0:
        y_trimmed = y_trimmed / max_amp

    return y_trimmed


def extract_sequence_features(y, sr):
    """
    Ekstraksi:
    - 13 MFCC
    - 13 Delta MFCC

    Total = 26 fitur per frame.
    """

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13,
        n_fft=256,
        hop_length=128,
    )

    n_frames = mfcc.shape[1]

    if n_frames >= 7:
        width = 7

    elif n_frames >= 5:
        width = 5

    elif n_frames >= 3:
        width = 3

    else:
        raise ValueError(
            f"Audio terlalu pendek untuk menghitung Delta. "
            f"Jumlah frame = {n_frames}"
        )

    delta = librosa.feature.delta(
        mfcc,
        width=width,
    )

    return mfcc, delta


def analyze_pitch(y, sr):
    """
    Estimasi pitch menggunakan PYIN.

    Parameter mengikuti notebook:
    FMIN = 60 Hz
    FMAX = 400 Hz
    FRAME_LENGTH = 512
    HOP_LENGTH = 128
    """

    try:

        f0, voiced_flag, voiced_prob = librosa.pyin(
            y,
            fmin=FMIN,
            fmax=FMAX,
            sr=sr,
            frame_length=FRAME_LENGTH,
            hop_length=HOP_LENGTH,
        )

        valid = (
            voiced_flag
            & ~np.isnan(f0)
        )

        if valid.sum() == 0:
            return None

        f0_valid = f0[valid]

        result = {
            "f0_mean": float(
                np.mean(f0_valid)
            ),

            "f0_median": float(
                np.median(f0_valid)
            ),

            "f0_min": float(
                np.min(f0_valid)
            ),

            "f0_max": float(
                np.max(f0_valid)
            ),

            "voiced_ratio": float(
                valid.mean()
            ),

            "f0": f0,

            "voiced": valid,
        }

        # Perubahan pitch awal -> akhir
        if valid.sum() >= MIN_VOICED:

            voiced_values = f0_valid

            start = np.median(
                voiced_values[:3]
            )

            end = np.median(
                voiced_values[-3:]
            )

            if start > 0 and end > 0:

                delta_semitone = (
                    12
                    * np.log2(end / start)
                )

                result["d_st"] = float(
                    delta_semitone
                )

        return result

    except Exception:
        return None


def parse_fsdd_filename(filename):
    """
    Format FSDD:
    digit_speaker_index.wav
    """

    match = re.match(
        r"^([0-9])_([^_]+)_(\d+)\.wav$",
        filename,
        re.I,
    )

    if not match:
        return None

    return {
        "digit": int(
            match.group(1)
        ),

        "speaker": match.group(2),

        "index": int(
            match.group(3)
        ),
    }


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "🎙️ ADS W11"
)

st.sidebar.caption(
    "Speech Digit Analysis"
)

page = st.sidebar.radio(
    "Menu",
    [
        "🏠 Overview",
        "📊 Dataset & Features",
        "🤖 Model Performance",
        "📈 Duration & Pitch",
        "🎧 Audio Analysis",
        "📝 Findings",
    ],
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Dashboard ini dibuat berdasarkan hasil analisis "
    "pada notebook ADS_W11_SPEECH_GABUNGAN."
)


# ============================================================
# OVERVIEW
# ============================================================

if page == "🏠 Overview":

    st.title(
        "🎙️ Speech Digit Analysis"
    )

    st.subheader(
        "Free Spoken Digit Dataset (FSDD)"
    )

    st.write(
        "Dashboard ini merupakan ringkasan dari analisis "
        "klasifikasi spoken digit menggunakan fitur MFCC, "
        "Delta MFCC, DTW-kNN, SVM RBF, serta analisis "
        "durasi dan pitch."
    )

    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Jumlah Audio",
        f"{N_AUDIO:,}",
    )

    c2.metric(
        "Jumlah Digit",
        N_DIGITS,
    )

    c3.metric(
        "Jumlah Speaker",
        N_SPEAKERS,
    )

    c4.metric(
        "Model Terbaik",
        BEST_MODEL,
    )

    st.markdown("---")

    st.subheader(
        "Ringkasan Performa Model"
    )

    st.dataframe(
        MODEL_RESULTS.style.format(
            {
                "Accuracy": "{:.2%}",
                "Macro F1": "{:.2%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "Best Accuracy",
            f"{BEST_ACCURACY:.2%}",
        )

    with c2:

        st.metric(
            "Best Macro F1",
            f"{BEST_F1:.2%}",
        )

    st.success(
        f"Berdasarkan hasil evaluasi pada notebook, "
        f"{BEST_MODEL} memberikan performa tertinggi "
        f"dengan Accuracy {BEST_ACCURACY:.2%} dan "
        f"Macro F1 {BEST_F1:.2%}."
    )

    st.markdown("---")

    st.subheader(
        "Pipeline Analisis"
    )

    pipeline = [
        "Audio FSDD",
        "Silence removal",
        "Amplitude normalization",
        "MFCC + Delta MFCC",
        "DTW-kNN",
        "SVM RBF",
        "Evaluasi LOSO",
        "Analisis durasi dan pitch",
    ]

    for i, step in enumerate(
        pipeline,
        start=1,
    ):

        st.write(
            f"**{i}.** {step}"
        )


# ============================================================
# DATASET & FEATURES
# ============================================================

elif page == "📊 Dataset & Features":

    st.title(
        "📊 Dataset & Feature Extraction"
    )

    st.subheader(
        "Dataset"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Rekaman",
        "3.000",
    )

    c2.metric(
        "Rekaman / Digit",
        "300",
    )

    c3.metric(
        "Rekaman / Speaker",
        "500",
    )

    st.write(
        "Dataset menggunakan Free Spoken Digit Dataset (FSDD) "
        "yang terdiri dari digit 0–9 dan enam speaker."
    )

    st.markdown(
        "### Distribusi Digit"
    )

    digit_count = pd.DataFrame(
        {
            "Digit": list(
                range(10)
            ),

            "Jumlah": [300] * 10,
        }
    )

    st.bar_chart(
        digit_count.set_index(
            "Digit"
        )
    )

    st.caption(
        "Setiap digit memiliki 300 rekaman."
    )

    st.markdown(
        "### Distribusi Speaker"
    )

    speaker_count = pd.DataFrame(
        {
            "Speaker": SPEAKERS,

            "Jumlah": [500] * 6,
        }
    )

    st.bar_chart(
        speaker_count.set_index(
            "Speaker"
        )
    )

    st.markdown("---")

    st.subheader(
        "Feature Extraction"
    )

    f1, f2, f3 = st.columns(3)

    f1.metric(
        "MFCC",
        "13",
    )

    f2.metric(
        "Delta MFCC",
        "13",
    )

    f3.metric(
        "Total Sequence Features",
        "26",
    )

    st.info(
        "Setiap audio menghasilkan 13 MFCC dan 13 Delta MFCC, "
        "sehingga terdapat 26 fitur pada setiap frame."
    )

    st.markdown(
        "### Fixed-length Feature untuk SVM"
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Mean",
        "26 fitur",
    )

    c2.metric(
        "Standard Deviation",
        "26 fitur",
    )

    st.success(
        "Untuk SVM, 26 fitur per frame diringkas menggunakan "
        "mean dan standard deviation sehingga menjadi "
        "52 fitur fixed-length."
    )

    st.markdown(
        "### Evaluasi"
    )

    st.write(
        "Evaluasi model menggunakan Leave-One-Speaker-Out "
        "(LOSO). Pada setiap fold, satu speaker digunakan "
        "sebagai data testing, sedangkan speaker lainnya "
        "digunakan sebagai data training."
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "🤖 Model Performance":

    st.title(
        "🤖 Model Performance"
    )

    st.subheader(
        "Perbandingan Model"
    )

    display_df = MODEL_RESULTS.copy()

    display_df["Accuracy"] = (
        display_df["Accuracy"]
        .map(lambda x: f"{x:.2%}")
    )

    display_df["Macro F1"] = (
        display_df["Macro F1"]
        .map(lambda x: f"{x:.2%}")
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    metric = st.selectbox(
        "Pilih metrik",
        [
            "Accuracy",
            "Macro F1",
        ],
    )

    chart_df = (
        MODEL_RESULTS
        .set_index("Method")[[metric]]
    )

    st.bar_chart(
        chart_df
    )

    st.markdown("---")

    st.subheader(
        "Model Terbaik"
    )

    st.success(
        f"{BEST_MODEL} merupakan model dengan "
        f"Accuracy tertinggi, yaitu "
        f"{BEST_ACCURACY:.2%}."
    )

    st.write(
        f"Macro F1 dari {BEST_MODEL} adalah "
        f"{BEST_F1:.2%}."
    )

    st.markdown("---")

    st.subheader(
        "Perbandingan DTW-kNN"
    )

    dtw_results = MODEL_RESULTS[
        MODEL_RESULTS["Method"].str.contains(
            "DTW"
        )
    ].copy()

    dtw_display = dtw_results.copy()

    dtw_display["Accuracy"] = (
        dtw_display["Accuracy"]
        .map(lambda x: f"{x:.2%}")
    )

    dtw_display["Macro F1"] = (
        dtw_display["Macro F1"]
        .map(lambda x: f"{x:.2%}")
    )

    st.dataframe(
        dtw_display,
        use_container_width=True,
        hide_index=True,
    )

    st.write(
        "Dari tiga konfigurasi DTW-kNN yang dibandingkan, "
        "5NN memberikan hasil paling tinggi."
    )

    st.markdown("---")

    st.subheader(
        "SVM berdasarkan Speaker"
    )

    svm_plot = (
        SVM_SPEAKER_RESULTS
        .set_index("Speaker")
    )

    st.bar_chart(
        svm_plot
    )

    st.caption(
        "Nilai menunjukkan Accuracy SVM pada masing-masing "
        "speaker dalam skema LOSO."
    )

    st.markdown("---")

    st.subheader(
        "Kesalahan Klasifikasi SVM"
    )

    st.write(
        "Beberapa kesalahan klasifikasi yang cukup sering "
        "muncul pada hasil notebook:"
    )

    error_data = pd.DataFrame(
        {
            "Actual → Predicted": [
                "6 → 3",
                "0 → 2",
                "4 → 2",
                "9 → 0",
            ],

            "Jumlah": [
                54,
                52,
                45,
                43,
            ],
        }
    )

    st.dataframe(
        error_data,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    st.subheader(
        "Kelas Relatif Mudah dan Sulit"
    )

    st.write(
        "Pada hasil SVM, digit 8 memiliki F1-score "
        "yang relatif tinggi, sekitar 0,8567."
    )

    st.write(
        "Sebaliknya, digit 0 memiliki F1-score "
        "yang lebih rendah, sekitar 0,4870."
    )


# ============================================================
# DURATION & PITCH
# ============================================================

elif page == "📈 Duration & Pitch":

    st.title(
        "📈 Duration, Pitch & Intonation"
    )

    st.subheader(
        "Rata-rata Durasi per Digit"
    )

    duration_plot = (
        DIGIT_DURATION
        .set_index("Digit")
    )

    st.bar_chart(
        duration_plot
    )

    st.write(
        "Digit 0 dan 9 cenderung memiliki durasi "
        "lebih panjang, sedangkan digit 2 memiliki "
        "durasi rata-rata paling pendek."
    )

    st.markdown("---")

    st.subheader(
        "Akurasi DTW + 5NN per Digit"
    )

    accuracy_plot = (
        DIGIT_ACCURACY
        .set_index("Digit")
    )

    st.bar_chart(
        accuracy_plot
    )

    st.write(
        "Digit 1 dan 7 termasuk digit yang relatif "
        "lebih mudah dikenali, sedangkan digit 6, 9, "
        "dan 0 memiliki akurasi yang lebih rendah."
    )

    st.markdown("---")

    st.subheader(
        "Hasil Uji Statistik"
    )

    formatted_anova = (
        ANOVA_RESULTS.copy()
    )

    formatted_anova["F"] = (
        formatted_anova["F"]
        .map(lambda x: f"{x:.3f}")
    )

    formatted_anova["p_ANOVA"] = (
        formatted_anova["p_ANOVA"]
        .map(lambda x: f"{x:.2e}")
    )

    formatted_anova["H_Kruskal"] = (
        formatted_anova["H_Kruskal"]
        .map(lambda x: f"{x:.3f}")
    )

    formatted_anova["p_Kruskal"] = (
        formatted_anova["p_Kruskal"]
        .map(lambda x: f"{x:.2e}")
    )

    formatted_anova["Eta Squared"] = (
        formatted_anova["Eta Squared"]
        .map(lambda x: f"{x:.3f}")
    )

    st.dataframe(
        formatted_anova,
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "Durasi memiliki ukuran efek paling besar "
        "terhadap digit dengan eta squared sekitar "
        "0,123."
    )

    st.markdown("---")

    st.subheader(
        "Intonasi"
    )

    st.write(
        "Dari 2.481 rekaman dengan pitch yang dianggap "
        "cukup andal, median perubahan pitch dari awal "
        "ke akhir ucapan adalah sekitar −1,70 semitone."
    )

    st.write(
        "Nilai negatif menunjukkan bahwa secara umum "
        "intonasi ucapan cenderung menurun dari awal "
        "ke akhir."
    )

    st.write(
        "Perbedaan perubahan pitch antar digit terdeteksi "
        "secara statistik, tetapi ukuran efeknya relatif kecil."
    )


# ============================================================
# AUDIO ANALYSIS
# ============================================================

elif page == "🎧 Audio Analysis":

    st.title(
        "🎧 Audio Analysis"
    )

    st.write(
        "Upload satu file audio untuk melihat "
        "preprocessing, waveform, MFCC, Delta MFCC, "
        "durasi, dan pitch."
    )

    uploaded = st.file_uploader(
        "Upload file audio",
        type=[
            "wav",
            "mp3",
            "flac",
            "ogg",
            "m4a",
        ],
    )

    if uploaded is None:

        st.info(
            "Silakan upload file audio untuk "
            "memulai analisis."
        )

    else:

        try:

            # ------------------------------------------------
            # LOAD AUDIO
            # ------------------------------------------------

            y_original, sr = load_audio(
                uploaded
            )

            y_processed = preprocess_audio(
                y_original
            )

            original_duration = (
                len(y_original) / sr
            )

            processed_duration = (
                len(y_processed) / sr
            )

            st.audio(
                uploaded
            )

            # ------------------------------------------------
            # FSDD METADATA
            # ------------------------------------------------

            metadata = parse_fsdd_filename(
                uploaded.name
            )

            if metadata:

                st.success(
                    f"File FSDD terdeteksi: "
                    f"digit {metadata['digit']}, "
                    f"speaker {metadata['speaker']}, "
                    f"index {metadata['index']}."
                )

                st.caption(
                    "Informasi digit pada bagian ini berasal "
                    "dari nama file, bukan hasil prediksi model."
                )

            # ------------------------------------------------
            # AUDIO SUMMARY
            # ------------------------------------------------

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Sample Rate",
                f"{sr:,} Hz",
            )

            c2.metric(
                "Durasi Sebelum",
                f"{original_duration:.3f} s",
            )

            c3.metric(
                "Durasi Setelah",
                f"{processed_duration:.3f} s",
            )

            # ------------------------------------------------
            # WAVEFORM
            # ------------------------------------------------

            st.markdown(
                "### 1. Waveform"
            )

            fig, axes = plt.subplots(
                2,
                1,
                figsize=(12, 6),
            )

            librosa.display.waveshow(
                y_original,
                sr=sr,
                ax=axes[0],
            )

            axes[0].set_title(
                "Sebelum Preprocessing"
            )

            axes[0].set_xlabel(
                "Time (s)"
            )

            axes[0].set_ylabel(
                "Amplitude"
            )

            librosa.display.waveshow(
                y_processed,
                sr=sr,
                ax=axes[1],
            )

            axes[1].set_title(
                "Setelah Preprocessing"
            )

            axes[1].set_xlabel(
                "Time (s)"
            )

            axes[1].set_ylabel(
                "Amplitude"
            )

            plt.tight_layout()

            st.pyplot(
                fig
            )

            plt.close(fig)

            # ------------------------------------------------
            # MFCC
            # ------------------------------------------------

            st.markdown(
                "### 2. MFCC"
            )

            mfcc, delta = extract_sequence_features(
                y_processed,
                sr,
            )

            fig1, ax1 = plt.subplots(
                figsize=(12, 4)
            )

            img1 = librosa.display.specshow(
                mfcc,
                x_axis="time",
                sr=sr,
                ax=ax1,
            )

            fig1.colorbar(
                img1,
                ax=ax1,
            )

            ax1.set_title(
                "13 MFCC"
            )

            ax1.set_ylabel(
                "MFCC coefficient"
            )

            st.pyplot(
                fig1
            )

            plt.close(fig1)

            # ------------------------------------------------
            # DELTA MFCC
            # ------------------------------------------------

            st.markdown(
                "### 3. Delta MFCC"
            )

            fig2, ax2 = plt.subplots(
                figsize=(12, 4)
            )

            img2 = librosa.display.specshow(
                delta,
                x_axis="time",
                sr=sr,
                ax=ax2,
            )

            fig2.colorbar(
                img2,
                ax=ax2,
            )

            ax2.set_title(
                "13 Delta MFCC"
            )

            ax2.set_ylabel(
                "Delta coefficient"
            )

            st.pyplot(
                fig2
            )

            plt.close(fig2)

            # ------------------------------------------------
            # PITCH
            # ------------------------------------------------

            st.markdown(
                "### 4. Pitch"
            )

            pitch = analyze_pitch(
                y_processed,
                sr,
            )

            if pitch is None:

                st.warning(
                    "Pitch tidak dapat diestimasi "
                    "dengan cukup baik pada audio ini."
                )

            else:

                p1, p2, p3 = st.columns(3)

                p1.metric(
                    "Median F0",
                    f"{pitch['f0_median']:.0f} Hz",
                )

                p2.metric(
                    "F0 Minimum",
                    f"{pitch['f0_min']:.0f} Hz",
                )

                p3.metric(
                    "F0 Maximum",
                    f"{pitch['f0_max']:.0f} Hz",
                )

                st.metric(
                    "Voiced Ratio",
                    f"{pitch['voiced_ratio']:.1%}",
                )

                if "d_st" in pitch:

                    d_st = pitch["d_st"]

                    if d_st > 1.5:
                        direction = "naik"

                    elif d_st < -1.5:
                        direction = "turun"

                    else:
                        direction = "relatif datar"

                    st.metric(
                        "Perubahan Pitch",
                        f"{d_st:+.2f} semitone",
                        direction,
                    )

                # --------------------------------------------
                # PITCH PLOT
                # --------------------------------------------

                times = librosa.times_like(
                    pitch["f0"],
                    sr=sr,
                    hop_length=HOP_LENGTH,
                )

                fig3, ax3 = plt.subplots(
                    figsize=(12, 4)
                )

                ax3.plot(
                    times,
                    pitch["f0"],
                )

                ax3.set_title(
                    "Estimasi Pitch menggunakan PYIN"
                )

                ax3.set_xlabel(
                    "Time (s)"
                )

                ax3.set_ylabel(
                    "Frequency (Hz)"
                )

                st.pyplot(
                    fig3
                )

                plt.close(fig3)

        except Exception as e:

            st.error(
                f"Audio tidak dapat diproses: {e}"
            )


# ============================================================
# FINDINGS
# ============================================================

elif page == "📝 Findings":

    st.title(
        "📝 Findings & Conclusion"
    )

    st.subheader(
        "Hasil Utama"
    )

    findings = [
        (
            f"{BEST_MODEL} memberikan performa tertinggi "
            f"dengan Accuracy sekitar {BEST_ACCURACY:.2%} "
            f"dan Macro F1 sekitar {BEST_F1:.2%}."
        ),

        (
            "Konfigurasi DTW + 5NN memberikan hasil yang "
            "lebih tinggi dibandingkan DTW + 1NN dan "
            "DTW + 3NN pada hasil evaluasi yang digunakan."
        ),

        (
            "SVM RBF menghasilkan Accuracy sekitar "
            "68,67% dan Macro F1 sekitar 67,41%."
        ),

        (
            "Pada SVM, beberapa kesalahan klasifikasi "
            "yang cukup sering muncul adalah 6→3, 0→2, "
            "4→2, dan 9→0."
        ),

        (
            "Digit 0 dan 9 cenderung memiliki durasi "
            "lebih panjang, sedangkan digit 2 cenderung "
            "lebih pendek."
        ),

        (
            "Durasi memiliki ukuran efek paling besar "
            "dibandingkan variabel pitch yang diuji, "
            "dengan eta squared sekitar 0,123."
        ),

        (
            "Dari 2.481 rekaman dengan pitch yang cukup "
            "andal, median perubahan pitch adalah "
            "sekitar −1,70 semitone."
        ),

        (
            "Secara umum, pola intonasi dari awal hingga "
            "akhir ucapan cenderung menurun."
        ),
    ]

    for item in findings:

        st.markdown(
            f"- {item}"
        )

    st.markdown("---")

    st.subheader(
        "Kesimpulan"
    )

    st.success(
        f"Berdasarkan hasil eksperimen pada notebook, "
        f"{BEST_MODEL} merupakan konfigurasi dengan "
        f"performa tertinggi pada skema evaluasi yang digunakan."
    )

    st.write(
        "Hasil analisis juga menunjukkan bahwa karakteristik "
        "audio seperti durasi dan pitch memiliki perbedaan "
        "antar digit. Selain itu, performa model masih "
        "bervariasi antar speaker sehingga karakteristik "
        "pembicara tetap menjadi salah satu faktor yang "
        "perlu diperhatikan."
    )

    st.markdown("---")

    st.subheader(
        "Catatan Metodologis"
    )

    st.write(
        "Evaluasi klasifikasi menggunakan Leave-One-Speaker-Out "
        "(LOSO), sehingga model diuji pada speaker yang tidak "
        "digunakan dalam proses training pada fold tersebut."
    )

    st.write(
        "Dashboard ini menampilkan hasil eksperimen yang "
        "sudah diperoleh pada notebook. Dashboard tidak "
        "melakukan training ulang DTW pada saat aplikasi "
        "dibuka karena proses DTW pada seluruh dataset "
        "cukup berat untuk deployment Streamlit sederhana."
    )

    st.caption(
        "ADS W11 — Speech Digit Analysis"
    )
