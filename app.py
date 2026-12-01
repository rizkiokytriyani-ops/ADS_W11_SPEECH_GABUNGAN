import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
import librosa.display
import io


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Speech Digit Classification",
    page_icon="🎙️",
    layout="wide"
)


# ============================================================
# CONSTANTS
# ============================================================

FMIN = 60
FMAX = 400
FRAME_LENGTH = 512
HOP_LENGTH = 128
MIN_VOICED = 8


DIGITS = list(range(10))


# ============================================================
# DATA FROM NOTEBOOK
# ============================================================

# Dataset information
N_RECORDINGS = 3000
N_DIGITS = 10
N_SPEAKERS = 6

SPEAKERS = [
    "George",
    "Jackson",
    "Lucas",
    "Nicolas",
    "Theo",
    "Yweweler"
]


# Model performance obtained from the notebook
# DTW + 3NN and SVM values are confirmed from the notebook.
# 1NN and 5NN are left as NaN until the final notebook output
# is available.

model_results = pd.DataFrame({
    "Model": [
        "DTW + 1NN",
        "DTW + 3NN",
        "DTW + 5NN",
        "SVM RBF"
    ],
    "Accuracy": [
        np.nan,
        0.7017,
        np.nan,
        0.6867
    ],
    "Macro F1": [
        np.nan,
        0.6947,
        np.nan,
        0.6741
    ]
})


# SVM performance by speaker
svm_speaker = pd.DataFrame({
    "Speaker": [
        "George",
        "Jackson",
        "Lucas",
        "Nicolas",
        "Theo",
        "Yweweler"
    ],
    "Accuracy": [
        0.4360,
        0.9020,
        0.7340,
        0.5520,
        0.8840,
        0.6160
    ]
})


# DTW + 3NN accuracy by digit
dtw_digit_accuracy = pd.DataFrame({
    "Digit": DIGITS,
    "Accuracy": [
        0.580,
        0.960,
        0.670,
        0.720,
        0.690,
        0.700,
        0.557,
        0.880,
        0.740,
        0.563
    ]
})


# Mean duration by digit
duration_by_digit = pd.DataFrame({
    "Digit": DIGITS,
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
        0.487
    ]
})


# Statistical analysis from notebook
statistical_results = pd.DataFrame({
    "Variable": [
        "Durasi",
        "Median F0",
        "F0 Minimum",
        "F0 Maximum",
        "Perubahan Pitch"
    ],
    "F ANOVA": [
        46.554513,
        17.599784,
        23.742735,
        9.393329,
        7.635802
    ],
    "p ANOVA": [
        5.266634e-79,
        1.443162e-28,
        2.537820e-39,
        3.633649e-14,
        3.959945e-11
    ],
    "H Kruskal": [
        380.082782,
        140.699416,
        203.581056,
        83.551438,
        90.689404
    ],
    "p Kruskal": [
        2.423409e-76,
        7.398041e-26,
        5.879068e-39,
        3.174270e-14,
        1.183873e-15
    ],
    "Eta Squared": [
        0.122908,
        0.059629,
        0.078801,
        0.032735,
        0.027059
    ]
})


# ============================================================
# FUNCTIONS
# ============================================================

def preprocess_audio(y):
    """
    Preprocessing used for audio analysis:
    1. Remove silence
    2. Normalize amplitude
    """

    # Remove silence
    y_trimmed, _ = librosa.effects.trim(
        y,
        top_db=30
    )

    # Amplitude normalization
    max_value = np.max(np.abs(y_trimmed))

    if max_value > 0:
        y_trimmed = y_trimmed / max_value

    return y_trimmed


def extract_mfcc_delta(y, sr):
    """
    Extract 13 MFCC + 13 Delta MFCC.
    Total = 26 features per frame.
    """

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13
    )

    delta = librosa.feature.delta(
        mfcc
    )

    sequence = np.vstack([
        mfcc,
        delta
    ])

    return sequence


def analyze_pitch(y, sr):
    """
    Pitch extraction using librosa.pyin.

    Parameters follow the notebook:
    FMIN = 60
    FMAX = 400
    FRAME_LENGTH = 512
    HOP_LENGTH = 128
    """

    try:

        f0, voiced_flag, voiced_prob = librosa.pyin(
            y,
            fmin=FMIN,
            fmax=FMAX,
            frame_length=FRAME_LENGTH,
            hop_length=HOP_LENGTH
        )

        if f0 is None:
            return None

        valid_f0 = f0[np.isfinite(f0)]

        if len(valid_f0) < MIN_VOICED:
            return None

        f0_median = np.median(valid_f0)
        f0_min = np.min(valid_f0)
        f0_max = np.max(valid_f0)

        voiced_ratio = np.mean(
            np.isfinite(f0)
        )

        # Pitch change in semitones
        valid_indices = np.where(
            np.isfinite(f0)
        )[0]

        d_st = np.nan

        if len(valid_indices) >= MIN_VOICED:

            first_values = valid_f0[
                :min(5, len(valid_f0))
            ]

            last_values = valid_f0[
                -min(5, len(valid_f0)):
            ]

            first_median = np.median(
                first_values
            )

            last_median = np.median(
                last_values
            )

            if first_median > 0:

                d_st = (
                    12
                    * np.log2(
                        last_median /
                        first_median
                    )
                )

        return {
            "f0": f0,
            "f0_median": f0_median,
            "f0_min": f0_min,
            "f0_max": f0_max,
            "voiced_ratio": voiced_ratio,
            "d_st": d_st
        }

    except Exception:
        return None


def format_score(value):
    """
    Format model score.
    """

    if pd.isna(value):
        return "Belum tersedia"

    return f"{value * 100:.2f}%"


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🎙️ Speech Digit")

st.sidebar.markdown(
    "Dashboard klasifikasi spoken digit "
    "berdasarkan hasil eksperimen pada notebook."
)

menu = st.sidebar.radio(
    "Menu",
    [
        "Overview",
        "Dataset & Features",
        "Model Performance",
        "Duration & Pitch",
        "Audio Analysis",
        "Findings"
    ]
)


# ============================================================
# OVERVIEW
# ============================================================

if menu == "Overview":

    st.title("🎙️ Speech Digit Classification")

    st.markdown(
        """
        Dashboard ini digunakan untuk melihat hasil analisis dan
        klasifikasi **spoken digit** menggunakan dataset
        **Free Spoken Digit Dataset (FSDD)**.

        Analisis mencakup preprocessing audio, ekstraksi MFCC,
        Delta MFCC, klasifikasi menggunakan DTW + kNN,
        SVM RBF, serta analisis durasi dan pitch.
        """
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Jumlah Rekaman",
        "3,000"
    )

    col2.metric(
        "Jumlah Digit",
        "10"
    )

    col3.metric(
        "Jumlah Speaker",
        "6"
    )

    col4.metric(
        "Model Terbaik",
        "DTW + 3NN"
    )

    st.markdown("---")

    st.subheader("Ringkasan Performa")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "DTW + 3NN Accuracy",
            "70.17%"
        )

    with col2:

        st.metric(
            "DTW + 3NN Macro F1",
            "69.47%"
        )

    st.info(
        "DTW + 3NN memberikan performa terbaik "
        "berdasarkan hasil eksperimen pada notebook."
    )


# ============================================================
# DATASET & FEATURES
# ============================================================

elif menu == "Dataset & Features":

    st.title("📊 Dataset & Features")

    st.subheader("Dataset")

    dataset_info = pd.DataFrame({
        "Informasi": [
            "Dataset",
            "Jumlah Rekaman",
            "Jumlah Digit",
            "Jumlah Speaker",
            "Rekaman per Digit",
            "Rekaman per Speaker"
        ],
        "Nilai": [
            "Free Spoken Digit Dataset (FSDD)",
            "3,000",
            "10",
            "6",
            "300",
            "500"
        ]
    })

    st.table(dataset_info)

    st.markdown("---")

    st.subheader("Speaker")

    speaker_df = pd.DataFrame({
        "Speaker": SPEAKERS
    })

    st.dataframe(
        speaker_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.subheader("Preprocessing")

    st.markdown(
        """
        Tahapan preprocessing yang digunakan:

        1. **Silence removal**
        2. **Amplitude normalization**
        3. Ekstraksi fitur MFCC
        4. Ekstraksi Delta MFCC
        """
    )

    st.markdown("---")

    st.subheader("Feature Extraction")

    feature_info = pd.DataFrame({
        "Feature": [
            "MFCC",
            "Delta MFCC",
            "Total Feature per Frame",
            "SVM Representation"
        ],
        "Description": [
            "13 MFCC coefficients",
            "13 Delta MFCC coefficients",
            "26 features",
            "Mean + Standard Deviation = 52 features"
        ]
    })

    st.table(feature_info)

    st.markdown("---")

    st.subheader("Evaluasi Model")

    st.write(
        "Model dievaluasi menggunakan skema "
        "**Leave-One-Speaker-Out (LOSO)** agar performa "
        "model dapat diuji pada speaker yang tidak digunakan "
        "dalam proses training."
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif menu == "Model Performance":

    st.title("📈 Model Performance")

    st.subheader("Perbandingan Model")

    display_results = model_results.copy()

    display_results["Accuracy"] = display_results[
        "Accuracy"
    ].apply(format_score)

    display_results["Macro F1"] = display_results[
        "Macro F1"
    ].apply(format_score)

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.subheader("Accuracy Comparison")

    # Only plot available results
    plot_df = model_results.dropna(
        subset=["Accuracy"]
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.bar(
        plot_df["Model"],
        plot_df["Accuracy"] * 100
    )

    ax.set_ylabel(
        "Accuracy (%)"
    )

    ax.set_ylim(
        0,
        100
    )

    ax.set_title(
        "Model Accuracy Comparison"
    )

    for i, value in enumerate(
        plot_df["Accuracy"] * 100
    ):

        ax.text(
            i,
            value + 1,
            f"{value:.2f}%",
            ha="center"
        )

    plt.xticks(
        rotation=15
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("---")

    st.subheader("DTW + 3NN")

    col1, col2 = st.columns(2)

    col1.metric(
        "Accuracy",
        "70.17%"
    )

    col2.metric(
        "Macro F1",
        "69.47%"
    )

    st.success(
        "DTW + 3NN merupakan model dengan performa "
        "terbaik berdasarkan hasil eksperimen."
    )

    st.markdown("---")

    st.subheader("SVM RBF")

    col1, col2 = st.columns(2)

    col1.metric(
        "Accuracy",
        "68.67%"
    )

    col2.metric(
        "Macro F1",
        "67.41%"
    )

    st.markdown("---")

    st.subheader("SVM Accuracy by Speaker")

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.bar(
        svm_speaker["Speaker"],
        svm_speaker["Accuracy"] * 100
    )

    ax.set_ylabel(
        "Accuracy (%)"
    )

    ax.set_ylim(
        0,
        100
    )

    ax.set_title(
        "SVM RBF Accuracy by Speaker"
    )

    for i, value in enumerate(
        svm_speaker["Accuracy"] * 100
    ):

        ax.text(
            i,
            value + 1,
            f"{value:.1f}%",
            ha="center"
        )

    plt.xticks(
        rotation=20
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("---")

    st.subheader("Confusion Errors pada SVM")

    confusion_errors = pd.DataFrame({
        "Actual → Predicted": [
            "6 → 3",
            "0 → 2",
            "4 → 2",
            "9 → 0"
        ],
        "Jumlah Kesalahan": [
            54,
            52,
            45,
            43
        ]
    })

    st.table(
        confusion_errors
    )

    st.markdown("---")

    st.subheader("Performa per Digit – DTW + 3NN")

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.bar(
        dtw_digit_accuracy["Digit"].astype(str),
        dtw_digit_accuracy["Accuracy"] * 100
    )

    ax.set_xlabel(
        "Digit"
    )

    ax.set_ylabel(
        "Accuracy (%)"
    )

    ax.set_ylim(
        0,
        100
    )

    ax.set_title(
        "DTW + 3NN Accuracy by Digit"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.info(
        "Digit 1 dan 7 memiliki akurasi relatif tinggi, "
        "sedangkan digit 0, 6, dan 9 memiliki performa "
        "yang relatif lebih rendah."
    )


# ============================================================
# DURATION & PITCH
# ============================================================

elif menu == "Duration & Pitch":

    st.title("🎵 Duration & Pitch")

    st.subheader("Durasi Rata-rata per Digit")

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.bar(
        duration_by_digit["Digit"].astype(str),
        duration_by_digit["Mean Duration"]
    )

    ax.set_xlabel(
        "Digit"
    )

    ax.set_ylabel(
        "Mean Duration (seconds)"
    )

    ax.set_title(
        "Mean Speech Duration by Digit"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("---")

    st.subheader("Hasil Uji Statistik")

    st.dataframe(
        statistical_results,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.subheader("Interpretasi")

    st.write(
        "Durasi menunjukkan perbedaan yang signifikan antar "
        "kelompok dengan ukuran efek terbesar dibandingkan "
        "variabel pitch lainnya."
    )

    st.write(
        "Nilai eta squared untuk durasi adalah sekitar "
        "**0.123**, sedangkan ukuran efek variabel pitch "
        "lebih kecil."
    )

    st.markdown("---")

    st.subheader("Pitch dan Intonasi")

    col1, col2 = st.columns(2)

    col1.metric(
        "Rekaman dengan Pitch Reliable",
        "2,481"
    )

    col2.metric(
        "Median Perubahan Pitch",
        "-1.70 semitone"
    )

    st.write(
        "Perubahan pitch dari awal menuju akhir ucapan "
        "secara umum menunjukkan kecenderungan menurun."
    )

    st.info(
        "Perbedaan intonasi antar digit signifikan secara "
        "statistik, tetapi ukuran efeknya relatif kecil."
    )


# ============================================================
# AUDIO ANALYSIS
# ============================================================

elif menu == "Audio Analysis":

    st.title("🎧 Audio Analysis")

    st.write(
        "Upload file audio untuk melihat waveform, "
        "MFCC, Delta MFCC, dan pitch menggunakan "
        "parameter yang digunakan pada analisis notebook."
    )

    uploaded_file = st.file_uploader(
        "Upload audio (.wav)",
        type=["wav"]
    )

    if uploaded_file is not None:

        try:

            # Load audio
            audio_bytes = uploaded_file.read()

            y, sr = librosa.load(
                io.BytesIO(audio_bytes),
                sr=None,
                mono=True
            )

            st.audio(
                audio_bytes,
                format="audio/wav"
            )

            st.markdown("---")

            # ------------------------------------------------
            # File information
            # ------------------------------------------------

            st.subheader("Audio Information")

            col1, col2, col3 = st.columns(3)

            duration = (
                len(y) / sr
            )

            col1.metric(
                "Sampling Rate",
                f"{sr} Hz"
            )

            col2.metric(
                "Duration",
                f"{duration:.2f} s"
            )

            col3.metric(
                "Samples",
                f"{len(y):,}"
            )

            # ------------------------------------------------
            # Preprocessing
            # ------------------------------------------------

            y_processed = preprocess_audio(
                y
            )

            st.markdown("---")

            # ------------------------------------------------
            # Waveform
            # ------------------------------------------------

            st.subheader("Waveform")

            fig, ax = plt.subplots(
                figsize=(12, 4)
            )

            librosa.display.waveshow(
                y_processed,
                sr=sr,
                ax=ax
            )

            ax.set_title(
                "Preprocessed Waveform"
            )

            ax.set_xlabel(
                "Time (s)"
            )

            ax.set_ylabel(
                "Amplitude"
            )

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

            # ------------------------------------------------
            # MFCC
            # ------------------------------------------------

            st.markdown("---")

            st.subheader(
                "MFCC & Delta MFCC"
            )

            sequence = extract_mfcc_delta(
                y_processed,
                sr
            )

            fig, axes = plt.subplots(
                2,
                1,
                figsize=(12, 8)
            )

            img1 = librosa.display.specshow(
                sequence[:13],
                x_axis="time",
                sr=sr,
                hop_length=HOP_LENGTH,
                ax=axes[0]
            )

            fig.colorbar(
                img1,
                ax=axes[0]
            )

            axes[0].set_title(
                "13 MFCC"
            )

            img2 = librosa.display.specshow(
                sequence[13:],
                x_axis="time",
                sr=sr,
                hop_length=HOP_LENGTH,
                ax=axes[1]
            )

            fig.colorbar(
                img2,
                ax=axes[1]
            )

            axes[1].set_title(
                "13 Delta MFCC"
            )

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

            # ------------------------------------------------
            # Pitch
            # ------------------------------------------------

            st.markdown("---")

            st.subheader(
                "Pitch"
            )

            pitch = analyze_pitch(
                y_processed,
                sr
            )

            if pitch is None:

                st.warning(
                    "Pitch tidak dapat diukur dengan cukup "
                    "baik pada audio ini."
                )

            else:

                p1, p2, p3 = st.columns(3)

                p1.metric(
                    "Median F0",
                    f"{pitch['f0_median']:.0f} Hz"
                )

                p2.metric(
                    "F0 Range",
                    f"{pitch['f0_min']:.0f}–"
                    f"{pitch['f0_max']:.0f} Hz"
                )

                p3.metric(
                    "Voiced Ratio",
                    f"{pitch['voiced_ratio']:.1%}"
                )

                if np.isfinite(
                    pitch["d_st"]
                ):

                    d_st = pitch["d_st"]

                    if d_st > 1.5:
                        label = "naik"

                    elif d_st < -1.5:
                        label = "turun"

                    else:
                        label = "datar"

                    st.metric(
                        "Perubahan Pitch",
                        f"{d_st:+.2f} semitone",
                        label
                    )

                times = librosa.times_like(
                    pitch["f0"],
                    sr=sr,
                    hop_length=HOP_LENGTH
                )

                fig, ax = plt.subplots(
                    figsize=(12, 4)
                )

                ax.plot(
                    times,
                    pitch["f0"]
                )

                ax.set_title(
                    "Pitch menggunakan PYIN"
                )

                ax.set_xlabel(
                    "Time (s)"
                )

                ax.set_ylabel(
                    "Frequency (Hz)"
                )

                plt.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

        except Exception as e:

            st.error(
                f"Audio tidak dapat diproses: {e}"
            )


# ============================================================
# FINDINGS
# ============================================================

elif menu == "Findings":

    st.title("📝 Findings")

    st.subheader(
        "Hasil Utama"
    )

    findings = [

        "DTW + 3NN memberikan performa terbaik "
        "dengan Accuracy 70,17% dan Macro F1 69,47%.",

        "SVM RBF menghasilkan Accuracy 68,67% "
        "dan Macro F1 67,41%.",

        "Pada SVM, beberapa digit masih sering "
        "tertukar, terutama 6→3, 0→2, 4→2, dan 9→0.",

        "Durasi berbeda secara signifikan antar digit "
        "dan speaker. Digit 0 dan 9 cenderung lebih "
        "panjang, sedangkan digit 2 lebih pendek.",

        "Median perubahan pitch dari awal ke akhir "
        "ucapan adalah −1,70 semitone sehingga pola "
        "intonasi secara umum cenderung menurun.",

        "Perbedaan intonasi antar digit signifikan, "
        "tetapi ukuran efeknya relatif kecil.",

        "Akurasi DTW + 3NN juga berbeda antar digit "
        "dan speaker sehingga karakteristik speaker "
        "masih berpengaruh terhadap hasil klasifikasi."
    ]

    for item in findings:

        st.markdown(
            f"- {item}"
        )

    st.markdown("---")

    st.subheader(
        "Kesimpulan"
    )

    st.write(
        "Berdasarkan eksperimen pada notebook, "
        "DTW + 3NN merupakan metode yang memberikan "
        "hasil terbaik untuk klasifikasi spoken digit "
        "pada dataset dan skema evaluasi yang digunakan. "
        "Analisis tambahan menunjukkan bahwa durasi, "
        "pitch, dan karakteristik speaker ikut berkaitan "
        "dengan variasi hasil klasifikasi."
    )

    st.caption(
        "Dashboard ini menampilkan hasil eksperimen "
        "yang sudah diperoleh di notebook dan menyediakan "
        "analisis audio interaktif untuk file baru."
    )
