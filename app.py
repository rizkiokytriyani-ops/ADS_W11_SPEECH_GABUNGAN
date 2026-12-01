import re
import io
import numpy as np
import pandas as pd
import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Speech Digit Analysis Dashboard",
    page_icon="🎙️",
    layout="wide",
)

# ============================================================
# Project constants taken from the accompanying notebook
# ============================================================
N_AUDIO = 3000
N_DIGITS = 10
N_SPEAKERS = 6
SPEAKERS = ["Lucas", "Yweweler", "George", "Nicolas", "Theo", "Jackson"]

DIGIT_COUNTS = {i: 300 for i in range(10)}
SPEAKER_COUNTS = {s: 500 for s in SPEAKERS}

# Values explicitly reported in the notebook
MODEL_RESULTS = pd.DataFrame({
    "Method": ["DTW + 3NN", "SVM RBF"],
    "Accuracy": [0.7017, 0.6867],
    "Macro F1": [0.6947, 0.6741],
})

NOTEBOOK_CONCLUSIONS = [
    "DTW + 3NN merupakan metode terbaik pada evaluasi LOSO dengan Accuracy 70,17% dan Macro F1 69,47%.",
    "SVM RBF berada pada posisi kedua dengan Accuracy 68,67% dan Macro F1 67,41%.",
    "Pitch absolut lebih banyak mencerminkan perbedaan antar speaker daripada antar digit.",
    "Pola intonasi umum cenderung menurun, dengan median perubahan sekitar -1,70 semitone.",
    "Digit 0 dan 9 cenderung memiliki durasi lebih panjang, sedangkan digit 2 lebih pendek.",
    "Notebook mencatat bahwa durasi dan ketersediaan pitch yang kurang andal berkaitan dengan lebih banyak kesalahan DTW + 3NN, tetapi hubungan tersebut bersifat deskriptif/korelasional.",
]


def safe_load_audio(uploaded_file):
    """Load an uploaded WAV/audio file for dashboard analysis."""
    audio_bytes = uploaded_file.getvalue()
    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=True)
    return y, sr


def preprocess_audio(y):
    """Match the notebook's silence removal + amplitude normalization."""
    y_trimmed, _ = librosa.effects.trim(y, top_db=30)

    max_amp = np.max(np.abs(y_trimmed))
    if max_amp > 0:
        y_normalized = y_trimmed / max_amp
    else:
        y_normalized = y_trimmed

    return y_normalized


def extract_mfcc_delta(y, sr):
    """Match the notebook's 13 MFCC + 13 Delta representation."""
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13,
        n_fft=256,
        hop_length=128,
    )

    n_frames = mfcc.shape[1]
    if n_frames >= 7:
        delta_width = 7
    elif n_frames >= 5:
        delta_width = 5
    elif n_frames >= 3:
        delta_width = 3
    else:
        raise ValueError(f"Audio terlalu pendek untuk menghitung Delta ({n_frames} frame).")

    delta = librosa.feature.delta(mfcc, width=delta_width)
    return mfcc, delta


def estimate_pitch(y, sr):
    """Pitch estimate using PYIN, following the notebook's analysis direction."""
    try:
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
        )

        valid = np.isfinite(f0)
        if valid.sum() == 0:
            return None

        f0_valid = f0[valid]
        return {
            "median": float(np.median(f0_valid)),
            "min": float(np.min(f0_valid)),
            "max": float(np.max(f0_valid)),
            "voiced_ratio": float(valid.mean()),
            "f0": f0,
        }
    except Exception:
        return None


def parse_fsdd_filename(filename):
    """
    FSDD filenames follow digit_speaker_index.wav.
    This is only used to display metadata when the uploaded filename follows
    the same naming convention; it is NOT a model prediction.
    """
    match = re.match(r"^([0-9])_([^_]+)_(\d+)\.wav$", filename, re.I)
    if not match:
        return None

    return {
        "digit": int(match.group(1)),
        "speaker": match.group(2),
        "index": int(match.group(3)),
    }


# ============================================================
# Sidebar
# ============================================================
st.sidebar.title("🎙️ Speech Dashboard")
st.sidebar.caption("FSDD — MFCC, DTW-kNN, SVM, Pitch & Duration")

page = st.sidebar.radio(
    "Navigasi",
    [
        "🏠 Overview",
        "📊 Dataset",
        "🤖 Model Performance",
        "🎧 Audio Analysis",
        "📝 Findings",
    ],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Dashboard ini dibuat berdasarkan hasil analisis pada notebook "
    "`ADS_W11_SPEECH_GABUNGAN`."
)


# ============================================================
# Overview
# ============================================================
if page == "🏠 Overview":
    st.title("🎙️ Speech Digit Analysis Dashboard")
    st.subheader("Free Spoken Digit Dataset (FSDD)")

    st.markdown(
        """
        Dashboard ini merangkum analisis pengenalan angka berbasis suara yang
        dilakukan pada notebook proyek. Pipeline utama mencakup preprocessing
        audio, ekstraksi MFCC + Delta, reduksi dimensi PCA, klasifikasi SVM RBF,
        DTW-kNN dengan evaluasi LOSO, serta analisis durasi, pitch, dan intonasi.
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Audio", f"{N_AUDIO:,}")
    c2.metric("Jumlah Digit", N_DIGITS)
    c3.metric("Jumlah Speaker", N_SPEAKERS)
    c4.metric("Model Terbaik", "DTW + 3NN")

    st.markdown("### Ringkasan performa")
    col1, col2 = st.columns(2)

    with col1:
        st.metric("DTW + 3NN Accuracy", "70,17%")
        st.metric("DTW + 3NN Macro F1", "69,47%")

    with col2:
        st.metric("SVM RBF Accuracy", "68,67%")
        st.metric("SVM RBF Macro F1", "67,41%")

    st.markdown("---")
    st.markdown(
        """
        **Catatan:** dashboard ini menampilkan hasil eksperimen yang sudah
        dilaporkan pada notebook. Dashboard tidak melakukan retraining DTW
        3NN setiap kali halaman dibuka karena notebook tidak menyimpan model
        DTW terlatih sebagai artefak dan proses DTW penuh pada 3.000 audio
        cukup berat untuk deployment sederhana.
        """
    )


# ============================================================
# Dataset
# ============================================================
elif page == "📊 Dataset":
    st.title("📊 Dataset Overview")

    tab1, tab2 = st.tabs(["Distribusi Digit", "Distribusi Speaker"])

    with tab1:
        digit_df = pd.DataFrame(
            {"Digit": list(DIGIT_COUNTS.keys()), "Jumlah": list(DIGIT_COUNTS.values())}
        )
        st.bar_chart(digit_df.set_index("Digit"))
        st.caption(
            "Notebook melaporkan 300 rekaman untuk masing-masing digit 0–9."
        )

    with tab2:
        speaker_df = pd.DataFrame(
            {"Speaker": list(SPEAKER_COUNTS.keys()), "Jumlah": list(SPEAKER_COUNTS.values())}
        )
        st.bar_chart(speaker_df.set_index("Speaker"))
        st.caption(
            "Notebook melaporkan 500 rekaman untuk masing-masing dari 6 speaker."
        )

    st.markdown("### Struktur data")
    structure = pd.DataFrame({
        "Variabel": ["path", "digit", "speaker", "index"],
        "Keterangan": [
            "Lokasi file audio",
            "Label angka 0–9",
            "Identitas pembicara",
            "Nomor rekaman",
        ],
    })
    st.dataframe(structure, use_container_width=True, hide_index=True)

    st.markdown("### Representasi fitur")
    f1, f2, f3 = st.columns(3)
    f1.metric("MFCC", "13")
    f2.metric("Delta MFCC", "13")
    f3.metric("Fixed-length SVM", "52 fitur")

    st.info(
        "Setiap audio diproses dengan silence removal dan normalisasi amplitudo. "
        "MFCC + Delta menghasilkan 26 fitur per frame, kemudian mean dan standard "
        "deviation digunakan untuk membentuk 52 fitur fixed-length untuk SVM."
    )


# ============================================================
# Model performance
# ============================================================
elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")

    st.markdown("### Perbandingan metode yang dilaporkan")
    st.dataframe(
        MODEL_RESULTS.style.format({
            "Accuracy": "{:.2%}",
            "Macro F1": "{:.2%}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    metric = st.selectbox("Pilih metrik", ["Accuracy", "Macro F1"])

    chart_df = MODEL_RESULTS.set_index("Method")[[metric]]
    st.bar_chart(chart_df, y=metric)

    st.markdown("### Evaluasi")
    st.success(
        "DTW + 3NN merupakan konfigurasi terbaik yang dilaporkan pada notebook "
        "dengan Accuracy 70,17% dan Macro F1 69,47%."
    )

    st.markdown(
        """
        **Skema evaluasi:** Leave-One-Speaker-Out (LOSO). Pada setiap iterasi,
        satu speaker digunakan sebagai data uji dan speaker lainnya sebagai
        data pelatihan.
        """
    )

    st.markdown("### Insight confusion matrix")
    st.write(
        "- Pada SVM, digit 2 memiliki 263 prediksi benar dan digit 8 memiliki 251 prediksi benar."
    )
    st.write(
        "- Kesalahan SVM yang cukup besar antara lain 6 → 3 sebanyak 54 kali, "
        "0 → 2 sebanyak 52 kali, 4 → 2 sebanyak 45 kali, dan 9 → 0 sebanyak 43 kali."
    )
    st.write(
        "- Pada DTW + 1NN, digit 1 dan 7 termasuk digit dengan jumlah prediksi benar yang tinggi."
    )
    st.write(
        "- Pada DTW + 5NN, digit 1 dilaporkan memiliki 290 prediksi benar."
    )


# ============================================================
# Audio analysis
# ============================================================
elif page == "🎧 Audio Analysis":
    st.title("🎧 Interactive Audio Analysis")

    st.write(
        "Upload satu file audio untuk melihat waveform, preprocessing, MFCC, "
        "Delta MFCC, durasi, dan estimasi pitch."
    )

    uploaded = st.file_uploader(
        "Upload file audio",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
    )

    if uploaded is None:
        st.info("Silakan upload file audio untuk memulai analisis.")
    else:
        try:
            y_original, sr = safe_load_audio(uploaded)
            duration_original = len(y_original) / sr

            y_processed = preprocess_audio(y_original)
            duration_processed = len(y_processed) / sr

            st.audio(uploaded)

            meta = parse_fsdd_filename(uploaded.name)

            c1, c2, c3 = st.columns(3)
            c1.metric("Sample Rate", f"{sr:,} Hz")
            c2.metric("Durasi Sebelum", f"{duration_original:.3f} s")
            c3.metric("Durasi Setelah", f"{duration_processed:.3f} s")

            if meta:
                st.info(
                    f"Nama file mengikuti format FSDD: digit **{meta['digit']}**, "
                    f"speaker **{meta['speaker']}**, index **{meta['index']}**. "
                    "Label tersebut berasal dari nama file, bukan hasil prediksi dashboard."
                )

            st.markdown("### 1. Waveform sebelum dan sesudah preprocessing")
            fig, axes = plt.subplots(2, 1, figsize=(12, 6))

            librosa.display.waveshow(y_original, sr=sr, ax=axes[0])
            axes[0].set_title("Sebelum Preprocessing")
            axes[0].set_xlabel("Time")
            axes[0].set_ylabel("Amplitude")

            librosa.display.waveshow(y_processed, sr=sr, ax=axes[1])
            axes[1].set_title("Setelah Preprocessing")
            axes[1].set_xlabel("Time")
            axes[1].set_ylabel("Amplitude")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            mfcc, delta = extract_mfcc_delta(y_processed, sr)

            st.markdown("### 2. MFCC")
            fig1, ax1 = plt.subplots(figsize=(12, 4))
            img1 = librosa.display.specshow(
                mfcc, x_axis="time", sr=sr, ax=ax1
            )
            fig1.colorbar(img1, ax=ax1)
            ax1.set_title("13 MFCC")
            ax1.set_ylabel("MFCC coefficient")
            st.pyplot(fig1)
            plt.close(fig1)

            st.markdown("### 3. Delta MFCC")
            fig2, ax2 = plt.subplots(figsize=(12, 4))
            img2 = librosa.display.specshow(
                delta, x_axis="time", sr=sr, ax=ax2
            )
            fig2.colorbar(img2, ax=ax2)
            ax2.set_title("13 Delta MFCC")
            ax2.set_ylabel("Delta coefficient")
            st.pyplot(fig2)
            plt.close(fig2)

            st.markdown("### 4. Pitch")
            pitch = estimate_pitch(y_processed, sr)

            if pitch is None:
                st.warning("Pitch tidak dapat diestimasi secara andal pada audio ini.")
            else:
                p1, p2, p3 = st.columns(3)
                p1.metric("Median F0", f"{pitch['median']:.0f} Hz")
                p2.metric("F0 Minimum", f"{pitch['min']:.0f} Hz")
                p3.metric("F0 Maximum", f"{pitch['max']:.0f} Hz")

                times = librosa.times_like(pitch["f0"], sr=sr)
                fig3, ax3 = plt.subplots(figsize=(12, 4))
                ax3.plot(times, pitch["f0"])
                ax3.set_title("Estimasi Pitch (PYIN)")
                ax3.set_xlabel("Time (s)")
                ax3.set_ylabel("Frequency (Hz)")
                st.pyplot(fig3)
                plt.close(fig3)

                st.caption(
                    f"Proporsi frame bersuara: {pitch['voiced_ratio']:.1%}"
                )

        except Exception as e:
            st.error(f"Audio tidak dapat diproses: {e}")


# ============================================================
# Findings
# ============================================================
else:
    st.title("📝 EDA Findings & Conclusion")

    for item in NOTEBOOK_CONCLUSIONS:
        st.markdown(f"- {item}")

    st.markdown("---")
    st.markdown("### Kesimpulan utama")
    st.success(
        "Pada eksperimen notebook, DTW + 3NN memberikan performa terbaik "
        "dibandingkan konfigurasi DTW-kNN lain dan SVM RBF."
    )

    st.markdown("### Catatan metodologis")
    st.warning(
        "Notebook mencatat bahwa enam speaker masing-masing menyumbang 500 "
        "rekaman. Karena itu, observasi tidak sepenuhnya independen. Notebook "
        "juga menekankan bahwa kesimpulan pitch, durasi, dan hubungan dengan "
        "kesalahan model bersifat deskriptif/korelasional, bukan bukti sebab-akibat."
    )

    st.markdown("### Ringkasan pipeline")
    pipeline = [
        "Audio WAV",
        "Silence removal + normalisasi",
        "MFCC + Delta MFCC",
        "52 fixed-length features untuk SVM",
        "PCA / visualisasi",
        "LOSO: SVM RBF",
        "LOSO: DTW + kNN",
        "Analisis durasi, pitch, dan intonasi",
    ]

    for i, step in enumerate(pipeline, 1):
        st.write(f"**{i}.** {step}")
