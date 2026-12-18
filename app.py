import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import librosa
import librosa.display
import matplotlib.pyplot as plt
import io
import zipfile
import re
import random

st.set_page_config(
    page_title="SonicLab | Speech Analytics",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #080d19;
    color: #eef2ff;
}

[data-testid="stSidebar"] {
    background: #0d1424;
    border-right: 1px solid #202b43;
}

[data-testid="stHeader"] {
    background: rgba(8,13,25,0.9);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.hero {
    background:
        radial-gradient(circle at 85% 20%, rgba(48,211,180,.22), transparent 28%),
        linear-gradient(120deg,#17233c 0%,#101a2e 55%,#132b36 100%);
    border: 1px solid #2b4056;
    border-radius: 24px;
    padding: 30px 34px;
    margin-bottom: 22px;
}

.eyebrow {
    color:#64e4c5;
    text-transform:uppercase;
    letter-spacing:2px;
    font-size:11px;
    font-weight:700;
}

.hero h1 {
    font-family:'Space Grotesk';
    font-size:38px;
    line-height:1.1;
    margin:8px 0 10px;
    color:#f7faff;
}

.hero p {
    color:#b6c4d8;
    font-size:15px;
    max-width:760px;
}

.section-title {
    font-family:'Space Grotesk';
    font-size:23px;
    font-weight:700;
    color:#f4f7ff;
    margin:18px 0 4px;
}

.section-sub {
    color:#91a2bb;
    font-size:13px;
    margin-bottom:16px;
}

.metric {
    background:linear-gradient(145deg,#141f33,#101827);
    border:1px solid #27364f;
    border-radius:17px;
    padding:17px 19px;
    min-height:112px;
}

.metric-label {
    color:#9aabc3;
    font-size:12px;
    font-weight:600;
    text-transform:uppercase;
}

.metric-value {
    color:#f5f8ff;
    font-family:'Space Grotesk';
    font-size:29px;
    font-weight:700;
    margin-top:7px;
}

.metric-note {
    color:#65d9bd;
    font-size:11px;
}

.panel {
    background:#101929;
    border:1px solid #24334b;
    border-radius:18px;
    padding:18px 20px;
}

.insight {
    background:linear-gradient(120deg,rgba(41,193,164,.12),rgba(69,130,230,.08));
    border:1px solid rgba(91,218,190,.3);
    border-radius:15px;
    padding:16px 18px;
    color:#d7e9ed;
}

.small-muted {
    color:#91a2bb;
    font-size:12px;
}

.stTabs [data-baseweb="tab-list"] {
    gap:8px;
}

.stTabs [data-baseweb="tab"] {
    background:#111b2d;
    border-radius:10px 10px 0 0;
    padding:10px 18px;
    color:#aab8ce;
}

.stTabs [aria-selected="true"] {
    background:#1a3040;
    color:#68e2c4;
}

div[data-testid="stAudio"] {
    margin-top:10px;
}

.stDownloadButton button {
    width:100%;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# COLOR & CHART SETTINGS
# =========================================================

TEAL = "#58d9bd"
BLUE = "#6c9eff"
PURPLE = "#a78bfa"
ORANGE = "#ffb86b"

PLOT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#dbe5f5", family="DM Sans"),
    margin=dict(l=20,r=20,t=45,b=20),
    xaxis=dict(gridcolor="#26344b"),
    yaxis=dict(gridcolor="#26344b")
)

# =========================================================
# MODEL RESULTS
# =========================================================

model_df = pd.DataFrame([
    ["DTW + 1NN", 0.641000, 0.631452],
    ["DTW + 3NN", 0.789667, 0.781894],
    ["DTW + 5NN", 0.804000, 0.794890],
    ["SVM RBF", 0.686333, 0.673789]
], columns=["Metode","Accuracy","Macro F1"])

model_df["Rata-rata"] = model_df[["Accuracy","Macro F1"]].mean(axis=1)

svm_class = pd.DataFrame({
    "Digit": list(range(10)),
    "Precision":[.6070,.6647,.5746,.5729,.9227,.6667,.5993,.7624,.8776,.7677],
    "Recall":[.4067,.7600,.8733,.7333,.7167,.6867,.5733,.7700,.8367,.5067],
    "F1-score":[.4870,.7092,.6931,.6433,.8068,.6765,.5860,.7662,.8567,.6104],
    "Support":[300]*10
})

speaker_svm = pd.DataFrame({
    "Speaker":["George","Jackson","Lucas","Nicolas","Theo","Yweweler"],
    "Accuracy":[.436,.766,.674,.588,.884,.770],
    "Macro F1":[.387996,.758197,.673256,.582195,.884632,.756458]
})

speaker_dtw = pd.DataFrame({
    "Speaker":["George","Jackson","Lucas","Nicolas","Theo","Yweweler"],
    "DTW + 1NN":[.536,.830,.506,.414,.840,.720],
    "DTW + 3NN":[.654,.870,.912,.564,.888,.850],
    "DTW + 5NN":[.622,.870,.940,.634,.922,.836]
})

confusions = pd.DataFrame([
    [6,3,54],
    [0,2,52],
    [4,2,45],
    [9,0,43],
    [7,2,40],
    [8,6,39],
    [6,7,34],
    [9,1,34],
    [0,1,34],
    [9,3,31]
], columns=["Digit asli","Diprediksi sebagai","Jumlah"])

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def metric_card(label, value, note=""):
    st.markdown(f"""
    <div class="metric">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)

def heading(title, subtitle):
    st.markdown(
        f'<div class="section-title">{title}</div>'
        f'<div class="section-sub">{subtitle}</div>',
        unsafe_allow_html=True
    )

def chart_style(fig, height=350):
    fig.update_layout(**PLOT, height=height)
    return fig

def parse_filename(filename):
    """
    Membaca metadata FSDD.
    Contoh:
    0_george_0.wav
    """
    name = filename.lower().split("/")[-1]

    match = re.match(r"([0-9])_([^_]+)_([0-9]+)\.wav$", name)

    if match:
        digit = int(match.group(1))
        speaker = match.group(2).capitalize()
        recording = int(match.group(3))
        return digit, speaker, recording

    return None, "Unknown", None

def load_audio_bytes(audio_bytes, sr=8000):
    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=sr, mono=True)
    return y, sr

def calculate_audio_features(audio_bytes):
    y, sr = load_audio_bytes(audio_bytes)

    duration = len(y) / sr

    try:
        f0 = librosa.yin(
            y,
            fmin=60,
            fmax=400,
            sr=sr
        )

        f0 = f0[np.isfinite(f0)]

        if len(f0) > 0:
            pitch_median = float(np.median(f0))
        else:
            pitch_median = np.nan

    except Exception:
        pitch_median = np.nan

    return y, sr, duration, pitch_median

def create_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(11,3))
    librosa.display.waveshow(
        y,
        sr=sr,
        ax=ax,
        color=TEAL
    )
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    return fig

def create_mfcc(y, sr):
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13
    )

    fig, ax = plt.subplots(figsize=(11,4))
    img = librosa.display.specshow(
        mfcc,
        x_axis="time",
        ax=ax
    )
    ax.set_title("MFCC — 13 Koefisien")
    ax.set_ylabel("MFCC")
    ax.set_xlabel("Waktu (detik)")
    fig.colorbar(img, ax=ax)
    fig.tight_layout()
    return fig

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown("## 🎙️ SONICLAB")
st.sidebar.caption("Speech Analytics Dashboard")

page = st.sidebar.radio(
    "NAVIGASI",
    [
        "Overview",
        "Performa Model",
        "Karakteristik Suara",
        "Eksplorasi Audio"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("**Dataset**")
st.sidebar.markdown("Free Spoken Digit Dataset")
st.sidebar.markdown("3.000 audio · 10 digit · 6 speaker")

st.sidebar.divider()

st.sidebar.markdown("### 📂 Upload Dataset")

uploaded_audio = st.sidebar.file_uploader(
    "Upload WAV atau ZIP",
    type=["wav","zip"],
    help="Upload satu file WAV atau ZIP berisi dataset FSDD."
)

uploaded_csv = st.sidebar.file_uploader(
    "Opsional: Upload CSV",
    type=["csv"],
    help="CSV digunakan hanya untuk hasil analisis tambahan."
)

# =========================================================
# LOAD AUDIO DATA
# =========================================================

audio_files = {}

if uploaded_audio is not None:

    if uploaded_audio.name.lower().endswith(".wav"):
        audio_files[uploaded_audio.name] = uploaded_audio.getvalue()

    elif uploaded_audio.name.lower().endswith(".zip"):

        try:
            with zipfile.ZipFile(uploaded_audio) as z:
                for file_name in z.namelist():
                    if file_name.lower().endswith(".wav"):
                        audio_files[file_name] = z.read(file_name)

        except Exception as e:
            st.sidebar.error(f"Gagal membaca ZIP: {e}")

# =========================================================
# CSV OPTIONAL
# =========================================================

csv_data = None

if uploaded_csv is not None:
    try:
        csv_data = pd.read_csv(uploaded_csv)
    except Exception as e:
        st.sidebar.error(f"CSV error: {e}")

# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">
        AUDIO INTELLIGENCE · FINAL PROJECT
    </div>
    <h1>
        Understanding Speech,<br>
        One Digit at a Time.
    </h1>
    <p>
        Dashboard interaktif untuk mengeksplorasi pengenalan
        angka dari suara, membandingkan performa model,
        dan memahami karakteristik audio melalui MFCC,
        DTW, pitch, intonasi, serta durasi.
    </p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# PAGE 1 — OVERVIEW
# =========================================================

if page == "Overview":

    heading(
        "Project at a glance",
        "Ringkasan dataset dan hasil eksperimen."
    )

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        metric_card(
            "Total Rekaman",
            "3.000",
            "Free Spoken Digit Dataset"
        )

    with c2:
        metric_card(
            "Kelas Digit",
            "10",
            "Digit 0 sampai 9"
        )

    with c3:
        metric_card(
            "Jumlah Speaker",
            "6",
            "George hingga Yweweler"
        )

    with c4:
        metric_card(
            "Model Terbaik",
            "80,40%",
            "DTW + 5NN"
        )

    st.write("")

    left,right = st.columns([1.25,1])

    with left:
        heading(
            "Model Performance",
            "Perbandingan Accuracy dan Macro F1."
        )

        mlong = model_df.melt(
            id_vars="Metode",
            value_vars=["Accuracy","Macro F1"],
            var_name="Metrik",
            value_name="Skor"
        )

        fig = px.bar(
            mlong,
            x="Metode",
            y="Skor",
            color="Metrik",
            barmode="group",
            color_discrete_sequence=[TEAL,BLUE],
            text_auto=".1%"
        )

        fig.update_yaxes(
            range=[0,1],
            tickformat=".0%"
        )

        st.plotly_chart(
            chart_style(fig,370),
            use_container_width=True
        )

    with right:
        heading(
            "Dataset Composition",
            "Distribusi rekaman audio."
        )

        fig = go.Figure()

        fig.add_trace(
            go.Pie(
                labels=["Dataset FSDD"],
                values=[3000],
                hole=.72,
                marker=dict(colors=[TEAL]),
                textinfo="none",
                showlegend=False
            )
        )

        fig.add_annotation(
            text="<b>3.000</b><br>audio",
            x=.5,
            y=.5,
            showarrow=False,
            font=dict(
                size=22,
                color="#f5f8ff"
            )
        )

        st.plotly_chart(
            chart_style(fig,280),
            use_container_width=True
        )

        st.caption(
            "10 kelas digit dengan total 3.000 rekaman."
        )

    heading(
        "Key Findings",
        "Temuan utama dari eksperimen."
    )

    a,b,c = st.columns(3)

    with a:
        st.markdown("""
        <div class="insight">
        <b>01 · Model</b><br><br>
        DTW + 5NN menghasilkan performa tertinggi
        dengan Accuracy 80,40% dan Macro F1 79,49%.
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="insight">
        <b>02 · Pitch</b><br><br>
        Pitch dapat diukur secara andal pada 2.481
        rekaman atau sekitar 82,7% dari keseluruhan audio.
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="insight">
        <b>03 · Speech</b><br><br>
        Karakteristik suara dapat berbeda antar speaker,
        sehingga variasi pembicara menjadi salah satu
        faktor penting dalam pengenalan digit.
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# PAGE 2 — MODEL PERFORMANCE
# =========================================================

elif page == "Performa Model":

    heading(
        "Model Performance Lab",
        "Perbandingan performa metode klasifikasi."
    )

    best = model_df.sort_values(
        "Rata-rata",
        ascending=False
    ).iloc[0]

    c1,c2,c3 = st.columns(3)

    with c1:
        metric_card(
            "Best Model",
            best["Metode"],
            "Rata-rata Accuracy dan Macro F1"
        )

    with c2:
        metric_card(
            "Accuracy",
            f'{best["Accuracy"]:.2%}',
            "DTW + 5NN"
        )

    with c3:
        metric_card(
            "Macro F1",
            f'{best["Macro F1"]:.2%}',
            "DTW + 5NN"
        )

    st.write("")

    left,right = st.columns([1.2,1])

    with left:
        heading(
            "Model Comparison",
            "Accuracy dan Macro F1."
        )

        long = model_df.melt(
            id_vars="Metode",
            value_vars=["Accuracy","Macro F1"],
            var_name="Metrik",
            value_name="Skor"
        )

        fig = px.bar(
            long,
            x="Metode",
            y="Skor",
            color="Metrik",
            barmode="group",
            color_discrete_sequence=[TEAL,BLUE],
            text_auto=".1%"
        )

        fig.update_yaxes(
            range=[0,1],
            tickformat=".0%"
        )

        st.plotly_chart(
            chart_style(fig,390),
            use_container_width=True
        )

    with right:
        heading(
            "Model Ranking",
            "Ranking berdasarkan rata-rata Accuracy dan Macro F1."
        )

        rank = model_df.sort_values(
            "Rata-rata",
            ascending=True
        )

        fig = px.bar(
            rank,
            x="Rata-rata",
            y="Metode",
            orientation="h",
            text="Rata-rata",
            color="Rata-rata",
            color_continuous_scale=["#34506b",TEAL]
        )

        fig.update_xaxes(
            range=[0,1],
            tickformat=".0%"
        )

        fig.update_traces(
            texttemplate="%{x:.2%}",
            textposition="outside"
        )

        st.plotly_chart(
            chart_style(fig,390),
            use_container_width=True
        )

    heading(
        "Performance per Speaker",
        "Pilih konfigurasi DTW-kNN untuk melihat performa setiap speaker."
    )

    selected = st.selectbox(
        "Pilih Model",
        [
            "DTW + 1NN",
            "DTW + 3NN",
            "DTW + 5NN"
        ]
    )

    fig = px.bar(
        speaker_dtw,
        x="Speaker",
        y=selected,
        color=selected,
        color_continuous_scale=["#34506b",PURPLE],
        text_auto=".1%"
    )

    fig.update_yaxes(
        range=[0,1],
        tickformat=".0%"
    )

    st.plotly_chart(
        chart_style(fig,330),
        use_container_width=True
    )

    with st.expander("Lihat tabel hasil model"):
        st.dataframe(
            model_df.style.format({
                "Accuracy":"{:.2%}",
                "Macro F1":"{:.2%}",
                "Rata-rata":"{:.2%}"
            }),
            use_container_width=True
        )

    heading(
        "SVM RBF Performance",
        "Performa SVM berdasarkan speaker."
    )

    fig = px.bar(
        speaker_svm,
        x="Speaker",
        y="Accuracy",
        color="Accuracy",
        color_continuous_scale=["#34445f",BLUE],
        text_auto=".1%"
    )

    fig.update_yaxes(
        range=[0,1],
        tickformat=".0%"
    )

    st.plotly_chart(
        chart_style(fig,320),
        use_container_width=True
    )

    heading(
        "Classification Report · SVM RBF",
        "Precision, Recall, dan F1-score per digit."
    )

    chosen = st.multiselect(
        "Pilih Digit",
        list(range(10)),
        default=list(range(10))
    )

    cls = svm_class[
        svm_class["Digit"].isin(chosen)
    ]

    fig = px.bar(
        cls.melt(
            id_vars="Digit",
            value_vars=[
                "Precision",
                "Recall",
                "F1-score"
            ],
            var_name="Metrik",
            value_name="Skor"
        ),
        x="Digit",
        y="Skor",
        color="Metrik",
        barmode="group",
        color_discrete_sequence=[
            TEAL,BLUE,PURPLE
        ],
        text_auto=".2f"
    )

    fig.update_yaxes(range=[0,1])

    st.plotly_chart(
        chart_style(fig,350),
        use_container_width=True
    )

    st.dataframe(
        cls.style.format({
            "Precision":"{:.4f}",
            "Recall":"{:.4f}",
            "F1-score":"{:.4f}"
        }),
        use_container_width=True
    )

    heading(
        "Most Frequent Misclassifications",
        "Kesalahan klasifikasi yang paling sering terjadi."
    )

    st.dataframe(
        confusions,
        use_container_width=True,
        hide_index=True
    )

# =========================================================
# PAGE 3 — VOICE CHARACTERISTICS
# =========================================================

elif page == "Karakteristik Suara":

    heading(
        "Voice Characteristics",
        "Analisis karakteristik pitch, intonasi, dan durasi."
    )

    c1,c2,c3 = st.columns(3)

    with c1:
        metric_card(
            "Pitch Reliable",
            "82,7%",
            "2.481 dari 3.000 rekaman"
        )

    with c2:
        metric_card(
            "Median F0",
            "124 Hz",
            "Rekaman dengan pitch andal"
        )

    with c3:
        metric_card(
            "Median Pitch Change",
            "−1,70 st",
            "Intonasi cenderung menurun"
        )

    st.write("")

    tab1,tab2,tab3 = st.tabs([
        "Pitch · YIN vs PYIN",
        "Intonasi",
        "Durasi"
    ])

    with tab1:

        heading(
            "Pitch Estimation",
            "Perbandingan hasil estimasi pitch."
        )

        p1,p2,p3 = st.columns(3)

        with p1:
            metric_card(
                "Korelasi F0",
                "0,96",
                "YIN dan PYIN"
            )

        with p2:
            metric_card(
                "Median Selisih",
                "2,5 cent",
                "Selisih absolut"
            )

        with p3:
            metric_card(
                "Selisih < 100 cent",
                "98,7%",
                "Frame yang dibandingkan"
            )

        st.markdown("""
        <div class="insight">
        PYIN digunakan sebagai acuan analisis selanjutnya
        karena menyediakan keputusan voiced/unvoiced dan
        memberikan estimasi kontur pitch yang lebih stabil
        pada data yang dianalisis.
        </div>
        """, unsafe_allow_html=True)

    with tab2:

        heading(
            "Intonation Analysis",
            "Perubahan pitch dari awal hingga akhir ucapan."
        )

        st.markdown("""
        <div class="insight">
        Mayoritas ucapan mengalami penurunan pitch.
        Perbedaan intonasi antar digit signifikan secara statistik,
        tetapi ukuran efeknya relatif kecil (η² = 0,026).
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.markdown("""
        - Digit 2 dan 3 menunjukkan penurunan median paling curam.
        - Digit 6 cenderung memiliki perubahan pitch yang lebih datar.
        - Digit 9 memiliki proporsi intonasi naik yang relatif tinggi.
        """)

    with tab3:

        heading(
            "Speech Duration",
            "Durasi ucapan setelah silence trimming."
        )

        d1,d2,d3 = st.columns(3)

        with d1:
            metric_card(
                "Rata-rata Durasi",
                "0,419 detik",
                "SD 0,118 detik"
            )

        with d2:
            metric_card(
                "Digit Terpanjang",
                "0",
                "Rata-rata 0,493 detik"
            )

        with d3:
            metric_card(
                "Digit Terpendek",
                "2",
                "Rata-rata 0,371 detik"
            )

        st.markdown("""
        <div class="insight">
        Pengaruh speaker terhadap durasi
        (η² = 0,258) lebih kuat dibanding
        pengaruh digit (η² = 0,123).
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# PAGE 4 — AUDIO EXPLORER
# =========================================================

elif page == "Eksplorasi Audio":

    heading(
        "Explore Your Audio",
        "Eksplorasi langsung file audio dari Free Spoken Digit Dataset."
    )

    if len(audio_files) == 0:

        st.markdown("""
        <div class="panel">
        <b>🎙️ Belum ada audio yang dimuat</b><br><br>
        Upload satu file <b>.wav</b> atau file <b>.zip</b>
        yang berisi dataset audio melalui sidebar.
        <br><br>
        Untuk FSDD, kamu dapat langsung mengunggah ZIP dataset
        tanpa mengubah file audio menjadi CSV.
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "Tips: jika menggunakan seluruh FSDD, upload folder "
            "recordings dalam bentuk ZIP."
        )

    else:

        metadata = []

        for filename in audio_files.keys():

            digit, speaker, recording = parse_filename(filename)

            metadata.append({
                "File": filename,
                "Digit": digit,
                "Speaker": speaker,
                "Recording": recording
            })

        audio_df = pd.DataFrame(metadata)

        heading(
            "Dataset Loaded",
            "Metadata dibaca otomatis dari nama file audio."
        )

        c1,c2,c3,c4 = st.columns(4)

        with c1:
            metric_card(
                "Audio",
                f"{len(audio_df):,}",
                "File WAV berhasil dibaca"
            )

        with c2:
            metric_card(
                "Digit",
                str(audio_df["Digit"].nunique()),
                "Kelas terdeteksi"
            )

        with c3:
            metric_card(
                "Speaker",
                str(audio_df["Speaker"].nunique()),
                "Speaker terdeteksi"
            )

        with c4:
            metric_card(
                "Format",
                "WAV",
                "Audio mono"
            )

        st.write("")

        heading(
            "Filter Audio",
            "Gunakan filter untuk mempersempit audio yang ingin dianalisis."
        )

        f1,f2,f3 = st.columns([1,1,1])

        with f1:
            digit_options = sorted(
                audio_df["Digit"].dropna().unique().tolist()
            )

            selected_digits = st.multiselect(
                "Pilih Digit",
                digit_options,
                default=digit_options
            )

        with f2:
            speaker_options = sorted(
                audio_df["Speaker"].dropna().unique().tolist()
            )

            selected_speakers = st.multiselect(
                "Pilih Speaker",
                speaker_options,
                default=speaker_options
            )

        filtered_df = audio_df[
            audio_df["Digit"].isin(selected_digits) &
            audio_df["Speaker"].isin(selected_speakers)
        ].copy()

        with f3:
            st.metric(
                "Audio Setelah Filter",
                f"{len(filtered_df):,}"
            )

        if len(filtered_df) == 0:

            st.warning(
                "Tidak ada audio yang sesuai dengan filter."
            )

        else:

            heading(
                "Audio Explorer",
                "Pilih satu rekaman untuk melihat sinyal dan karakteristik audionya."
            )

            selected_file = st.selectbox(
                "Pilih Audio",
                filtered_df["File"].tolist()
            )

            selected_bytes = audio_files[selected_file]

            digit, speaker, recording = parse_filename(
                selected_file
            )

            y, sr, duration, pitch_median = calculate_audio_features(
                selected_bytes
            )

            st.audio(
                selected_bytes,
                format="audio/wav"
            )

            st.write("")

            c1,c2,c3,c4 = st.columns(4)

            with c1:
                metric_card(
                    "Digit",
                    str(digit),
                    "Label dari nama file"
                )

            with c2:
                metric_card(
                    "Speaker",
                    speaker,
                    "Speaker rekaman"
                )

            with c3:
                metric_card(
                    "Durasi",
                    f"{duration:.3f} s",
                    "Setelah audio loading"
                )

            with c4:

                if np.isnan(pitch_median):
                    pitch_text = "N/A"
                else:
                    pitch_text = f"{pitch_median:.1f} Hz"

                metric_card(
                    "Median Pitch",
                    pitch_text,
                    "Estimasi YIN"
                )

            st.write("")

            tab1,tab2,tab3 = st.tabs([
                "Waveform",
                "MFCC",
                "Audio Information"
            ])

            with tab1:

                heading(
                    "Waveform",
                    "Representasi amplitudo terhadap waktu."
                )

                fig = create_waveform(
                    y,
                    sr
                )

                st.pyplot(
                    fig,
                    use_container_width=True
                )

                plt.close(fig)

            with tab2:

                heading(
                    "MFCC",
                    "Mel-Frequency Cepstral Coefficients untuk merepresentasikan karakteristik spektral suara."
                )

                fig = create_mfcc(
                    y,
                    sr
                )

                st.pyplot(
                    fig,
                    use_container_width=True
                )

                plt.close(fig)

            with tab3:

                info_df = pd.DataFrame({
                    "Informasi":[
                        "Nama File",
                        "Digit",
                        "Speaker",
                        "Nomor Rekaman",
                        "Sampling Rate",
                        "Durasi",
                        "Median Pitch"
                    ],
                    "Nilai":[
                        selected_file,
                        digit,
                        speaker,
                        recording,
                        f"{sr} Hz",
                        f"{duration:.3f} detik",
                        (
                            "N/A"
                            if np.isnan(pitch_median)
                            else f"{pitch_median:.2f} Hz"
                        )
                    ]
                })

                st.dataframe(
                    info_df,
                    use_container_width=True,
                    hide_index=True
                )

            st.write("")

            heading(
                "Dataset Preview",
                "Metadata audio yang sedang dimuat."
            )

            st.dataframe(
                filtered_df.head(500),
                use_container_width=True,
                hide_index=True
            )

            csv_export = filtered_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Export Metadata Filter",
                csv_export,
                file_name="metadata_audio_filtered.csv",
                mime="text/csv"
            )

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div style='text-align:center;color:#72839d;font-size:12px'>
SONICLAB · Speech Recognition & Audio Analytics
<br>
Built with Streamlit
</div>
""", unsafe_allow_html=True)
