import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="SonicLab | Speech Analytics",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM DESIGN
# =====================================================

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

[data-testid="stHeader"] {
    background: rgba(8, 13, 25, 0.9);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* =====================================================
   SIDEBAR
   ===================================================== */

[data-testid="stSidebar"] {
    background: #0d1424;
    border-right: 1px solid #202b43;
}

[data-testid="stSidebar"] * {
    color: #dbe5f5;
}

[data-testid="stSidebar"] .stMarkdown {
    color: #dbe5f5;
}

[data-testid="stSidebar"] label {
    color: #dbe5f5 !important;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #91a2bb !important;
}

[data-testid="stSidebar"] hr {
    border-color: #27364f;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #111b2d;
    border: 1px solid #2b4056;
    border-radius: 12px;
    padding: 10px;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: transparent;
    border: none;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    color: #f4f7ff !important;
    background: #1a3040;
    border: 1px solid #3a536d;
    border-radius: 8px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #dbe5f5 !important;
}

/* =====================================================
   HERO
   ===================================================== */

.hero {
    background:
        radial-gradient(
            circle at 85% 20%,
            rgba(48,211,180,.22),
            transparent 28%
        ),
        linear-gradient(
            120deg,
            #17233c 0%,
            #101a2e 55%,
            #132b36 100%
        );
    border: 1px solid #2b4056;
    border-radius: 24px;
    padding: 30px 34px;
    margin-bottom: 22px;
}

.eyebrow {
    color: #64e4c5;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 11px;
    font-weight: 700;
}

.hero h1 {
    font-family: 'Space Grotesk';
    font-size: 38px;
    line-height: 1.1;
    margin: 8px 0 10px;
    color: #f7faff;
}

.hero p {
    color: #b6c4d8;
    font-size: 15px;
    max-width: 760px;
    line-height: 1.7;
}

/* =====================================================
   SECTION
   ===================================================== */

.section-title {
    font-family: 'Space Grotesk';
    font-size: 23px;
    font-weight: 700;
    color: #f4f7ff;
    margin: 18px 0 4px;
}

.section-sub {
    color: #91a2bb;
    font-size: 13px;
    margin-bottom: 16px;
}

/* =====================================================
   METRIC
   ===================================================== */

.metric {
    background: linear-gradient(
        145deg,
        #141f33,
        #101827
    );
    border: 1px solid #27364f;
    border-radius: 17px;
    padding: 17px 19px;
    min-height: 112px;
}

.metric-label {
    color: #9aabc3;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
}

.metric-value {
    color: #f5f8ff;
    font-family: 'Space Grotesk';
    font-size: 29px;
    font-weight: 700;
    margin-top: 7px;
}

.metric-note {
    color: #65d9bd;
    font-size: 11px;
}

/* =====================================================
   PANEL
   ===================================================== */

.panel {
    background: #101929;
    border: 1px solid #24334b;
    border-radius: 18px;
    padding: 18px 20px;
}

/* =====================================================
   INSIGHT
   ===================================================== */

.insight {
    background: linear-gradient(
        120deg,
        rgba(41,193,164,.12),
        rgba(69,130,230,.08)
    );
    border: 1px solid rgba(91,218,190,.3);
    border-radius: 15px;
    padding: 16px 18px;
    color: #d7e9ed;
    line-height: 1.6;
}

.small-muted {
    color: #91a2bb;
    font-size: 12px;
}

/* =====================================================
   TABS
   ===================================================== */

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    background: #111b2d;
    border-radius: 10px 10px 0 0;
    padding: 10px 18px;
    color: #aab8ce;
}

.stTabs [aria-selected="true"] {
    background: #1a3040;
    color: #68e2c4;
}

/* =====================================================
   STREAMLIT METRIC
   ===================================================== */

div[data-testid="stMetric"] {
    background: #101929;
    border: 1px solid #27364f;
    border-radius: 15px;
    padding: 12px;
}

/* =====================================================
   DATAFRAME
   ===================================================== */

[data-testid="stDataFrame"] {
    border: 1px solid #27364f;
    border-radius: 12px;
}

/* =====================================================
   BUTTON
   ===================================================== */

.stDownloadButton button {
    background: #1a3040;
    color: #eaf7f4;
    border: 1px solid #3a536d;
    border-radius: 10px;
}

.stDownloadButton button:hover {
    background: #234456;
    border-color: #58d9bd;
}

/* =====================================================
   SELECTBOX & MULTISELECT
   ===================================================== */

div[data-baseweb="select"] > div {
    background: #111b2d;
    border-color: #2b4056;
}

/* =====================================================
   FOOTER
   ===================================================== */

.footer {
    text-align: center;
    color: #72839d;
    font-size: 12px;
    padding: 10px 0 0;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# COLOR & CHART SETTINGS
# =====================================================

PLOT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(
        color="#dbe5f5",
        family="DM Sans"
    ),
    margin=dict(
        l=20,
        r=20,
        t=45,
        b=20
    ),
    xaxis=dict(
        gridcolor="#26344b"
    ),
    yaxis=dict(
        gridcolor="#26344b"
    )
)

TEAL = "#58d9bd"
BLUE = "#6c9eff"
PURPLE = "#a78bfa"
ORANGE = "#ffb86b"

# =====================================================
# MODEL RESULTS
# =====================================================

model_df = pd.DataFrame([
    ["DTW + 1NN", 0.641000, 0.631452],
    ["DTW + 3NN", 0.789667, 0.781894],
    ["DTW + 5NN", 0.804000, 0.794890],
    ["SVM RBF", 0.686333, 0.673789]
], columns=[
    "Metode",
    "Accuracy",
    "Macro F1"
])

model_df["Rata-rata"] = model_df[
    ["Accuracy", "Macro F1"]
].mean(axis=1)

# =====================================================
# SVM CLASSIFICATION REPORT
# =====================================================

svm_class = pd.DataFrame({
    "Digit": list(range(10)),
    "Precision": [
        .6070, .6647, .5746, .5729, .9227,
        .6667, .5993, .7624, .8776, .7677
    ],
    "Recall": [
        .4067, .7600, .8733, .7333, .7167,
        .6867, .5733, .7700, .8367, .5067
    ],
    "F1-score": [
        .4870, .7092, .6931, .6433, .8068,
        .6765, .5860, .7662, .8567, .6104
    ],
    "Support": [300] * 10
})

# =====================================================
# SVM PERFORMANCE PER SPEAKER
# =====================================================

speaker_svm = pd.DataFrame({
    "Speaker": [
        "George",
        "Jackson",
        "Lucas",
        "Nicolas",
        "Theo",
        "Yweweler"
    ],
    "Accuracy": [
        .436,
        .766,
        .674,
        .588,
        .884,
        .770
    ],
    "Macro F1": [
        .387996,
        .758197,
        .673256,
        .582195,
        .884632,
        .756458
    ]
})

# =====================================================
# DTW PERFORMANCE PER SPEAKER
# =====================================================

speaker_dtw = pd.DataFrame({
    "Speaker": [
        "George",
        "Jackson",
        "Lucas",
        "Nicolas",
        "Theo",
        "Yweweler"
    ],
    "DTW + 1NN": [
        .536,
        .830,
        .506,
        .414,
        .840,
        .720
    ],
    "DTW + 3NN": [
        .654,
        .870,
        .912,
        .564,
        .888,
        .850
    ],
    "DTW + 5NN": [
        .622,
        .870,
        .940,
        .634,
        .922,
        .836
    ]
})

# =====================================================
# MOST FREQUENT SVM CONFUSIONS
# =====================================================

confusions = pd.DataFrame([
    [6, 3, 54],
    [0, 2, 52],
    [4, 2, 45],
    [9, 0, 43],
    [7, 2, 40],
    [8, 6, 39],
    [6, 7, 34],
    [9, 1, 34],
    [0, 1, 34],
    [9, 3, 31]
], columns=[
    "Digit asli",
    "Diprediksi sebagai",
    "Jumlah"
])

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def heading(title, subtitle):
    st.markdown(
        f"""
        <div class="section-title">{title}</div>
        <div class="section-sub">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def chart_style(fig, height=350):
    fig.update_layout(
        **PLOT,
        height=height
    )
    return fig

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.markdown(
    """
    <div style="
        font-family:'Space Grotesk';
        font-size:24px;
        font-weight:700;
        color:#f4f7ff;
        margin-bottom:2px;
    ">
        🎙️ SONICLAB
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.caption(
    "Speech Analytics Dashboard"
)

st.sidebar.markdown("### 🧭 Navigasi")

page = st.sidebar.radio(
    "Pilih halaman",
    [
        "Overview",
        "Performa Model",
        "Karakteristik Suara",
        "Eksplorasi Data"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown("### 📊 Dataset")

st.sidebar.markdown(
    """
    <div style="
        background:#111b2d;
        border:1px solid #27364f;
        border-radius:12px;
        padding:13px;
        margin:8px 0 16px 0;
    ">
        <div style="
            color:#f4f7ff;
            font-weight:600;
            font-size:13px;
        ">
            Free Spoken Digit Dataset
        </div>
        <div style="
            color:#91a2bb;
            font-size:12px;
            margin-top:5px;
        ">
            3.000 audio · 10 digit · 6 speaker
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("### 📂 Data Explorer")

st.sidebar.caption(
    "Upload hasil analisis dari Google Colab."
)

uploaded = st.sidebar.file_uploader(
    "Pilih file CSV",
    type=["csv"]
)

st.sidebar.divider()

st.sidebar.caption(
    "Google Colab — ADS W11 Speech"
)

# =====================================================
# OPTIONAL CSV UPLOAD
# =====================================================

data = None

if uploaded is not None:
    try:
        data = pd.read_csv(uploaded)
        st.sidebar.success("CSV berhasil dimuat.")
    except Exception as e:
        st.sidebar.error(
            f"CSV error: {e}"
        )

# =====================================================
# HEADER
# =====================================================

st.markdown(
    """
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
    """,
    unsafe_allow_html=True
)

# =====================================================
# PAGE 1 — OVERVIEW
# =====================================================

if page == "Overview":

    heading(
        "Project at a glance",
        "Ringkasan dataset dan hasil eksperimen."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Total Rekaman",
            "3.000",
            "Audio recordings"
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
            "500 rekaman per speaker"
        )

    with c4:
        metric_card(
            "Model Terbaik",
            "80,40%",
            "DTW + 5NN"
        )

    st.write("")

    left, right = st.columns([1.25, 1])

    with left:
        heading(
            "Model Performance",
            "Perbandingan Accuracy dan Macro F1."
        )

        mlong = model_df.melt(
            id_vars="Metode",
            value_vars=[
                "Accuracy",
                "Macro F1"
            ],
            var_name="Metrik",
            value_name="Skor"
        )

        fig = px.bar(
            mlong,
            x="Metode",
            y="Skor",
            color="Metrik",
            barmode="group",
            color_discrete_sequence=[
                TEAL,
                BLUE
            ],
            text_auto=".1%"
        )

        fig.update_yaxes(
            range=[0, 1],
            tickformat=".0%"
        )

        st.plotly_chart(
            chart_style(fig, 370),
            use_container_width=True
        )

    with right:
        heading(
            "Dataset Composition",
            "Distribusi dataset."
        )

        fig = go.Figure()

        fig.add_trace(
            go.Pie(
                labels=["Digit 0–9"],
                values=[3000],
                hole=.72,
                marker=dict(
                    colors=[TEAL]
                ),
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
            chart_style(fig, 280),
            use_container_width=True
        )

        st.caption(
            "10 kelas digit dengan total 3.000 rekaman."
        )

    heading(
        "Key Findings",
        "Temuan utama dari eksperimen."
    )

    a, b, c = st.columns(3)

    with a:
        st.markdown(
            """
            <div class="insight">
                <b>01 · Model</b><br><br>
                DTW + 5NN menghasilkan performa
                tertinggi dengan Accuracy 80,40%
                dan Macro F1 79,49%.
            </div>
            """,
            unsafe_allow_html=True
        )

    with b:
        st.markdown(
            """
            <div class="insight">
                <b>02 · Pitch</b><br><br>
                Pitch dapat diukur secara andal
                pada 2.481 rekaman atau 82,7%
                dari keseluruhan audio.
            </div>
            """,
            unsafe_allow_html=True
        )

    with c:
        st.markdown(
            """
            <div class="insight">
                <b>03 · Voice</b><br><br>
                Karakteristik suara dapat bervariasi
                berdasarkan speaker dan karakteristik
                pengucapan.
            </div>
            """,
            unsafe_allow_html=True
        )

# =====================================================
# PAGE 2 — MODEL PERFORMANCE
# =====================================================

elif page == "Performa Model":

    heading(
        "Model Performance Lab",
        "Perbandingan performa metode klasifikasi."
    )

    best = model_df.sort_values(
        "Rata-rata",
        ascending=False
    ).iloc[0]

    c1, c2, c3 = st.columns(3)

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

    left, right = st.columns([1.2, 1])

    with left:
        heading(
            "Model Comparison",
            "Accuracy dan Macro F1."
        )

        long = model_df.melt(
            id_vars="Metode",
            value_vars=[
                "Accuracy",
                "Macro F1"
            ],
            var_name="Metrik",
            value_name="Skor"
        )

        fig = px.bar(
            long,
            x="Metode",
            y="Skor",
            color="Metrik",
            barmode="group",
            color_discrete_sequence=[
                TEAL,
                BLUE
            ],
            text_auto=".1%"
        )

        fig.update_yaxes(
            range=[0, 1],
            tickformat=".0%"
        )

        st.plotly_chart(
            chart_style(fig, 390),
            use_container_width=True
        )

    with right:
        heading(
            "Model Ranking",
            "Ranking berdasarkan rata-rata dua metrik."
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
            color_continuous_scale=[
                "#34506b",
                TEAL
            ]
        )

        fig.update_xaxes(
            range=[0, 1],
            tickformat=".0%"
        )

        fig.update_traces(
            texttemplate="%{x:.2%}",
            textposition="outside"
        )

        st.plotly_chart(
            chart_style(fig, 390),
            use_container_width=True
        )

    heading(
        "Performance per Speaker",
        "Pilih konfigurasi DTW-kNN."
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
        color_continuous_scale=[
            "#34506b",
            PURPLE
        ],
        text_auto=".1%"
    )

    fig.update_yaxes(
        range=[0, 1],
        tickformat=".0%"
    )

    st.plotly_chart(
        chart_style(fig, 330),
        use_container_width=True
    )

    with st.expander(
        "Lihat tabel hasil model"
    ):
        st.dataframe(
            model_df.style.format({
                "Accuracy": "{:.2%}",
                "Macro F1": "{:.2%}",
                "Rata-rata": "{:.2%}"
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
        color_continuous_scale=[
            "#34445f",
            BLUE
        ],
        text_auto=".1%"
    )

    fig.update_yaxes(
        range=[0, 1],
        tickformat=".0%"
    )

    st.plotly_chart(
        chart_style(fig, 320),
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
            TEAL,
            BLUE,
            PURPLE
        ],
        text_auto=".2f"
    )

    fig.update_yaxes(
        range=[0, 1]
    )

    st.plotly_chart(
        chart_style(fig, 350),
        use_container_width=True
    )

    st.dataframe(
        cls.style.format({
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-score": "{:.4f}"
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

# =====================================================
# PAGE 3 — VOICE CHARACTERISTICS
# =====================================================

elif page == "Karakteristik Suara":

    heading(
        "Voice Characteristics",
        "Analisis karakteristik pitch, intonasi, dan durasi."
    )

    c1, c2, c3 = st.columns(3)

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

    tab1, tab2, tab3 = st.tabs([
        "Pitch · YIN vs PYIN",
        "Intonasi",
        "Durasi"
    ])

    with tab1:
        heading(
            "Pitch Estimation",
            "Perbandingan hasil estimasi pitch."
        )

        p1, p2, p3 = st.columns(3)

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

        st.markdown(
            """
            <div class="insight">
                PYIN digunakan sebagai acuan analisis
                selanjutnya karena menyediakan keputusan
                voiced/unvoiced dan dinilai lebih stabil
                pada contoh kontur.
            </div>
            """,
            unsafe_allow_html=True
        )

        st.info(
            "Grafik pitch per digit membutuhkan "
            "tabel hasil analisis pitch dari Colab."
        )

    with tab2:
        heading(
            "Intonation Analysis",
            "Perubahan pitch dari awal hingga akhir ucapan."
        )

        st.markdown(
            """
            <div class="insight">
                Mayoritas ucapan mengalami penurunan pitch.
                Perbedaan intonasi antar digit signifikan
                secara statistik, tetapi ukuran efeknya kecil
                (η² = 0,026).
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown("""
        - Digit 2 dan 3 menunjukkan penurunan median paling curam.
        - Digit 6 cenderung datar.
        - Digit 9 memiliki proporsi intonasi naik yang relatif tinggi.
        """)

    with tab3:
        heading(
            "Speech Duration",
            "Durasi ucapan setelah silence trimming."
        )

        d1, d2, d3 = st.columns(3)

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

        st.markdown(
            """
            <div class="insight">
                Pengaruh speaker terhadap durasi
                (η² = 0,258) lebih kuat dibanding
                pengaruh digit (η² = 0,123).
            </div>
            """,
            unsafe_allow_html=True
        )

# =====================================================
# PAGE 4 — DATA EXPLORER
# =====================================================

elif page == "Eksplorasi Data":

    heading(
        "Explore Your Audio Results",
        "Eksplorasi data hasil analisis dari Google Colab."
    )

    st.markdown(
        """
        <div class="panel">
            <b>📂 Upload hasil analisis CSV</b><br>
            <span style="color:#91a2bb;">
                Unggah file CSV yang diekspor dari Google Colab
                untuk melihat hasil analisis per rekaman.
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.code(
        'res.to_csv("hasil_analisis_suara.csv", index=False)',
        language="python"
    )

    if data is None:

        st.warning(
            "Belum ada CSV yang diunggah. "
            "Silakan upload hasil analisis dari Colab "
            "melalui sidebar."
        )

    else:

        st.success(
            f"Berhasil memuat {len(data):,} baris."
        )

        cols = data.columns.tolist()

        digit_col = (
            "digit"
            if "digit" in cols
            else None
        )

        speaker_col = (
            "speaker"
            if "speaker" in cols
            else None
        )

        f1, f2, f3 = st.columns(3)

        digit_filter = None
        speaker_filter = None

        if digit_col:

            digits = sorted(
                data[digit_col]
                .dropna()
                .unique()
                .tolist()
            )

            with f1:

                digit_filter = st.multiselect(
                    "Filter Digit",
                    digits,
                    default=digits
                )

        if speaker_col:

            speakers = sorted(
                data[speaker_col]
                .dropna()
                .unique()
                .tolist()
            )

            with f2:

                speaker_filter = st.multiselect(
                    "Filter Speaker",
                    speakers,
                    default=speakers
                )

        filtered = data.copy()

        if (
            digit_col
            and digit_filter is not None
        ):
            filtered = filtered[
                filtered[digit_col].isin(
                    digit_filter
                )
            ]

        if (
            speaker_col
            and speaker_filter is not None
        ):
            filtered = filtered[
                filtered[speaker_col].isin(
                    speaker_filter
                )
            ]

        with f3:

            st.metric(
                "Data Setelah Filter",
                f"{len(filtered):,}"
            )

        numeric = filtered.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric:

            default_index = (
                numeric.index("dur")
                if "dur" in numeric
                else 0
            )

            chosen = st.selectbox(
                "Pilih Variabel Numerik",
                numeric,
                index=default_index
            )

            if digit_col:

                fig = px.box(
                    filtered,
                    x=digit_col,
                    y=chosen,
                    color=digit_col
                )

            else:

                fig = px.histogram(
                    filtered,
                    x=chosen,
                    nbins=35,
                    color_discrete_sequence=[
                        TEAL
                    ]
                )

            st.plotly_chart(
                chart_style(fig, 370),
                use_container_width=True
            )

        st.markdown(
            "### Preview Data"
        )

        st.dataframe(
            filtered.head(500),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Unduh Data Hasil Filter",
            filtered.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="hasil_filter_suara.csv",
            mime="text/csv"
        )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        SONICLAB · Speech Recognition & Audio Analytics
        <br>
        Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
