import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import librosa
import soundfile as sf

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(
    page_title="SONICLAB | Speech Analytics",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# STYLE
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html,body,[class*="css"]{
    font-family:'Inter',sans-serif;
}

.stApp{
    background:#07111f;
    color:#e8f1f8;
}

[data-testid="stSidebar"]{
    background:#091827;
    border-right:1px solid #17324a;
}

[data-testid="stSidebar"] *{
    color:#dbeaf4;
}

.main-title{
    font-size:38px;
    font-weight:800;
    color:#f2f8fc;
    margin-bottom:2px;
}

.subtitle{
    color:#86a5b9;
    font-size:14px;
    margin-bottom:25px;
}

.section-title{
    font-size:24px;
    font-weight:700;
    color:#f1f7fb;
    margin-top:10px;
    margin-bottom:4px;
}

.section-subtitle{
    color:#7f9bae;
    font-size:13px;
    margin-bottom:18px;
}

.metric-card{
    background:linear-gradient(145deg,#0d2031,#0a1928);
    border:1px solid #183b54;
    border-radius:14px;
    padding:18px;
    min-height:125px;
}

.metric-label{
    color:#7fa0b5;
    font-size:12px;
    font-weight:600;
    text-transform:uppercase;
    letter-spacing:.6px;
}

.metric-value{
    color:#4dd6d2;
    font-size:27px;
    font-weight:800;
    margin-top:8px;
}

.metric-desc{
    color:#7894a7;
    font-size:11px;
    margin-top:5px;
}

.info-box{
    background:#0b1c2c;
    border:1px solid #19415a;
    border-left:4px solid #36cfc9;
    border-radius:10px;
    padding:15px 18px;
    margin:12px 0;
}

.warning-box{
    background:#211b0d;
    border:1px solid #5b4818;
    border-left:4px solid #e7b84b;
    border-radius:10px;
    padding:15px 18px;
    margin:12px 0;
}

.small-text{
    color:#89a5b7;
    font-size:12px;
}

div[data-testid="stMetric"]{
    background:#0b1c2c;
    border:1px solid #183b54;
    padding:14px;
    border-radius:12px;
}

div[data-testid="stMetricLabel"]{
    color:#7fa0b5;
}

div[data-testid="stMetricValue"]{
    color:#4dd6d2;
}

.stButton>button{
    border-radius:8px;
    border:1px solid #24526b;
    background:#0d2638;
    color:#dff8f7;
}

.stButton>button:hover{
    border-color:#4dd6d2;
    color:#4dd6d2;
}

hr{
    border-color:#17344b;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# DATA MODEL
# =========================================================
model_results = pd.DataFrame({
    "Model": [
        "DTW + 1NN",
        "DTW + 3NN",
        "DTW + 5NN",
        "SVM RBF"
    ],
    "Accuracy": [
        0.674000,
        0.701667,
        0.691333,
        0.686333
    ],
    "Macro F1": [
        0.661955,
        0.694749,
        0.683696,
        0.673834
    ]
})

speaker_results_dtw = pd.DataFrame({
    "Speaker": [
        "george",
        "jackson",
        "lucas",
        "nicolas",
        "theo",
        "yweweler"
    ],
    "1NN": [
        0.520,
        0.894,
        0.804,
        0.500,
        0.658,
        0.668
    ],
    "3NN": [
        0.596,
        0.902,
        0.798,
        0.526,
        0.684,
        0.704
    ],
    "5NN": [
        0.610,
        0.904,
        0.772,
        0.518,
        0.680,
        0.664
    ]
})

speaker_results_svm = pd.DataFrame({
    "Speaker": [
        "george",
        "jackson",
        "lucas",
        "nicolas",
        "theo",
        "yweweler"
    ],
    "Accuracy": [
        0.436,
        0.766,
        0.674,
        0.588,
        0.884,
        0.770
    ],
    "Macro F1": [
        0.387996,
        0.758197,
        0.673256,
        0.582463,
        0.884632,
        0.756458
    ]
})

confusion_data = pd.DataFrame({
    "Actual": ["4","4","3","7","9","5","6","8","1","2"],
    "Predicted": ["9","7","2","9","4","6","5","9","7","7"],
    "Count": [38,31,29,28,26,24,23,22,21,20]
})

svm_report = pd.DataFrame({
    "Digit": [0,1,2,3,4,5,6,7,8,9],
    "Precision": [0.71,0.67,0.67,0.67,0.69,0.69,0.68,0.67,0.71,0.69],
    "Recall": [0.75,0.70,0.65,0.68,0.67,0.66,0.69,0.64,0.73,0.67],
    "F1": [0.73,0.68,0.66,0.67,0.68,0.67,0.68,0.65,0.72,0.68]
})

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:10px 0 22px 0;">
        <div style="font-size:34px;">🎙️</div>
        <div style="font-size:23px;font-weight:800;color:#4dd6d2;">SONICLAB</div>
        <div style="font-size:11px;color:#718fa4;letter-spacing:1px;">
            SPEECH ANALYTICS
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Performa Model",
            "Karakteristik Suara",
            "Analisis Lanjutan",
            "Audio Explorer"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("""
    <div class="small-text">
    <b>Dataset</b><br>
    Free Spoken Digit Dataset (FSDD)<br><br>
    <b>Recordings</b><br>
    3,000 audio recordings<br><br>
    <b>Classes</b><br>
    10 spoken digits<br><br>
    <b>Speakers</b><br>
    6 speakers
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# HELPER
# =========================================================
def metric_card(label,value,desc=""):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-desc">{desc}</div>
    </div>
    """, unsafe_allow_html=True)

def section_title(title,subtitle=""):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )
    if subtitle:
        st.markdown(
            f'<div class="section-subtitle">{subtitle}</div>',
            unsafe_allow_html=True
        )

# =========================================================
# OVERVIEW
# =========================================================
if page == "Overview":

    st.markdown(
        '<div class="main-title">SONICLAB | Speech Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Analisis klasifikasi digit ucapan dan karakteristik sinyal suara menggunakan FSDD</div>',
        unsafe_allow_html=True
    )

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        metric_card("Recordings","3,000","Total audio FSDD")

    with c2:
        metric_card("Digit Classes","10","Digit 0–9")

    with c3:
        metric_card("Speakers","6","Speaker berbeda")

    with c4:
        metric_card("Best Accuracy","70.17%","DTW + 3NN")

    st.markdown("---")

    section_title(
        "Ringkasan Analisis",
        "Gambaran umum dataset, model klasifikasi, dan hasil utama."
    )

    col1,col2 = st.columns([1.25,1])

    with col1:
        st.markdown("""
        <div class="info-box">
        <b>Tujuan Analisis</b><br><br>
        SONICLAB digunakan untuk mengevaluasi performa beberapa pendekatan
        klasifikasi digit ucapan serta mengeksplorasi karakteristik sinyal suara
        pada Free Spoken Digit Dataset (FSDD).
        <br><br>
        Pendekatan klasifikasi yang dibandingkan meliputi Dynamic Time Warping
        (DTW) dengan K-Nearest Neighbors serta Support Vector Machine (SVM)
        dengan kernel RBF.
        </div>
        """, unsafe_allow_html=True)

    with col2:
        best_model = model_results.loc[
            model_results["Accuracy"].idxmax()
        ]

        st.markdown("""
        <div class="info-box">
        <b>Model Terbaik</b><br><br>
        DTW + 3NN memberikan performa terbaik berdasarkan hasil evaluasi
        klasifikasi.
        </div>
        """, unsafe_allow_html=True)

        st.metric(
            "DTW + 3NN Accuracy",
            f"{best_model['Accuracy']*100:.2f}%"
        )

        st.metric(
            "DTW + 3NN Macro F1",
            f"{best_model['Macro F1']*100:.2f}%"
        )

    st.markdown("---")

    section_title(
        "Perbandingan Model",
        "Accuracy dan Macro F1 dari seluruh model yang diuji."
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=model_results["Model"],
        y=model_results["Accuracy"]*100,
        name="Accuracy",
        text=[
            f"{x*100:.2f}%"
            for x in model_results["Accuracy"]
        ],
        textposition="outside"
    ))

    fig.add_trace(go.Bar(
        x=model_results["Model"],
        y=model_results["Macro F1"]*100,
        name="Macro F1",
        text=[
            f"{x*100:.2f}%"
            for x in model_results["Macro F1"]
        ],
        textposition="outside"
    ))

    fig.update_layout(
        barmode="group",
        height=430,
        yaxis_title="Score (%)",
        xaxis_title="Model",
        plot_bgcolor="#07111f",
        paper_bgcolor="#07111f",
        font=dict(color="#dbeaf4"),
        legend=dict(orientation="h",y=1.12),
        margin=dict(l=30,r=20,t=50,b=40)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =========================================================
# PERFORMA MODEL
# =========================================================
elif page == "Performa Model":

    st.markdown(
        '<div class="main-title">Performa Model</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Evaluasi performa klasifikasi digit ucapan</div>',
        unsafe_allow_html=True
    )

    section_title(
        "Perbandingan Model",
        "Evaluasi berdasarkan Accuracy dan Macro F1."
    )

    st.dataframe(
        model_results.style.format({
            "Accuracy":"{:.3f}",
            "Macro F1":"{:.3f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=model_results["Model"],
        y=model_results["Accuracy"]*100,
        name="Accuracy"
    ))

    fig.add_trace(go.Bar(
        x=model_results["Model"],
        y=model_results["Macro F1"]*100,
        name="Macro F1"
    ))

    fig.update_layout(
        barmode="group",
        height=420,
        yaxis_title="Score (%)",
        plot_bgcolor="#07111f",
        paper_bgcolor="#07111f",
        font=dict(color="#dbeaf4")
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")

    section_title(
        "Performa per Speaker",
        "Perbandingan performa SVM dan DTW pada masing-masing speaker."
    )

    col1,col2 = st.columns(2)

    with col1:
        st.markdown("### SVM RBF")

        fig_svm = px.bar(
            speaker_results_svm,
            x="Speaker",
            y="Accuracy",
            text=speaker_results_svm["Accuracy"].map(
                lambda x:f"{x*100:.1f}%"
            )
        )

        fig_svm.update_layout(
            yaxis_title="Accuracy",
            xaxis_title="Speaker",
            yaxis_range=[0,1],
            plot_bgcolor="#07111f",
            paper_bgcolor="#07111f",
            font=dict(color="#dbeaf4")
        )

        st.plotly_chart(
            fig_svm,
            use_container_width=True
        )

    with col2:
        st.markdown("### DTW + 3NN")

        dtw_best = speaker_results_dtw[
            ["Speaker","3NN"]
        ].rename(columns={"3NN":"Accuracy"})

        fig_dtw = px.bar(
            dtw_best,
            x="Speaker",
            y="Accuracy",
            text=dtw_best["Accuracy"].map(
                lambda x:f"{x*100:.1f}%"
            )
        )

        fig_dtw.update_layout(
            yaxis_title="Accuracy",
            xaxis_title="Speaker",
            yaxis_range=[0,1],
            plot_bgcolor="#07111f",
            paper_bgcolor="#07111f",
            font=dict(color="#dbeaf4")
        )

        st.plotly_chart(
            fig_dtw,
            use_container_width=True
        )

    st.markdown("---")

    section_title(
        "Classification Report SVM",
        "Precision, recall, dan F1-score untuk masing-masing digit."
    )

    st.dataframe(
        svm_report.style.format({
            "Precision":"{:.2f}",
            "Recall":"{:.2f}",
            "F1":"{:.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    section_title(
        "Frequent Confusions",
        "Pasangan digit yang paling sering mengalami kesalahan klasifikasi."
    )

    st.dataframe(
        confusion_data,
        use_container_width=True,
        hide_index=True
    )

    fig_conf = px.bar(
        confusion_data,
        x="Count",
        y=confusion_data["Actual"]+" → "+confusion_data["Predicted"],
        orientation="h",
        text="Count"
    )

    fig_conf.update_layout(
        height=450,
        xaxis_title="Jumlah Kesalahan",
        yaxis_title="Actual → Predicted",
        plot_bgcolor="#07111f",
        paper_bgcolor="#07111f",
        font=dict(color="#dbeaf4")
    )

    st.plotly_chart(
        fig_conf,
        use_container_width=True
    )

# =========================================================
# KARAKTERISTIK SUARA
# =========================================================
elif page == "Karakteristik Suara":

    st.markdown(
        '<div class="main-title">Karakteristik Suara</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Eksplorasi karakteristik pitch, durasi, dan variasi suara pada dataset FSDD</div>',
        unsafe_allow_html=True
    )

    section_title(
        "Pitch Analysis",
        "Ringkasan hasil ekstraksi pitch menggunakan metode YIN/PYIN."
    )

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        metric_card(
            "Pitch Reliable",
            "82.7%",
            "2,481 dari 3,000 recordings"
        )

    with c2:
        metric_card(
            "Median F0",
            "124 Hz",
            "Median fundamental frequency"
        )

    with c3:
        metric_card(
            "Median Pitch Change",
            "−1.70 st",
            "Perubahan pitch"
        )

    with c4:
        metric_card(
            "YIN vs PYIN",
            "0.96",
            "Korelasi"
        )

    st.markdown("---")

    section_title(
        "YIN vs PYIN",
        "Perbandingan hasil estimasi fundamental frequency."
    )

    c1,c2 = st.columns(2)

    with c1:
        metric_card(
            "Median Absolute Difference",
            "2.5 cents",
            "Perbedaan absolut median"
        )

    with c2:
        metric_card(
            "Frame Difference <100 cents",
            "98.7%",
            "Konsistensi estimasi pitch"
        )

    st.markdown("---")

    section_title(
        "Durasi Audio",
        "Karakteristik panjang rekaman berdasarkan digit."
    )

    c1,c2,c3 = st.columns(3)

    with c1:
        metric_card(
            "Mean Duration",
            "0.419 s",
            "Rata-rata seluruh recording"
        )

    with c2:
        metric_card(
            "SD Duration",
            "0.118 s",
            "Standar deviasi"
        )

    with c3:
        metric_card(
            "Longest Digit",
            "0",
            "Mean 0.493 s"
        )

    st.markdown("""
    <div class="info-box">
    <b>Digit dengan durasi terpendek:</b> Digit 2 dengan rata-rata durasi
    sekitar <b>0.371 detik</b>.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    section_title(
        "Effect Size",
        "Kontribusi speaker dan digit terhadap variasi karakteristik suara."
    )

    c1,c2,c3 = st.columns(3)

    with c1:
        metric_card(
            "Speaker Effect",
            "η² = 0.258",
            "Efek speaker"
        )

    with c2:
        metric_card(
            "Digit Effect",
            "η² = 0.123",
            "Efek digit"
        )

    with c3:
        metric_card(
            "Intonation Effect",
            "η² = 0.026",
            "Efek intonasi"
        )

    st.markdown("""
    <div class="info-box">
    Hasil effect size menunjukkan bahwa variasi antar-speaker memberikan
    kontribusi yang lebih besar terhadap variasi karakteristik suara
    dibandingkan efek digit maupun intonasi.
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# ANALISIS LANJUTAN
# =========================================================
elif page == "Analisis Lanjutan":

    st.markdown(
        '<div class="main-title">Analisis Lanjutan</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Eksplorasi hasil eksperimen dan analisis tambahan</div>',
        unsafe_allow_html=True
    )

    # -----------------------------------------------------
    # MODEL TERBAIK
    # -----------------------------------------------------
    section_title(
        "Model Terbaik",
        "Ringkasan performa model berdasarkan hasil evaluasi."
    )

    best_model = model_results.loc[
        model_results["Accuracy"].idxmax()
    ]

    c1,c2,c3 = st.columns(3)

    with c1:
        metric_card(
            "Best Model",
            "DTW + 3NN",
            "Model dengan Accuracy tertinggi"
        )

    with c2:
        metric_card(
            "Accuracy",
            f"{best_model['Accuracy']*100:.2f}%",
            "Hasil evaluasi"
        )

    with c3:
        metric_card(
            "Macro F1",
            f"{best_model['Macro F1']*100:.2f}%",
            "Macro averaged F1"
        )

    st.markdown("---")

    # -----------------------------------------------------
    # MODEL COMPARISON
    # -----------------------------------------------------
    section_title(
        "Perbandingan Final Model",
        "Perbandingan Accuracy dan Macro F1."
    )

    fig_model = go.Figure()

    fig_model.add_trace(go.Bar(
        x=model_results["Model"],
        y=model_results["Accuracy"]*100,
        name="Accuracy",
        text=[
            f"{x*100:.2f}%"
            for x in model_results["Accuracy"]
        ],
        textposition="outside"
    ))

    fig_model.add_trace(go.Bar(
        x=model_results["Model"],
        y=model_results["Macro F1"]*100,
        name="Macro F1",
        text=[
            f"{x*100:.2f}%"
            for x in model_results["Macro F1"]
        ],
        textposition="outside"
    ))

    fig_model.update_layout(
        barmode="group",
        height=430,
        yaxis_title="Performance (%)",
        xaxis_title="Model",
        yaxis_range=[0,80],
        plot_bgcolor="#07111f",
        paper_bgcolor="#07111f",
        font=dict(color="#dbeaf4"),
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    st.plotly_chart(
        fig_model,
        use_container_width=True
    )

    st.markdown("""
    <div class="info-box">
    <b>Interpretasi:</b> DTW + 3NN memberikan performa terbaik dengan
    Accuracy sebesar <b>70.17%</b> dan Macro F1 sebesar <b>69.47%</b>.
    Hasil ini menunjukkan bahwa penggunaan tiga tetangga memberikan
    performa yang lebih baik dibandingkan konfigurasi 1NN dan 5NN.
    </div>
    """, unsafe_allow_html=True)

    # -----------------------------------------------------
    # DTW PER SPEAKER
    # -----------------------------------------------------
    st.markdown("---")

    section_title(
        "Performa DTW-kNN per Speaker",
        "Perbandingan Accuracy berdasarkan speaker."
    )

    fig_dtw_speaker = go.Figure()

    fig_dtw_speaker.add_trace(go.Bar(
        x=speaker_results_dtw["Speaker"],
        y=speaker_results_dtw["1NN"]*100,
        name="1NN"
    ))

    fig_dtw_speaker.add_trace(go.Bar(
        x=speaker_results_dtw["Speaker"],
        y=speaker_results_dtw["3NN"]*100,
        name="3NN"
    ))

    fig_dtw_speaker.add_trace(go.Bar(
        x=speaker_results_dtw["Speaker"],
        y=speaker_results_dtw["5NN"]*100,
        name="5NN"
    ))

    fig_dtw_speaker.update_layout(
        barmode="group",
        height=430,
        yaxis_title="Accuracy (%)",
        xaxis_title="Speaker",
        yaxis_range=[0,100],
        plot_bgcolor="#07111f",
        paper_bgcolor="#07111f",
        font=dict(color="#dbeaf4")
    )

    st.plotly_chart(
        fig_dtw_speaker,
        use_container_width=True
    )

    st.dataframe(
        speaker_results_dtw.style.format({
            "1NN":"{:.2%}",
            "3NN":"{:.2%}",
            "5NN":"{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------------------------
    # SVM PER SPEAKER
    # -----------------------------------------------------
    st.markdown("---")

    section_title(
        "Performa SVM RBF per Speaker",
        "Accuracy dan Macro F1 berdasarkan speaker."
    )

    fig_svm_speaker = go.Figure()

    fig_svm_speaker.add_trace(go.Bar(
        x=speaker_results_svm["Speaker"],
        y=speaker_results_svm["Accuracy"]*100,
        name="Accuracy",
        text=[
            f"{x*100:.1f}%"
            for x in speaker_results_svm["Accuracy"]
        ],
        textposition="outside"
    ))

    fig_svm_speaker.update_layout(
        height=420,
        yaxis_title="Accuracy (%)",
        xaxis_title="Speaker",
        yaxis_range=[0,100],
        plot_bgcolor="#07111f",
        paper_bgcolor="#07111f",
        font=dict(color="#dbeaf4")
    )

    st.plotly_chart(
        fig_svm_speaker,
        use_container_width=True
    )

    st.dataframe(
        speaker_results_svm.style.format({
            "Accuracy":"{:.2%}",
            "Macro F1":"{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------------------------
    # PITCH VS PREDICTION
    # -----------------------------------------------------
    st.markdown("---")

    section_title(
        "Pitch dan Hasil Klasifikasi",
        "Perbandingan median F0 antara prediksi benar dan salah."
    )

    c1,c2,c3 = st.columns(3)

    with c1:
        metric_card(
            "Median F0 Correct",
            "120.70 Hz",
            "Prediksi benar"
        )

    with c2:
        metric_card(
            "Median F0 Incorrect",
            "134.70 Hz",
            "Prediksi salah"
        )

    with c3:
        metric_card(
            "Mann–Whitney U",
            "p < 0.001",
            "Perbedaan signifikan"
        )

    pitch_comparison = pd.DataFrame({
        "Prediction": [
            "Correct",
            "Incorrect"
        ],
        "Median F0 (Hz)": [
            120.70,
            134.70
        ]
    })

    fig_pitch = px.bar(
        pitch_comparison,
        x="Prediction",
        y="Median F0 (Hz)",
        text="Median F0 (Hz)"
    )

    fig_pitch.update_traces(
        texttemplate="%{text:.2f} Hz",
        textposition="outside"
    )

    fig_pitch.update_layout(
        height=350,
        yaxis_title="Median F0 (Hz)",
        xaxis_title="Prediction Result",
        plot_bgcolor="#07111f",
        paper_bgcolor="#07111f",
        font=dict(color="#dbeaf4")
    )

    st.plotly_chart(
        fig_pitch,
        use_container_width=True
    )

    st.markdown("""
    <div class="info-box">
    <b>Interpretasi:</b> Median F0 pada rekaman dengan prediksi benar
    adalah <b>120.70 Hz</b>, sedangkan pada prediksi salah sebesar
    <b>134.70 Hz</b>. Hasil uji Mann–Whitney menunjukkan adanya
    perbedaan median F0 yang signifikan antara kedua kelompok.
    </div>
    """, unsafe_allow_html=True)

    # -----------------------------------------------------
    # PITCH DETECTION
    # -----------------------------------------------------
    st.markdown("---")

    section_title(
        "Ringkasan Pitch Detection",
        "Ringkasan hasil ekstraksi pitch pada dataset."
    )

    c1,c2,c3 = st.columns(3)

    with c1:
        metric_card(
            "Total Recordings",
            "3,000",
            "Jumlah seluruh audio"
        )

    with c2:
        metric_card(
            "Pitch Detected",
            "2,508",
            "83.6% dari seluruh rekaman"
        )

    with c3:
        metric_card(
            "No Pitch",
            "492",
            "16.4% dari seluruh rekaman"
        )

# =========================================================
# AUDIO EXPLORER
# =========================================================
elif page == "Audio Explorer":

    st.markdown(
        '<div class="main-title">Audio Explorer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload dan eksplorasi langsung file audio FSDD dalam format WAV</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-box">
    <b>Audio Explorer</b><br>
    Upload satu file <b>.wav</b> untuk mendengarkan rekaman,
    melihat waveform, estimasi pitch, dan MFCC.
    </div>
    """, unsafe_allow_html=True)

    uploaded_audio = st.file_uploader(
        "Upload Audio (.wav)",
        type=["wav"],
        help="Gunakan file audio WAV, terutama file dari FSDD."
    )

    if uploaded_audio is None:

        st.markdown("""
        <div class="warning-box">
        <b>Belum ada audio.</b><br>
        Silakan upload file <b>.wav</b> untuk memulai eksplorasi.
        Contoh nama file FSDD: <b>7_lucas_12.wav</b>.
        </div>
        """, unsafe_allow_html=True)

    else:

        audio_bytes = uploaded_audio.getvalue()

        st.markdown("### 🔊 Audio Playback")
        st.audio(
            audio_bytes,
            format="audio/wav"
        )

        try:
            audio_buffer = io.BytesIO(audio_bytes)
            y,sr = sf.read(
                audio_buffer,
                dtype="float32"
            )

            if y.ndim > 1:
                y = np.mean(y,axis=1)

            duration = len(y)/sr if sr > 0 else 0

        except Exception as e:
            st.error(
                f"Audio tidak dapat dibaca: {e}"
            )
            st.stop()

        # -------------------------------------------------
        # FILE NAME
        # -------------------------------------------------
        filename = uploaded_audio.name
        name_without_ext = filename.rsplit(".",1)[0]
        parts = name_without_ext.split("_")

        if len(parts) >= 1 and parts[0].isdigit():
            digit_label = parts[0]
        else:
            digit_label = "-"

        if len(parts) >= 2:
            speaker_label = parts[1].title()
        else:
            speaker_label = "-"

        # -------------------------------------------------
        # AUDIO INFORMATION
        # -------------------------------------------------
        st.markdown("---")

        section_title(
            "Audio Information",
            "Informasi dasar dari file audio."
        )

        c1,c2,c3,c4 = st.columns(4)

        with c1:
            metric_card(
                "Filename",
                filename,
                "Nama file"
            )

        with c2:
            metric_card(
                "Duration",
                f"{duration:.3f} s",
                "Durasi audio"
            )

        with c3:
            metric_card(
                "Sampling Rate",
                f"{sr:,} Hz",
                "Sampling rate"
            )

        with c4:
            metric_card(
                "Samples",
                f"{len(y):,}",
                "Jumlah sample"
            )

        c5,c6 = st.columns(2)

        with c5:
            metric_card(
                "Label Digit",
                digit_label,
                "Dari nama file FSDD"
            )

        with c6:
            metric_card(
                "Speaker",
                speaker_label,
                "Dari nama file FSDD"
            )

        st.caption(
            "Label digit dan speaker dibaca dari nama file FSDD, "
            "bukan hasil prediksi model."
        )

        # -------------------------------------------------
        # WAVEFORM
        # -------------------------------------------------
        st.markdown("---")

        section_title(
            "Waveform",
            "Representasi amplitudo sinyal audio terhadap waktu."
        )

        max_points = 4000
        step = max(
            1,
            len(y)//max_points
        )

        waveform = y[::step]
        time_axis = np.arange(
            0,
            len(y),
            step
        )/sr

        fig_wave = go.Figure()

        fig_wave.add_trace(
            go.Scatter(
                x=time_axis,
                y=waveform,
                mode="lines",
                line=dict(width=1),
                name="Amplitude"
            )
        )

        fig_wave.update_layout(
            height=330,
            xaxis_title="Time (seconds)",
            yaxis_title="Amplitude",
            plot_bgcolor="#07111f",
            paper_bgcolor="#07111f",
            font=dict(color="#dbeaf4"),
            margin=dict(
                l=30,
                r=20,
                t=20,
                b=40
            )
        )

        st.plotly_chart(
            fig_wave,
            use_container_width=True
        )

        # -------------------------------------------------
        # PITCH
        # -------------------------------------------------
        st.markdown("---")

        section_title(
            "Pitch Analysis",
            "Estimasi fundamental frequency menggunakan PYIN."
        )

        with st.spinner("Menghitung pitch..."):

            try:

                f0,voiced_flag,voiced_prob = librosa.pyin(
                    y,
                    fmin=librosa.note_to_hz("C2"),
                    fmax=librosa.note_to_hz("C7"),
                    sr=sr
                )

                pitch_time = librosa.times_like(
                    f0,
                    sr=sr
                )

                valid_pitch = f0[
                    np.isfinite(f0)
                ]

                if len(valid_pitch) > 0:

                    median_f0 = float(
                        np.median(valid_pitch)
                    )

                    mean_f0 = float(
                        np.mean(valid_pitch)
                    )

                    pitch_reliable = float(
                        len(valid_pitch)/len(f0)*100
                    )

                else:

                    median_f0 = np.nan
                    mean_f0 = np.nan
                    pitch_reliable = 0

            except Exception:

                f0 = None
                pitch_time = None
                median_f0 = np.nan
                mean_f0 = np.nan
                pitch_reliable = 0

        c1,c2,c3 = st.columns(3)

        with c1:

            value = (
                f"{median_f0:.1f} Hz"
                if np.isfinite(median_f0)
                else "N/A"
            )

            metric_card(
                "Median F0",
                value,
                "Median fundamental frequency"
            )

        with c2:

            value = (
                f"{mean_f0:.1f} Hz"
                if np.isfinite(mean_f0)
                else "N/A"
            )

            metric_card(
                "Mean F0",
                value,
                "Mean fundamental frequency"
            )

        with c3:

            metric_card(
                "Voiced Frames",
                f"{pitch_reliable:.1f}%",
                "Frame dengan estimasi pitch"
            )

        if f0 is not None:

            fig_pitch = go.Figure()

            fig_pitch.add_trace(
                go.Scatter(
                    x=pitch_time,
                    y=f0,
                    mode="lines",
                    line=dict(width=1.5),
                    name="F0"
                )
            )

            fig_pitch.update_layout(
                height=330,
                xaxis_title="Time (seconds)",
                yaxis_title="Frequency (Hz)",
                plot_bgcolor="#07111f",
                paper_bgcolor="#07111f",
                font=dict(color="#dbeaf4"),
                margin=dict(
                    l=30,
                    r=20,
                    t=20,
                    b=40
                )
            )

            st.plotly_chart(
                fig_pitch,
                use_container_width=True
            )

        # -------------------------------------------------
        # MFCC
        # -------------------------------------------------
        st.markdown("---")

        section_title(
            "MFCC",
            "Mel-Frequency Cepstral Coefficients."
        )

        with st.spinner("Menghitung MFCC..."):

            try:

                mfcc = librosa.feature.mfcc(
                    y=y,
                    sr=sr,
                    n_mfcc=13
                )

                fig_mfcc = px.imshow(
                    mfcc,
                    aspect="auto",
                    origin="lower",
                    labels={
                        "x":"Frame",
                        "y":"MFCC Coefficient",
                        "color":"Value"
                    }
                )

                fig_mfcc.update_layout(
                    height=430,
                    plot_bgcolor="#07111f",
                    paper_bgcolor="#07111f",
                    font=dict(color="#dbeaf4"),
                    margin=dict(
                        l=30,
                        r=20,
                        t=20,
                        b=40
                    )
                )

                st.plotly_chart(
                    fig_mfcc,
                    use_container_width=True
                )

            except Exception as e:

                st.error(
                    f"MFCC tidak dapat dihitung: {e}"
                )

        # -------------------------------------------------
        # SUMMARY
        # -------------------------------------------------
        st.markdown("---")

        section_title(
            "Audio Summary",
            "Ringkasan hasil eksplorasi file."
        )

        summary_df = pd.DataFrame({
            "Parameter":[
                "Filename",
                "Digit",
                "Speaker",
                "Duration",
                "Sampling Rate",
                "Number of Samples",
                "Median F0",
                "Voiced Frames"
            ],
            "Value":[
                filename,
                digit_label,
                speaker_label,
                f"{duration:.3f} s",
                f"{sr:,} Hz",
                f"{len(y):,}",
                (
                    f"{median_f0:.2f} Hz"
                    if np.isfinite(median_f0)
                    else "N/A"
                ),
                f"{pitch_reliable:.2f}%"
            ]
        })

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("""
        <div class="info-box">
        <b>Catatan:</b> Audio Explorer digunakan untuk eksplorasi individual
        terhadap file WAV. Hasil klasifikasi pada halaman Performa Model
        merupakan hasil evaluasi model penelitian.
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# FOOTER
# =========================================================
st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#607f93;font-size:11px;padding:8px;">
SONICLAB | Speech Analytics Dashboard · Free Spoken Digit Dataset
</div>
""", unsafe_allow_html=True)
