    )


# ============================================================
# AUDIO ANALYSIS
# ============================================================

elif page == "🎧 Audio Analysis":

    st.title(
        "🎧 Audio Analysis"
    )

    st.write(
        "Bagian ini digunakan untuk menampilkan analisis "
        "audio seperti preprocessing, waveform, MFCC, "
        "Delta MFCC, durasi, dan pitch."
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
