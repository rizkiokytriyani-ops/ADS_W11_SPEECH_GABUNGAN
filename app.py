            img2 = librosa.display.specshow(
                sequence[13:],
                x_axis="time",
                sr=sr,
                ax=axes[1],
            )
            fig.colorbar(img2, ax=axes[1])
            axes[1].set_title("13 Delta MFCC")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("### Pitch")

            pitch = analyze_pitch(
                y_processed,
                sr,
            )

            if pitch is None:

                st.warning(
                    "Pitch tidak dapat diukur dengan cukup baik pada audio ini."
                )

            else:

                p1, p2, p3 = st.columns(3)

                p1.metric(
                    "Median F0",
                    f"{pitch['f0_median']:.0f} Hz",
                )

                p2.metric(
                    "F0 Range",
                    f"{pitch['f0_min']:.0f}–{pitch['f0_max']:.0f} Hz",
                )

                p3.metric(
                    "Voiced Ratio",
                    f"{pitch['voiced_ratio']:.1%}",
                )

                if "d_st" in pitch:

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
                        label,
                    )

                times = librosa.times_like(
                    pitch["f0"],
                    sr=sr,
                    hop_length=HOP_LENGTH,
                )

                fig, ax = plt.subplots(figsize=(12, 4))

                ax.plot(
                    times,
                    pitch["f0"],
                )

                ax.set_title("Pitch menggunakan PYIN")
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Frequency (Hz)")

                st.pyplot(fig)
                plt.close(fig)

        except Exception as e:

            st.error(
                f"Audio tidak dapat diproses: {e}"
            )


# ============================================================
# FINDINGS
# ============================================================

else:

    st.title("📝 Findings")

    st.subheader("Hasil Utama")

    findings = [
        "DTW + 3NN memberikan performa terbaik dengan Accuracy 70,17% dan Macro F1 69,47%.",
        "SVM RBF menghasilkan Accuracy 68,67% dan Macro F1 67,41%.",
        "Pada SVM, beberapa digit masih sering tertukar, terutama 6→3, 0→2, 4→2, dan 9→0.",
        "Durasi berbeda secara signifikan antar digit dan speaker. Digit 0 dan 9 cenderung lebih panjang, sedangkan digit 2 lebih pendek.",
        "Median perubahan pitch dari awal ke akhir ucapan adalah −1,70 semitone sehingga pola intonasi secara umum cenderung menurun.",
        "Perbedaan intonasi antar digit signifikan, tetapi ukuran efeknya kecil.",
        "Rekaman yang salah diprediksi DTW + 3NN cenderung lebih pendek daripada rekaman yang benar.",
        "Akurasi DTW + 3NN juga berbeda antar digit dan speaker, sehingga karakteristik speaker masih berpengaruh terhadap hasil klasifikasi.",
    ]

    for item in findings:
        st.markdown(f"- {item}")

    st.markdown("---")

    st.subheader("Kesimpulan")

    st.write(
        "Berdasarkan eksperimen pada notebook, DTW + 3NN merupakan metode "
        "yang memberikan hasil terbaik untuk klasifikasi spoken digit pada "
        "dataset dan skema evaluasi yang digunakan. Analisis tambahan "
        "menunjukkan bahwa durasi, pitch, dan karakteristik speaker ikut "
        "berkaitan dengan variasi hasil klasifikasi."
    )

    st.caption(
        "Dashboard ini menampilkan hasil eksperimen yang sudah diperoleh "
        "di notebook dan menyediakan analisis audio interaktif untuk file baru."
