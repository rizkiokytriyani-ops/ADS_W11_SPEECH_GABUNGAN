# ADS_W11_SPEECH_GABUNGAN

Project ini berisi analisis dan klasifikasi suara menggunakan **Free Spoken Digit Dataset (FSDD)**.

Notebook digunakan untuk melakukan pengolahan data audio, ekstraksi fitur, analisis data, dan pengujian beberapa metode klasifikasi. Hasil analisis tersebut kemudian dibuat dalam bentuk dashboard sederhana menggunakan Streamlit agar hasilnya lebih mudah dilihat.

## Isi Project

Beberapa tahap yang dilakukan dalam project ini adalah:

- membaca dan menyiapkan 3.000 file audio
- melihat distribusi digit dan speaker
- preprocessing audio dengan menghilangkan silence dan melakukan normalisasi amplitudo
- ekstraksi 13 MFCC dan 13 Delta MFCC
- membuat 52 fitur fixed-length untuk SVM
- analisis fitur menggunakan ANOVA dan PCA
- klasifikasi SVM RBF dengan skema Leave-One-Speaker-Out (LOSO)
- klasifikasi menggunakan DTW-kNN
- evaluasi menggunakan Accuracy, Macro F1, confusion matrix, dan classification report
- analisis tambahan terhadap durasi, pitch, dan perubahan intonasi

## Dataset

Dataset yang digunakan adalah **Free Spoken Digit Dataset (FSDD)**.

Dataset terdiri dari:

- 3.000 rekaman audio
- 10 kelas digit, yaitu 0 sampai 9
- 6 speaker
- 300 rekaman untuk setiap digit
- 500 rekaman untuk setiap speaker

Nama file digunakan untuk mengambil informasi digit, speaker, dan nomor rekaman.

## Dashboard

Dashboard dibuat menggunakan **Streamlit** dan terdiri dari beberapa bagian:

- **Overview** — ringkasan dataset dan hasil model
- **Dataset** — distribusi digit dan speaker serta informasi fitur
- **Model Performance** — perbandingan hasil SVM dan DTW-kNN
- **Audio Analysis** — melihat waveform, MFCC, Delta MFCC, durasi, dan pitch dari audio yang di-upload
- **Findings** — rangkuman hasil analisis dan kesimpulan

## Hasil Klasifikasi

Berdasarkan hasil yang diperoleh pada notebook, performa rata-rata model adalah:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| DTW + 3NN | 70,17% | 69,47% |
| SVM RBF | 68,67% | 67,41% |

Dari hasil tersebut, **DTW + 3NN** memberikan hasil terbaik dibandingkan SVM RBF pada evaluasi yang dilakukan.

Pada SVM, beberapa digit masih cukup sering tertukar. Kesalahan yang paling banyak terlihat adalah digit 6 yang diprediksi sebagai 3, kemudian digit 0 sebagai 2, digit 4 sebagai 2, dan digit 9 sebagai 0.

## Struktur Repository

```text
ADS_W11_SPEECH_GABUNGAN/
├── ADS_W11_SPEECH_GABUNGAN (1).ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Menjalankan Dashboard

Install library yang diperlukan:

```bash
pip install -r requirements.txt
```

Kemudian jalankan:

```bash
streamlit run app.py
```

Dashboard akan terbuka melalui alamat lokal yang diberikan oleh Streamlit.

## Catatan

Dashboard digunakan sebagai tampilan ringkas dari hasil analisis pada notebook. Fitur upload audio pada dashboard digunakan untuk melihat karakteristik audio seperti waveform, MFCC, Delta MFCC, durasi, dan pitch.

Model DTW + 3NN tidak dilatih ulang setiap kali dashboard dijalankan. Hasil performa model yang ditampilkan pada dashboard berasal dari hasil evaluasi yang sudah dilakukan pada notebook.

## Referensi Dataset

Free Spoken Digit Dataset (FSDD):

https://github.com/Jakobovski/free-spoken-digit-dataset
