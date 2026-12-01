# ADS_W11_SPEECH_GABUNGAN

Dashboard interaktif untuk proyek **Speech Digit Analysis** berdasarkan notebook `ADS_W11_SPEECH_GABUNGAN`.

## Isi Dashboard

Dashboard dibuat dengan Streamlit dan mencakup:

- Overview dataset
- Distribusi digit dan speaker
- Ringkasan MFCC + Delta MFCC
- Perbandingan performa DTW + 3NN dan SVM RBF
- Insight confusion matrix dari notebook
- Upload audio interaktif
- Waveform sebelum dan sesudah preprocessing
- MFCC dan Delta MFCC
- Estimasi pitch menggunakan PYIN
- Ringkasan findings dan kesimpulan

## Struktur Repository

```text
ADS_W11_SPEECH_GABUNGAN/
├── ADS_W11_SPEECH_GABUNGAN (1).ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Menjalankan Dashboard di Komputer

Pastikan Python sudah terpasang.

### 1. Install dependency

```bash
pip install -r requirements.txt
```

### 2. Jalankan Streamlit

```bash
streamlit run app.py
```

Setelah itu buka alamat yang diberikan Streamlit, biasanya:

```text
http://localhost:8501
```

## Deploy ke Streamlit Community Cloud

1. Pastikan `app.py`, `requirements.txt`, dan notebook sudah berada di repository GitHub.
2. Buka Streamlit Community Cloud.
3. Hubungkan akun GitHub.
4. Pilih repository `ADS_W11_SPEECH_GABUNGAN`.
5. Pilih branch `main`.
6. Pada file utama, pilih `app.py`.
7. Deploy.

## Catatan

Dashboard menampilkan hasil eksperimen yang sudah dilaporkan pada notebook.

Notebook melaporkan:

- Dataset: 3.000 rekaman
- Digit: 0–9
- Speaker: 6
- MFCC: 13 koefisien
- Delta MFCC: 13 koefisien
- Fixed-length feature untuk SVM: 52 fitur
- DTW + 3NN: Accuracy 70,17%; Macro F1 69,47%
- SVM RBF: Accuracy 68,67%; Macro F1 67,41%

Dashboard **tidak melakukan retraining DTW + 3NN** ketika aplikasi dibuka. Notebook tidak menyimpan model DTW terlatih sebagai file model, sedangkan perhitungan DTW penuh pada seluruh dataset cukup berat untuk deployment sederhana.

Fitur **Audio Analysis** tetap dapat digunakan untuk mengeksplorasi file audio baru melalui waveform, preprocessing, MFCC, Delta MFCC, durasi, dan pitch.

## Sumber Dataset

Proyek notebook menggunakan Free Spoken Digit Dataset (FSDD):

https://github.com/Jakobovski/free-spoken-digit-dataset
