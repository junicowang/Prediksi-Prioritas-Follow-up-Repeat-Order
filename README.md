# Prediksi Prioritas Follow-up Repeat Order Pelanggan Motor

Model machine learning untuk menentukan pelanggan mana yang paling layak dihubungi duluan untuk ditawari pembelian motor berikutnya. Projek ini dikerjakan untuk kompetisi **SPARC 2026**.

## Project Overview

**Problem statement:** Dealer motor punya puluhan ribu pelanggan, tapi tenaga penjualannya terbatas, jadi tidak mungkin semua pelanggan dihubungi untuk ditawari pembelian berikutnya. Keputusan pelanggan untuk beli lagi dipengaruhi banyak hal: profil pelanggan, cara bayar, besar cicilan, jenis motor, sampai jumlah unit yang dibeli. Projek ini membangun model yang bisa memprediksi pelanggan mana yang paling berpeluang **melakukan repeat order dalam 24 bulan** berdasarkan informasi di transaksi pertamanya.

**Dataset:** 319.978 transaksi penjualan motor dari 2019 sampai 2025 di tujuh wilayah dealer di Kalimantan, dengan 28 kolom yang mencakup profil pelanggan, lokasi, cara pembayaran, dan produk yang dibeli. Label repeat tidak tersedia, jadi target dibentuk sendiri dari riwayat pembelian setiap pelanggan.

**Metrik evaluasi:** PR-AUC sebagai metrik utama, didukung ROC-AUC dan lift di 10% skor teratas. Datanya sangat tidak seimbang (cuma sekitar 7% pelanggan yang repeat), jadi akurasi akan menyesatkan. Tujuan bisnisnya adalah mengurutkan prioritas, jadi yang penting adalah seberapa tepat pelanggan di urutan atas.

**Hasil akhir:** ROC-AUC **0,613** dan PR-AUC **0,105** di data uji 2023. Dari 10% pelanggan dengan skor tertinggi, 12,6% benar-benar repeat, hampir **1,8 kali** rata-rata.

## Alur Pengerjaan

1. **Pembersihan data.** Merapikan format rupiah dan tanggal yang campur aduk, membuang duplikat (termasuk yang isinya sama tapi formatnya beda), dan menghitung ulang umur dari tanggal lahir karena kolom `umur` asli banyak anomali.
2. **Koreksi skala rupiah.** DP dan cicilan tahun 2019 s.d. 2023 serta OTR tahun 2023 ternyata tercatat 10 kali lipat. Polanya berubah tepat di pergantian tahun, jadi nilainya dikoreksi.
3. **Pembentukan target.** Pelanggan disebut repeat kalau membeli lagi dalam 24 bulan, dengan jeda minimal 30 hari dan tanggal lahir yang sama. Jendela waktu ini dipakai supaya pelanggan lama tidak kelihatan lebih setia cuma karena diamati lebih lama.
4. **Feature engineering.** Semua fitur diambil dari transaksi pertama, seperti umur saat membeli, rasio DP dan cicilan terhadap harga motor, jumlah unit yang dibeli, dan bulan pembelian.
5. **EDA.** Melihat kelompok mana yang lebih sering repeat dibanding rata-rata.
6. **Modeling.** Membandingkan dummy classifier, logistic regression, random forest, dan LightGBM, lalu tuning LightGBM. Data dibagi berdasarkan tahun pembelian pertama: latih 2019 s.d. 2021, validasi 2022, uji 2023.
7. **Prioritas follow-up.** Pelanggan 2024 s.d. 2025 yang belum repeat diberi skor dan dibagi ke tier Tinggi, Sedang, dan Rendah.

## Hasil Model

Hasil di data uji 2023 (47.386 pelanggan, 7,03% repeat):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Dummy (tebakan rata-rata) | 0,500 | 0,070 |
| Logistic Regression | 0,599 | 0,100 |
| **LightGBM (tuning)** | **0,613** | **0,105** |

Kalau tim menghubungi pelanggan sesuai urutan skor:

| Pelanggan yang dihubungi | Repeat yang terjangkau |
|---|---|
| 10% teratas | 12,6% di antaranya benar-benar repeat (1,8 kali rata-rata) |
| 20% teratas | 31,6% dari seluruh pelanggan repeat |
| 30% teratas | 43% dari seluruh pelanggan repeat |

## Insight Utama

- **Cara bayar jadi sinyal paling jelas.** Pembeli kredit lebih sering repeat (7,4%) dibanding pembeli tunai (5,4%), dan makin pendek tenornya makin tinggi peluangnya (8,8% untuk tenor di bawah 1 tahun).
- **Beli beberapa unit sekaligus itu tanda kuat.** Pembeli 2 unit di hari pertama repeat rate nya 14,3%, dan 3 unit atau lebih 20,8%.
- **Usia matang dan wirausaha lebih sering balik.** Puncaknya di umur 36 s.d. 45 tahun (7,8%), dengan wiraswasta dagang (9,1%) dan jasa (8,3%) paling tinggi.
- **Pembeli motor bebek dan sport lebih sering repeat** (9,5%) dibanding pembeli skuter matik kelas menengah (5,6%).
- **Fitur paling berpengaruh** di model adalah rasio cicilan terhadap harga motor, umur saat membeli, dan pekerjaan.

## Rekomendasi Bisnis

- Mulai follow-up dari **tier Tinggi** (8.305 pelanggan). Dengan jumlah kontak yang sama, tim diperkirakan menjangkau sekitar 79% lebih banyak calon repeat dibanding memilih acak.
- Jadwalkan follow-up menjelang cicilan lunas, karena pelanggan bertenor pendek paling sering balik.
- Siapkan penawaran khusus untuk wiraswasta dan pembeli beberapa unit, misalnya program tukar tambah atau pembelian unit kedua.
- Perbaiki pencatatan data di sumber: seragamkan satuan rupiah dan pakai satu ID unik per orang.

## Struktur Repository

```
.
├── README.md
├── SPARC_Repeat_Order.ipynb    # notebook utama (EDA, preprocessing, modeling, evaluasi)
└── prioritas_followup.csv      # dibuat otomatis saat notebook dijalankan
```

## Cara Menjalankan

1. Clone repository ini.
2. Install library yang dibutuhkan:
   ```bash
   pip install pandas numpy scikit-learn lightgbm matplotlib seaborn
   ```
3. Buka dan jalankan notebook dari atas sampai bawah. Data dimuat langsung dari repository resmi kompetisi, jadi tidak perlu download manual.

Notebook sudah diuji tanpa error di pandas 2.2, scikit-learn 1.6, dan lightgbm 4.5. Semua proses acak memakai `SEED = 42`, jadi hasilnya sama setiap kali dijalankan ulang.

## Tech Stack

Python, pandas, NumPy, scikit-learn, LightGBM, Matplotlib, Seaborn

## Keterbatasan

- Fitur cuma berasal dari transaksi pertama. Data setelah pembelian (riwayat servis, ketepatan bayar cicilan, interaksi dengan dealer) kemungkinan besar bisa meningkatkan performa.
- Skor model bukan peluang yang terkalibrasi, jadi untuk perencanaan lebih baik pakai repeat rate nyata per tier yang diukur dari data uji.
- Koreksi skala rupiah didasarkan pada pola data yang sangat konsisten, tapi belum dikonfirmasi langsung oleh pemilik data.

## Catatan

Dataset merupakan milik penyelenggara SPARC 2026 dan tidak disertakan di repository ini.
