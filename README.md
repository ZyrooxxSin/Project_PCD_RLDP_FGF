# RLDP-FGF untuk Reduksi Kabut dan Bayangan Awan pada Citra Remote Sensing

Final Project Pengolahan Citra Digital — Informatika, Universitas Sebelas Maret.

**Kelompok:**
- Zalfa Arengga Goevian
- Muhammad Raditya Boy Wiratama
- Zuljuhdi Nurnubli
- Muhammad Rafi Al-Farrel

## Deskripsi Singkat
Implementasi metode non-deep learning untuk menghilangkan kabut semitransparan dan bayangan awan pada citra satelit (dataset RICE1). Proyek ini membandingkan:
1. **RLDP Murni** (Ning et al., 2023) dengan pencarian patch iteratif CRME (`k = 20..120`).
2. **RLDP-FGF** dengan patch tetap (`k = 121`) dan Fast Guided Filter (`r = 45, eps = 0.1, s = 4`) untuk merapikan tepi peta transmisi kabut dan bayangan.

Parameter dasar kedua metode disamakan: `omega = 0.95`, `s_const = 100.0`, `t0 = 0.1`, `s0 = 0.25`, dan batas `A` pada `[180, 245]`.

## Ringkasan Hasil (500 Citra RICE1)

| Kategori (Jumlah) | RLDP Murni (PSNR / SSIM / CIEDE2000) | RLDP-FGF (PSNR / SSIM / CIEDE2000) | Waktu RLDP / FGF (s) |
| :--- | :---: | :---: | :---: |
| Alpine (108) | 22,96 dB / 0,9139 / 6,11 | 24,22 dB / 0,9216 / 5,45 | 0,4868 / 0,1615 |
| Flat (118) | 24,17 dB / 0,8957 / 5,89 | 24,94 dB / 0,9023 / 5,76 | 0,3680 / 0,1621 |
| Mountain (54) | 19,60 dB / 0,8779 / 9,48 | 21,22 dB / 0,8953 / 8,17 | 0,2890 / 0,1652 |
| Sandy (110) | 12,30 dB / 0,7560 / 17,26 | 12,17 dB / 0,7723 / 18,04 | 0,2748 / 0,2087 |
| Sea (110) | 20,82 dB / 0,7806 / 10,99 | 21,05 dB / 0,7911 / 10,89 | 0,3459 / 0,1718 |
| **Overall (500)** | **20,07 dB / 0,8417 / 9,95** | **20,72 dB / 0,8527 / 9,78** | **0,3598 / 0,1747** |

## Struktur Folder

```text
Project_PCD_RLDP_FGF/
├── Input/                      # 15 citra sampel uji (3 per kategori) + folder Label/
├── Output/
│   ├── 1_RLDP_Murni/           # Hasil citra & peta transmisi RLDP Murni (15 sampel)
│   ├── 2_RLDP_FGF/             # Hasil citra & peta transmisi RLDP-FGF (15 sampel)
│   ├── 3_Perbandingan/         # Visual perbandingan & hasil_metrik.csv (15 sampel)
│   ├── 4_Uji_Patch/            # Hasil uji ukuran patch k = 15..121
│   ├── 5_Evaluasi_500_Citra/   # Rekap CSV evaluasi 500 citra RICE1
│   └── 6_Tuning_FGF/           # Hasil tuning parameter (s0, r, eps)
├── References/
│   └── remotesensing-15-00938-v2.pdf
├── uji_patch.py                # Uji 8 kandidat ukuran patch (15..121)
├── tuning_fgf.py               # Uji kombinasi parameter FGF (s0, r, eps)
├── uji_coba.py                 # Implementasi RLDP & RLDP-FGF + uji 15 sampel
├── uji_semua_kategori.py       # Evaluasi 500 citra RICE1 per 5 kategori
└── requirements.txt
```

Folder `Dataset/` (500 citra mentah RICE1) dan gambar keluaran 500 citra tidak diunggah ke repo karena ukurannya besar.

## Cara Menjalankan

```powershell
python -m venv venv
.\venv\Scripts\pip.exe install -r requirements.txt

# 1. Uji ukuran patch (15..121)
.\venv\Scripts\python.exe uji_patch.py

# 2. Tuning parameter FGF
.\venv\Scripts\python.exe tuning_fgf.py

# 3. Uji coba & simpan perbandingan 15 citra sampel
.\venv\Scripts\python.exe uji_coba.py

# 4. Evaluasi 500 citra RICE1 (butuh folder Dataset/RICE1_Per_Kategori/)
.\venv\Scripts\python.exe uji_semua_kategori.py
```
