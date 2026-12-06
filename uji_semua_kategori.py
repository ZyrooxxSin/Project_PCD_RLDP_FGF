import os
import glob
import cv2
import numpy as np
import pandas as pd

from uji_coba import proses_rldp_murni, proses_rldp_fgf, hitung_metrik

# 5 kategori sesuai Table 1 Ning et al. (2023)
KATEGORI_LIST = ["Alpine", "Flat", "Mountain", "Sandy", "Sea"]
PATCH_FGF = 121


def _buat_panel_cepat(img_in, img_rldp, img_fgf, img_gt, psnr_r, psnr_f):
    # gabungkan 4 gambar sejajar pakai OpenCV biar cepat untuk 500 citra
    h, w = img_in.shape[:2]
    header_h = 32
    label_teks = [
        "1. Input Berkabut",
        f"2. RLDP Murni ({psnr_r:.2f} dB)",
        f"3. RLDP + FGF ({psnr_f:.2f} dB)",
        "4. Ground Truth",
    ]
    panel = []
    for img, teks in zip([img_in, img_rldp, img_fgf, img_gt], label_teks):
        kanvas = np.zeros((h + header_h, w, 3), dtype=np.uint8)
        kanvas[header_h:, :] = img
        cv2.putText(kanvas, teks, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        panel.append(kanvas)
    return cv2.hconcat(panel)


def _ringkas_grup(nama_grup, sub_df):
    return {
        "Kategori": nama_grup,
        "Jumlah": len(sub_df),
        "PSNR_RLDP(dB)": round(float(sub_df["PSNR_RLDP(dB)"].mean()), 2),
        "PSNR_FGF(dB)": round(float(sub_df["PSNR_FGF(dB)"].mean()), 2),
        "SSIM_RLDP": round(float(sub_df["SSIM_RLDP"].mean()), 4),
        "SSIM_FGF": round(float(sub_df["SSIM_FGF"].mean()), 4),
        "CIEDE_RLDP": round(float(sub_df["CIEDE_RLDP"].mean()), 2),
        "CIEDE_FGF": round(float(sub_df["CIEDE_FGF"].mean()), 2),
        "Waktu_RLDP(s)": round(float(sub_df["Waktu_RLDP(s)"].mean()), 4),
        "Waktu_FGF(s)": round(float(sub_df["Waktu_FGF(s)"].mean()), 4),
    }


def jalankan_evaluasi_500():
    dir_dataset = os.path.join("Dataset", "RICE1_Per_Kategori")
    dir_out = os.path.join("Output", "5_Evaluasi_500_Citra")
    os.makedirs(dir_out, exist_ok=True)

    rekap = []
    total_citra = 0

    for kat in KATEGORI_LIST:
        dir_cloud = os.path.join(dir_dataset, kat, "Cloud")
        dir_label = os.path.join(dir_dataset, kat, "Label")

        dir_out_rldp = os.path.join(dir_out, "Hasil_RLDP", kat)
        dir_out_fgf = os.path.join(dir_out, "Hasil_FGF", kat)
        dir_out_cmp = os.path.join(dir_out, "Perbandingan", kat)
        for d in [dir_out_rldp, dir_out_fgf, dir_out_cmp]:
            os.makedirs(d, exist_ok=True)

        daftar_img = sorted(
            glob.glob(os.path.join(dir_cloud, "*.png")),
            key=lambda p: int(os.path.splitext(os.path.basename(p))[0])
        )
        total_citra += len(daftar_img)
        print(f"\n--- Kategori: {kat} ({len(daftar_img)} citra) ---")

        for idx, path_cloud in enumerate(daftar_img, 1):
            nama_file = os.path.basename(path_cloud)
            nama_base = os.path.splitext(nama_file)[0]
            img_hazy = cv2.imread(path_cloud)
            img_gt = cv2.imread(os.path.join(dir_label, nama_file))
            if img_hazy is None or img_gt is None:
                continue

            hasil_rldp, _, _, w_rldp, patch_rldp = proses_rldp_murni(
                img_hazy, omega=0.95, s_const=100.0, t0=0.1, s0=0.25, pakai_crme=True
            )
            # pakai parameter final hasil tuning: k=121, r=45, eps=0.1
            hasil_fgf, _, _, w_fgf = proses_rldp_fgf(
                img_hazy, patch_tetap=PATCH_FGF, omega=0.95, s_const=100.0,
                t0=0.1, s0=0.25, fgf_r=45, fgf_eps=1e-1, fgf_sub=4
            )

            psnr_r, ssim_r, ciede_r, tepi_r = hitung_metrik(hasil_rldp, img_gt)
            psnr_f, ssim_f, ciede_f, tepi_f = hitung_metrik(hasil_fgf, img_gt)

            # simpan semua gambar hasil dan panel perbandingannya
            cv2.imwrite(os.path.join(dir_out_rldp, f"{nama_base}_rldp.png"), hasil_rldp)
            cv2.imwrite(os.path.join(dir_out_fgf, f"{nama_base}_fgf.png"), hasil_fgf)
            panel = _buat_panel_cepat(img_hazy, hasil_rldp, hasil_fgf, img_gt, psnr_r, psnr_f)
            cv2.imwrite(os.path.join(dir_out_cmp, f"{nama_base}_perbandingan.png"), panel)

            rekap.append({
                "Kategori": kat,
                "Citra": nama_file,
                "Patch_CRME": patch_rldp,
                "Patch_FGF": PATCH_FGF,
                "PSNR_RLDP(dB)": round(psnr_r, 4),
                "PSNR_FGF(dB)": round(psnr_f, 4),
                "SSIM_RLDP": round(ssim_r, 4),
                "SSIM_FGF": round(ssim_f, 4),
                "CIEDE_RLDP": round(ciede_r, 4),
                "CIEDE_FGF": round(ciede_f, 4),
                "TajamTepi_RLDP": round(tepi_r, 2),
                "TajamTepi_FGF": round(tepi_f, 2),
                "Waktu_RLDP(s)": round(w_rldp, 4),
                "Waktu_FGF(s)": round(w_fgf, 4),
            })

            if idx % 20 == 0 or idx == len(daftar_img):
                print(f"  [{kat}] {idx}/{len(daftar_img)} selesai")

    df = pd.DataFrame(rekap)
    df.to_csv(os.path.join(dir_out, "hasil_per_citra_500.csv"), index=False)

    df_ringkas = pd.DataFrame(
        [_ringkas_grup(kat, df[df["Kategori"] == kat]) for kat in KATEGORI_LIST]
        + [_ringkas_grup("Overall", df)]
    )
    df_ringkas.to_csv(os.path.join(dir_out, "ringkasan_per_kategori.csv"), index=False)

    print(f"\n=== RINGKASAN {total_citra} CITRA RICE1 ===")
    print(df_ringkas.to_string(index=False))


if __name__ == "__main__":
    jalankan_evaluasi_500()
