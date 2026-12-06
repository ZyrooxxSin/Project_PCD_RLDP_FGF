import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from uji_coba import proses_rldp_fgf, hitung_metrik, muat_pasangan_citra

# rentang patch ganjil dari 15 (standar DCP) sampai 121 (batas CRME paper)
KANDIDAT_PATCH = [15, 21, 31, 45, 61, 81, 101, 121]


def jalankan_uji_patch():
    dir_out = os.path.join("Output", "4_Uji_Patch")
    os.makedirs(dir_out, exist_ok=True)

    pasangan = [(n, inp, gt) for n, inp, gt in muat_pasangan_citra() if gt is not None]
    if not pasangan:
        print("Pasangan citra di Input/ dan Input/Label/ tidak ditemukan.")
        return

    print(f"Menguji {len(KANDIDAT_PATCH)} ukuran patch pada {len(pasangan)} citra...\n")
    rekap = []

    for k in KANDIDAT_PATCH:
        l_psnr, l_ssim, l_ciede, l_tepi, l_waktu = [], [], [], [], []
        for _, img_in, img_gt in pasangan:
            # pakai setelan awal FGF (r=30, eps=0.01) sebelum tahap tuning_fgf.py
            hasil, _, _, waktu = proses_rldp_fgf(
                img_in, patch_tetap=k, omega=0.95, s_const=100.0,
                t0=0.1, s0=0.25, fgf_r=30, fgf_eps=1e-2, fgf_sub=4
            )
            psnr, ssim, ciede, tepi = hitung_metrik(hasil, img_gt)
            l_psnr.append(psnr)
            l_ssim.append(ssim)
            l_ciede.append(ciede)
            l_tepi.append(tepi)
            l_waktu.append(waktu)

        baris = {
            "Patch(k)": k,
            "PSNR_Rata2(dB)": round(float(np.mean(l_psnr)), 2),
            "SSIM_Rata2": round(float(np.mean(l_ssim)), 4),
            "CIEDE2000_Rata2": round(float(np.mean(l_ciede)), 2),
            "TajamTepi_Rata2": round(float(np.mean(l_tepi)), 2),
            "Waktu_Rata2(s)": round(float(np.mean(l_waktu)), 4),
        }
        rekap.append(baris)
        print(
            f"k={k:3d} -> PSNR: {baris['PSNR_Rata2(dB)']:.2f} dB | "
            f"SSIM: {baris['SSIM_Rata2']:.4f} | CIEDE: {baris['CIEDE2000_Rata2']:.2f} | "
            f"Waktu: {baris['Waktu_Rata2(s)']:.4f} s"
        )

    df = pd.DataFrame(rekap)
    df.to_csv(os.path.join(dir_out, "hasil_uji_patch.csv"), index=False)

    best_k = int(df.loc[df["PSNR_Rata2(dB)"].idxmax(), "Patch(k)"])
    print(f"\nPatch terbaik (PSNR tertinggi): k = {best_k}")

    # plot kurva PSNR, SSIM, dan CIEDE2000
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    specs = [
        ("PSNR_Rata2(dB)", "o", "#1f77b4", "Pengaruh Patch terhadap PSNR (Tinggi = Baik)", "Rata-rata PSNR (dB)"),
        ("SSIM_Rata2", "s", "#2ca02c", "Pengaruh Patch terhadap SSIM (Mendekati 1 = Baik)", "Rata-rata SSIM"),
        ("CIEDE2000_Rata2", "^", "#d62728", "Pengaruh Patch terhadap CIEDE2000 (Rendah = Baik)", "Rata-rata CIEDE2000"),
    ]
    for i, (kol, mk, clr, title, ylabel) in enumerate(specs):
        ax[i].plot(df["Patch(k)"], df[kol], marker=mk, color=clr, linewidth=2)
        ax[i].axvline(best_k, color="red" if i < 2 else "gray", linestyle="--", alpha=0.7, label=f"k={best_k}")
        ax[i].set_title(title)
        ax[i].set_xlabel("Ukuran Patch (k x k)")
        ax[i].set_ylabel(ylabel)
        ax[i].grid(True, linestyle=":", alpha=0.6)
        ax[i].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(dir_out, "kurva_uji_patch.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    jalankan_uji_patch()
