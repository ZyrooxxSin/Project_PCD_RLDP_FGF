import os
import numpy as np
import pandas as pd

from uji_coba import proses_rldp_fgf, hitung_metrik, muat_pasangan_citra

# uji kombinasi s0, r, eps dengan k=121 dari uji_patch.py
KANDIDAT_S0 = [0.25, 0.35, 0.45, 0.55]
KANDIDAT_R = [15, 30, 45]
KANDIDAT_EPS = [1e-3, 1e-2, 1e-1]
PATCH_TETAP = 121


def main():
    dir_out = os.path.join("Output", "6_Tuning_FGF")
    os.makedirs(dir_out, exist_ok=True)

    pasangan = [(n, inp, gt) for n, inp, gt in muat_pasangan_citra() if gt is not None]
    if not pasangan:
        print("Pasangan citra di Input/ dan Input/Label/ tidak ditemukan.")
        return

    total = len(KANDIDAT_S0) * len(KANDIDAT_R) * len(KANDIDAT_EPS)
    print(f"Menguji {total} kombinasi (s0, fgf_r, fgf_eps) pada {len(pasangan)} citra...\n")

    rekap = []
    ke = 0
    for s0 in KANDIDAT_S0:
        for r in KANDIDAT_R:
            for eps in KANDIDAT_EPS:
                ke += 1
                l_psnr, l_ssim, l_ciede, l_waktu = [], [], [], []
                for _, img_in, img_gt in pasangan:
                    hasil, _, _, w = proses_rldp_fgf(
                        img_in, patch_tetap=PATCH_TETAP, omega=0.95, s_const=100.0,
                        t0=0.1, s0=s0, fgf_r=r, fgf_eps=eps, fgf_sub=4
                    )
                    psnr, ssim, ciede, _ = hitung_metrik(hasil, img_gt)
                    l_psnr.append(psnr)
                    l_ssim.append(ssim)
                    l_ciede.append(ciede)
                    l_waktu.append(w)

                rekap.append({
                    "s0": s0,
                    "fgf_r": r,
                    "fgf_eps": eps,
                    "PSNR_Rata2(dB)": round(float(np.mean(l_psnr)), 2),
                    "SSIM_Rata2": round(float(np.mean(l_ssim)), 4),
                    "CIEDE2000_Rata2": round(float(np.mean(l_ciede)), 2),
                    "Waktu_Rata2(s)": round(float(np.mean(l_waktu)), 4),
                })
                if ke % 9 == 0 or ke == total:
                    print(f"  Progres: {ke}/{total} kombinasi selesai")

    df = pd.DataFrame(rekap).sort_values(
        by=["PSNR_Rata2(dB)", "SSIM_Rata2"], ascending=[False, False]
    ).reset_index(drop=True)

    csv_path = os.path.join(dir_out, "hasil_tuning_fgf.csv")
    df.to_csv(csv_path, index=False)

    print("\n=== TOP 5 KOMBINASI TERBAIK ===")
    print(df.head(5).to_string(index=False))
    print(f"\nTersimpan di: {csv_path}")


if __name__ == "__main__":
    main()
