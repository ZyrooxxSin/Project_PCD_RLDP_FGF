import os
import time
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def fast_guided_filter(I_guide, p_input, r=45, eps=1e-1, s=4):
    # Fast Guided Filter (He & Sun, 2015) buat merapikan tepi peta transmisi
    h, w = p_input.shape[:2]
    h_sub, w_sub = max(2, h // s), max(2, w // s)
    r_sub = max(1, r // s)
    ksize = (2 * r_sub + 1, 2 * r_sub + 1)

    # pakai grayscale sebagai citra panduan biar komputasinya ringan
    if I_guide.ndim == 3:
        I_gray = cv2.cvtColor((I_guide * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    else:
        I_gray = I_guide.astype(np.float64)

    # subsampling rasio s
    I_sub = cv2.resize(I_gray, (w_sub, h_sub), interpolation=cv2.INTER_NEAREST)
    p_sub = cv2.resize(p_input.astype(np.float64), (w_sub, h_sub), interpolation=cv2.INTER_NEAREST)

    mean_I = cv2.boxFilter(I_sub, cv2.CV_64F, ksize)
    mean_p = cv2.boxFilter(p_sub, cv2.CV_64F, ksize)
    cov_Ip = cv2.boxFilter(I_sub * p_sub, cv2.CV_64F, ksize) - mean_I * mean_p
    var_I = cv2.boxFilter(I_sub * I_sub, cv2.CV_64F, ksize) - mean_I * mean_I

    # regresi linear lokal q = a*I + b
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.resize(cv2.boxFilter(a, cv2.CV_64F, ksize), (w, h), interpolation=cv2.INTER_LINEAR)
    mean_b = cv2.resize(cv2.boxFilter(b, cv2.CV_64F, ksize), (w, h), interpolation=cv2.INTER_LINEAR)

    return np.clip(mean_a * I_gray + mean_b, 0.0, 1.0)


def hitung_statistik_patch(img_float, patch_size):
    # hitung rata-rata (mu) dan standar deviasi (sigma) lokal per patch (Eq. 6)
    ksize = (patch_size, patch_size)
    mu = cv2.boxFilter(img_float, cv2.CV_64F, ksize)
    mean_sq = cv2.boxFilter(img_float ** 2, cv2.CV_64F, ksize)
    sigma = np.sqrt(np.maximum(0.0, mean_sq - mu ** 2))
    return mu, sigma


def estimasi_cahaya_atmosfer(I, theta_rdcp):
    # ambil top 0.1% piksel paling terang pada RDCP untuk estimasi A (Eq. 10)
    jml_top = max(1, int(theta_rdcp.size * 0.001))
    idx = np.argpartition(theta_rdcp.ravel(), -jml_top)[-jml_top:]
    A = float(np.max(np.mean(I.reshape(-1, 3)[idx], axis=0)))
    # jaga rentang A biar citra gelap (misal laut) ga over-exposed
    return np.clip(A, 180.0, 245.0)


def hitung_rdcp_dan_t_kasar(I, patch_size, omega, t0):
    # tahap 1: RDCP (mu - 3*sigma) dan peta transmisi kabut kasar t (Eq. 9 & 12)
    mu_I, sigma_I = hitung_statistik_patch(I, patch_size)
    theta_rdcp = np.min(np.maximum(0.0, mu_I - 3.0 * sigma_I), axis=2)
    A = estimasi_cahaya_atmosfer(I, theta_rdcp)
    t_kasar = np.clip(1.0 - omega * (theta_rdcp / A), t0, 1.0)
    return A, t_kasar


def hitung_s_kasar(J, patch_size, s_const, s0):
    # tahap 2: RLCP (mu + 3*sigma) dan peta bayangan kasar s (Eq. 8 & 14)
    mu_J, sigma_J = hitung_statistik_patch(J, patch_size)
    theta_rlcp = np.max(np.minimum(255.0, mu_J + 3.0 * sigma_J), axis=2)
    # pakai persentil ke-5 + batas bawah 50 biar ga ketarik outlier piksel hitam murni
    minmaxv = max(float(np.percentile(np.max(J, axis=2), 5)), 50.0)
    s_tilde = (theta_rlcp + s_const) / (minmaxv + s_const)
    # normalisasi ke [s0, 1] biar tetap sesuai sifat transmisi (0, 1]
    return np.clip(s_tilde / (np.max(s_tilde) + 1e-6), s0, 1.0)


def cari_patch_crme(I, k_min=20, k_max=120, step=10, theta=0.001):
    # pencarian ukuran patch adaptif CRME (Eq. 16 Ning et al., 2023)
    I_norm = I / 255.0
    prev_crme = None
    sps = k_min

    for k in range(k_min, k_max + 1, step):
        k_odd = k if k % 2 == 1 else k + 1  # boxFilter butuh kernel ganjil
        mu_k = cv2.boxFilter(I_norm, cv2.CV_64F, (k_odd, k_odd))
        diff_rel = np.abs(I_norm - mu_k) / (I_norm + mu_k + 1e-6)
        crme_k = float(np.cbrt(np.mean(diff_rel ** 3)))

        if prev_crme is not None and abs(crme_k - prev_crme) < theta:
            sps = k_odd
            break
        prev_crme = crme_k
        sps = k_odd

    return sps


def proses_rldp_murni(img_bgr, omega=0.95, s_const=100.0, t0=0.1, s0=0.25,
                      pakai_crme=True, patch_fallback=45):
    # RLDP asli (pakai loop CRME, tanpa FGF)
    t_start = time.perf_counter()
    I = img_bgr.astype(np.float64)

    patch_dipakai = cari_patch_crme(I) if pakai_crme else patch_fallback

    A, t_map = hitung_rdcp_dan_t_kasar(I, patch_dipakai, omega, t0)
    J = np.clip((I - A) / t_map[:, :, None] + A, 0.0, 255.0)

    s_map = hitung_s_kasar(J, patch_dipakai, s_const, s0)
    S_akhir = np.clip(J / s_map[:, :, None], 0, 255).astype(np.uint8)

    return S_akhir, t_map, s_map, time.perf_counter() - t_start, patch_dipakai


def proses_rldp_fgf(img_bgr, patch_tetap=121, omega=0.95, s_const=100.0,
                    t0=0.1, s0=0.25, fgf_r=45, fgf_eps=1e-1, fgf_sub=4):
    # RLDP + FGF (tanpa loop CRME, tepi t dan s dirapikan FGF)
    t_start = time.perf_counter()
    I = img_bgr.astype(np.float64)

    A, t_kasar = hitung_rdcp_dan_t_kasar(I, patch_tetap, omega, t0)
    t_fgf = np.clip(fast_guided_filter(I / 255.0, t_kasar, r=fgf_r, eps=fgf_eps, s=fgf_sub), t0, 1.0)
    J = np.clip((I - A) / t_fgf[:, :, None] + A, 0.0, 255.0)

    s_kasar = hitung_s_kasar(J, patch_tetap, s_const, s0)
    s_fgf = np.clip(fast_guided_filter(J / 255.0, s_kasar, r=fgf_r, eps=fgf_eps, s=fgf_sub), s0, 1.0)
    S_akhir = np.clip(J / s_fgf[:, :, None], 0, 255).astype(np.uint8)

    return S_akhir, t_fgf, s_fgf, time.perf_counter() - t_start


def hitung_ciede2000(img_uji_bgr, img_gt_bgr):
    # rumus CIEDE2000 (Sharma et al., 2005) pakai OpenCV + NumPy tanpa scikit-image
    lab_u = cv2.cvtColor(img_uji_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab).astype(np.float64)
    lab_g = cv2.cvtColor(img_gt_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab).astype(np.float64)

    L1, a1, b1 = lab_g[:, :, 0], lab_g[:, :, 1], lab_g[:, :, 2]
    L2, a2, b2 = lab_u[:, :, 0], lab_u[:, :, 1], lab_u[:, :, 2]

    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    C_bar7 = ((C1 + C2) / 2.0) ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp, dCp = L2 - L1, C2p - C1p
    dhp = h2p - h1p
    dhp = np.where((C1p * C2p) == 0.0, 0.0,
          np.where(np.abs(dhp) <= 180.0, dhp,
          np.where(dhp > 180.0, dhp - 360.0, dhp + 360.0)))
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2.0))

    Lp_bar, Cp_bar = (L1 + L2) / 2.0, (C1p + C2p) / 2.0
    hp_sum = h1p + h2p
    hp_bar = np.where((C1p * C2p) == 0.0, hp_sum,
             np.where(np.abs(h1p - h2p) <= 180.0, hp_sum / 2.0,
             np.where(hp_sum < 360.0, (hp_sum + 360.0) / 2.0, (hp_sum - 360.0) / 2.0)))

    T = (1.0 - 0.17 * np.cos(np.radians(hp_bar - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * hp_bar))
         + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0)))

    d_theta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar ** 7
    RC = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))
    L_term = (Lp_bar - 50.0) ** 2
    SL = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    de00 = np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))
    return float(np.mean(de00))


def hitung_metrik(img_uji, img_gt=None):
    # ketajaman tepi pakai gradien Sobel 3x3
    gray = cv2.cvtColor(img_uji, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tajam_tepi = float(np.mean(np.sqrt((gx ** 2 + gy ** 2) / 2.0)))

    if img_gt is None:
        return None, None, None, tajam_tepi

    u, g = img_uji.astype(np.float64), img_gt.astype(np.float64)
    mse = np.mean((u - g) ** 2)
    psnr = 100.0 if mse == 0 else 10.0 * np.log10((255.0 ** 2) / mse)

    # SSIM standar (Wang et al., 2004: K1=0.01, K2=0.03, window 11x11, sigma=1.5)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_u, mu_g = cv2.GaussianBlur(u, (11, 11), 1.5), cv2.GaussianBlur(g, (11, 11), 1.5)
    sig_u2 = cv2.GaussianBlur(u ** 2, (11, 11), 1.5) - mu_u ** 2
    sig_g2 = cv2.GaussianBlur(g ** 2, (11, 11), 1.5) - mu_g ** 2
    sig_ug = cv2.GaussianBlur(u * g, (11, 11), 1.5) - mu_u * mu_g
    ssim = float(np.mean(((2 * mu_u * mu_g + C1) * (2 * sig_ug + C2)) /
                         ((mu_u ** 2 + mu_g ** 2 + C1) * (sig_u2 + sig_g2 + C2))))

    ciede = hitung_ciede2000(img_uji, img_gt)
    return psnr, ssim, ciede, tajam_tepi


def muat_pasangan_citra(dir_in="Input", dir_gt=os.path.join("Input", "Label")):
    # helper buat baca semua pasangan citra berkabut & ground truth
    ekstensi = (".png", ".jpg", ".jpeg", ".tif", ".bmp")
    daftar_in = sorted([
        f for f in glob.glob(os.path.join(dir_in, "*"))
        if os.path.isfile(f) and f.lower().endswith(ekstensi)
    ])
    pasangan = []
    for path_in in daftar_in:
        nama = os.path.basename(path_in)
        path_gt = os.path.join(dir_gt, nama)
        img_in = cv2.imread(path_in)
        img_gt = cv2.imread(path_gt) if os.path.exists(path_gt) else None
        if img_in is not None:
            pasangan.append((nama, img_in, img_gt))
    return pasangan


def main():
    dir_out_rldp = os.path.join("Output", "1_RLDP_Murni")
    dir_out_fgf = os.path.join("Output", "2_RLDP_FGF")
    dir_out_cmp = os.path.join("Output", "3_Perbandingan")
    for d in [dir_out_rldp, dir_out_fgf, dir_out_cmp]:
        os.makedirs(d, exist_ok=True)

    pasangan = muat_pasangan_citra()
    if not pasangan:
        print("Folder Input/ masih kosong.")
        return

    # parameter hasil tuning: k=121 (uji_patch.py), r=45 & eps=0.1 (tuning_fgf.py)
    patch_fgf = 121
    rekap = []
    print(f"Memproses {len(pasangan)} citra...\n")

    for i, (nama_file, img_hazy, img_gt) in enumerate(pasangan, 1):
        nama_base = os.path.splitext(nama_file)[0]

        hasil_rldp, t_rldp, s_rldp, w_rldp, patch_rldp = proses_rldp_murni(
            img_hazy, omega=0.95, s_const=100.0, t0=0.1, s0=0.25, pakai_crme=True
        )
        hasil_fgf, t_fgf, s_fgf, w_fgf = proses_rldp_fgf(
            img_hazy, patch_tetap=patch_fgf, omega=0.95, s_const=100.0,
            t0=0.1, s0=0.25, fgf_r=45, fgf_eps=1e-1, fgf_sub=4
        )

        # simpan citra hasil dan peta t, s
        cv2.imwrite(os.path.join(dir_out_rldp, f"{nama_base}_hasil.png"), hasil_rldp)
        cv2.imwrite(os.path.join(dir_out_rldp, f"{nama_base}_peta_t.png"), (t_rldp * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(dir_out_rldp, f"{nama_base}_peta_s.png"), (s_rldp * 255).astype(np.uint8))

        cv2.imwrite(os.path.join(dir_out_fgf, f"{nama_base}_hasil.png"), hasil_fgf)
        cv2.imwrite(os.path.join(dir_out_fgf, f"{nama_base}_peta_t.png"), (t_fgf * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(dir_out_fgf, f"{nama_base}_peta_s.png"), (s_fgf * 255).astype(np.uint8))

        psnr_r, ssim_r, ciede_r, tepi_r = hitung_metrik(hasil_rldp, img_gt)
        psnr_f, ssim_f, ciede_f, tepi_f = hitung_metrik(hasil_fgf, img_gt)

        rekap.append({
            "Citra": nama_file,
            "Patch_CRME": patch_rldp,
            "Patch_FGF": patch_fgf,
            "PSNR_RLDP(dB)": round(psnr_r, 2) if psnr_r is not None else np.nan,
            "PSNR_FGF(dB)": round(psnr_f, 2) if psnr_f is not None else np.nan,
            "SSIM_RLDP": round(ssim_r, 4) if ssim_r is not None else np.nan,
            "SSIM_FGF": round(ssim_f, 4) if ssim_f is not None else np.nan,
            "CIEDE_RLDP": round(ciede_r, 2) if ciede_r is not None else np.nan,
            "CIEDE_FGF": round(ciede_f, 2) if ciede_f is not None else np.nan,
            "TajamTepi_RLDP": round(tepi_r, 2),
            "TajamTepi_FGF": round(tepi_f, 2),
            "Waktu_RLDP(s)": round(w_rldp, 4),
            "Waktu_FGF(s)": round(w_fgf, 4),
        })

        # panel 6 gambar buat bahan analisis visual di paper
        fig, ax = plt.subplots(2, 3, figsize=(15, 9))
        ax[0, 0].imshow(cv2.cvtColor(img_hazy, cv2.COLOR_BGR2RGB))
        ax[0, 0].set_title("1. Citra Input Berkabut")

        ax[0, 1].imshow(cv2.cvtColor(hasil_rldp, cv2.COLOR_BGR2RGB))
        ax[0, 1].set_title(f"2. RLDP Murni (k={patch_rldp}, PSNR: {psnr_r:.2f} dB)" if psnr_r else f"2. RLDP Murni (k={patch_rldp})")

        ax[0, 2].imshow(cv2.cvtColor(hasil_fgf, cv2.COLOR_BGR2RGB))
        ax[0, 2].set_title(f"3. RLDP + FGF (k={patch_fgf}, PSNR: {psnr_f:.2f} dB)" if psnr_f else f"3. RLDP + FGF (k={patch_fgf})")

        ax[1, 0].imshow(t_rldp, cmap="inferno", vmin=0.1, vmax=1.0)
        ax[1, 0].set_title("4. Peta Transmisi RLDP (Tepi Kabur)")

        ax[1, 1].imshow(t_fgf, cmap="inferno", vmin=0.1, vmax=1.0)
        ax[1, 1].set_title("5. Peta Transmisi RLDP + FGF (Tepi Tajam)")

        selisih = np.mean(np.abs(hasil_rldp.astype(np.float64) - hasil_fgf.astype(np.float64)), axis=2)
        im = ax[1, 2].imshow(selisih, cmap="jet")
        ax[1, 2].set_title("6. Selisih Absolut (Merah = Efek Halo/Beda Tepi)")
        plt.colorbar(im, ax=ax[1, 2], fraction=0.046, pad=0.04)

        for a in ax.flat:
            a.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(dir_out_cmp, f"{nama_base}_perbandingan.png"), dpi=150)
        plt.close(fig)
        print(f"[{i}/{len(pasangan)}] Selesai: {nama_file}")

    df = pd.DataFrame(rekap)
    df.to_csv(os.path.join(dir_out_cmp, "hasil_metrik.csv"), index=False)
    print("\n=== HASIL UJI COBA ===")
    print(df.fillna("-").to_string(index=False))

    if df["PSNR_RLDP(dB)"].notna().any():
        print(f"\nRata-rata PSNR      : RLDP = {df['PSNR_RLDP(dB)'].mean():.2f} dB | FGF = {df['PSNR_FGF(dB)'].mean():.2f} dB")
        print(f"Rata-rata SSIM      : RLDP = {df['SSIM_RLDP'].mean():.4f}   | FGF = {df['SSIM_FGF'].mean():.4f}")
        print(f"Rata-rata CIEDE2000 : RLDP = {df['CIEDE_RLDP'].mean():.2f}     | FGF = {df['CIEDE_FGF'].mean():.2f}")
    print(f"Rata-rata Waktu     : RLDP = {df['Waktu_RLDP(s)'].mean():.4f} s | FGF = {df['Waktu_FGF(s)'].mean():.4f} s")


if __name__ == "__main__":
    main()
