# Super-Resolusi Generatif untuk Citra Satelit

Final project Deep Learning TA 2026/2027. Proyek ini menguji apakah detail yang dihasilkan model super-resolusi **generatif** (Real-ESRGAN) membantu atau justru merugikan **klasifikasi tutupan lahan**. Pembandingnya model regresi dengan generator yang identik (Real-ESRNet), pada dataset UC Merced Land Use dengan skala ×4.

| RQ | Pertanyaan | Dijawab oleh |
| --- | --- | --- |
| RQ1 | Perception–distortion: Real-ESRGAN vs Real-ESRNet pada PSNR, SSIM, LPIPS | `results/summary.csv`, `pairwise.csv` (E2:E1, E4:E3) |
| RQ2 | Tekstur GAN menaikkan atau menurunkan akurasi classifier beku? | akurasi, F1, uji McNemar E2 vs E1 dan vs bicubic |
| RQ3 | Ketahanan terhadap degradasi realistis | E1 vs E3 dan E2 vs E4 pada test B |

## Struktur

```
srgen/            library: arsitektur, degradasi, data, loss, metrik, classifier, bobot resmi
scripts/          prepare_data, train_sr, train_classifier, evaluate, export_for_app
configs/          E1–E4 (YAML)
app/              Streamlit demo + requirements CPU
notebooks/        kaggle_runner.ipynb
tests/            smoke test end-to-end dengan data sintetis
```

## Matriks eksperimen

| ID | Model | Loss | Latih | Config |
| --- | --- | --- | --- | --- |
| E0 | Bicubic | — | — | (di evaluate.py) |
| E1 | Real-ESRNet (RRDBNet) | L1 | B | `configs/e1_realesrnet_B.yaml` |
| E2 | Real-ESRGAN (RRDBNet + U-Net SN) | L1 + perseptual + GAN | B | `configs/e2_realesrgan_B.yaml` |
| E3 | Real-ESRNet | L1 | A | `configs/e3_realesrnet_A.yaml` |
| E4 | Real-ESRGAN | L1 + perseptual + GAN | A | `configs/e4_realesrgan_A.yaml` |
| C0 | ResNet-18, dilatih di HR lalu dibekukan | CE | HR | `scripts/train_classifier.py` |

Setiap model diuji pada test A dan test B. Dengan flag `--official`, bobot resmi tanpa fine-tune ikut dievaluasi sebagai referensi zero-shot.

**Degradasi**
- **A:** downsampling bicubic ×4 (PIL, antialiased).
- **B:** blur Gaussian (σ 0,2–3,0, kernel 21), lalu bicubic ×4, lalu noise Gaussian (σ 1–25), lalu JPEG (kualitas 30–95). Saat training parameternya diacak per sampel. Untuk val dan test dibangkitkan sekali per citra dengan seed tetap.

**Training** (mengikuti config fine-tune resmi Real-ESRGAN)
- Inisialisasi dari `RealESRNet_x4plus` / `RealESRGAN_x4plus` (+ `RealESRGAN_x4plus_netD`).
- Adam lr 1e-4, betas (0,9; 0,99).
- Loss: L1 1,0, perseptual VGG19 1,0 (conv1_2…conv5_4: 0,1/0,1/1/1/1), GAN vanilla 0,1.
- EMA 0,999, AMP untuk generator.
- Checkpoint terbaik dipilih pakai PSNR val (Real-ESRNet) atau LPIPS val (Real-ESRGAN).

## Menjalankan di Kaggle (disarankan)

1. Push repo ini ke GitHub kelompok.
2. Buat notebook Kaggle: GPU T4 ×2, Internet On, *Add Input* dataset UC Merced Land Use.
3. Upload `notebooks/kaggle_runner.ipynb`, isi `REPO_URL`, lalu jalankan sel berurutan.
4. Jalankan **benchmark** dulu (`--benchmark 30`) untuk tahu detik/iterasi, lalu tetapkan `ITERS`. Pasangan E1/E2 dan E3/E4 harus pakai `ITERS` yang sama.
5. Kuota Kaggle sekitar 30 GPU-jam/minggu per akun dengan sesi maksimal 12 jam. Run bisa dibagi ke akun anggota. Training otomatis lanjut dari `runs/<nama>/latest.pth` (lihat sel *Resume*).

## Menjalankan lokal / manual

```bash
pip install -r requirements.txt
python scripts/prepare_data.py --src /path/UCMerced_LandUse/Images --out data
python scripts/train_sr.py --config configs/e1_realesrnet_B.yaml --benchmark 30
python scripts/train_sr.py --config configs/e1_realesrnet_B.yaml --set train.total_iters=8000
python scripts/train_classifier.py --data-dir data --out runs/c0_resnet18
python scripts/evaluate.py --data-dir data --classifier runs/c0_resnet18/best.pth \
  --models E1=runs/e1_realesrnet_B/best.pth E2=runs/e2_realesrgan_B/best.pth \
           E3=runs/e3_realesrnet_A/best.pth E4=runs/e4_realesrgan_A/best.pth --official --out results
```

Semua key config bisa di-override: `--set train.batch_size=4 val.every=500`.

### Output evaluasi

- `summary.csv`: per kondisi × degradasi uji, berisi PSNR, SSIM (kanal Y, crop 4 px), LPIPS (AlexNet), akurasi, F1 makro, semuanya dengan CI 95% bootstrap.
- `pairwise.csv`: berisi:
  - uji McNemar exact dengan p-value dan **p Holm** (koreksi multiple comparison);
  - selisih akurasi dengan CI bootstrap berpasangan;
  - selisih PSNR/LPIPS per citra.
- `per_image.csv` dan `samples/*.png`: perbandingan visual LR | bicubic | model | HR.

## Demo Streamlit

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

**Sumber bobot app**, dicoba berurutan:
1. Secret/env `HF_REPO_ID`, berisi file dari `export_for_app.py`.
2. Folder `MODEL_DIR` (default `app/models/`).
3. Kalau dua-duanya tidak ada, app memakai bobot resmi tanpa fine-tune dan tanpa classifier.

**Deploy ke Streamlit Community Cloud**
1. New app → repo ini → main file `app/streamlit_app.py`.
2. Di Advanced settings pilih Python 3.12. Di Secrets isi:
   ```toml
   HF_REPO_ID = "<username-hf>/sr-generatif-ucmerced"
   # HF_TOKEN = "..."   # hanya jika repo HF private
   ```
3. Input LR dipotong maksimal 128 px dan HR 256 px supaya inferensi CPU tetap beberapa detik.

## Batasan yang harus disebut di laporan

- Degradasi B tetap **simulasi**, bukan pasangan LR–HR dari sensor nyata.
- Detail hasil GAN adalah **tebakan model**. Kenaikan akurasi tidak berarti citra SR setara citra HR asli.
- Classifier dibekukan setelah dilatih di HR, jadi hasilnya mengukur SR sebagai pra-proses.
- Citra UC Merced yang bukan 256×256 di-resize bicubic ke 256×256. Duplikat piksel-identik dibuang sebelum split. Keduanya tercatat di `data/splits.json`.
- Test set 420 citra: selisih akurasi kecil wajib dibaca bersama p Holm dan CI, bukan hanya angka rata-rata.

## Smoke test

```bash
bash tests/smoke.sh   # CPU, data sintetis, ~1–2 menit; hanya mengecek semua script berjalan
```

## Referensi kode

Arsitektur RRDBNet dan UNetDiscriminatorSN mengikuti [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) dan BasicSR, sehingga bobot resmi ter-load dengan `strict=True`. Bobot resmi diunduh dari rilis GitHub Real-ESRGAN dan diverifikasi dengan SHA-256 (lihat `srgen/weights.py`).
