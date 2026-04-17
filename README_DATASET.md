# 🗂️ DeepGuard — Dataset Guide

## ✅ Recommended Dataset (Best for Your Project)

### "140k Real and Fake Faces" — by xhlulu
**This is the best dataset for your project. Here is why:**

| Property | Value |
|---|---|
| Size | ~1.6 GB (manageable) |
| Real images | 70,000 |
| Fake images | 70,000 |
| Balance | Perfect 1:1 ratio (no class imbalance!) |
| Image type | Face-centred, consistent quality |
| Format | JPG |
| Kaggle URL | https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces |

**Why it's the best:**
- Perfectly balanced → no "all fake" or "all real" bias
- All images are face-only crops → model learns faces, not backgrounds
- Large enough (140k) → model can generalise well
- Consistent quality → preprocessing is uniform
- Widely used in research → you can cite it credibly in your paper

---

## 📥 Step-by-Step Download Instructions

### Step 1 — Create Kaggle account (if you don't have one)
Go to: https://www.kaggle.com
Sign up with Google → free

### Step 2 — Download the dataset
Go to: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

Click the blue **Download** button (top right of the page)

You will download a file called:
```
archive.zip   (approx 1.6 GB)
```

### Step 3 — Extract the ZIP
Right-click the downloaded file → Extract All

You will see a folder structure like:
```
real_vs_fake/
└── real-vs-fake/
    ├── train/
    │   ├── real/      ← training real images
    │   └── fake/      ← training fake images
    └── test/
        ├── real/      ← test real images
        └── fake/      ← test fake images
```

### Step 4 — Copy images into your project

In your `deepfake_detector` project folder, create:
```
dataset/
├── real/
└── fake/
```

Then:
- Copy **all images** from `real-vs-fake/train/real/` → `dataset/real/`
- Copy **all images** from `real-vs-fake/train/fake/` → `dataset/fake/`

> **Note:** If 70,000 images takes too long to train, use only the first
> 5,000–10,000 from each folder. That is still more than enough.

### Step 5 — Verify counts
Open PowerShell in your project folder and run:
```powershell
(Get-ChildItem dataset\real).Count
(Get-ChildItem dataset\fake).Count
```
Both should show similar numbers.

---

## ⚡ Smaller Option (if 140k is too large)

### "Real vs Fake Faces - 10k" — by Sachchit Kunichetty

| Property | Value |
|---|---|
| Size | 287 MB |
| Total images | ~10,000 |
| Balance | Near-balanced |
| Kaggle URL | https://www.kaggle.com/datasets/sachchit/real-vs-fake-faces |

Same download and copy steps as above.
This gives ~75–80% accuracy vs ~82–88% for the 140k dataset.

---

## ❌ Datasets to Avoid

| Dataset | Why to Avoid |
|---|---|
| Deepfake-vs-Real-Classification (PRITHIV) | 22 GB — too large for laptop |
| FaceForensics++ full | Videos, not images — different format |
| DFDC full | 470 GB — impossible for student project |
| Random Google Images | Unlabelled — not suitable |

---

## 📊 Expected Accuracy by Dataset Size

| Dataset size (per class) | Expected Val Accuracy |
|---|---|
| 500 images | 60–70% |
| 1,000 images | 68–78% |
| 3,500 images | 75–83% |
| 7,000 images | 80–88% |
| 15,000+ images | 84–90% |

---

## 🔬 How to Cite in Research Paper

```
xhlulu. (2020). "140k Real and Fake Faces." Kaggle.
Available: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
Generated from: NVIDIA StyleGAN (fake) + Flickr-Faces-HQ (real)
```

In your literature review:
> "The dataset used for training consists of 140,000 face images, equally
> distributed between authentic images sourced from the Flickr-Faces-HQ
> dataset and synthetic deepfake images generated using NVIDIA StyleGAN.
> The balanced 1:1 class distribution eliminates class-imbalance bias."

---

## 🚀 Quick Start (After Download)

```bash
# 1. Activate venv
.\venv\Scripts\Activate.ps1

# 2. Run diagnosis to check everything is correct
python diagnose.py

# 3. Train the model
python train.py

# 4. Start the web app
python app.py
```

Open: http://127.0.0.1:5000
