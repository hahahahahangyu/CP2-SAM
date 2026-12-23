# CP2-SAM: Pothole Segmentation in the Dark

This final-year project tests how well the Segment Anything Model (SAM) can outline potholes when a road photo is dark or degraded. It compares plain SAM with RobustSAM, a version of SAM made for poor-quality images, and with three simple ways to brighten the photo first.

No model was trained. The project uses only public datasets and released models. It also has a small demo app, so you can try every method on your own road photo.

The full method and results are in the project report.

## What was tested

Every method gets the same box around each pothole:

1. **SAM** (ViT-B), with no changes
2. **CLAHE + SAM:** raises the contrast first
3. **Adaptive gamma + SAM:** brightens the whole photo first
4. **Zero-DCE + SAM:** brightens the photo with a small neural network first
5. **RobustSAM** (ViT-B): a SAM version trained for degraded images

## Tech stack

| Part | Technology |
|---|---|
| Language | Python |
| Models | PyTorch, Ultralytics (SAM), RobustSAM, Zero-DCE |
| Image processing | OpenCV, Albumentations, imgaug |
| Data and statistics | NumPy, pandas, SciPy, Matplotlib |
| Demo app | Gradio |
| Hardware used | NVIDIA L40S cloud GPU (experiments), MacBook Air M5 (demo) |

## Architecture

```
road photo
  → darken.py / degrade.py    make it dark, foggy, rainy or blurry
  → methods.py                brighten it (optional), then run SAM or RobustSAM
  → pothole mask
  → IoU against the correct outline
```

The demo app and the experiments use the same code for these steps.

```
CP2-SAM/
├── demo/
│   ├── app.py               # the demo app, start here
│   ├── effects_worker.py    # makes the fog, rain and blur versions for the app
│   └── verify_demo.py       # checks the app against the experiment results
├── scripts/
│   ├── darken.py            # simulated darkness
│   ├── degrade.py           # RobustSAM's fog, rain, blur and low-light effects
│   ├── methods.py           # the five methods
│   ├── potholemix.py        # reads the Pothole Mix images and masks
│   ├── benchmark.py         # runs the main experiment
│   ├── night_check.py       # runs the test on real night photos
│   ├── analyze.py           # statistics and result tables
│   └── ...                  # extra checks and figures
├── configs/levels.json      # settings for the three darkness levels
├── data/                    # image lists (the datasets are not included)
├── results/                 # result files used in the report
├── cloud/                   # setup and run scripts for a cloud GPU
├── requirements.txt
├── third_party/             # RobustSAM and Zero-DCE code (you download this)
└── weights/                 # model weights (you download this)
```

## Getting started

These steps start the demo app. You don't need the datasets for it.

### Prerequisites

- macOS or Linux (on Windows, use WSL)
- Python 3.10 or 3.11
- Git
- About 10 GB of free space on Linux, less on a Mac
- A GPU is optional. The app uses an NVIDIA or Apple GPU if there is one. On a CPU it works, but slowly.

### 1. Download the project

```bash
git clone https://github.com/hahahahahangyu/CP2-SAM.git
cd CP2-SAM
```

### 2. Install the packages

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.4.1 torchvision==0.19.1
pip install -r requirements.txt
```

### 3. Download the models

```bash
mkdir -p third_party weights
git clone --depth 1 https://github.com/robustsam/RobustSAM third_party/RobustSAM
git clone --depth 1 https://github.com/Li-Chongyi/Zero-DCE third_party/Zero-DCE
curl -L -o weights/robustsam_checkpoint_b.pth \
  https://huggingface.co/robustsam/robustsam/resolve/main/model_checkpoint/robustsam_checkpoint_b.pth
```

The RobustSAM file is about 613 MB. The SAM file (375 MB) downloads by itself the first time you start the app. The Zero-DCE model comes with its code.

### 4. Add the fog, rain and blur effects (optional)

These effects need older package versions, so they have their own environment. Without it, the app still runs but skips the five effects.

```bash
python3.11 -m venv .venv-degrade
.venv-degrade/bin/pip install numpy==1.23.5 albumentations==1.3.1 imgaug==0.4.0 \
  opencv-python-headless==4.8.1.78 "scipy<1.12" "scikit-image<0.22" pillow
```

### 5. Start the demo app

```bash
source .venv/bin/activate
python demo/app.py
```

Wait until the terminal shows `Running on local URL: http://127.0.0.1:7860`, then open that address in your browser. Keep the terminal open while you use the app, and press `Ctrl + C` to stop it.

### 6. Use the app

1. **Open app:** check that the models show "ready", then press **Start**.
2. **Upload & prompt:** upload a road photo and click two opposite corners of a box around one pothole. Then trace the pothole's outline with the brush and press **Run segmentation**.
3. **Results:** compare the masks and scores, and download them if you want.

Your photos stay on your computer.

## Run the experiments (optional)

You only need this to repeat the experiments. Download both datasets and put them in these folders:

| Dataset | Download | Put it in |
|---|---|---|
| Pothole Mix | [Mendeley Data](https://data.mendeley.com/datasets/kfth5g2xk3/2) | `data/raw/pothole-mix/` (contains `training/`, `validation/`, `testing/`) |
| NPD (night photos) | [Roboflow, version 3, COCO format](https://universe.roboflow.com/project-5iscr/-j2sbh) | `data/raw/NPD/` |

For NPD, the code expects the label files as `annotations/instances_train.json`, `instances_valid.json` and `instances_test.json`, so rename the ones from Roboflow to match.

Quick test on 5 images:

```bash
POTHOLEMIX_ROOT=data/raw/pothole-mix python scripts/benchmark.py --limit 5 --out results/smoke.csv
```

The full run needs a Linux machine with an NVIDIA GPU. See `cloud/setup_gpu.sh` and `cloud/run_full.sh`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Run `source .venv/bin/activate` first, then start the app again. |
| Page 1 shows RobustSAM as "missing" | Check that `robustsam_checkpoint_b.pth` is in `weights/`, then restart the app. |
| `UnpicklingError: invalid load key` | The RobustSAM file didn't download properly. Delete it and repeat step 3. It should be about 613 MB. |
| Page 1 shows the RobustSAM effects as "missing" | Do step 4, then restart the app. |
| `Cannot find empty port in range: 7860-7860` | The app is already running, or something else uses that port. Close it, or run `PORT=7861 python demo/app.py` and open `http://127.0.0.1:7861`. |
| `MPS backend out of memory` on a Mac | Use a smaller photo size: `DEMO_MAX_SIDE=1024 python demo/app.py` |
| "The outline is not closed" | Trace all the way around the pothole until the line meets. |
| It runs very slowly | Pick fewer conditions and methods on page 2, especially without a GPU. |
| `FutureWarning` about `torch.load` | You can ignore this. The app still works. |

## Data and licences

- **Pothole Mix (SHREC 2022):** CC BY-NC 3.0.
- **NPD:** Ling, Shi et al., *Electronics* 2024, doi:10.3390/electronics13193790. The copy used here is a Roboflow re-upload listed as CC BY 4.0, with images stretched to 640×640. The [official release](https://github.com/hhaozhang/NPD) is for research and non-commercial use.
- **Code and weights:**
  - RobustSAM: Chen et al., CVPR 2024. MIT licence. Its effect settings are from its `data/augment.py`.
  - Zero-DCE: Guo et al., CVPR 2020. The weights are CC BY-NC 4.0.
  - SAM: Kirillov et al., 2023, run through ultralytics (AGPL-3.0).
- **Darkening model:** Lv, Li & Lu, arXiv:1908.00682.
- **Noise model:** Guo et al. (CBDNet), CVPR 2019, arXiv:1807.04686.
