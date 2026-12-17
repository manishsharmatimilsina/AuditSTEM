# AuditSTEM

**Finding atomic defects in electron microscope images without measuring every pixel.**
Machine Learning for Microscopy Hackathon 3, challenge 1.25: Reconstruction-Free Defect Detection from Sparse STEM Measurements.

Manish Sharma Timilsina, PhD student, Department of Chemical Engineering, Imperial College London

AuditSTEM takes an image in which only some pixels were measured and returns the positions of likely defects, each with a score. It does not need to rebuild the missing pixels first. It can also choose which pixels to measure next.

![Accuracy versus pixels measured](pitch-chart.png)

**[Open the live demo](https://auditstem.159-65-240-114.sslip.io)** (view-only, no sign-in). It shows finished examples on three tuning images. To run your own analysis, follow the setup steps below.

## Main results

F1 on 18 reserved WSe2 images (it combines missed and false detections; 1 is perfect). Models, thresholds and the sampling rule were locked before this single test.

| Pixels measured | Random pixels, direct | Random pixels, rebuild first | Adaptive pixels, direct |
| --- | ---: | ---: | ---: |
| 10% | 0.325 | 0.332 | |
| 20% | 0.656 | 0.629 | |
| 30% | 0.809 | 0.792 | 0.851 |
| 40% | 0.885 | 0.879 | 0.902 |
| 50% | 0.927 | 0.914 | 0.929 |
| 100% | 0.977 | 0.970 | |

"Rebuild first" here means simple interpolation. In a follow-up at 20% of pixels, rebuilding with the trained network FSHNet reached 0.678, slightly better than direct detection.

With half the pixels, direct detection keeps 95% of its full-scan score.

The adaptive gain is confirmed at 30% only. At 40%, our main comparison, and at 50%, the 95% intervals include zero.

## Follow-up: a cause and a fix for the failures

Adaptive sampling failed on the brightest images. Scaling each image to the typical training brightness, using only measured pixels, raised adaptive F1 at 40% of pixels from 0.909 to 0.941 on 22 images from an earlier test. It then beat random pixels on all 22. The table above and the app do not include this correction.

We also tested two ideas from SmartEM (Meirovitch et al., 2026), a similar method for brain tissue. Training on mixed patterns made results worse. Looking where a second network predicts mistakes raised F1 at 40% of pixels from 0.942 to 0.957 on the same 22 images, but this is not confirmed. Details are in [PITCH.md](PITCH.md).

The detector did not carry over to images recorded on another day, even with every pixel measured. [PITCH.md](PITCH.md) explains both checks.

## Where to look

| | |
| --- | --- |
| [AuditSTEM-summary.pdf](AuditSTEM-summary.pdf) | Short project summary |
| [PITCH.md](PITCH.md) | Findings, related work, failures and limits |
| [AuditSTEM-results.ipynb](AuditSTEM-results.ipynb) | Every result, plus one success and one failure re-run live |
| [accuracy/](accuracy/) | Training and evaluation code |
| [results/](results/) | Result files and the locked plan |
| [results/literature/](results/literature/README.md) | Literature search with the Valency MCP: searches, closest studies and limits |
| [auditstem/](auditstem/) | The web app and the detection code |

## Input and output

- **Input:** a grayscale image (1024 x 1024 here) and a mask saying which pixels were measured. Everything else is hidden from the detector.
- **Output:** a list of defect positions (x, y) with scores, plus precision, recall, F1 and position error when annotations exist.

## Run it

You need Python 3.11 or newer (tested with 3.13 on Windows 11). No graphics card is needed. In PowerShell, from this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe get_data.py
```

`get_data.py` downloads the 107 images and their annotations from Hugging Face and checks every file. The trained models are already included.

**Notebook:** open `AuditSTEM-results.ipynb` in VS Code or Jupyter and choose Run All. It takes a minute or two.

**App:**

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Open http://127.0.0.1:8000. No sign-in is needed on your own computer. Choose an image, pick the methods and pixel budgets, and run. `stop.ps1` stops the app. More detail is in [APP-GUIDE.md](APP-GUIDE.md).

On Linux or macOS use `.venv/bin/python`, then run `manage.py migrate`, `manage.py install_demo`, and `manage.py runworker` and `manage.py runserver` in two terminals. We have not tested this.

## Limits

Pixels were hidden in images that had already been recorded, so this does not measure savings in electron dose, time or damage. The results cover one material and probably one recording day; the detector did not work on another day's images. [PITCH.md](PITCH.md) has the full list.

## Licence, data and credit

Our code is under the [MIT licence](LICENSE). The images and other third-party work keep their own licences.

The WSe2 images come from Khan et al. (2023) through the EMSeek dataset (Chen et al., 2026). Sources and licences are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
