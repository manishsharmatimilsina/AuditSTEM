# Study code

| Script | Purpose |
| --- | --- |
| `study.py` | The study: `dev` tunes, `lock` freezes, `confirm` runs the final test once |
| `train_reconstruction.py` | Trains the two rebuild-first detectors |
| `finalize.py` | Makes the chart and installs the final model in the app |
| `explore_combination.py` | Follow-up: averaging the two models (development images) |
| `explore_confidence.py` | Follow-up: pixel choice with each model, disagreement flags, calibration |
| `fshnet_adapter.py`, `compare_fshnet.py` | Follow-up: FSHNet rebuilds the image, then a detector trained on its output |
| `reliability.py` | Follow-up: accuracy as a share of the full scan, and variation between sampling patterns |
| `explain_failure.py`, `test_brightness.py` | Follow-up: why adaptive sampling failed on image 55 |
| `check_brightness_fix.py` | Follow-up: the brightness correction, checked on the 22 earlier test images |
| `check_other_day.py` | Follow-up: images from another recording day (download `Exp_STEM_DayB_211images.zip` from Zenodo record 7696721 first) |
| `compare_smartem.py` | Follow-up: two ideas from SmartEM, tested on our data. Its three networks are in `smartem/` |
| `measure_time.py` | Processing time, one job at a time |

`split-v2.json` lists which image was used for what: 64 for training, 3 for development, 22 for an earlier pilot test, and 18 for the final test. The 18 were evaluated once on 15 December 2026, after locking. Anything done with them since is labelled follow-up.

Do not edit `study.py`: its fingerprint is part of the locked plan. `study.py confirm` refuses to run when `confirmation-started.txt` exists; that marker is not included here, so you can repeat the final test yourself.
