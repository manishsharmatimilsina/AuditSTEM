# AuditSTEM: look where it matters

**Challenge 1.25, reconstruction-free defect detection from sparse STEM measurements**

Finding atomic defects usually means scanning every pixel. We asked how few pixels are enough, and whether it helps to let the detector choose the next ones.

![Accuracy versus pixels measured](pitch-chart.png)

*Final test on 18 reserved WSe2 images, three sampling patterns each. F1 combines missed and false detections. Bands are 95% intervals from resampling the images.*

## What we found

The challenge asks for defects to be found directly from sparse pixels, compared with rebuilding the image first. We did both on the same images with the same pixel budgets. We then went one step beyond the brief and let the detector choose where to measure next.

1. **Letting the detector choose helps most when pixels are scarce.** At 30% of pixels, adaptive sampling raises F1 from 0.81 to 0.85 (gain 0.04, 95% interval 0.01 to 0.07). Our main comparison, fixed in advance, was at 40%: the gain there was 0.02 and is not confirmed (interval -0.01 to 0.04). At 50% there is no confirmed gain.
2. **Half the pixels keep 95% of full-scan accuracy.** With 50% of pixels chosen at random, direct detection scores 0.93, against 0.98 with every pixel. It finds 91% of annotated defects at 95% precision. With every pixel it finds 99% at 97%.
3. **Simple rebuilding did not help with random pixels, but a trained network did slightly.** Given the same training, direct detection matches or slightly beats interpolating the image and then detecting. The largest difference in its favour is 0.03 F1, at 20% of pixels. In a later check at 20%, rebuilding with FSHNet beat direct detection by 0.02 (below). At 10%, direct detection and simple rebuilding both fail.

**How few pixels are enough?** That depends on how much accuracy a user can give up, so we report each budget as a share of the same method's full-scan score (for adaptive sampling, direct detection's).

| Share of full-scan F1 kept | 20% of pixels | 30% | 40% | 50% |
| --- | ---: | ---: | ---: | ---: |
| Random pixels, direct | 67% | 83% | 91% | 95% |
| Random pixels, rebuild first | 64% | 81% | 90% | 94% |
| Adaptive pixels, direct | | 87% | 92% | 95% |

**Does the sampling pattern matter?** Little. From 30% of pixels, the overall F1 of direct and adaptive detection changed by less than 0.01 between our three sampling patterns.

**How exact are the positions?** Correct detections were on average about 1 pixel from the annotation, in images 1,024 pixels wide. A detection counts as correct only within 4 pixels.

### Follow-up checks

We ran these after the final test. Unless stated, they reused its 18 images, so they are exploratory, not a second independent test.

- **A brightness correction repairs the worst failures.** See "Where it fails" below.

- **A trained rebuilding network, FSHNet, did slightly better at 20% of pixels.** FSHNet (He et al., 2021) is the reference method named in the challenge. We retrained it on our 64 training images, then trained a detector on its output. It reached F1 0.68, against 0.66 for direct detection and 0.63 for simple rebuilding. Its lead over direct detection is 0.02 (95% interval 0.00 to 0.04, just above zero). The comparison is not equal: FSHNet had extra training and was tuned for 20% only, while our direct detector handles every budget. We have not tested it at other budgets or with adaptive pixels.
- **Best combination so far: let the direct model choose the pixels, then rebuild and detect.** On the same adaptively chosen pixels, the rebuild-first model beat the direct model at every budget tested: F1 0.87 against 0.85 at 30%, 0.91 against 0.90 at 40%, and 0.95 against 0.93 at 50%. The gains are small (0.01 to 0.02), but their 95% intervals exclude zero. So even simple rebuilding can help when measurements are concentrated around likely defects.
- **Disagreement between the two models marks likely mistakes.** With 40% adaptive pixels, 67% of the spots where they disagreed were real mistakes, about 10 spots per image. Flagging the same number of the direct model's least certain spots found 46%. The flags caught only 24% of all mistakes, and with random pixels they were no better than the simpler check.
- **Raw scores are not probabilities.** At 40% random pixels, candidates scoring between 0.7 and 0.8 were real defects only 35% of the time. Converting scores to probabilities using the three development images cut the average calibration error from 0.16 to 0.05. A conversion made at 50% of pixels was clearly less reliable at 20%, so it should be redone for each budget.

## How it works

The detector is a small U-Net built in PyTorch, with about 119,000 parameters. It reads the measured pixels and a map of where they are, ignores everything unmeasured, and gives every position a defect score. Peaks in that score above a locked threshold become detections. It was trained on 64 images in 128-pixel patches, with a different share of pixels hidden each time, for 2,200 steps in total (about 20 minutes on a laptop processor). The rebuild-first detector started from the same model and had the same number of steps.

The system measures 20% of pixels at random and the detector marks likely defects. It then measures more pixels around them, in steps, until the budget is spent. A quarter of each step is reserved for random pixels, so areas that look clean still get checked. Every measured pixel counts toward the budget.

## Related work and what we add

- **SmartEM (Meirovitch et al., 2026)** already does guided rescanning live on a scanning electron microscope. It scans brain tissue fast, then rescans only the areas that need a better signal, up to about 7 times faster overall. So the idea of letting a network decide where to look again is not ours. [DOI](https://doi.org/10.1038/s41592-025-02929-3)
- **Potocek et al. (2020)** ran real random sparse scans of brain tissue, rebuilt the images, then segmented them with a network. [DOI](https://doi.org/10.1017/S1431927620001361)
- **Morshuis et al. (2025 preprint)** compared seven methods for segmenting incomplete MRI data. Simple methods that rebuild first did best, which fits our FSHNet result. [arXiv](https://arxiv.org/abs/2508.18975)
- **Cao et al. (2022)** detected graphene defects directly from incomplete images, using one learned sampling pattern for every frame. They did not report a comparison with random sampling or with rebuilding the image first. [DOI](https://doi.org/10.1007/978-3-030-96498-6_28)
- **STEMGym (Polat et al., 2026 preprint)** found no significant gain from adaptive navigation over a raster scan in simulated microscopes. Its navigators did not use the detector's output, and the authors call that the natural next test. They work with whole tiles across a large sample; we work with pixels inside recorded images. [arXiv](https://arxiv.org/abs/2606.29592)
- **Roccapriore et al. (2024)** found defects live on a real microscope and took spectra only at chosen sites, starting from an ordinary overview image. Detection from fewer pixels could one day reduce the cost of that first image; we have not tested this. [DOI](https://doi.org/10.1126/sciadv.adn5899)
- **Khan et al. (2023)** recorded the WSe2 images and detected vacancies using every pixel. [DOI](https://doi.org/10.1038/s41524-023-01042-3)

Detection from sparse data and network-guided measurement both existed before this project. Our contribution is the controlled comparison for atomic defects on real WSe2 images: direct, rebuild-first and detector-guided, with equal pixel budgets and equal training for the direct and rebuild-first models. We searched for such a study with the Valency MCP, using 11 meaning-based searches plus keyword and citation searches, and did not find one. The searches, results and limits are in [results/literature](results/literature/README.md).

## Where it fails, why, and a fix

Adaptive sampling beat random sampling on 14 of 18 images at 40% of pixels, and lost on four. On the worst, image 55, it missed 221 of 456 annotated defects across three runs, against 141 for random sampling.

**The cause is brightness.** Those four images are the brightest of the 18. Image 55 is brighter than all 64 training images. Its defects had been measured: about 97% of the pixels around them were scanned, but the detector still missed them. Dimming image 55 to a normal level restored the result, and brightening a good image broke it.

**The fix:** use the first 20% of pixels to scale the image to the typical brightness of the training images. Nothing is retrained. We fixed this rule before checking it on 22 other images. Those images were not used to train or tune these models or to find the rule, but an earlier version of the project had been tested on them.

| 22 images, 40% of pixels | As locked | With brightness correction |
| --- | ---: | ---: |
| Adaptive, F1 | 0.909 | **0.941** |
| Random, F1 | 0.886 | 0.908 |
| Adaptive, worst image | 0.66 | 0.92 |

- The correction raises adaptive F1 by 0.03 (95% interval 0.01 to 0.06).
- With both methods corrected, adaptive sampling beat random pixels on all 22 images, by 0.03 F1 overall (0.03 to 0.04).
- On image 55, missed defects fell from 221 to 29 for adaptive sampling, and from 141 to 47 for random pixels.

The main results above remain those of the locked test, without this correction. The app does not include it yet.

## Two ideas from SmartEM, tested on our data

SmartEM came up in our literature search, so we tried two of its ideas at 40% of pixels, with the brightness correction. Thresholds were tuned on the three development images. The 22 images had been used before, so this is exploratory.

| F1 on 22 images, 40% of pixels | Before | After | Images improved |
| --- | ---: | ---: | ---: |
| **1. Train on mixed patterns.** Compared with the same extra training on random patterns | 0.946 | 0.903 | 0 of 22 |
| **2. Look where a second network predicts mistakes,** with our original detector | 0.942 | 0.957 | 21 of 22 |

- **Mixed training made things worse** (change -0.043, 95% interval -0.048 to -0.038), mainly through more false detections. We have not tested why.
- **Predicting mistakes looks promising but is not confirmed.** With our original detector the gain was 0.015 (0.011 to 0.018), and it appeared on all 18 final-test images too. But the main check we had planned used the mixed-trained detector, and there the gain was not clear (0.002, -0.002 to 0.006). At 30% of pixels it was small. It needs new images.

These follow SmartEM's ideas, not its full method: it scans every pixel fast and rescans slowly, while we skip pixels. All numbers: `results/follow-up/smartem-ideas.json`. Code: `accuracy/compare_smartem.py`.

## Another recording day: the detector does not carry over

Khan et al. also recorded 211 images of the same material on another day. Nobody has published defect markings for them that we could find, so we could only check agreement between sparse and full scans. We matched brightness and contrast to the training images and ran 30 of the 211.

The detector failed this check. Even with every pixel it marked a median of about 1,800 spots per image, against about 155 on our test images. That is too many to trust. Sparse detection from half the pixels agreed with the full scan at F1 0.66, against 0.95 on our test images. The other day's images look noisier, with uneven background and a different contrast between the two kinds of atom.

Others have seen the same weakness. Networks that locate atoms do poorly when background intensity differs strongly from their training data ([Wei et al., 2022](https://doi.org/10.1093/micmic/ozac043)), and networks for high-resolution TEM did not carry over between microscope settings ([Sytwu et al., 2023](https://arxiv.org/abs/2306.11853)).

So brightness can be corrected with a simple rule, but a new recording session needs more than that: probably a small set of marked images from that session to retrain on.

## Why you can trust the numbers

- The models, thresholds and sampling rule were tuned on three development images and locked, with file fingerprints, before the 18 test images were opened. The test ran once.
- Both approaches had the same training images, starting model, number of steps and tuning procedure. We trained two reconstruction versions and kept the stronger one.

## What we do not claim

- No saving in electron dose, scan time or damage. We hid pixels in images that were already recorded. Adaptive sampling also needs a microscope that can return to chosen pixels.
- Not real-time. On a laptop processor, direct detection and simple rebuilding each take about 4 seconds per image. Adaptive sampling takes about 10 seconds at 30% of pixels and 18 at 50%, because it looks several times. We have not tried a graphics card.
- Scores are relative to the supplied annotations, for one material. The dataset does not say which images share a specimen.
- Not ready for other recording days, as shown above. The image count matches a single-day set in Khan et al., so all our images probably come from one day.
- Adaptive sampling was compared with random pixels only, not with evenly spaced pixels or a line-by-line scan.
- Rebuilding is not shown to be unnecessary. Our main baseline is interpolation, and FSHNet, tested only at 20% of pixels, did slightly better than direct detection.

## The path to a live microscope

Scanning only chosen pixels is already possible. Kovarik et al. (2016) ran sparse scans on a microscope and reported at least five times less dose and acquisition time than a conventional scan ([DOI](https://doi.org/10.1063/1.4965720)). Zobelli et al. (2020) built random scanning into the scan hardware ([DOI](https://doi.org/10.1016/j.ultramic.2019.112912)). Both then rebuilt the image. We have not run either system.

**Before going live:**

1. Mark defects in a few images from another day, retrain, and test on the rest of that day.
2. Add evenly spaced sampling as a baseline, with a detector trained for it.
3. Build the brightness correction into the app and test it once on new marked images.

**First live test:** compare adaptive with random pixels on neighbouring areas of the same WSe2 sample, at 30% of pixels.

- Measure the defects found, the dose delivered, and the total time, including beam movement and the detector's thinking time.
- Scan each area fully afterwards to check the answer and look for beam damage.
- Adaptive sampling is worth using only if it finds more defects without losing the time saved. On our laptop each look takes seconds, so this may need a graphics card.

## Demo (about 2 minutes)

1. Open a validation image and compare direct, reconstruction and adaptive at 30% and 40% of pixels.
2. Show the measured pixels, then the detections against the annotations.
3. Open `AuditSTEM-results.ipynb` and show image 38 (success) and image 55 (failure, then corrected).
4. Close on the chart.
