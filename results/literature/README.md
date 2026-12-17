# Literature search with the Valency MCP

**Date:** 16 December 2026. **Tool:** Valency MCP, run through Claude Code. **Question:** has anyone already compared direct, rebuild-first and detector-guided sparse detection of atomic defects at equal pixel budgets?

**Answer:** we found no such study. The search did show that detector-guided rescanning is already established in another field, so we do not claim that idea as new.

## What Valency changed in this project

| Before the search | What Valency showed us | What we changed |
| --- | --- | --- |
| We presented detector-guided sampling as one of our new ideas | SmartEM already rescans guided by a network, live on a microscope | We credit SmartEM and claim only the controlled three-way comparison |
| Brightness and recording-day failures looked like a weakness of our model alone | Wei et al. and Sytwu et al. report the same kind of failure | We present them as a known problem in the field, with sources |
| We looked again only where the detector already saw a likely defect | SmartEM trains on mixed scans, and uses a second network to predict mistakes | We tested both ideas. Mixed training made results worse; predicting mistakes looks promising but is not confirmed ([numbers](../follow-up/smartem-ideas.json)) |

**Check it yourself:** [valency-log.json](valency-log.json) lists all 37 calls we made, with the time, tool, exact input and papers returned. To repeat one, connect the Valency MCP and send the same input. Results may change as Valency adds papers.

## What we found

| Study | What it did | How AuditSTEM differs |
| --- | --- | --- |
| [SmartEM, Meirovitch et al. (2026)](https://doi.org/10.1038/s41592-025-02929-3) | Scans every pixel fast, then slowly rescans the areas that need a better signal. Runs live on an SEM, up to about 7 times faster, for brain tissue | Atomic defects in STEM images. We skip pixels instead of scanning all of them fast, and compare with rebuilding first. Not live |
| [Mi et al. (2020)](https://doi.org/10.1007/978-3-030-59722-1_8) | Takes a quick low-quality image, then a network picks a small set of pixels to collect at higher resolution | As above |
| [Potocek et al. (2020)](https://doi.org/10.1017/S1431927620001361) | Real random sparse scans of brain tissue, rebuilt first, then segmented by a network | We also detect without rebuilding, and let the detector choose pixels |
| [Dahmen et al. (2016)](https://doi.org/10.1038/srep25350) | A quick first scan, then a second scan of detailed areas only | Our choice follows a defect detector, not image detail |
| [Ede (2020)](https://arxiv.org/abs/2004.02786) | A network steers a partial STEM scan so that the image can be completed well | We score defects found, not image quality |
| [Smith et al. (2026)](https://doi.org/10.1093/mam/ozag105), [Hujsak et al. (2018)](https://doi.org/10.1016/j.micron.2018.03.001) | Change the sampling during a live STEM spectrum scan | We work on ordinary images and defect positions |
| [Morshuis et al. (2025)](https://arxiv.org/abs/2508.18975) | Compares seven methods for segmenting incomplete MRI data. Simple methods that rebuild first, using the measured data, did best | Closest comparison we found, in another field. It agrees with our FSHNet result that a good rebuilding step can help |

Two studies support what we saw in our failures:

- [Wei et al. (2022)](https://doi.org/10.1093/micmic/ozac043) found that networks locating atoms in STEM images do poorly outside their training data, for example where background intensity differs strongly.
- [Sytwu et al. (2023)](https://arxiv.org/abs/2306.11853) found that networks for high-resolution TEM did not carry over between microscope settings, and that image preparation matters a lot.

[Kazimi and Sandfeld (2025)](https://doi.org/10.1093/mam/ozae093) found that instance normalization, which rescales each image inside the network, beat batch normalization on TEM images. Training with it is a natural alternative to our brightness correction. We have not tried it.

`references.bib` lists these studies and the others we cite that Valency holds.

## Searches

Meaning-based searches (`semantic_search_papers`), top 15 or 20 results each, all sources:

1. detecting atomic defects directly from sparsely sampled scanning transmission electron microscopy images without reconstructing the image
2. neural network detects defects from incomplete or partial electron microscope scans with missing pixels
3. adaptive scanning in electron microscopy where a detector's output decides which pixels to measure next
4. automated experiment in STEM with deep learning guiding the electron beam to atomic defects
5. task-driven compressed sensing comparing detection directly on undersampled data with reconstruct-then-detect in microscopy
6. sparse sampling and inpainting for low dose STEM imaging effect on downstream analysis accuracy
7. robustness of deep learning atomic defect detection to changes in imaging conditions, brightness or recording session in STEM
8. domain shift between electron microscopy datasets degrades defect segmentation, intensity normalization
9. segmentation or detection directly from undersampled measurements compared with reconstructing the image first, with learned or adaptive sampling for the downstream task
10. vacancies or dopants in 2D transition metal dichalcogenides found from sparse or low-dose scans with adaptive rescanning of candidate sites
11. sparse scan microscopy, neural network finds objects of interest and rescans only those regions, compared with random sampling at equal pixel budget (from 2022 onwards)

We also ran one title search and one batch of six keyword searches, which added nothing relevant. We then followed papers similar to STEMGym and SmartEM (`find_similar_papers`) and papers citing Mi et al. and Potocek et al. (`get_citing_papers`).

## Limits

- We judged papers by title and abstract. For Potocek et al. we also checked the publisher's page, which states that the image is rebuilt before segmentation.
- Valency mainly covers PubMed and preprint servers, so some conference papers are missing. A title search did not find Cao et al. (2022), the closest study on defects, which we knew from an earlier search. Other studies could be missing in the same way.
- "Not found" does not prove that no such study exists.
