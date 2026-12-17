# Scientific engine

The package is independent of Django. The API exposes `run_analysis`,
`train_model` and `evaluate_model`; the same code is available through
`python -m auditstem.science`.

## Detection

`run_analysis(image_path, output_dir, fraction, method, seed,
checkpoint_path=None, annotations_path=None, threshold=None)` returns actual
candidate locations, observation costs, runtime, artifacts and optional
annotation-relative metrics. Supported methods are `direct`, `reconstruction`
and `full`. The full reference always charges every original pixel.

All detector input intensities come from permitted observations. Annotations
are read only after inference. Passing no annotation file leaves accuracy
metrics unavailable. Output overlays contain predictions over available
observations, with no hidden full-image or annotation overlay.

Without a checkpoint, the package uses a clearly labelled untrained local
contrast diagnostic. That fallback has poor defect performance and must not be
represented as a trained scientific detector. With a checkpoint, it uses a
small two-input-channel U-Net. Sigmoid outputs are uncalibrated scores.

The reconstruction comparator is nearest-neighbor filling with Gaussian
smoothing. It is not FSHNet. Shared-detector training includes both masked
and interpolation-filled inputs, with the original observation mask.

## Training

Training reads only the supplied training IDs and uses declared validation
IDs for threshold selection. It never reads the test images. The initial
delivered recipe has channels16/32/64, native128-pixel patches, batch4,
AdamW at0.001 and weighted BCE plus soft Dice. A full-observation warm-up
precedes mixed5/10/20/40/100% sampling. These are prototype settings,
not an established optimal method.

The default validation subset is the first three declared validation IDs.
The checkpoint records that scope and the validation-F1-selected threshold.
This is different from the methodology's later10FP/MP operating point.
`warmup-model.pt` preserves the dense checkpoint; sparse inputs are explicitly
flagged out of scope for a dense-only checkpoint.

## Locked evaluation

The `evaluate` subcommand evaluates a fixed checkpoint and threshold across
all images in a selected split, using matched masks for direct and
interpolation conditions. It adds a100% reference automatically. Example:

```powershell
python -m auditstem.science evaluate --data-root data-quality-audit/physics-evidence/wse2-full --split auditstem-methodology/proposed-image-split.json --checkpoint var/checkpoints/improved/model.pt --output var/benchmarks/heldout-initial --split-name test --fractions .2 .4 --seeds 125
```

It writes a locked plan before evaluation, aggregate and per-case CSV/JSON,
coordinate CSV, and precision/recall/F1 plus runtime plots. It performs no
threshold fitting. The first held-out evaluation uses22 numbered images and
one mask seed. Unknown acquisition grouping and annotation correctness limit
scientific generalization. Pixel masking does not establish physical dose,
damage or acquisition-time savings.

Scientific pipeline timings exclude artifact rendering. Locked evaluation
also excludes source-file I/O and model loading after a synthetic warm-up;
interactive analysis may include cold model setup in its measured duration.
Compare timings only under matching conditions.

## Verification

`python -m unittest auditstem.science.test_science -v` covers exact and nested
budgets, hidden-pixel independence, annotation independence, one-to-one
matching, unavailable unlabelled accuracy, image bit depth, plateau
postprocessing and a real tiny training/checkpoint roundtrip that has no test
image files. The tiny test verifies plumbing rather than scientific accuracy.
