# AuditSTEM methodology

Software architecture, AI training, API integration and customer validation

Version 1.2, 15 December 2026. Methodology and implementation record for microscopy challenge 1.25. The Django research application, model training and initial held-out evaluation are implemented. Customer validation and instrument integration remain subsequent stages. Start with the [application guide](README.md).

### Implemented research release

The current application includes accounts, dataset import/upload, queued training and analysis, image/candidate review, matched comparisons, reports and one-provider API integration with a disclosed local-command fallback. A native database-backed worker supports Windows; Celery/Redis deployment definitions are also supplied.

The bundled pilot uses a compact three-level U-Net with channels 16/32/64, 128-pixel training patches, 10 epochs of 100 batches, and three full-observation warm-up epochs. Its threshold was selected by mean F1 on three declared validation images, rather than the stricter proposed 10-FP/MP operating point below. The reconstruction control is interpolation plus the shared detector. Adaptive acquisition has since been implemented and tested on 18 reserved images (see [PITCH.md](PITCH.md)). Formal stopping guarantees and a reproduced FSHNet comparator remain research extensions. The original proposed protocol remains below so these differences are explicit.

The first frozen evaluation used 22 held-out images and one mask seed. See the [measured results](var/benchmarks/heldout-initial/RESULTS.md), [bundled checkpoint metadata](bundled-models/metadata.json) and [actual training configuration](var/checkpoints/improved/training-result.json). No model or threshold was tuned on that test. API providers are integrated and tested with mocks; a live provider request needs the user's configured API key.

## 1. Product decision and scientific question

Build a research application that predicts defect locations from partially observed STEM images, compares those predictions with reconstruction-first analysis, and makes the evidence behind each result inspectable. A conversational assistant lets researchers configure experiments and examine their results.

The primary hypothesis is that a detector trained directly on sparse observations can preserve useful defect localization with fewer observed pixels or less processing time than reconstruction followed by detection. A second hypothesis is that choosing additional observations can improve this tradeoff over random acquisition after all verification costs are included. Both require experiments; neither has been established.

Published [WSe2 defect-analysis work by Khan et al.](https://doi.org/10.1038/s41524-023-01042-3) supports the experimental context, while the [EMSeek publication](https://doi.org/10.1126/sciadv.aed0583) documents the parent benchmark. These sources motivate the study and its provenance; they do not establish our sparse model's performance or physical acquisition savings.

The first product serves atomic-resolution WSe2 analysis within the validated image conditions. Generalization to other materials, microscopes, acquisition settings and native data formats requires additional data and validation. The product should always identify its supported domain.

| Stage | User-visible capability | Evidence needed |
| --- | --- | --- |
| Hackathon demonstrator | Replay sparse observations from recorded images, predict locations, compare methods and export evidence | Held-out annotation-relative results at matched observation budgets |
| Research pilot | Analyse partner images, support expert review and quantify workflow benefit | Independent acquisition groups and adjudicated reference labels |
| Acquisition pilot | Suggest the next measurement while an operator controls the instrument | Shadow-mode logs and instrument-specific checks |
| Integrated product | Execute bounded acquisition through an approved adapter | Prospective accuracy, dose/time, reliability and recovery tests |

The current dataset supports the first row. Replaying pixels from an already recorded image cannot recover acquisition time or electron dose already spent.

## 2. User workflow

Offer two explicit modes. In **benchmark mode**, reference annotations allow precision, recall and localization error to be calculated after a run. In **new-data analysis mode**, the software produces candidate defects and evidence for expert review; it cannot report measured accuracy without a reference.

The intended workflow is:

1. Select a benchmark dataset or upload supported images and available calibration metadata.
2. Review data quality, supported-domain status and the permitted measurement budget.
3. Choose a preset or ask the assistant to configure an experiment.
4. Run direct detection, reconstruction-first detection or a matched comparison.
5. Inspect coordinates, observed-pixel masks, model scores, disagreement regions and measurement history.
6. Request further observations within the remaining budget or record an expert decision.
7. Export coordinates, configuration, masks, plots and a report with traceable run identifiers.

Keep predicted candidates, expert-confirmed defects, rejected candidates and unresolved regions distinct. Additional observations can strengthen evidence; agreement between two models alone does not establish ground truth.

## 3. Software architecture

Build a **Django web application with a separate scientific worker**. Django serves the browser interface, application endpoints, user accounts and experiment records. Keep the computer-vision code in reusable Python modules invoked by the worker.

| Component | Initial implementation | Responsibility |
| --- | --- | --- |
| Research interface | Django templates, CSS and JavaScript, with Canvas for image overlays | Dataset selection, image overlays, comparison curves, chat, review and exports |
| Application API | Django REST Framework within the same project | Validate requests, enforce permissions, manage experiments and dispatch tools |
| Task queue | Celery with Redis as broker | Dispatch long-running jobs and return job identifiers promptly |
| Scientific worker | Dedicated Celery worker using PyTorch, NumPy and SciPy | Training, inference, reconstruction, acquisition replay and evaluation |
| Metadata store | Django ORM with SQLite for light local development; PostgreSQL for deployment | Experiments, durable job states, artifact references and review decisions |
| Artifact store | Local filesystem behind a storage interface | Original images, masks, checkpoints, predictions and reports |
| Language-model adapter | One OpenAI or Claude provider | Translate requests into tool calls and explain returned evidence |

These are proposed technology choices. [Django REST Framework](https://www.django-rest-framework.org/) provides the API layer, while [Celery's Django integration](https://docs.celeryq.dev/en/stable/django/first-steps-with-django.html) provides task dispatch. PyTorch provides the training components described in its [official workflow tutorial](https://docs.pytorch.org/tutorials/beginner/basics/intro.html). Long-running scientific work executes in the worker, outside Django's HTTP request handlers.

```mermaid
flowchart TB
    UI[Django templates and JavaScript] --> API[Django views and REST API]
    API --> LLM[Backend provider adapter and GPT or Claude]
    LLM -->|Tool requests| API
    API --> JOBS[Celery queue with Redis broker]
    JOBS --> WORKER[PyTorch scientific worker]
    WORKER --> DETECT[Direct defect detector]
    WORKER --> RECON[Reconstruction and detector]
    BROKER[Observation broker] --> WORKER
    REFERENCE[Restricted recorded images] --> BROKER
    DETECT --> RESULTS[Predictions and run artifacts]
    RECON --> RESULTS
    RESULTS --> EVAL[Benchmark evaluator]
    LABELS[Restricted annotations] --> EVAL
    RESULTS --> STORE[Django ORM and artifact storage]
    EVAL --> STORE
    STORE --> API
    API --> UI
```

The observation broker reveals only requested positions. The model and acquisition policy receive observation artifacts rather than unrestricted paths to complete source images. Annotation access belongs to the training pipeline and benchmark evaluator. During an active acquisition experiment, UI previews, region inspection and downloadable image artifacts expose permitted observations only. For final testing, reveal reference images and overlays only after every locked method, budget and mask seed has completed. A reference reveal closes the field to further uncontaminated acquisition decisions in that final evaluation; exploratory follow-ups must be labelled separately and cannot be used to retune the reported test.

Use one Django project with applications for accounts/projects, datasets, experiments, analysis, the copilot and reports. Django models hold dataset revisions, runs, observation batches, prediction artifacts and review decisions. Forms and API endpoints call the same service functions, so chat requests and browser actions obey identical scientific and permission checks. Use authenticated status polling for initial job progress and JavaScript for interactive image review.

For deployment beyond a single laboratory workstation, retain these module boundaries while replacing SQLite with PostgreSQL and the filesystem with object storage. SQLite suits light local development; keep transactions short and move to PostgreSQL when concurrent web/worker writes become material. Scale worker capacity only after profiling actual workloads.

The planned worker environment is Linux containers or WSL2 on this Windows workstation; [Celery's platform documentation](https://docs.celeryq.dev/en/stable/getting-started/introduction.html) does not support native Windows. Verify the available CPU/GPU execution path during implementation. Use a dedicated GPU queue with concurrency one, initialize the model/CUDA inside the worker, and implement cooperative cancellation between batches. Redis transports tasks; durable scientific job state remains in Django's database.

### Data and execution contracts

An observation record contains image/run identifiers, measured coordinates, intensities, channel, mask, coordinate convention, replay/acquisition mode and cumulative observation costs. Coordinates are initially zero-based original-image pixels, with x increasing rightward and y downward. Physical units are included only when their calibration is known.

A result contains predicted coordinates and scores, model/preprocessing versions, measured fraction, observation history, supported-domain status and artifact identifiers. Benchmark metrics are a separate evaluation object; they are null or unavailable for an unlabelled upload.

Every run manifest records dataset revision and hashes, split IDs, mask seeds, preprocessing, code revision, checkpoint hash, threshold, matching rule, environment and timing hardware. Original artifacts are immutable. Expert corrections create a new annotation version rather than overwriting benchmark truth.

Jobs have queued, running, succeeded, failed or cancelled states. Training and inference run outside HTTP request handling. Start with one bounded worker queue to avoid GPU-memory contention. Store completed artifacts even when a later stage fails; retries should identify the failed stage.

Track both **unique observed positions** and **total acquisition events**. Charge previews, tile borders and verification. Reusing a previously observed value adds no unique position; a real repeat acquisition still costs an event and exposure. Re-reading the same stored pixel in replay is not a fresh independent noisy measurement. Idempotency keys distinguish an accidental request retry from an intentional repeat.

## 4. Dataset preparation and reference definition

The complete local audit inspected 107 grayscale 1024 x 1024 images, 107 RGB masks and 107 box files with 16,030 class-0 annotations. Dataset revision: `8f4a987c78af743098459e5d467f2c1b5f5c11b3`. See the [full provenance audit](data-quality-audit/1.25-dataset-provenance.md) and [pinned source directory](https://huggingface.co/datasets/gary23ai/EMSeek/tree/8f4a987c78af743098459e5d467f2c1b5f5c11b3/atomic_defects/WSe2).

Use the supplied box centers as the canonical localization targets. The masks contain blue and green markers, but their species mapping is unresolved. The union of nonblack mask components reproduces the boxes; touching colors can merge into one target. Preserve this convention rather than silently introducing different object counts. Report predicted annotated-defect locations without assigning chemical species.

Internal box-mask consistency does not prove annotation completeness or correctness. Independently review a frozen random subset with a microscopy expert, retaining ambiguous cases and recording adjudication. If that review is unavailable during the hackathon, report annotation-relative performance explicitly.

Prefer source-specimen/session/overlapping-field groups for splitting. Their mapping is currently unavailable. The provisional fallback is **64 training, 21 validation and 22 test images**. Frames 1-20 remain in training because their count statistics were already used for exploratory analysis. The accompanying [provisional split](auditstem-methodology/proposed-image-split.json) fixes the remaining IDs by a seeded shuffle. It is image separation, not demonstrated acquisition independence. Recovering source groups takes precedence over these counts; revise and version the split before training if groups become available.

Split before extracting patches, augmenting, fitting preprocessing or selecting thresholds. Keep all variants of a frame together. Do not adapt model settings from final-test results. Preserve the upstream and mirror attribution/license notices in the reproducibility bundle; verify the terms of any reused model/code separately.

## 5. AI solution and training procedure

Train the **computer-vision model** on the microscopy labels. Use the API language model with prompts and tool definitions; no language-model fine-tuning is needed for the initial product.

### Model input and output

A small U-Net is the initial architecture hypothesis. U-Net's encoder-decoder structure combines spatial context with localization; this is established architecture, not our proposed novelty. See [Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597).

Use two input channels at original pixel resolution:

- Observed intensity: `X = M * (I / 255)` for the supplied 8-bit exports.
- Observation mask: `M = 1` for measured positions and `0` otherwise.

Missing intensity values are zero placeholders distinguished by M. Never use hidden test pixels for normalization, registration, lattice fitting or choosing crops. If standardization is added, fit its parameters on training data and freeze them. Native higher-bit-depth customer images will need a separately validated preprocessing contract.

The model produces a defect-score heatmap, not an estimated intensity image. Convert each annotated box center into a training heatmap peak, initially using a Gaussian standard deviation of 2 original pixels and maximum composition where targets overlap. A heatmap score is not automatically a calibrated probability.

### Proposed starting configuration

These values are initial engineering settings, not validated hyperparameters. They are also recorded in [experiment-plan.yaml](auditstem-methodology/experiment-plan.yaml).

| Setting | Initial choice |
| --- | --- |
| Network | Small U-Net, two input channels, widths 16/32/64/128, one heatmap output |
| Training patches | 256 x 256 at native resolution |
| Patch selection | Half centered near training annotations, half uniformly sampled |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001 |
| Batch size | 8, reduce if memory requires and record the change |
| Loss | Equal-weight soft Dice and weighted binary cross-entropy; initial positive weight 20 |
| Full-observation warm-up | 5 epochs, then check learnability and continue if underfit |
| Sparse training | Up to 20 additional epochs, approximately 200 batches per epoch |
| Sparse fractions | 5%, 10%, 20%, 40% and 100% |
| Model selection | Mean validation recall across 5/10/20/40% at a validation-selected false-positive burden of at most 10 per megapixel; patience 4 checks after learnability is established |
| Inference | 256-pixel tiles with 64-pixel overlap; average overlapping heatmaps |

First establish a useful full-observation detector. If it cannot learn the supplied targets, inspect labels, target generation, crop boundaries and model capacity before attributing failure to sparse measurements. Five epochs is a diagnostic budget, not proof of convergence.

Initialize a sparse model from the full-observation checkpoint and train on mixed sampling fractions. Use fresh training masks, but fixed validation/test masks. Prefer organizer-defined masks when available. Otherwise document the primary exact-count random-pixel mask generator and add a line/interlaced mask family as a separate acquisition-pattern experiment. Generate full-frame masks before extracting training patches.

Apply 90-degree rotations and flips jointly to image, mask and targets. Modest training contrast changes can be tested, initially gain 0.9-1.1 and offset plus/minus 0.05 after unit scaling. Synthetic noise tests remain separate from calibrated electron-dose claims. Masked pixels remain masked after augmentation.

For postprocessing, start with local-maximum suppression radius 6 pixels. Tune suppression and method/budget-specific thresholds on validation data and freeze them before final testing. Select the highest validation recall satisfying the proposed false-positive burden of at most 10 per megapixel; use the mean across 5/10/20/40% to select the sparse checkpoint and the 100% condition for the full-image reference. Report actual test false-positive burden because the validation constraint may not transfer. If no useful operating point satisfies it, retain the precision-recall curve and document the failure. Positive weighting and target-centered crop sampling can distort score calibration, so report scores honestly and assess reliability separately. Uniform validation fields must represent the evaluation distribution.

If resources permit, repeat training with additional seeds to assess optimization variability. Prioritize a valid primary comparison over a large architecture search. No training runtime is known yet; profile one short run before committing to a schedule.

## 6. Experimental design and acceptance criteria

The primary experiment compares localization at matched observed-pixel budgets. Every sparse arm gets the same observed coordinates, values and masks, with comparable training information.

| Arm | Purpose |
| --- | --- |
| Full-observation detector | Reference performance with all recorded pixels |
| Interpolation plus detection | Simple reconstruction-first control |
| Learned reconstruction plus detection | Stronger reconstruction-first comparator when reproducible |
| Direct mask-aware detection | Test the main reconstruction-free hypothesis |
| Direct detection with additional observations | Test adaptive selection against equal-cost random/fixed acquisition |

The supplied [FSHNet reference](https://github.com/icthrm/Sparse-Sampling-Reconstruction) accompanies the [ICCV 2021 paper](https://openaccess.thecvf.com/content/ICCV2021/papers/He_A_Hybrid_Frequency-Spatial_Domain_Model_for_Sparse_Image_Reconstruction_in_ICCV_2021_paper.pdf). Its multi-frame input assumptions must be matched for a primary comparison. If it requires extra frames or measurements unavailable to the direct arm, report it as a separate secondary experiment; disclosure alone does not make unequal observations a fair primary comparison. A weak interpolation control alone cannot establish superiority over modern reconstruction. Let reconstruction-first detectors train on reconstructed training inputs and use the original mask if useful; otherwise a domain-mismatched detector could make the comparison unfair. Report extra pretraining sources and compute.

Use five fixed mask seeds per image and budget initially. Record realized sampling fractions. Count reconstruction, preprocessing, detection, tile stitching and postprocessing in end-to-end latency. Report cold/warm execution conditions and hardware. API assistant latency is a separate product metric.

Match predicted and annotated coordinates one-to-one, maximizing valid matches before minimizing distance. Start with a 4-pixel matching tolerance and report sensitivity at 2 and 6 pixels. This tolerance is an evaluation choice requiring inspection, not a known physical distance.

Primary results are precision-recall curves and recall versus budget at the validation-selected operating point. Define megapixels using the original full field of view, independent of the sampled fraction. Select validation thresholds using the proposed maximum of 10 false positives per original-field megapixel; report achieved test false-positive burden and precision rather than assuming the validation constraint transfers. Include localization error, count bias and per-image outcomes.

Aggregate repeated masks within source images and quantify uncertainty by images or recovered acquisition groups, not by individual boxes or patches. Report sample sizes and the limited generalization supported by this small, potentially related collection. Count comparisons include a zero-observation training-mean predictor: the exploratory 20-image diagnostic showed that count-only accuracy can be deceptively easy.

**Proposed success target:** approach at least 90% of the full-observation detector's recall at comparable precision using no more than 50% of the unique pixels. Publish absolute precision and recall alongside this relative target. This is a gate to test, not a promised result; a weak full-image detector is insufficient evidence of scientific usefulness.

The direct method should improve accuracy, processing time, or both relative to a competent reconstruction-first comparator at the same observation budget. Retain negative results and identify conditions where reconstruction helps. Such a result still answers the challenge.

## 7. Additional measurements and reliability

Add acquisition selection only after fixed-budget performance is useful. Start with a deterministic policy and compare it with random/fixed selection under identical cumulative budgets.

A proposed first round uses a 10% preview and equal-sized subsequent batches, for example 5 percentage points of additional unique positions per round up to a 40% limit. Within a batch, a starting allocation is half to candidate/disagreement regions and half to uniform exploration. These allocations are policy hypotheses selected on validation data. Constrain choices to the declared mask/trajectory family; do not silently compare different physical sensing operators.

The policy can use candidate scores, observed coverage and model disagreement where available. It cannot use annotations, hidden pixels or full-image statistics. Tile borders and contextual observations enter the budget. Random exploration gives predicted-clean areas a chance to be inspected.

Dense observations in a tile permit another model assessment, but do not automatically provide a trustworthy defect count. Call this additional measurement or reinspection. Expert-confirmed labels remain a distinct status. An annotation-based offline audit simulates an oracle and must be labelled as such.

Score calibration only concerns the population of generated candidates. It does not bound defects that never produced a candidate. Disagreement and entropy are diagnostic signals until tested. Initially use fixed budgets and an empirical review recommendation. A formal stop rule requires a separate validation/calibration protocol and appropriate sequential statistics; repeatedly inspecting ordinary fixed-sample confidence intervals is insufficient.

If a review/stop policy is evaluated, report wrong-stop frequency, accepted-image coverage, total success across all starting images and failures/refusals. Never improve the apparent reliability by omitting difficult cases from the denominator. Until evidence supports a calibrated claim, the UI should say that reliability is unvalidated or requires review.

## 8. ChatGPT or Claude API integration

Use **one provider initially** behind a small adapter. The [OpenAI Responses function-calling guide](https://developers.openai.com/api/docs/guides/function-calling) and [Claude tool-use guide](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works) describe the relevant mechanism: the model requests a named operation, our application executes it, and the result returns for explanation.

The initial assistant supports four operations:

| Tool | Inputs | Returned evidence |
| --- | --- | --- |
| `run_analysis` | Dataset/frame, allowed method and budget | Job ID, then predictions and observation artifacts |
| `compare_runs` | Completed run IDs | Backend-computed comparison tables and plots |
| `inspect_region` | Run and region ID | Available observations, predictions and diagnostic summaries |
| `export_report` | Experiment ID | Report and reproducibility-bundle references |

Example request: "Compare 10%, 20% and 40% sampling on the validation benchmark and show where the methods fail." The assistant proposes valid tool arguments; the application submits jobs; completed results contain computed metrics and artifact links; the assistant describes the tradeoff using those results.

Validate tool arguments with strict schemas and independent backend checks: permissions, dataset/method compatibility, locked evaluation configuration, coordinates, budget, run state and reference-data access. Schema correctness establishes structure, not scientific truth. Do not expose arbitrary shell commands, model-generated SQL or unrestricted Python execution as scientific tools.

Send compact result JSON and artifact identifiers by default. Share only permitted observed crops when image context is needed. Keep API credentials on the backend. Use timeouts, bounded retries, request identifiers, cached completed summaries and token/cost logging. Call the LLM at experiment setup or review checkpoints, outside the pixel-acquisition and timed detection loops. The application remains usable through forms when the API is unavailable.

The assistant must distinguish computed benchmark metrics, model predictions, cited background and proposed next steps. For unlabelled data it cannot claim measured recall, identify all missed defects or certify defect absence. It should link claims to run/region IDs and cite retrieved literature when discussing background. A small curated source library can reuse the literature already reviewed; retrieval context does not substitute for measurements.

Evaluate this integration separately with predefined requests: valid experiment creation, report accuracy, correct distinction between labelled and unlabelled cases, recovery from tool errors, task completion time and API latency/cost. Compare the assistant-assisted workflow with forms. Using an LLM does not by itself establish an improvement in defect detection.

## 9. Path to a deployable product

| Area | Hackathon scope | Product readiness requirement |
| --- | --- | --- |
| Image ingestion | Audited PNG benchmark and explicit metadata | Validated native-format adapters preserving bit depth and calibration |
| Scientific scope | WSe2 annotation-relative benchmark | Independent sessions/specimens and supported-domain checks |
| Review | Candidate overlays and exports | Versioned expert decisions, access controls and traceable corrections |
| Models | Versioned checkpoints and configurations | Reproducible retraining, model registry, regression comparisons and rollback |
| Deployment | Workstation/container with persistent artifacts | Lab/on-prem or approved hosting, backups, monitoring and reproducible installation |
| Operations | Job states and structured errors | Authentication, quotas, worker recovery, cancellations and storage recovery checks |
| Acquisition | Retrospective observation broker | Instrument adapter, calibrated costs, arming, enforced limits, watchdog and abort |
| Data handling | Backend API keys; summary-first LLM context | Customer-approved retention, access and external-data processing configuration |

The first deployment deliverable after implementation should be a reproducible launch definition covering Django, Redis and the scientific worker, persistent storage mounts, required checkpoints and explicitly detected GPU/CPU configuration. A fresh-machine launch must reproduce a saved demonstration configuration. The current methodology/configuration files do not constitute an implemented or runnable application.

Start instrument work in shadow mode. The operator retains control while proposed actions and predicted costs are logged. A later adapter translates allowed requests into supported instrument operations. Keep instrument limits and abort behavior independent of the LLM and analysis UI.

[Nion Swift](https://nionswift.readthedocs.io/en/stable/api/hardware.html) documents hardware/acquisition APIs and Python extensions, illustrating a possible integration surface. It does not establish compatibility with a particular customer's microscope or the ability to execute arbitrary sparse trajectories. Choose one partner instrument and verify its capabilities before promising integration.

Meaningful automated checks cover observation isolation, coordinate/budget accounting, one-to-one point matching, split overlap, job retry behavior and API tool validation. Model validation uses held-out scientific data. Prospective hardware tests must measure actual current/dwell, motion/blanking overhead and any damage-sensitive endpoint. Repeated imaging can change the specimen, so reference acquisition and order effects require controls.

## 10. Customer and business methodology

The first user hypothesis is a materials microscopy researcher analysing defects in two-dimensional materials. A staff scientist or postdoc may be the daily user; a core-facility director or principal investigator may control adoption and spending. These are hypotheses requiring discovery, not verified demand.

The immediate offline value proposition is inspectable candidate review, repeatable method comparisons and exportable scientific evidence. Acquisition savings become a separate proposition after prospective instrument validation. Existing tools such as [AtomAI](https://atomai.readthedocs.io/en/latest/) already provide microscopy machine-learning and analysis capabilities. Position AuditSTEM through a demonstrated workflow benefit and matched-budget evidence rather than a claim that no analysis tools exist.

Before building a commercial integration, interview prospective users about a recent difficult case: the slowest decision, how defects are verified, acceptable misses and false alarms, required exports, data restrictions, instrument/software ownership and the budget holder. Ask for examples and measurable acceptance criteria. No outreach is authorized or performed by this methodology.

Run three successive pilot stages:

1. **Independent scientific validation.** Obtain partner fields from separate acquisition sessions, define defect categories and ambiguous-case handling, and adjudicate a blinded subset. Measure localization and failure modes by session.
2. **Operator review comparison.** Counterbalance ordinary review and AuditSTEM-assisted review across matched cases. Measure time, confirmed findings, misses, false-positive reviews and manual corrections. Predefine an acceptable quality margin with the partner; faster review with more misses may be unacceptable. Report paired differences and uncertainty.
3. **Acquisition study.** Begin in shadow mode, then compare bounded workflows on matched regions with instrument-specific reference and damage controls. Measure actual physical costs before advertising savings.

Open-source the hackathon scientific workflow, benchmark and schemas. A possible business model is paid instrument adapters, private deployment, workflow setup, training and support. Test willingness to pay after identifying a recurring problem, a decision-maker and a measurable benefit. No market size, price, return on investment or customer demand has been established.

For an economic pilot, estimate benefit from measured review time and measured instrument use, subtracting compute/API expense, verification effort and integration/support cost. Keep scientific quality as a separate acceptance condition rather than converting missed defects into an invented monetary value.

### Customer pitch

"We are building AuditSTEM to help materials microscopy teams inspect defects with a clear record of the evidence used. It predicts candidate locations from partial observations, compares analysis methods and highlights regions needing further review. Researchers can ask for a controlled comparison in plain language and export the coordinates, settings and results. Our first validation measures accuracy against supplied WSe2 annotations. With a facility partner, we would next test whether the workflow reduces expert review time while preserving findings, then evaluate acquisition efficiency on an instrument."

After experiments, replace general statements with the actual held-out results and their scope. Avoid a percentage dose-saving headline derived from withheld PNG pixels.

## 11. Execution plan and deliverables

The following is a proposed 48-hour allocation assuming a small team with usable GPU access; it is not a measured training-time estimate. With one person, complete stages in order and reduce optional features.

| Window | Main work | Reviewable output / gate |
| --- | --- | --- |
| Hours 0-4 | Verify targets, inspect labels, freeze data/splits/masks and metric code | Dataset manifest and reproducible point-matching examples |
| Hours 4-12 | Train full-image reference and run a short sparse pilot | Learnability gate; revise data/targets if full-image detection fails |
| Hours 12-24 | Train sparse model and competent reconstruction controls | Validation budget curves with complete cost/latency accounting |
| Hours 24-34 | Connect worker, interface, exports and one LLM provider | Reproducible natural-language experiment and evidence review |
| Hours 34-40 | Add equal-cost acquisition ablation only if core results are sound | Adaptive versus random comparison, or explicitly deferred extension |
| Hours 40-44 | Freeze settings and evaluate final test | Absolute metrics, per-image failures and documented limitations |
| Hours 44-48 | Prepare demonstration, report, repository and pitch | Repeatable demo including a failure case and an honest result |

Suggested parallel ownership is scientific/data work, backend/worker work and interface/assistant work. One owner must keep split definitions, measurement accounting and report claims consistent across components.

Deliver a reproducible notebook/CLI, frozen split and mask manifests, trained checkpoints, environment specification, comparison figures, CSV/JSON predictions, observation ledger, interface, report and short demonstration. Archive the final configuration and distinguish fresh computation from cached demonstration results.

The first technical decision is whether a useful full-image detector can be established. The next is whether sparse detection offers a meaningful tradeoff. Adaptive acquisition, statistical stopping and physical savings each require their own evidence gate. Product expansion follows those results.
