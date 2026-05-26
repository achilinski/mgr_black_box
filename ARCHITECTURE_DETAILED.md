# Black-Box Adversarial Patch Trainer: Detailed Architecture

This document explains how the full program works end-to-end, from configuration loading to patch optimization, validation, and artifacts. It is written as a defense-ready technical reference.

---

## 1) System Goal

The system trains a **universal adversarial patch** that reduces confidence of a target object detector class (for example `dog`, class id `16` in COCO) in a **black-box** setting:

- no detector gradients are used,
- only detector outputs (confidence scores) are used,
- optimization is done with zeroth-order methods (DE / NES).

The core entrypoint is:

- `src/bbps/train.py` -> `run_training(cfg)`

---

## 2) High-Level Architecture

```mermaid
flowchart TD
    A[Config YAML] --> B[train.py run_training]
    B --> C[ImageFolderDataset]
    B --> D[DetectorAdapter]
    B --> E[GeneratorAdapter]
    B --> F[ZOOptimizer]

    E --> E1[render patch from params]
    C --> C1[sample/load image batches]
    E1 --> G[apply_patch_batch]
    C1 --> G
    D --> D1[target_boxes_batch optional]
    D1 --> G
    G --> H[EoT 2D]
    H --> I[EoT 3D optional]
    I --> J[Detector score_batch]
    J --> K[Objective and metrics]
    K --> F
    F --> E

    K --> L[metrics.jsonl]
    K --> M[patch_step_XXXX.png]
    K --> N[patch_best_val.png]
```

---

## 3) Module-by-Module Responsibilities

### 3.1 Training Orchestration

- `src/bbps/train.py`
  - Parses config path (`parse_args`).
  - Sets random seeds (`set_seed`).
  - Builds:
    - dataset (`ImageFolderDataset`),
    - detector (`build_detector`),
    - generator (`build_generator`),
    - optimizer (`build_optimizer`).
  - Executes training loop:
    - candidate evaluation for black-box optimizer,
    - periodic validation,
    - model selection by best validation detector mean,
    - logging and artifact saving.

### 3.2 Data Layer

- `src/bbps/data.py` (`ImageFolderDataset`)
  - Loads images from `data.images_dir`.
  - Filters by configured extensions.
  - Converts to RGB tensors in `[0,1]`.
  - Optional fixed square padding (`target_size`) for consistent batch shapes.
  - Sampling policy: random with replacement (`random.choices`).

### 3.3 Patch Application Layer

- `src/bbps/patch.py` (`apply_patch_batch`)
  - Resizes patch based on `patch_scale`.
  - Places patch using one of:
    - `random`,
    - `center`,
    - `target_box` (around detector-predicted target bbox center).
  - Overwrites image pixels in patch region.
  - Clamps output to `[0,1]`.

### 3.4 EoT Layer (Robustness Transformations)

- `src/bbps/eot/transforms2d.py`
  - Random affine (rotation, translation, scale),
  - brightness/contrast jitter,
  - optional blur,
  - additive Gaussian noise.
- `src/bbps/eot/transforms3d.py`
  - Placeholder pass-through unless PyTorch3D-based stage is enabled/implemented.

### 3.5 Detector Adapters

- Interface: `src/bbps/detectors/base.py`
  - `score_batch(images) -> per-image score`
  - `target_boxes_batch(images) -> per-image bbox | None`
- Implementations:
  - `ultralytics_yolo.py`
  - `ultralytics_rtdetr.py` (currently subclasses YOLO adapter behavior)

Score definition:

- Per image: `max confidence` among detections of configured `class_id`.
- If target class absent: score `0.0`.

This makes lower scores better for attack optimization.

### 3.6 Generator Adapters

- Interface: `src/bbps/generators/base.py`
  - Param init / flatten / unflatten
  - `render_patch`, `render_patch_batch`
  - `regularization`

Implementations:

1. `pixel_patch.py`
   - Direct pixel optimization (`3 x H x W`).
2. `low_res_pixel_patch.py`
   - Optimize low-res patch (`3 x opt_size x opt_size`),
   - bilinear upsample to final patch size,
   - TV regularization.
3. `sd15_diffusers.py`
   - Diffusion-based generation with SD1.5+LCM or SD-Turbo,
   - hybrid params:
     - latent tensor,
     - single token embedding delta,
   - regularization is L2 norm of token delta.

### 3.7 Optimizers (Zeroth-Order)

- Interface: `src/bbps/optimizers/base.py`
  - `step(param_vector, evaluate_fn, evaluate_batch_fn)`
- Implementations:
  - `nes.py` antithetic NES gradient estimate.
  - `de.py` Differential Evolution:
    - population-based mutation/crossover/select,
    - same EoT randomness for parent vs trial during a DE step (`fork_rng` + same seed),
    - supports bounded parameter domain.

### 3.8 Config and Device Utilities

- `src/bbps/config.py`
  - YAML load/save.
- `src/bbps/device.py`
  - Resolves torch and ultralytics device strings.

### 3.9 Optional Co-Evolution Loop

- `src/bbps/loops/coevolution.py`
  - Round 1: train against base detector config.
  - Next rounds: train against hardened detector config.

---

## 4) Detailed Training Lifecycle

```mermaid
sequenceDiagram
    participant Main as train.py
    participant Data as ImageFolderDataset
    participant Gen as Generator
    participant Det as Detector
    participant Opt as Optimizer(DE/NES)

    Main->>Main: load YAML + set seed
    Main->>Data: initialize dataset
    Main->>Det: build detector adapter
    Main->>Gen: build generator adapter
    Main->>Opt: build optimizer
    Main->>Gen: init_params -> flatten to param_vector
    Main->>Main: optional fixed DE train set, optional fixed val set

    loop steps
        Main->>Opt: step(param_vector, evaluate_vector/batch)
        Opt->>Main: candidate vectors
        Main->>Gen: unflatten + render_patch(_batch)
        Main->>Main: apply_patch_batch
        Main->>Main: apply_eot2d + apply_eot3d
        Main->>Det: score_batch
        Main->>Opt: objective values
        Opt-->>Main: updated param_vector, optimizer_mean_objective

        Main->>Gen: render current patch
        Main->>Det: train-time monitoring score/asr
        Main->>Det: periodic validation score/asr
        Main->>Main: save metrics row + snapshots
    end
```

---

## 5) Objective Function and Metrics

For a candidate parameter vector `theta`:

1. render patch `p(theta)`,
2. place patch on images,
3. apply EoT transforms,
4. get detector scores per image.

Let:

- `s_i(theta)` = detector confidence on target class for image `i`.
- `R(theta)` = generator regularization term.
- `lambda` = `objective.token_reg_weight`.

Then the optimization objective is:

`L(theta) = mean_i(s_i(theta)) + lambda * R(theta)`

The optimizer minimizes `L(theta)`.

### Logged metrics

In `metrics.jsonl` each row can include:

- `optimizer_mean_objective`: optimizer-side mean objective over population evaluations.
- `detector_mean`: online monitor mean score on a fresh batch.
- `detector_asr`: attack success rate on online monitor batch.
  - computed as fraction with score `<= objective.asr_success_threshold`.
- `token_reg`: current regularization value.
- `total_objective`: `detector_mean + lambda * token_reg`.
- Validation fields:
  - `validation_detector_mean`,
  - `validation_asr`,
  - `best_validation_detector_mean`,
  - `best_validation_step`,
  - `validation_evals_without_improve`.

---

## 6) Why the Architecture Is Black-Box

The detector is never differentiated. The training loop:

- only queries detector outputs (`score_batch`),
- never calls backward through detector logits,
- uses DE/NES to update generator parameters from scalar evaluations.

This matches black-box threat assumptions.

---

## 7) Memory and Throughput Design (Important for 6 GB GPUs)

The code uses multiple chunking controls:

- `train.eval_batch_size`: candidate rendering chunk size.
- `train.detector_eval_batch_size`: detector scoring chunk size.
- `train.fitness_repeats`: objective averaging over multiple EoT draws.

Practical effect:

- Lower chunk sizes reduce peak VRAM.
- More repeats improve objective stability but increase runtime.

The scoring helper in `train.py` (`_score_patch_on_images`) processes detector scoring in chunks, which is crucial for avoiding OOM during long runs.

---

## 8) Design Rationale for Each Major Choice

1. **Adapter pattern** (detector/generator/optimizer)
   - decouples experiment logic from backend specifics.
2. **Config-driven experiments**
   - reproducible and easy to sweep.
3. **EoT during training**
   - improves physical robustness and reduces overfitting to one viewpoint.
4. **Population-based DE support**
   - strong choice for noisy, non-differentiable black-box objective landscapes.
5. **Validation mini-batch + best checkpoint**
   - separates optimization signal from generalization estimate.
6. **ASR metric logging**
   - complements confidence mean with success-rate interpretation.

---

## 9) Common Failure Modes and How This Code Addresses Them

1. **Noisy objective / lucky samples**
   - DE uses same EoT randomness for parent/trial within a step.
   - optional `fitness_repeats > 1` averages noise.
2. **OOM during evaluation**
   - chunked render and chunked detector scoring.
3. **Flat validation despite training fluctuations**
   - validation repeats + EoT can reveal true robustness trends.
4. **Poor transferability**
   - larger `de_train_size` and stronger EoT diversity usually help.

---

## 10) End-to-End Run Outputs

For each run directory:

- `resolved_config.yaml`: exact effective config.
- `metrics.jsonl`: step-by-step metrics.
- `patch_step_XXXX.png`: periodic snapshots.
- `patch_best_val.png`: best validation checkpoint.
- `patch_final.png`: final patch at end of run.
- optional debug images if enabled.

These artifacts provide traceability for experiments and defense presentation.

---

## 11) Suggested Defense Narrative (Short Version)

1. **Problem framing**: robust black-box adversarial patch generation against object detectors.
2. **Architecture**: modular adapters + config-driven pipeline.
3. **Method**:
   - patch generator parameterization (pixel/low-res/diffusion),
   - patch placement + EoT,
   - detector confidence minimization,
   - DE/NES black-box optimization.
4. **Engineering robustness**:
   - chunked evaluation,
   - ASR + validation tracking,
   - best-checkpoint selection.
5. **Results interpretation**:
   - monitor objective trend, validation detector mean, and validation ASR jointly.

---

## 12) File Map (Quick Lookup)

- Main training: `src/bbps/train.py`
- Data loading: `src/bbps/data.py`
- Patch compositing: `src/bbps/patch.py`
- EoT transforms: `src/bbps/eot/transforms2d.py`, `src/bbps/eot/transforms3d.py`
- Detector adapters: `src/bbps/detectors/`
- Generator adapters: `src/bbps/generators/`
- Optimizers: `src/bbps/optimizers/`
- Co-evolution loop: `src/bbps/loops/coevolution.py`
- Config utilities: `src/bbps/config.py`
- Device helpers: `src/bbps/device.py`

---

If you want, I can also prepare a second file with a **defense slide script** (10-15 slides, speaker notes, and likely committee questions with answers) based directly on this architecture.

---

## 13) Optimization with Stable Diffusion (DE vs NES)

This section explains in detail how black-box optimizers interact with the Stable Diffusion generator in this project.

### 13.1 What Is Actually Optimized in SD Mode

When `generator.backend: sd15_diffusers`, the optimizer does **not** optimize patch pixels directly.
It optimizes a flattened vector composed of:

1. **Latent tensor** (`latent`)
   - Shape: `1 x 4 x latent_h x latent_w`
   - For patch size 128, typically `1 x 4 x 16 x 16` (1024 values).
2. **Token embedding delta** (`token_delta`)
   - Shape: `hidden_size` (typically 768 values for SD1.5 text encoder).

Total optimized dimension is therefore roughly:

`1024 + 768 = 1792`

This is far lower than direct 128x128x3 pixel optimization (`49152`), which makes black-box search more feasible.

### 13.2 How SD Output Is Changed by Optimizer Parameters

For each candidate parameter vector `theta`:

1. `theta` is unflattened into:
   - `latent`
   - `token_delta`
2. Prompt embedding is built from `prompt_template`.
3. `token_delta` is temporarily added to one token embedding (optimized token position).
4. SD pipeline renders an image from:
   - prompt embeds,
   - negative prompt embeds,
   - latent.
5. Image is resized to patch size and converted to tensor `[0,1]`.

Interpretation:

- `latent` controls low-level generated content/texture arrangement.
- `token_delta` changes semantic direction of the textual conditioning.

The optimizer therefore searches in SD control space, not image space directly.

### 13.3 Black-Box Objective in SD Mode

For a candidate `theta`, define:

- `p(theta)` = SD-rendered patch,
- `s_i(theta)` = detector target-class confidence for image `i` after patch + EoT,
- `R(theta)` = regularization term from generator,
- `lambda` = `token_reg_weight`.

Then:

`L(theta) = mean_i s_i(theta) + lambda * R(theta)`

The optimizer minimizes `L(theta)`.

In code, this is evaluated through:

- patch insertion (`apply_patch_batch`),
- EoT transforms (`apply_eot2d_batch`, optionally 3D stage),
- detector query (`score_batch`),
- regularization addition.

### 13.4 NES: Zeroth-Order Gradient Estimation

NES (Natural Evolution Strategies) performs local search by estimating gradient from symmetric perturbation queries.

At current vector `theta`:

1. sample random directions `eps_i`,
2. evaluate:
   - `L(theta + sigma * eps_i)`,
   - `L(theta - sigma * eps_i)`,
3. estimate gradient with antithetic differences,
4. update:
   - `theta <- theta - lr * grad_est`.

Key hyperparameters:

- `population`: number of directions,
- `sigma`: perturbation scale,
- `lr`: step size.

Practical behavior:

- Usually smoother local refinement,
- can struggle with highly non-convex/noisy landscapes if query budget is limited.

### 13.5 DE: Population-Based Evolutionary Search

DE (Differential Evolution) performs global search with a population of candidate vectors.

For each candidate parent `x_i`:

1. pick 3 other candidates `x_r1, x_r2, x_r3`,
2. mutate:
   - `v = x_r1 + F * (x_r2 - x_r3)`,
3. crossover with parent using probability `CR`,
4. form trial `u`,
5. if `L(u) < L(x_i)`, replace parent.

Key hyperparameters:

- `population`,
- `F` (mutation strength),
- `CR` (crossover rate),
- `bounds` (parameter clamping).

Practical behavior:

- Better exploration than NES,
- more robust to non-smooth black-box objectives,
- often preferred for universal patch search in high-dimensional but structured parameter spaces.

### 13.6 Why DE Needs Care with EoT Noise

EoT introduces stochasticity. If parent/trial are evaluated under different random transforms, selection can be unfair.
This implementation addresses that by evaluating parent and trial under the same per-step RNG seed inside DE (`fork_rng` scope).

Additionally, `fitness_repeats > 1` averages multiple EoT draws, reducing variance of objective estimates.

### 13.7 Token Regularization: Meaning and Role

In SD generator:

- `R(theta) = ||token_delta||_2`

So objective adds:

- `lambda * ||token_delta||_2`

with `lambda = token_reg_weight`.

Purpose:

- Prevent excessively large text-embedding perturbations,
- keep conditioning changes controlled,
- reduce degenerate semantics and improve stability/transfer.

Trade-off:

- Larger `token_reg_weight` -> more constrained, may plateau sooner.
- Smaller `token_reg_weight` -> stronger attack search freedom, but can produce less semantically controlled perturbations.

### 13.8 End-to-End Optimization Loop in SD Mode

```mermaid
flowchart LR
    A[Optimizer vector theta] --> B[Unflatten to latent + token_delta]
    B --> C[Stable Diffusion render_patch]
    C --> D[Patch on training images]
    D --> E[EoT transforms]
    E --> F[Detector score_batch]
    F --> G[mean detector score]
    B --> H[token regularization]
    G --> I[Total objective L]
    H --> I
    I --> A
```

### 13.9 Defense-Friendly Summary

A concise oral explanation:

> In SD mode, we optimize a low-dimensional control vector (latent + token embedding delta), not pixels directly.
> DE or NES proposes candidate vectors, SD renders a patch for each, and detector confidence under EoT provides scalar feedback.
> The objective minimizes target-class confidence while regularizing token shift magnitude.
> This keeps optimization black-box, query-driven, and computationally tractable for universal adversarial patch training.

---

## 14) Related Work Comparison (Match-to-Ours Matrix)

This section positions the current system against the closest literature and clarifies what is reused vs. what is integrated in a novel way.

### 14.1 Comparison Matrix

- **SAP-DIFF (2025, arXiv:2502.19710)**
  - **Black-box:** Yes
  - **Task:** Face recognition impersonation
  - **Diffusion-based patch generation:** Yes
  - **Latent/semantic optimization:** Yes
  - **DE/NES optimizer:** Not the same as our DE/NES loop
  - **Detector-focused objective:** No (FR-specific objective)
  - **EoT robustness framing:** Partially aligned
  - **Match to our pipeline:** **High conceptual similarity**, different downstream task/objective

- **BadPatch (2024/2025, arXiv:2412.01440)**
  - **Black-box:** Not identical in threat model details
  - **Task:** Physical adversarial patches (person detection context)
  - **Diffusion-based patch generation:** Yes
  - **Latent-space control:** Yes
  - **DE/NES optimizer:** Different optimization strategy
  - **Detector-focused objective:** Yes
  - **EoT/physical robustness orientation:** Yes
  - **Match to our pipeline:** **High on diffusion patching**, lower on optimizer specifics

- **DE-based black-box detector patches (EAAI 2024)**
  - **Black-box:** Yes
  - **Task:** Object detector attacks
  - **Diffusion-based generator:** No
  - **DE optimizer:** Yes (core contribution)
  - **Detector-focused objective:** Yes
  - **EoT/robustness flavor:** Yes (robust fitness design)
  - **Match to our pipeline:** **High on optimizer + detector setting**, no diffusion module

- **Evolution Strategies black-box attacks (arXiv:2104.15064)**
  - **Black-box:** Yes
  - **Task:** Primarily classification
  - **Diffusion-based generator:** No
  - **NES/ES family:** Yes
  - **Detector patch objective:** Not primary
  - **Match to our pipeline:** **Methodological support for NES**, but not patch+detector+diffusion integrated

- **EoT foundation (Athalye et al., 2018)**
  - **Black-box:** Not the main contribution
  - **Task:** Robust adversarial examples under transformations
  - **Diffusion-based generator:** No
  - **Optimizer family:** Not DE/NES-centered
  - **EoT formalism:** Yes (canonical)
  - **Match to our pipeline:** **Foundational training principle** reused in our robustness stage

### 14.2 Key Positioning Statement (Defense-Ready)

The current system is best described as a **hybrid integration** of:

1. diffusion-based semantic patch generation ideas (SAP-DIFF/BadPatch line), and  
2. black-box evolutionary optimization for detector suppression (DE/NES line),  
3. trained with EoT-style robustness constraints.

To the best of our literature mapping, there is **no single prior paper** that matches the exact end-to-end combination implemented here:

- object detector black-box objective,
- SD latent + token-delta joint control,
- DE/NES zeroth-order optimization loop,
- chunked EoT-aware scoring for resource-constrained GPUs.

This makes the implementation a practical research synthesis, not a direct copy of one published pipeline.

### 14.3 Suggested Citations

- SAP-DIFF: [https://arxiv.org/abs/2502.19710](https://arxiv.org/abs/2502.19710)  
- BadPatch: [https://arxiv.org/abs/2412.01440](https://arxiv.org/abs/2412.01440)  
- ES black-box attacks: [https://arxiv.org/abs/2104.15064](https://arxiv.org/abs/2104.15064)  
- EoT foundation: [http://proceedings.mlr.press/v80/athalye18b.html](http://proceedings.mlr.press/v80/athalye18b.html)
