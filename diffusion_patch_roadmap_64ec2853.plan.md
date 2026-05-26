---
name: Diffusion Patch Roadmap
overview: Build a modern black-box adversarial patch framework in black-box-patch-soft, starting with a fast Phase 1 (LCM/SD-Turbo + hybrid latent and single-token optimization + YOLO detector objective), then extending to 3D EoT and co-evolutionary hardening/transfer phases.
todos:
  - id: phase1-generator
    content: Implement fast diffusers generator module (LCM/SD-Turbo) with hybrid latent and single-token render interface
    status: completed
  - id: phase1-trainer-wireup
    content: Integrate generator parameters + EoT 2D into trainer objective loop
    status: completed
  - id: phase1-config
    content: Extend YAML config with generator/eot/objective sections and defaults
    status: completed
  - id: phase1-optimizer-interface
    content: Generalize NES optimizer to operate on abstract parameter vectors
    status: completed
  - id: phase1-validation
    content: Add run artifacts and smoke test profile for CPU and GPU readiness
    status: completed
  - id: phase2-3d-eot
    content: Add optional PyTorch3D-based 3D EoT stage with fallback path
    status: completed
  - id: phase3-coevolution
    content: Implement co-evolution workflow and transfer evaluation adapters
    status: completed
isProject: false
---

# Black-Box Patch Soft Roadmap

## Objective
Deliver a research-grade pipeline for black-box adversarial patch generation using diffusion, zeroth-order optimization, and iterative hardening against modern detectors, while remaining runnable on CPU (local testing) and NVIDIA GPU (full runs).

## Current Baseline (already in place)
- Config-driven trainer shell and detector adapter are implemented in [README.md](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/README.md), [configs/train.yaml](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/configs/train.yaml), and [src/bbps/train.py](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/src/bbps/train.py).
- Ultralytics YOLO scoring backend and NES optimizer baseline exist in [src/bbps/detectors/ultralytics_yolo.py](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/src/bbps/detectors/ultralytics_yolo.py) and [src/bbps/optimizers/nes.py](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/src/bbps/optimizers/nes.py).
- Chosen Phase 1 defaults: **SD1.5 with LCM-LoRA or SD-Turbo** and **hybrid optimization (single-token embedding + latent)**.

## Architecture Roadmap
```mermaid
flowchart LR
  config[ConfigsYAML] --> trainer[TrainerLoop]
  trainer --> generator[DiffusionPatchGenerator]
  trainer --> eot[EoT2DStage]
  trainer --> detector[DetectorAdapterYOLO]
  detector --> objective[BlackBoxObjective]
  objective --> zo[ZOOptimizerNES_SPSA]
  zo --> generator
  trainer --> outputs[RunsArtifacts]
  outputs --> phase2[Phase2_3DEoT]
  outputs --> phase3[Phase3_CoEvolution]
```

## Phase 1 (implement next)
- Build diffusion patch generator module:
  - New files: [src/bbps/generators/base.py](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/src/bbps/generators/base.py), [src/bbps/generators/sd15_diffusers.py](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/src/bbps/generators/sd15_diffusers.py).
  - Use `diffusers` SD1.5 pipeline with **LCM-LoRA or SD-Turbo inference path** and CPU/GPU-safe device routing.
  - Default low-step generation (`1-4` denoise steps), with fallback to slower SD1.5 steps for debugging.
  - Output patch tensor normalized to `[0,1]`, fixed `patch_size`.
- Add hybrid parameterization:
  - Optimize **one token embedding only** (`1 x 768`) plus latent seed vector; keep prompt template fixed.
  - Prompt template example: `"a high quality photo of a [OPT_TOKEN]"`.
  - Provide clamp/projection helpers for stable ZO updates.
- Wire generator into trainer:
  - Replace direct pixel patch init in [src/bbps/train.py](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/src/bbps/train.py) with `generator.render(params)`.
  - Keep existing detector objective path and run artifact saving.
- Add EoT 2D module (lightweight first):
  - New file: [src/bbps/eot/transforms2d.py](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/src/bbps/eot/transforms2d.py).
  - Include perspective jitter, brightness/contrast jitter, blur/noise.
- Expand optimizer API:
  - Update [src/bbps/optimizers/base.py](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/src/bbps/optimizers/base.py) and NES to accept arbitrary parameter vectors (not only patch tensors).
  - Keep NES first; leave SPSA as phase-1.5 extension.
- Add Phase 1 config schema:
  - Extend [configs/train.yaml](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/configs/train.yaml) with `generator`, `eot`, and `objective` blocks.
  - Include explicit controls for `num_inference_steps`, `single_token_only`, `prompt_template`, and `token_reg_weight`.
- Validation artifacts:
  - Save per-step rendered patch image, transformed sample grid, objective curve, and resolved config.

## Phase 2 (after Phase 1)
- Add 3D EoT branch using PyTorch3D:
  - New module [src/bbps/eot/transforms3d.py](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/src/bbps/eot/transforms3d.py).
  - Start with cloth-plane warp + lighting randomization; keep fallback to 2D-only mode when PyTorch3D is unavailable.

## Phase 3 (co-evolution loop)
- Add hardening orchestration:
  - New workflow module [src/bbps/loops/coevolution.py](/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft/src/bbps/loops/coevolution.py).
  - Steps: generate patch V1 -> harden detector -> regenerate V2 against hardened detector.
- Add transfer benchmark adapters:
  - Evaluate final patches on held-out detector family (RT-DETR adapter) to measure transferability.

## Acceptance Criteria
- Phase 1 run works on CPU with low-step config and generates patch + logs end-to-end.
- Same config runs on NVIDIA GPU by switching/installing CUDA torch build.
- Hybrid **single-token + latent** optimization demonstrably changes detector confidence trajectory.
- Fast diffusion mode (LCM/SD-Turbo) gives materially better throughput than baseline SD1.5 multi-step mode.
- Clear artifact folder under `runs/` with reproducible config snapshot and metrics log.