# black-box-patch-soft

Clean restart project for black-box adversarial patch training with:

- config-driven experiment setup
- detector adapter interface
- modern detector backends (Ultralytics YOLO + RT-DETR)
- CPU and NVIDIA GPU support (`device: auto`)
- fast diffusion patch generation (SD1.5 + LCM-LoRA or SD-Turbo)
- hybrid black-box optimization (single-token embedding + latent)

## Quick start

```bash
cd "/Users/x/praca_magisterska/black-box-gan/black-box-patch-soft"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH="src" python -m bbps.train --config configs/train.yaml
```

## Project layout

- `configs/train.yaml`: training config (paths, model, optimizer, EOT)
- `configs/smoke_cpu.yaml`: tiny profile for quick local checks
- `configs/pixel_patch.yaml`: direct pixel-space black-box baseline
- `configs/pixel_patch_stable.yaml`: conservative pixel baseline (lower NES noise, larger validation)
- `src/bbps/detectors/`: detector adapter API + Ultralytics YOLO/RT-DETR adapters
- `src/bbps/generators/`: diffusion generator adapters
- `src/bbps/eot/`: 2D and optional 3D EoT transforms
- `src/bbps/train.py`: main black-box training entrypoint
- `src/bbps/loops/coevolution.py`: co-evolution workflow orchestration
- `runs/`: generated patches, logs, and resolved config snapshots

## Notes

- Put training images in the folder configured by `data.images_dir`.
- Training batches are sampled randomly with replacement (not strict epoch traversal).
- For local CPU testing keep `train.steps` and `optimizer.population` low.
- On NVIDIA GPU, keep `device: auto` and install a CUDA-enabled PyTorch build.
- Co-evolution workflow can be enabled with `coevolution.enabled: true`.
- Control artifact size with `run.save_every` (patch snapshots) and `run.save_debug_every` (clean/patched/transformed debug images; set `0` to disable).
- Optional fixed validation mini-batch can be enabled with `validation.*` to log `validation_detector_mean` every N steps.
- When validation is enabled, the trainer saves `patch_best_val.png` whenever `validation_detector_mean` improves.
- `train.eval_batch_size` controls how many NES candidates are evaluated per chunk to improve GPU utilization.
- For stable validation trends, use `validation.repeats > 1`, `validation.use_eot: false`, larger `validation.batch_size`, and optional `validation.early_stop_patience`.
- Patch placement is controlled by `train.placement_mode`: `random`, `center`, or `target_box` (target-aware placement near detected class boxes).
- Generator backend can be `sd15_diffusers` (diffusion) or `pixel_patch` (direct pixel optimization, still black-box).

## Vertex AI container

Build and push image:

```bash
docker build -t gcr.io/<PROJECT_ID>/bbps-train:latest .
docker push gcr.io/<PROJECT_ID>/bbps-train:latest
```

Run a Vertex AI custom job (example):

```bash
gcloud ai custom-jobs create \
  --region=<REGION> \
  --display-name=bbps-train \
  --worker-pool-spec=machine-type=n1-standard-8,replica-count=1,accelerator-type=NVIDIA_TESLA_L4,accelerator-count=1,container-image-uri=gcr.io/<PROJECT_ID>/bbps-train:latest \
  --env=CONFIG_PATH=configs/train.yaml
```
