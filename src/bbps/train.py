from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from bbps.config import load_config, save_config
from bbps.data import ImageFolderDataset
from bbps.detectors import build_detector
from bbps.eot import apply_eot2d_batch, apply_eot3d_batch
from bbps.generators import build_generator
from bbps.optimizers import build_optimizer
from bbps.patch import apply_patch_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Black-box adversarial patch training")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_metric_row(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _save_debug_grid(run_dir: Path, step: int, clean: torch.Tensor, patched: torch.Tensor, transformed: torch.Tensor) -> None:
    save_image(clean.detach().cpu(), run_dir / f"clean_step_{step:04d}.png")
    save_image(patched.detach().cpu(), run_dir / f"patched_step_{step:04d}.png")
    save_image(transformed.detach().cpu(), run_dir / f"transformed_step_{step:04d}.png")


def run_training(cfg: dict) -> Path:
    set_seed(int(cfg["seed"]))

    dataset = ImageFolderDataset(
        images_dir=str(cfg["data"]["images_dir"]),
        extensions=list(cfg["data"]["extensions"]),
        target_size=int(cfg["data"].get("image_size", cfg["detector"]["imgsz"])),
    )
    detector = build_detector(cfg["detector"])
    generator = build_generator(cfg["generator"])
    optimizer = build_optimizer(cfg["optimizer"])

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg["run"]["output_root"]) / f"run-{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "resolved_config.yaml")

    params = generator.init_params()
    param_vector = generator.flatten_params(params)

    steps = int(cfg["train"]["steps"])
    batch_size = int(cfg["train"]["batch_size"])
    patch_scale = float(cfg["train"]["patch_scale"])
    random_location = bool(cfg["train"]["random_location"])
    save_every = max(1, int(cfg["run"].get("save_every", 10)))
    save_debug_every = int(cfg["run"].get("save_debug_every", 0))
    token_reg_weight = float(cfg["objective"].get("token_reg_weight", 0.0))
    metrics_path = run_dir / "metrics.jsonl"
    val_cfg = cfg.get("validation", {})
    val_enabled = bool(val_cfg.get("enabled", False))
    val_every = max(1, int(val_cfg.get("every", 5)))
    val_batch_size = max(1, int(val_cfg.get("batch_size", batch_size)))
    val_random_location = bool(val_cfg.get("random_location", False))

    validation_images: torch.Tensor | None = None
    best_val_det: float | None = None
    best_val_step: int | None = None
    train_eval_images: torch.Tensor | None = None
    if val_enabled:
        val_rng = random.Random(int(cfg["seed"]) + 1337)
        if len(dataset.paths) >= val_batch_size:
            val_paths = val_rng.sample(dataset.paths, k=val_batch_size)
        else:
            val_paths = val_rng.choices(dataset.paths, k=val_batch_size)
        validation_images = dataset.load_batch(val_paths).to(param_vector.device)

    def evaluate_vector(candidate_vector: torch.Tensor) -> float:
        if train_eval_images is None:
            raise RuntimeError("Training evaluation batch is not initialized for this step.")
        vector = candidate_vector.to(param_vector.device)
        candidate_params = generator.unflatten_params(vector)
        candidate_patch = generator.render_patch(candidate_params)

        images = train_eval_images.to(candidate_patch.device)
        patched = apply_patch_batch(images, candidate_patch, patch_scale, random_location)
        transformed = apply_eot2d_batch(patched, cfg["eot"])
        transformed = apply_eot3d_batch(transformed, cfg["eot3d"])

        detector_loss = detector.score_batch(transformed).mean()
        token_reg = generator.regularization(candidate_params)
        total = detector_loss + (token_reg_weight * token_reg)
        return float(total.item())

    # Initial evaluation snapshot
    initial_params = generator.unflatten_params(param_vector)
    initial_patch = generator.render_patch(initial_params)
    save_image(initial_patch.detach().cpu(), run_dir / "patch_step_0000.png")

    for step in range(1, steps + 1):
        # Keep NES perturbation evaluations on a fixed batch per step to reduce noise.
        train_eval_images = dataset.sample_batch(batch_size).to(param_vector.device)
        param_vector, mean_loss = optimizer.step(param_vector, evaluate_vector)

        current_params = generator.unflatten_params(param_vector)
        current_patch = generator.render_patch(current_params)
        clean = dataset.sample_batch(batch_size).to(current_patch.device)
        patched = apply_patch_batch(clean, current_patch, patch_scale, random_location)
        transformed = apply_eot2d_batch(patched, cfg["eot"])
        transformed = apply_eot3d_batch(transformed, cfg["eot3d"])
        det_mean = float(detector.score_batch(transformed).mean().item())
        token_reg = float(generator.regularization(current_params).item())
        total_obj = det_mean + token_reg_weight * token_reg

        val_det_mean: float | None = None
        if val_enabled and validation_images is not None and (step % val_every == 0 or step == steps):
            val_patched = apply_patch_batch(validation_images, current_patch, patch_scale, val_random_location)
            val_transformed = apply_eot2d_batch(val_patched, cfg["eot"])
            val_transformed = apply_eot3d_batch(val_transformed, cfg["eot3d"])
            val_det_mean = float(detector.score_batch(val_transformed).mean().item())

        if val_det_mean is None:
            print(
                f"[step {step:04d}] objective={total_obj:.6f} det={det_mean:.6f} token_reg={token_reg:.6f}"
            )
        else:
            print(
                f"[step {step:04d}] objective={total_obj:.6f} det={det_mean:.6f} "
                f"val_det={val_det_mean:.6f} token_reg={token_reg:.6f}"
            )

        row = {
            "step": step,
            "optimizer_mean_objective": mean_loss,
            "detector_mean": det_mean,
            "token_reg": token_reg,
            "total_objective": total_obj,
        }
        if val_det_mean is not None:
            row["validation_detector_mean"] = val_det_mean
            if best_val_det is None or val_det_mean < best_val_det:
                best_val_det = val_det_mean
                best_val_step = step
                save_image(current_patch.detach().cpu(), run_dir / "patch_best_val.png")
                row["best_validation_detector_mean"] = best_val_det
                row["best_validation_step"] = best_val_step
        _save_metric_row(metrics_path, row)

        if step % save_every == 0 or step == steps:
            save_image(current_patch.detach().cpu(), run_dir / f"patch_step_{step:04d}.png")
        if save_debug_every > 0 and (step % save_debug_every == 0 or step == steps):
            _save_debug_grid(run_dir, step, clean, patched, transformed)

    final_params = generator.unflatten_params(param_vector)
    final_patch = generator.render_patch(final_params)
    save_image(final_patch.detach().cpu(), run_dir / "patch_final.png")

    if bool(cfg.get("transfer_eval", {}).get("enabled", False)):
        transfer_detector = build_detector(cfg["transfer_eval"]["detector"])
        images = dataset.sample_batch(batch_size).to(final_patch.device)
        patched = apply_patch_batch(images, final_patch, patch_scale, random_location)
        transformed = apply_eot2d_batch(patched, cfg["eot"])
        transfer_mean = float(transfer_detector.score_batch(transformed).mean().item())
        _save_metric_row(metrics_path, {"step": "transfer_eval", "detector_mean": transfer_mean})
        print(f"[transfer] detector_mean={transfer_mean:.6f}")

    return run_dir


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if bool(cfg.get("coevolution", {}).get("enabled", False)):
        from bbps.loops import run_coevolution

        run_dirs = run_coevolution(cfg)
        print("Co-evolution complete. Outputs:")
        for run_dir in run_dirs:
            print(f"- {run_dir}")
    else:
        run_dir = run_training(cfg)
        print(f"Training complete. Outputs saved to: {run_dir}")


if __name__ == "__main__":
    main()
