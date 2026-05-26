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
    placement_mode = str(
        cfg["train"].get("placement_mode", "random" if random_location else "center")
    ).lower()
    if placement_mode not in {"random", "center", "target_box"}:
        raise ValueError("train.placement_mode must be one of: random, center, target_box")
    save_every = max(1, int(cfg["run"].get("save_every", 10)))
    save_debug_every = int(cfg["run"].get("save_debug_every", 0))
    token_reg_weight = float(cfg["objective"].get("token_reg_weight", 0.0))
    asr_success_threshold = float(cfg["objective"].get("asr_success_threshold", 0.0))
    metrics_path = run_dir / "metrics.jsonl"
    eval_batch_size = max(1, int(cfg["train"].get("eval_batch_size", 4)))
    fitness_repeats = max(1, int(cfg["train"].get("fitness_repeats", 1)))
    detector_eval_batch_size = max(1, int(cfg["train"].get("detector_eval_batch_size", batch_size)))
    val_cfg = cfg.get("validation", {})
    val_enabled = bool(val_cfg.get("enabled", False))
    val_every = max(1, int(val_cfg.get("every", 5)))
    val_batch_size = max(1, int(val_cfg.get("batch_size", batch_size)))
    val_random_location = bool(val_cfg.get("random_location", False))
    val_repeats = max(1, int(val_cfg.get("repeats", 1)))
    val_use_eot = bool(val_cfg.get("use_eot", False))
    val_early_stop_patience = int(val_cfg.get("early_stop_patience", 0))

    validation_images: torch.Tensor | None = None
    best_val_det: float | None = None
    best_val_step: int | None = None
    val_evals_without_improve = 0
    train_eval_images: torch.Tensor | None = None
    train_eval_boxes: list[tuple[int, int, int, int] | None] | None = None
    val_target_boxes: list[tuple[int, int, int, int] | None] | None = None
    if val_enabled:
        val_rng = random.Random(int(cfg["seed"]) + 1337)
        if len(dataset.paths) >= val_batch_size:
            val_paths = val_rng.sample(dataset.paths, k=val_batch_size)
        else:
            val_paths = val_rng.choices(dataset.paths, k=val_batch_size)
        validation_images = dataset.load_batch(val_paths).to(param_vector.device)
        if placement_mode == "target_box":
            val_target_boxes = detector.target_boxes_batch(validation_images)

    def _score_patch_on_images(
        images: torch.Tensor,
        candidate_patch: torch.Tensor,
        *,
        target_boxes: list[tuple[int, int, int, int] | None] | None,
        repeats: int,
        use_random_location: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        repeat_means: list[torch.Tensor] = []
        repeat_asrs: list[torch.Tensor] = []
        for _ in range(repeats):
            chunk_scores: list[torch.Tensor] = []
            for start in range(0, int(images.shape[0]), detector_eval_batch_size):
                end = min(int(images.shape[0]), start + detector_eval_batch_size)
                image_chunk = images[start:end]
                box_chunk = target_boxes[start:end] if target_boxes is not None else None
                patched = apply_patch_batch(
                    image_chunk,
                    candidate_patch,
                    patch_scale,
                    use_random_location,
                    placement_mode=placement_mode,
                    target_boxes=box_chunk,
                )
                transformed = apply_eot2d_batch(patched, cfg["eot"])
                transformed = apply_eot3d_batch(transformed, cfg["eot3d"])
                chunk_scores.append(detector.score_batch(transformed).to(dtype=torch.float32))

            all_scores = torch.cat(chunk_scores, dim=0)
            repeat_means.append(all_scores.mean())
            repeat_asrs.append((all_scores <= asr_success_threshold).to(dtype=torch.float32).mean())

        return torch.stack(repeat_means).mean(), torch.stack(repeat_asrs).mean()

    def evaluate_vector(candidate_vector: torch.Tensor) -> float:
        if train_eval_images is None:
            raise RuntimeError("Training evaluation batch is not initialized for this step.")
        vector = candidate_vector.to(param_vector.device)
        candidate_params = generator.unflatten_params(vector)
        candidate_patch = generator.render_patch(candidate_params)
        images = train_eval_images.to(candidate_patch.device)
        detector_loss, _ = _score_patch_on_images(
            images,
            candidate_patch,
            target_boxes=train_eval_boxes,
            repeats=fitness_repeats,
            use_random_location=random_location,
        )
        token_reg = generator.regularization(candidate_params)
        total = detector_loss + (token_reg_weight * token_reg)
        return float(total.item())

    def evaluate_batch(candidate_vectors: torch.Tensor) -> torch.Tensor:
        if train_eval_images is None:
            raise RuntimeError("Training evaluation batch is not initialized for this step.")

        losses: list[torch.Tensor] = []
        num = int(candidate_vectors.shape[0])
        start = 0
        chunk_size = eval_batch_size
        while start < num:
            current_chunk_size = min(chunk_size, num - start)
            chunk = candidate_vectors[start : start + current_chunk_size]
            params_batch = [generator.unflatten_params(v.to(param_vector.device)) for v in chunk]
            try:
                patches = generator.render_patch_batch(params_batch)
            except torch.OutOfMemoryError:
                if current_chunk_size <= 1:
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                chunk_size = max(1, current_chunk_size // 2)
                continue
            for idx, params in enumerate(params_batch):
                candidate_patch = patches[idx]
                images = train_eval_images.to(candidate_patch.device)
                detector_loss, _ = _score_patch_on_images(
                    images,
                    candidate_patch,
                    target_boxes=train_eval_boxes,
                    repeats=fitness_repeats,
                    use_random_location=random_location,
                )
                token_reg = generator.regularization(params)
                losses.append(detector_loss + (token_reg_weight * token_reg))
            start += current_chunk_size
        return torch.stack(losses).to(param_vector.device, dtype=torch.float32)

    # Initial evaluation snapshot
    initial_params = generator.unflatten_params(param_vector)
    initial_patch = generator.render_patch(initial_params)
    save_image(initial_patch.detach().cpu(), run_dir / "patch_step_0000.png")

    # If using DE, we need a fixed training dataset to evaluate fitness consistently
    is_de = cfg["optimizer"]["name"] == "de"
    if is_de:
        de_train_size = int(cfg["train"].get("de_train_size", 20))
        print(f"DE optimizer detected. Using a fixed training set of {de_train_size} images.")
        train_eval_images = dataset.sample_batch(de_train_size).to(param_vector.device)
        if placement_mode == "target_box":
            train_eval_boxes = detector.target_boxes_batch(train_eval_images)
        else:
            train_eval_boxes = None

    for step in range(1, steps + 1):
        if not is_de:
            # Keep NES perturbation evaluations on a fixed batch per step to reduce noise.
            train_eval_images = dataset.sample_batch(batch_size).to(param_vector.device)
            if placement_mode == "target_box":
                train_eval_boxes = detector.target_boxes_batch(train_eval_images)
            else:
                train_eval_boxes = None
                
        param_vector, mean_loss = optimizer.step(
            param_vector,
            evaluate_vector,
            evaluate_batch_fn=evaluate_batch,
        )

        current_params = generator.unflatten_params(param_vector)
        current_patch = generator.render_patch(current_params)
        clean = dataset.sample_batch(batch_size).to(current_patch.device)
        clean_boxes: list[tuple[int, int, int, int] | None] | None = None
        if placement_mode == "target_box":
            clean_boxes = detector.target_boxes_batch(clean)
        patched = apply_patch_batch(
            clean,
            current_patch,
            patch_scale,
            random_location,
            placement_mode=placement_mode,
            target_boxes=clean_boxes,
        )
        transformed = apply_eot2d_batch(patched, cfg["eot"])
        transformed = apply_eot3d_batch(transformed, cfg["eot3d"])
        det_scores = detector.score_batch(transformed).to(dtype=torch.float32)
        det_mean = float(det_scores.mean().item())
        det_asr = float((det_scores <= asr_success_threshold).to(dtype=torch.float32).mean().item())
        token_reg = float(generator.regularization(current_params).item())
        total_obj = det_mean + token_reg_weight * token_reg

        val_det_mean: float | None = None
        val_asr_mean: float | None = None
        stop_now = False
        if val_enabled and validation_images is not None and (step % val_every == 0 or step == steps):
            val_repeat_means: list[float] = []
            val_repeat_asrs: list[float] = []
            for _ in range(val_repeats):
                val_chunk_scores: list[torch.Tensor] = []
                for start in range(0, int(validation_images.shape[0]), detector_eval_batch_size):
                    end = min(int(validation_images.shape[0]), start + detector_eval_batch_size)
                    val_image_chunk = validation_images[start:end]
                    val_box_chunk = val_target_boxes[start:end] if val_target_boxes is not None else None
                    val_patched = apply_patch_batch(
                        val_image_chunk,
                        current_patch,
                        patch_scale,
                        val_random_location,
                        placement_mode=placement_mode,
                        target_boxes=val_box_chunk,
                    )
                    if val_use_eot:
                        val_transformed = apply_eot2d_batch(val_patched, cfg["eot"])
                        val_transformed = apply_eot3d_batch(val_transformed, cfg["eot3d"])
                    else:
                        val_transformed = val_patched
                    val_chunk_scores.append(detector.score_batch(val_transformed).to(dtype=torch.float32))
                val_scores = torch.cat(val_chunk_scores, dim=0)
                val_repeat_means.append(float(val_scores.mean().item()))
                val_repeat_asrs.append(
                    float((val_scores <= asr_success_threshold).to(dtype=torch.float32).mean().item())
                )
            val_det_mean = float(sum(val_repeat_means) / len(val_repeat_means))
            val_asr_mean = float(sum(val_repeat_asrs) / len(val_repeat_asrs))

        if val_det_mean is None:
            print(
                f"[step {step:04d}] objective={total_obj:.6f} det={det_mean:.6f} "
                f"asr={det_asr:.3f} token_reg={token_reg:.6f}"
            )
        else:
            print(
                f"[step {step:04d}] objective={total_obj:.6f} det={det_mean:.6f} "
                f"asr={det_asr:.3f} val_det={val_det_mean:.6f} "
                f"val_asr={val_asr_mean:.3f} token_reg={token_reg:.6f}"
            )

        row = {
            "step": step,
            "optimizer_mean_objective": mean_loss,
            "detector_mean": det_mean,
            "detector_asr": det_asr,
            "token_reg": token_reg,
            "total_objective": total_obj,
        }
        if val_det_mean is not None:
            row["validation_detector_mean"] = val_det_mean
            row["validation_asr"] = val_asr_mean
            if best_val_det is None or val_det_mean < best_val_det:
                best_val_det = val_det_mean
                best_val_step = step
                val_evals_without_improve = 0
                save_image(current_patch.detach().cpu(), run_dir / "patch_best_val.png")
                row["best_validation_detector_mean"] = best_val_det
                row["best_validation_step"] = best_val_step
            else:
                val_evals_without_improve += 1
            row["validation_evals_without_improve"] = val_evals_without_improve
            if val_early_stop_patience > 0 and val_evals_without_improve >= val_early_stop_patience:
                row["early_stop_triggered"] = True
                stop_now = True
        _save_metric_row(metrics_path, row)

        if step % save_every == 0 or step == steps or stop_now:
            save_image(current_patch.detach().cpu(), run_dir / f"patch_step_{step:04d}.png")
        if save_debug_every > 0 and (step % save_debug_every == 0 or step == steps or stop_now):
            _save_debug_grid(run_dir, step, clean, patched, transformed)
        if stop_now:
            print(
                f"[early-stop] validation did not improve for {val_evals_without_improve} validation checks. "
                f"Stopping at step {step}."
            )
            break

    final_params = generator.unflatten_params(param_vector)
    final_patch = generator.render_patch(final_params)
    save_image(final_patch.detach().cpu(), run_dir / "patch_final.png")

    if bool(cfg.get("transfer_eval", {}).get("enabled", False)):
        transfer_detector = build_detector(cfg["transfer_eval"]["detector"])
        images = dataset.sample_batch(batch_size).to(final_patch.device)
        transfer_boxes: list[tuple[int, int, int, int] | None] | None = None
        if placement_mode == "target_box":
            transfer_boxes = transfer_detector.target_boxes_batch(images)
        patched = apply_patch_batch(
            images,
            final_patch,
            patch_scale,
            random_location,
            placement_mode=placement_mode,
            target_boxes=transfer_boxes,
        )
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
