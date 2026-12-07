"""Content pretraining, SDT teacher forcing, checkpoint/resume, fixed demos."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from ..common.config import atomic_json, fingerprint, resolve_device, seed_everything
from ..data.dataset import (ContentDataset, HandwritingDataset, collate_episodes,
                   fixed_demo_items, load_manifest, seed_worker)
from .sdt_losses import sdt_loss
from ..models.sdt import CompactSDT
from ..common.visualization import generate_demo


def build_model(config: dict) -> CompactSDT:
    return CompactSDT(config["model"], config["encoding"]["max_seq_len"],
                      config["data"]["image_size"], config["encoding"].get("max_points"))


def atomic_checkpoint(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict:
    path = Path(path)
    if path.name == "last.pt" and not path.exists():
        path = path.with_name("latest.pt")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    return checkpoint


def content_snapshot(checkpoint: dict | None, directory: Path) -> dict | None:
    if checkpoint is not None:
        if "content_encoder" in checkpoint:
            return checkpoint
        if "pretraining" in checkpoint:
            return checkpoint["pretraining"]
    legacy = directory / "content_pretrained.pt"
    return load_checkpoint(legacy) if legacy.is_file() else None


def import_legacy_checkpoints(source: Path, output: Path, latest: dict) -> None:
    """Seed the new pair from retained legacy epochs that have a matching loss record."""
    log = source.parent / "metrics.jsonl"
    if not log.is_file():
        return
    losses = {}
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("kind") == "epoch" and math.isfinite(row["loss"]):
                losses[row["epoch"], row["step"]] = row["loss"]
    latest_key = latest["epoch"], latest["global_step"]
    if latest_key not in losses:
        return
    latest["epoch_train_loss"] = losses[latest_key]
    latest["pretraining"] = content_snapshot(latest, source.parent)
    best = latest
    if not (output / "best.pt").exists():
        for (epoch, step), loss in sorted(losses.items(), key=lambda item: item[1]):
            if loss >= latest["epoch_train_loss"]:
                break
            path = source.parent / f"epoch_{epoch:04d}.pt"
            if epoch <= latest["epoch"] and path.is_file():
                candidate = load_checkpoint(path)
                if candidate["global_step"] == step and candidate["config"] == latest["config"]:
                    best = dict(candidate, epoch_train_loss=loss, pretraining=latest["pretraining"])
                    break
        atomic_checkpoint(output / "best.pt", best)
    if not (output / "latest.pt").is_file():
        atomic_checkpoint(output / "latest.pt", latest)


def capture_rng() -> dict:
    numpy_state = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": [numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                      int(numpy_state[3]), float(numpy_state[4])],
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    values = state["numpy"]
    np.random.set_state((values[0], np.asarray(values[1], dtype=np.uint32), *values[2:]))
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def loader_options(config: dict, device: torch.device) -> dict:
    workers = config["data"]["num_workers"]
    return {"num_workers": workers, "pin_memory": bool(config["data"]["pin_memory"] and
            device.type == "cuda"), "worker_init_fn": seed_worker,
            "persistent_workers": False}


def pretrain_content(model: CompactSDT, config: dict, manifest: dict,
                      device: torch.device, initial: dict | None = None) -> None:
    settings = config["training"]
    epochs = settings["content_pretrain_epochs"]
    if epochs <= 0:
        return
    steps = settings.get("content_pretrain_steps_per_epoch")
    if steps is not None and steps < 1:
        raise ValueError("content_pretrain_steps_per_epoch must be positive or null")
    target = settings.get("content_pretrain_target_accuracy", 1.0)
    if not 0 < target <= 1:
        raise ValueError("content_pretrain_target_accuracy must be in (0, 1]")
    cached = settings.get("content_pretrain_cache_images", False)
    print("Indexing canonical glyphs...", flush=True)
    dataset = ContentDataset(config, manifest)
    classifier = nn.Linear(config["model"]["d_model"], len(dataset)).to(device)
    rate = settings.get("content_pretrain_learning_rate", settings["learning_rate"])
    optimizer = torch.optim.Adam(list(model.content_encoder.parameters()) + list(classifier.parameters()),
                                 lr=rate)
    directory = Path(config["output_dir"])
    checkpoint_path = directory / "latest.pt"
    start_epoch, global_step = 1, 0
    previous_accuracy = 0.0
    existing = load_checkpoint(checkpoint_path) if checkpoint_path.exists() else None
    saved = initial or (content_snapshot(existing, directory)
                        if settings.get("content_pretrain_resume", True) else None)
    if saved:
        if saved["characters"] != dataset.codes:
            raise ValueError("Content pretraining character list changed; use a new output_dir")
        model.content_encoder.load_state_dict(saved["content_encoder"])
        if "classifier" in saved and "optimizer" in saved:
            classifier.load_state_dict(saved["classifier"])
            optimizer.load_state_dict(saved["optimizer"])
            start_epoch = saved["epoch"] + 1
            global_step = saved["global_step"]
            previous_accuracy = saved.get("eval_accuracy", 0.0)
            restore_rng(saved["rng"])
            print(f"Resume content pretraining at epoch {start_epoch}, "
                  f"clean accuracy={previous_accuracy:.4f}", flush=True)
        else:
            print("Warm-start legacy content encoder; its classifier/optimizer were not saved, "
                  "so the classification head and pretraining budget restart.", flush=True)
    for group in optimizer.param_groups:
        group["lr"] = rate
    if previous_accuracy >= target:
        print(f"Content pretraining already reached target {target:.4f}; reuse checkpoint.", flush=True)
        return
    if start_epoch > epochs:
        print(f"Content pretraining budget already exhausted at accuracy={previous_accuracy:.4f}; "
              "increase content_pretrain_epochs to continue this stage.", flush=True)
        return
    if existing and "model" in existing:
        raise FileExistsError(f"{checkpoint_path} holds joint training. Use another output_dir for pretraining.")
    if cached:
        print(f"Preloading {len(dataset)} canonical glyphs into CPU memory...", flush=True)
        dataset.preload_images()
    options = loader_options(config, device)
    if cached:
        # In-memory tensor indexing is faster without Windows process startup.
        options.update(num_workers=0, persistent_workers=False)
    batch_size = settings["content_pretrain_batch_size"]
    evaluation = DataLoader(dataset, batch_size=batch_size, shuffle=False, **options)
    batches = steps or math.ceil(len(dataset)/batch_size)
    print(f"Content pretrain: {len(dataset)} classes, chance={1/len(dataset):.6f}, "
          f"up to {epochs*batches} updates, lr={rate:g}, clean target={target:.2%}", flush=True)
    for epoch in range(start_epoch, epochs+1):
        generator = torch.Generator().manual_seed(config["seed"]+100000+epoch)
        sampler = RandomSampler(dataset, replacement=steps is not None,
                                num_samples=steps*batch_size if steps else None,
                                generator=generator)
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                            generator=generator, **options)
        model.train()
        classifier.train()
        total, correct, samples = 0.0, 0, 0
        progress = tqdm(loader, desc=f"Content pretrain {epoch}/{epochs}")
        for images, labels in progress:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            predictions = classifier(model.content_encoder(images))
            loss = nn.functional.cross_entropy(predictions, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite FP32 content pretraining loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.content_encoder.parameters()) + list(classifier.parameters()),
                                    settings["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*len(images)
            correct += int((predictions.argmax(-1) == labels).sum())
            samples += len(images)
            global_step += 1
            if global_step % 20 == 0:
                progress.set_postfix(loss=f"{total/samples:.3f}", accuracy=f"{correct/samples:.3%}")
        model.eval()
        classifier.eval()
        eval_correct, eval_loss = 0, 0.0
        with torch.no_grad():
            for images, labels in evaluation:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                predictions = classifier(model.content_encoder(images))
                eval_loss += float(nn.functional.cross_entropy(predictions, labels, reduction="sum"))
                eval_correct += int((predictions.argmax(-1) == labels).sum())
        previous_accuracy = eval_correct/len(dataset)
        summary = {"epoch": epoch, "global_step": global_step, "train_loss": total/samples,
                   "train_accuracy": correct/samples, "eval_loss": eval_loss/len(dataset),
                   "eval_accuracy": previous_accuracy, "chance_accuracy": 1/len(dataset)}
        print(f"Content pretrain: train_accuracy={correct/samples:.4f}, "
              f"clean_accuracy={previous_accuracy:.4f}, eval_loss={eval_loss/len(dataset):.4f}", flush=True)
        with (directory / "content_pretrain_metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(summary)+"\n")
        atomic_checkpoint(checkpoint_path,
                          {"format_version": 1, "config": config,
                           "content_encoder": model.content_encoder.state_dict(),
                           "classifier": classifier.state_dict(), "optimizer": optimizer.state_dict(),
                           "epoch": epoch, "global_step": global_step, "characters": dataset.codes,
                           "eval_accuracy": previous_accuracy, "rng": capture_rng()})
        if previous_accuracy >= target:
            print("Content pretraining reached clean-glyph target; start joint SDT training.", flush=True)
            break
    if previous_accuracy < target:
        print(f"Content pretraining ended below target ({previous_accuracy:.2%} < {target:.2%}). "
              "Joint training will continue; this is not evidence of a trained content recognizer. "
              "Increase its budget to continue from the saved stage checkpoint.", flush=True)
    del classifier, optimizer


def precision_settings(config: dict, device: torch.device) -> dict:
    """Prefer BF16's exponent range; use GradScaler only for CUDA FP16."""
    enabled = bool(config["training"]["amp"] and device.type == "cuda")
    name = config["training"].get("amp_dtype", "auto")
    if name not in {"auto", "float16", "bfloat16"}:
        raise ValueError("amp_dtype must be auto, float16 or bfloat16")
    if not enabled:
        return {"enabled": False, "dtype": torch.float32, "name": "float32"}
    if name == "auto":
        name = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    if name == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support BF16; use amp_dtype=auto or float16")
    return {"enabled": True, "dtype": getattr(torch, name), "name": name}


def gradient_norm(model: nn.Module) -> torch.Tensor:
    """Inspect the unscaled norm without corrupting gradients before recovery."""
    norms = [parameter.grad.detach().float().norm(2) for parameter in model.parameters()
             if parameter.grad is not None]
    if not norms:
        raise RuntimeError("No gradients were produced")
    return torch.stack(norms).norm(2)


def optimization_step(model: CompactSDT, batch: dict, optimizer: torch.optim.Optimizer,
                      scaler: torch.amp.GradScaler, config: dict, device: torch.device,
                      precision: dict) -> dict:
    """Retry an AMP overflow in FP32. Never update weights with invalid gradients."""
    retry = False
    for attempt in range(2):
        use_amp = precision["enabled"] and attempt == 0
        scaled = use_amp and scaler.is_enabled()
        optimizer.zero_grad(set_to_none=True)
        targets = batch["targets"]
        history, next_points = noised_history(targets, batch["valid"],
                                             config["training"].get("history_jitter", 0.))
        rollout = {}
        if config["training"].get("rollout_steps",0) and config["training"].get("rollout_fraction",0.):
            rollout = dict(clean_targets=targets,rollout_steps=config["training"]["rollout_steps"],
                           rollout_fraction=config["training"]["rollout_fraction"])
            if (config["loss"].get("reconstruction_weight", 0)
                    and config["loss"].get("reconstruction_mode") == "rollout"):
                rollout["return_rollout_window"] = True
        with torch.autocast(device_type=device.type, dtype=precision["dtype"], enabled=use_amp):
            outputs = model(batch["styles"],batch["content"],history,batch["valid"],**rollout)
            loss, metrics = sdt_loss(outputs, outputs.get("recovery_targets",next_points), batch["valid"],
                                     batch["writer_ids"], config["model"], config["loss"],batch.get("state_valid"),
                                     target_ink=batch.get("target_ink"), clean_targets=targets)
        if rollout:
            metrics["rollout_batch_used"] = float("recovery_targets" in outputs)
        finite_loss = bool(torch.isfinite(loss))
        norm = loss.new_tensor(float("nan"))
        if finite_loss:
            if scaled:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            norm = gradient_norm(model)
        if finite_loss and torch.isfinite(norm):
            # Keep strict clipping checks; recovery happens BEFORE clipping.
            nn.utils.clip_grad_norm_(model.parameters(), config["training"]["grad_clip"],
                                     error_if_nonfinite=True)
            if scaled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            if "encoding_quality" in batch:
                names = ("encoding_cleanup_fraction", "encoding_component_walk_fraction",
                         "encoding_collapsed_components_per_sample", "encoding_centerline_recall_1_5px",
                         "encoding_centerline_mean_error_px","encoding_numbered_fraction","encoding_matched_geometry_fraction",
                         "encoding_projected_fraction")
                metrics.update(zip(names, batch["encoding_quality"].float().mean(0).tolist()))
            return {**metrics, "grad_norm": float(norm), "amp_overflow": float(retry),
                    "fp32_retry": float(retry), "amp_scale": float(scaler.get_scale())}
        bad = [name for name, parameter in model.named_parameters()
               if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]
        if not use_amp or not config["training"].get("amp_fallback_to_fp32", True):
            raise FloatingPointError(f"Nonfinite {'AMP' if use_amp else 'FP32'} loss/gradient: "
                                     f"loss={metrics['loss']}, norm={float(norm)}, parameters={bad[:8]}")
        if scaler.is_enabled():
            if not finite_loss:
                scaler.scale(loss)  # initialize lazy scale before an explicit update
            scaler.update(new_scale=max(1.0, scaler.get_scale()/2))
        print(f"AMP {precision['name']} overflow; retry batch in FP32. "
              f"scale={scaler.get_scale():g}, affected={bad[:4]}", flush=True)
        retry = True
    raise RuntimeError("Unreachable precision recovery state")


def noised_history(targets: torch.Tensor, valid: torch.Tensor, scale: float
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Add bounded position error and supervise recovery to the same true next point."""
    if scale <= 0:
        return targets, targets
    points = valid & (targets[..., 4] < .5)
    position = targets[..., :2].cumsum(1)
    perturbation = torch.randn_like(position)*scale
    perturbation = (.65*perturbation + .35*F.pad(perturbation[:, :-1], (0, 0, 1, 0)))
    perturbation = perturbation.clamp(-2*scale, 2*scale)*points[..., None]
    previous = F.pad(perturbation[:, :-1], (0, 0, 1, 0))
    history, expected = targets.clone(), targets.clone()
    history[..., :2] += (perturbation-previous)*points[..., None]
    expected[..., :2] -= previous*points[..., None]
    return history, expected


def learning_rate(config: dict, step: int, total_steps: int) -> float:
    training = config["training"]
    warmup = training["warmup_steps"]
    factor = min(1.0, (step+1)/max(1, warmup))
    if training["scheduler"] == "cosine" and step >= warmup:
        progress = min(1.0, (step-warmup)/max(1, total_steps-warmup))
        minimum = training["min_lr_ratio"]
        factor = minimum + (1-minimum)*0.5*(1+math.cos(math.pi*progress))
    elif training["scheduler"] not in {"constant", "cosine"}:
        raise ValueError("Unknown scheduler")
    return training["learning_rate"] * factor


def train(config: dict, resume: str | Path | None = None) -> Path:
    settings = config["training"]
    loss_settings = config["loss"]
    reconstruction_weight = loss_settings.get("reconstruction_weight", 0.)
    reconstruction_mode = loss_settings.get("reconstruction_mode", "whole")
    if reconstruction_mode not in {"whole", "rollout"}:
        raise ValueError("reconstruction_mode must be whole or rollout")
    if reconstruction_weight and reconstruction_mode == "rollout" and (
            not settings.get("rollout_steps") or not settings.get("rollout_fraction")):
        raise ValueError("Rollout reconstruction requires nonzero rollout_steps and rollout_fraction")
    if reconstruction_weight < 0 or (reconstruction_weight and (
            loss_settings.get("reconstruction_size", 0) < 2
            or loss_settings.get("reconstruction_radius", 0.) <= 0)):
        raise ValueError("Set nonnegative reconstruction_weight, raster size >= 2 and positive radius")
    if settings["epochs"] < 1 or settings["batch_size"] < 1:
        raise ValueError("epochs and batch_size must be positive")
    if config["demo"]["every_epochs"] < 1:
        raise ValueError("Demo interval must be positive")
    if settings["log_every"] < 1 or config["data"]["num_workers"] < 0:
        raise ValueError("Invalid log interval or worker count")
    if settings.get("rollout_steps",0)<0 or not 0.<=settings.get("rollout_fraction",0.)<=1.:
        raise ValueError("Rollout steps must be nonnegative and rollout_fraction must be in [0, 1]")
    decode_limit = min(config["demo"]["max_steps"], config["encoding"]["max_seq_len"])
    if not 0 <= config["demo"]["min_steps"] < decode_limit:
        raise ValueError("demo.min_steps must be smaller than the configured decoding limit")
    if settings["cpu_threads"] > 0:
        torch.set_num_threads(settings["cpu_threads"])
    seed_everything(config["seed"])
    device = resolve_device(settings["device"])
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    latest_path, best_path = output / "latest.pt", output / "best.pt"
    if not resume and ((output / "last.pt").exists() or best_path.exists() or
                       (latest_path.exists() and "model" in load_checkpoint(latest_path))):
        raise FileExistsError(f"Existing run at {output}; use --resume or another output_dir")
    checkpoint = load_checkpoint(resume) if resume else None
    initial_content = None
    if checkpoint and "model" not in checkpoint:
        initial_content, checkpoint = checkpoint, None
    if checkpoint:
        for section in ("model", "encoding", "loss"):
            if fingerprint(config[section]) != fingerprint(checkpoint["config"][section]):
                raise ValueError(f"Cannot resume with changed {section}; start a new run")
        previous_data = checkpoint["config"]["data"]
        if config["data"].get("minimum_component_inversion", 0.) != previous_data.get("minimum_component_inversion", 0.):
            raise ValueError("Cannot resume with changed minimum_component_inversion")
        if config.get("rollout_validation")!=checkpoint["config"].get("rollout_validation"):
            raise ValueError("Cannot resume with changed rollout_validation")
        for key in ("root", "image_size", "train_writer_limit", "test_writer_limit"):
            if config["data"][key] != previous_data[key]:
                raise ValueError(f"Cannot resume with changed data.{key}")
        for key in ("trajectory_source","targets_per_writer","priority_target_characters","stroke_templates","state_supervision"):
            if config["data"].get(key)!=previous_data.get(key):
                raise ValueError(f"Cannot resume with changed data.{key}")
    manifest = load_manifest(config)
    dataset = HandwritingDataset(config, manifest)
    demo_items = fixed_demo_items(config, manifest, output / "fixed_demo.json")
    model = build_model(config).to(device)
    print(f"Device: {device}; parameters: {model.parameter_counts()}; "
          f"writers: {len(dataset.names)}; target images: {len(dataset):,}", flush=True)
    (output / "config.resolved.yaml").write_text(yaml.safe_dump(config, allow_unicode=True,
                                                sort_keys=False), encoding="utf-8")
    atomic_json(output / "model_info.json", model.parameter_counts())
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        if "epoch_train_loss" not in checkpoint:
            import_legacy_checkpoints(Path(resume), output, checkpoint)
    elif settings.get("initialize_from"):
        initial_content = load_checkpoint(settings["initialize_from"])
        initialize_weights(model,config,initial_content)
    else:
        pretrain_content(model, config, manifest, device, initial_content)
    stage_snapshot = content_snapshot(checkpoint or (load_checkpoint(latest_path)
                                      if latest_path.exists() else initial_content), output)
    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}.get(settings["optimizer"])
    if optimizer_class is None:
        raise ValueError("optimizer must be adam or adamw")
    optimizer = optimizer_class(model.parameters(), lr=settings["learning_rate"],
                                weight_decay=settings["weight_decay"])
    precision = precision_settings(config, device)
    scale = settings.get("amp_init_scale", 1024.0)
    if scale <= 0:
        raise ValueError("amp_init_scale must be positive")
    scaler = torch.amp.GradScaler("cuda", init_scale=scale,
                                 enabled=precision["enabled"] and precision["dtype"] == torch.float16)
    print(f"Joint training precision: {precision['name']}; "
          f"GradScaler enabled={scaler.is_enabled()}", flush=True)
    epoch_start, global_step = 1, 0
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        # State loaded on CPU must follow parameters when resuming on CUDA.
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and key != "step":
                    state[key] = value.to(device)
        if scaler.is_enabled() and checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])
        epoch_start = checkpoint["epoch"]+1
        global_step = checkpoint["global_step"]
        restore_rng(checkpoint["rng"])
    steps = settings["steps_per_epoch"]
    if steps is not None and steps < 1:
        raise ValueError("steps_per_epoch must be positive or null")
    batches_per_epoch = steps or math.ceil(len(dataset)/settings["batch_size"])
    total_steps = settings["epochs"]*batches_per_epoch
    log_path = output / "metrics.jsonl"
    best_loss = math.inf
    validator = None
    best_validation = None
    if config.get("rollout_validation"):
        from .sdt_validation import RolloutValidation
        validator = RolloutValidation(config,manifest,device)
        atomic_json(output/"validation_cases.json",validator.rows)
        if best_path.is_file():
            best_validation = tuple(load_checkpoint(best_path)["validation_key"])
    elif best_path.is_file():
        best_loss = load_checkpoint(best_path)["epoch_train_loss"]
    elif checkpoint and "epoch_train_loss" in checkpoint:
        # A checkpoint copied to a fresh directory is the first available candidate.
        best_loss = checkpoint["epoch_train_loss"]
        atomic_checkpoint(best_path, checkpoint)
    with log_path.open("a", encoding="utf-8") as log:
        for epoch in range(epoch_start, settings["epochs"]+1):
            sample_generator = torch.Generator().manual_seed(config["seed"]+epoch)
            sampler = RandomSampler(dataset, replacement=steps is not None,
                                    num_samples=steps*settings["batch_size"] if steps else None,
                                    generator=sample_generator)
            loader = DataLoader(dataset, batch_size=settings["batch_size"], sampler=sampler,
                                collate_fn=collate_episodes, generator=sample_generator,
                                **loader_options(config, device))
            model.train()
            sums, observations = {}, 0
            began = time.perf_counter()
            progress = tqdm(loader, desc=f"Epoch {epoch}/{settings['epochs']}")
            for batch in progress:
                batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
                rate = learning_rate(config, global_step, total_steps)
                for group in optimizer.param_groups:
                    group["lr"] = rate
                metrics = optimization_step(model, batch, optimizer, scaler, config, device, precision)
                global_step += 1
                observations += 1
                for key, value in metrics.items():
                    sums[key] = sums.get(key, 0.0)+value
                if global_step % settings["log_every"] == 0:
                    log.write(json.dumps({"kind": "step", "epoch": epoch, "step": global_step,
                                           "lr": rate, **metrics})+"\n")
                    log.flush()
                    progress.set_postfix(loss=f"{metrics['loss']:.3f}")
            summary = {key: value/observations for key, value in sums.items()}
            summary.update(kind="epoch", epoch=epoch, step=global_step,
                           seconds=time.perf_counter()-began)
            log.write(json.dumps(summary)+"\n")
            log.flush()
            # Save before demos, so an interrupted rendering never loses the epoch.
            payload = {"format_version": 1, "config": config, "model": model.state_dict(),
                       "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                       "epoch": epoch, "global_step": global_step, "rng": capture_rng(),
                       "parameters": model.parameter_counts(), "precision": precision["name"],
                       "pretraining": stage_snapshot, "epoch_train_loss": summary["loss"]}
            if validator is None and summary["loss"] < best_loss:
                atomic_checkpoint(best_path, payload)
                best_loss = summary["loss"]
            atomic_checkpoint(latest_path, payload)
            if validator is not None and (epoch%validator.every==0 or epoch==settings["epochs"]):
                validation = validator.score(model)
                key = (-validation["recognized"],validation["centerline_distance_px"])
                log.write(json.dumps(dict(kind="rollout_validation",epoch=epoch,step=global_step,**validation))+"\n")
                log.flush()
                if best_validation is None or key<best_validation:
                    atomic_checkpoint(best_path,{**payload,"validation_key":key})
                    best_validation = key
                print(f"Free rollout validation at epoch {epoch}: {validation}",flush=True)
            if epoch % config["demo"]["every_epochs"] == 0:
                demo = generate_demo(model,config,manifest,demo_items,epoch,device,target_encoder=dataset.encode_target)
                print(f"Fixed demo: {demo}", flush=True)
            print(f"Epoch {epoch}: {summary}", flush=True)
    return latest_path if latest_path.exists() else Path(resume)


def initialize_weights(model: CompactSDT, config: dict, saved: dict) -> None:
    """Warm-start an optional absolute head from the legacy movement head."""
    previous = saved["config"]
    if config["encoding"]!=previous["encoding"]:
        raise ValueError("Initialization checkpoint uses a different encoding configuration")
    old,new = dict(previous["model"]),dict(config["model"])
    had_absolute = old.pop("absolute_stroke_starts",False)
    has_absolute = new.pop("absolute_stroke_starts",False)
    if old!=new or (had_absolute and not has_absolute):
        raise ValueError("Initialization checkpoint uses a different model configuration")
    weights = dict(saved["model"])
    if has_absolute and not had_absolute:
        # Absolute position and displacement coincide at the first token.
        weights["stroke_start_head.weight"] = weights["pen_head.3.weight"][:-3]
        weights["stroke_start_head.bias"] = weights["pen_head.3.bias"][:-3]
        weights["canvas_position.weight"] = torch.zeros_like(model.canvas_position.weight)
    model.load_state_dict(weights)

