#!/usr/bin/env python3
"""Train the five-class EfficientAT cry-type model for the Raspberry Pi stage."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


LABELS = ["belly_pain", "burping", "discomfort", "hungry", "tired"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


@dataclass(frozen=True)
class Bag:
    bag_id: str
    label: int
    label_name: str
    split: str
    source_name: str
    source_tier: str
    group_id: str
    parent_id: str
    variant_id: str
    weight: float
    rows: tuple[dict[str, str], ...]


def load_bags(root: Path) -> dict[str, list[Bag]]:
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    grouped: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["bag_id"]].append(row)
    output: defaultdict[str, list[Bag]] = defaultdict(list)
    for bag_id, bag_rows in grouped.items():
        first = bag_rows[0]
        values = {
            (
                row["label_index"], row["label"], row["split"], row["source_name"],
                row["source_tier"], row["group_id"], row["parent_id"],
                row["variant_id"], row["bag_weight"],
            )
            for row in bag_rows
        }
        if len(values) != 1:
            raise ValueError(f"Inconsistent metadata in bag {bag_id}")
        output[first["split"]].append(
            Bag(
                bag_id=bag_id,
                label=int(first["label_index"]),
                label_name=first["label"],
                split=first["split"],
                source_name=first["source_name"],
                source_tier=first["source_tier"],
                group_id=first["group_id"],
                parent_id=first["parent_id"],
                variant_id=first["variant_id"],
                weight=float(first["bag_weight"]),
                rows=tuple(sorted(bag_rows, key=lambda row: int(row["view_index"]))),
            )
        )
    for split in ("train", "val", "test"):
        counts = Counter(bag.label_name for bag in output[split])
        if set(counts) != set(LABELS):
            raise ValueError(f"{split} does not contain every class: {counts}")
        print(f"{split}: {len(output[split])} bags {dict(counts)}", flush=True)
    return dict(output)


def crop_with_padding(waveform: np.ndarray, start: int, length: int) -> np.ndarray:
    result = np.zeros(length, dtype=np.float32)
    source_start = max(0, start)
    source_end = min(len(waveform), start + length)
    if source_end > source_start:
        destination = source_start - start
        result[destination : destination + source_end - source_start] = waveform[
            source_start:source_end
        ]
    return result


class TypeBagDataset(Dataset[dict[str, Any]]):
    def __init__(self, root: Path, bags: list[Bag], config: dict[str, Any], training: bool):
        self.root = root
        self.bags = bags
        self.training = training
        self.rate = int(config["instances"]["source_sample_rate_hz"])
        self.instance_samples = round(float(config["instances"]["duration_s"]) * self.rate)
        self.hop_samples = round(float(config["instances"]["hop_s"]) * self.rate)
        self.max_instances = int(config["instances"]["max_instances_per_bag"])
        self.augmentation = config["augmentation"]
        self.background_paths: list[Path] = []
        background_probability = float(
            self.augmentation.get("background_mix_probability", 0.0)
        )
        if self.training and background_probability > 0.0:
            relative_manifest = self.augmentation.get("background_manifest")
            if not relative_manifest:
                raise ValueError(
                    "background_manifest is required when background mixing is enabled"
                )
            manifest_path = self.root / str(relative_manifest)
            with manifest_path.open(newline="", encoding="utf-8") as handle:
                background_rows = list(csv.DictReader(handle))
            self.background_paths = [
                self.root / row["audio_path"] for row in background_rows
            ]
            missing = [path for path in self.background_paths if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} background files; first={missing[0]}"
                )
            if not self.background_paths:
                raise ValueError(f"Background manifest is empty: {manifest_path}")
            print(
                f"Loaded {len(self.background_paths)} train-only background files "
                f"from {manifest_path}",
                flush=True,
            )

    def __len__(self) -> int:
        return len(self.bags)

    def _read(self, relative: str) -> np.ndarray:
        audio, rate = sf.read(self.root / relative, dtype="float32", always_2d=False)
        if rate != self.rate or audio.ndim != 1:
            raise ValueError(f"Invalid prepared audio {relative}: {audio.shape}, {rate}")
        return audio

    def _instances(self, bag: Bag) -> list[np.ndarray]:
        instances: list[np.ndarray] = []
        for row in bag.rows:
            waveform = self._read(row["audio_path"])
            valid = max(1, round(float(row["valid_duration_s"]) * self.rate))
            padding = max(0, (len(waveform) - valid) // 2)
            last = max(padding, padding + valid - self.instance_samples)
            starts = list(range(padding, last + 1, self.hop_samples))
            if not starts or starts[-1] != last:
                starts.append(last)
            instances.extend(
                crop_with_padding(waveform, start, self.instance_samples)
                for start in starts
            )
        if len(instances) > self.max_instances:
            if self.training:
                indices = sorted(
                    np.random.choice(len(instances), self.max_instances, replace=False).tolist()
                )
            else:
                indices = np.linspace(0, len(instances) - 1, self.max_instances).round().astype(int)
            instances = [instances[int(index)] for index in indices]
        return instances

    @staticmethod
    def _shift(waveform: np.ndarray, samples: int) -> np.ndarray:
        output = np.zeros_like(waveform)
        if samples > 0:
            output[samples:] = waveform[:-samples]
        elif samples < 0:
            output[:samples] = waveform[-samples:]
        else:
            output[:] = waveform
        return output

    def _background_segment(self) -> np.ndarray:
        path = self.background_paths[np.random.randint(0, len(self.background_paths))]
        audio, rate = sf.read(path, dtype="float32", always_2d=False)
        if rate != self.rate or audio.ndim != 1 or audio.size == 0:
            raise ValueError(
                f"Invalid prepared background {path}: shape={audio.shape}, rate={rate}"
            )
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        audio = audio - float(np.mean(audio))
        if len(audio) >= self.instance_samples:
            start = np.random.randint(0, len(audio) - self.instance_samples + 1)
            return audio[start : start + self.instance_samples].copy()
        repetitions = math.ceil(self.instance_samples / len(audio))
        return np.tile(audio, repetitions)[: self.instance_samples].copy()

    def _mix_background(self, waveform: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
        if not self.background_paths:
            return waveform
        if np.random.random() >= float(cfg.get("background_mix_probability", 0.0)):
            return waveform
        background = self._background_segment()
        signal_rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
        background_rms = float(
            np.sqrt(np.mean(np.square(background, dtype=np.float64)))
        )
        if signal_rms <= 1e-7 or background_rms <= 1e-7:
            return waveform
        snr_db = np.random.uniform(
            float(cfg["background_snr_db_min"]),
            float(cfg["background_snr_db_max"]),
        )
        target_background_rms = signal_rms / (10.0 ** (snr_db / 20.0))
        return waveform + background * (target_background_rms / background_rms)

    def _augment(self, waveform: np.ndarray) -> np.ndarray:
        if not self.training or not self.augmentation["enabled"]:
            return waveform
        cfg = self.augmentation
        if np.random.random() < float(cfg["speed_probability"]):
            factor = np.random.uniform(float(cfg["speed_min"]), float(cfg["speed_max"]))
            source = np.arange(len(waveform), dtype=np.float32)
            destination = np.arange(0, len(waveform), factor, dtype=np.float32)
            stretched = np.interp(destination, source, waveform).astype(np.float32)
            waveform = crop_with_padding(
                stretched,
                (len(stretched) - self.instance_samples) // 2,
                self.instance_samples,
            )
        maximum_shift = round(float(cfg["time_shift_s"]) * self.rate)
        if maximum_shift:
            waveform = self._shift(waveform, np.random.randint(-maximum_shift, maximum_shift + 1))
        gain_db = np.random.uniform(-float(cfg["gain_db"]), float(cfg["gain_db"]))
        waveform = waveform * (10.0 ** (gain_db / 20.0))
        waveform = self._mix_background(waveform, cfg)
        if np.random.random() < float(cfg["noise_probability"]):
            rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
            if rms > 1e-7:
                snr = np.random.uniform(float(cfg["snr_db_min"]), float(cfg["snr_db_max"]))
                noise_rms = rms / (10.0 ** (snr / 20.0))
                waveform += np.random.normal(0.0, noise_rms, waveform.shape).astype(np.float32)
        if np.random.random() < float(cfg["polarity_probability"]):
            waveform = -waveform
        return np.clip(waveform, -1.0, 1.0).astype(np.float32, copy=False)

    def __getitem__(self, index: int) -> dict[str, Any]:
        bag = self.bags[index]
        instances = [self._augment(value.copy()) for value in self._instances(bag)]
        return {
            "waveforms": torch.from_numpy(np.stack(instances)),
            "label": bag.label,
            "weight": bag.weight,
            "bag": bag,
        }


def collate_bags(items: list[dict[str, Any]]) -> dict[str, Any]:
    maximum = max(item["waveforms"].shape[0] for item in items)
    samples = items[0]["waveforms"].shape[1]
    waveforms = torch.zeros(len(items), maximum, samples)
    mask = torch.zeros(len(items), maximum, dtype=torch.bool)
    for index, item in enumerate(items):
        count = item["waveforms"].shape[0]
        waveforms[index, :count] = item["waveforms"]
        mask[index, :count] = True
    return {
        "waveforms": waveforms,
        "mask": mask,
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
        "weights": torch.tensor([item["weight"] for item in items], dtype=torch.float32),
        "bags": [item["bag"] for item in items],
    }


class CompatibleMelSTFT(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        model = config["model"]
        self.source_rate = int(config["instances"]["source_sample_rate_hz"])
        self.rate = int(model["sample_rate_hz"])
        self.win_length = int(model["window_length_samples"])
        self.hop_length = int(model["hop_length_samples"])
        self.n_fft = int(model["fft_length"])
        self.time_mask = int(config["augmentation"]["time_mask_frames"])
        self.frequency_mask = int(config["augmentation"]["frequency_mask_bins"])
        self.augment_enabled = bool(config["augmentation"]["enabled"])
        self.register_buffer("window", torch.hann_window(self.win_length, periodic=False), persistent=False)
        self.register_buffer(
            "preemphasis", torch.tensor([[[-0.97, 1.0]]], dtype=torch.float32), persistent=False
        )
        mel_basis, _ = torchaudio.compliance.kaldi.get_mel_banks(
            int(model["num_mel_bins"]), self.n_fft, self.rate,
            float(model["mel_min_hz"]), float(model["mel_max_hz"]),
            vtln_low=100.0, vtln_high=-500.0, vtln_warp_factor=1.0,
        )
        self.register_buffer("mel_basis", F.pad(mel_basis, (0, 1)), persistent=True)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=waveforms.device.type, enabled=False):
            values = waveforms.float()
            if self.source_rate != self.rate:
                values = torchaudio.functional.resample(values, self.source_rate, self.rate)
            values = F.conv1d(values.unsqueeze(1), self.preemphasis).squeeze(1)
            spectrum = torch.stft(
                values, self.n_fft, hop_length=self.hop_length,
                win_length=self.win_length, center=True, normalized=False,
                window=self.window, return_complex=True,
            )
            mel = torch.matmul(self.mel_basis, spectrum.abs().square())
            mel = torch.log(mel + 1e-5)
            if self.training and self.augment_enabled:
                if self.frequency_mask:
                    mel = torchaudio.functional.mask_along_axis(
                        mel,
                        mask_param=self.frequency_mask,
                        mask_value=0.0,
                        axis=1,
                    )
                if self.time_mask:
                    mel = torchaudio.functional.mask_along_axis(
                        mel,
                        mask_param=self.time_mask,
                        mask_value=0.0,
                        axis=2,
                    )
            return (mel + 4.5) / 5.0


def efficientat_width(name: str) -> float:
    widths = {"mn01": 0.1, "mn02": 0.2, "mn04": 0.4, "mn05": 0.5, "mn10": 1.0}
    if name[:4] not in widths:
        raise ValueError(f"Unsupported EfficientAT backbone {name}")
    return widths[name[:4]]


def load_backbone(root: Path, config: dict[str, Any]) -> nn.Module:
    root_text = str(root.resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    previous = Path.cwd()
    name = str(config["model"]["backbone"])
    try:
        os.chdir(root)
        from models.mn.model import get_model  # type: ignore[import-not-found]
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            backbone = get_model(
                num_classes=len(LABELS), pretrained_name=name,
                width_mult=efficientat_width(name), head_type="mlp",
                input_dim_f=int(config["model"]["num_mel_bins"]),
                input_dim_t=200, se_dims="c",
            )
        if "Dropping last layer." not in captured.getvalue():
            raise RuntimeError("EfficientAT did not replace its AudioSet classifier")
    finally:
        os.chdir(previous)
    weights = root / "resources" / config["model"]["pretrained_weight_file"]
    actual = sha256(weights)
    expected = config["model"]["pretrained_weight_sha256"]
    if actual != expected:
        raise RuntimeError(f"Pretrained weight hash mismatch: {actual} != {expected}")
    backbone.classifier[4].p = float(config["model"]["dropout"])
    print(f"Loaded {name} AudioSet weights and initialized five outputs: {actual}", flush=True)
    return backbone


class TypeClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, frontend: CompatibleMelSTFT, forward_batch: int, tau: float):
        super().__init__()
        self.backbone = backbone
        self.frontend = frontend
        self.forward_batch = forward_batch
        self.tau = tau

    def forward(self, waveforms: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = waveforms[mask]
        spectrograms = self.frontend(flat).unsqueeze(1)
        chunks = []
        for values in spectrograms.split(self.forward_batch):
            logits, _ = self.backbone(values)
            chunks.append(logits)
        instance_logits = torch.cat(chunks)
        padded = torch.full(
            (*mask.shape, len(LABELS)), -torch.inf,
            dtype=instance_logits.dtype, device=instance_logits.device,
        )
        padded[mask] = instance_logits
        count = mask.sum(dim=1).clamp_min(1).to(instance_logits.dtype)
        bag_logits = self.tau * (
            torch.logsumexp(padded / self.tau, dim=1) - torch.log(count).unsqueeze(1)
        )
        return bag_logits, instance_logits


def configure_trainable(model: TypeClassifier, fine_tuning: bool, blocks: int) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    for parameter in model.backbone.classifier.parameters():
        parameter.requires_grad = True
    if fine_tuning:
        for block in list(model.backbone.features.children())[-blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True


def frozen_batchnorm_eval(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and not any(
            parameter.requires_grad for parameter in module.parameters()
        ):
            module.eval()


def optimizer_for(model: TypeClassifier, config: dict[str, Any], fine_tuning: bool) -> torch.optim.Optimizer:
    training = config["training"]
    classifier_ids = {id(parameter) for parameter in model.backbone.classifier.parameters()}
    head = [p for p in model.parameters() if p.requires_grad and id(p) in classifier_ids]
    groups: list[dict[str, Any]] = [{"params": head, "lr": float(training["learning_rate_head"])}]
    if fine_tuning:
        features = [p for p in model.parameters() if p.requires_grad and id(p) not in classifier_ids]
        groups.append({"params": features, "lr": float(training["learning_rate_finetune"])})
    return torch.optim.AdamW(groups, weight_decay=float(training["weight_decay"]))


def sampling_weights(bags: list[Bag]) -> torch.Tensor:
    class_counts = Counter(bag.label for bag in bags)
    source_counts = Counter((bag.label, bag.source_name) for bag in bags)
    values = []
    for bag in bags:
        class_factor = len(bags) / (len(LABELS) * class_counts[bag.label])
        # A square-root correction increases corpus diversity without allowing a
        # one-file source (the Mendeley tired example) to receive the same total
        # probability mass as hundreds of independent DBL clips.
        source_factor = math.sqrt(
            class_counts[bag.label]
            / source_counts[(bag.label, bag.source_name)]
        )
        values.append(class_factor * source_factor)
    return torch.tensor(values, dtype=torch.double)


def make_loader(root: Path, bags: list[Bag], config: dict[str, Any], training: bool, seed: int) -> DataLoader:
    dataset = TypeBagDataset(root, bags, config, training)
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    shuffle = training
    if training:
        sampler = WeightedRandomSampler(
            sampling_weights(bags), int(config["training"]["samples_per_epoch"]),
            replacement=True, generator=generator,
        )
        shuffle = False
    return DataLoader(
        dataset, batch_size=int(config["training"]["batch_size"]),
        sampler=sampler, shuffle=shuffle,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=torch.cuda.is_available(), collate_fn=collate_bags,
        worker_init_fn=seed_worker, generator=generator, persistent_workers=False,
    )


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        **batch,
        "waveforms": batch["waveforms"].to(device, non_blocking=True),
        "mask": batch["mask"].to(device, non_blocking=True),
        "labels": batch["labels"].to(device, non_blocking=True),
        "weights": batch["weights"].to(device, non_blocking=True),
    }


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=range(len(LABELS))).tolist(),
        "classification_report": classification_report(
            labels, predictions, labels=range(len(LABELS)), target_names=LABELS,
            output_dict=True, zero_division=0,
        ),
    }


def evaluation_variant_subset(
    frame: pd.DataFrame,
    config: dict[str, Any],
    key: str,
) -> pd.DataFrame:
    variant = str(config.get("evaluation", {}).get(key, "")).strip()
    if not variant:
        return frame
    subset = frame[frame["variant_id"] == variant].reset_index(drop=True)
    if subset.empty:
        raise ValueError(f"No rows match evaluation {key}={variant!r}")
    missing = set(LABELS) - set(subset["label_name"])
    if missing:
        raise ValueError(
            f"Evaluation {key}={variant!r} is missing classes: {sorted(missing)}"
        )
    return subset


@torch.no_grad()
def predict(model: TypeClassifier, loader: DataLoader, device: torch.device, label: str) -> pd.DataFrame:
    model.eval()
    records: list[dict[str, Any]] = []
    started = time.time()
    for batch_index, raw in enumerate(loader, start=1):
        batch = move_batch(raw, device)
        logits, _ = model(batch["waveforms"], batch["mask"])
        values = logits.cpu().numpy()
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        for bag, row_logits, row_probs, instances in zip(
            raw["bags"], values, probs, raw["mask"].sum(dim=1).numpy()
        ):
            record: dict[str, Any] = {
                "bag_id": bag.bag_id, "label": bag.label,
                "label_name": bag.label_name, "split": bag.split,
                "source_name": bag.source_name, "source_tier": bag.source_tier,
                "group_id": bag.group_id, "parent_id": bag.parent_id,
                "variant_id": bag.variant_id, "instances": int(instances),
            }
            for index, name in enumerate(LABELS):
                record[f"logit_{name}"] = float(row_logits[index])
                record[f"prob_{name}"] = float(row_probs[index])
            records.append(record)
        if batch_index % 25 == 0 or batch_index == len(loader):
            print(f"{label}: {batch_index}/{len(loader)} batches, {time.time()-started:.1f}s", flush=True)
    return pd.DataFrame(records)


def frame_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    logits = frame[[f"logit_{label}" for label in LABELS]].to_numpy(np.float64)
    labels = frame["label"].to_numpy(np.int64)
    return labels, logits


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def fit_temperature(validation: pd.DataFrame) -> float:
    labels, logits = frame_arrays(validation)
    candidates = np.geomspace(0.25, 5.0, 300)
    losses = []
    for temperature in candidates:
        probabilities = softmax(logits / temperature)
        losses.append(-np.log(probabilities[np.arange(len(labels)), labels] + 1e-12).mean())
    return float(candidates[int(np.argmin(losses))])


def calibrated_probabilities(frame: pd.DataFrame, temperature: float) -> np.ndarray:
    _, logits = frame_arrays(frame)
    return softmax(logits / temperature)


def select_abstention(validation: pd.DataFrame, temperature: float, target_accuracy: float) -> float:
    labels, _ = frame_arrays(validation)
    probabilities = calibrated_probabilities(validation, temperature)
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    candidates = np.unique(np.concatenate(([0.0], confidence, [1.0])))
    eligible = []
    for threshold in candidates:
        accepted = confidence >= threshold
        if accepted.sum() and float((predictions[accepted] == labels[accepted]).mean()) >= target_accuracy:
            eligible.append((float(accepted.mean()), float(threshold)))
    return max(eligible)[1] if eligible else 1.0


def selective_metrics(frame: pd.DataFrame, temperature: float, threshold: float) -> dict[str, Any]:
    labels, _ = frame_arrays(frame)
    probabilities = calibrated_probabilities(frame, temperature)
    predictions = probabilities.argmax(axis=1)
    accepted = probabilities.max(axis=1) >= threshold
    return {
        "coverage": float(accepted.mean()),
        "accepted": int(accepted.sum()),
        "total": len(labels),
        "selective_accuracy": float((predictions[accepted] == labels[accepted]).mean()) if accepted.any() else None,
        "selective_macro_f1": float(f1_score(labels[accepted], predictions[accepted], average="macro", zero_division=0)) if accepted.any() else None,
    }


def training_epoch(model: TypeClassifier, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, config: dict[str, Any], epoch: int) -> dict[str, float]:
    model.train()
    frozen_batchnorm_eval(model)
    losses = 0.0
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    started = time.time()
    for batch_index, raw in enumerate(loader, start=1):
        batch = move_batch(raw, device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(batch["waveforms"], batch["mask"])
        per_item = F.cross_entropy(
            logits, batch["labels"], reduction="none",
            label_smoothing=float(config["training"]["label_smoothing"]),
        )
        weights = batch["weights"] / batch["weights"].mean().clamp_min(1e-6)
        loss = (per_item * weights).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}, batch {batch_index}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            float(config["training"]["gradient_clip_norm"]),
        )
        optimizer.step()
        loss_value = float(loss.detach())
        losses += loss_value * len(raw["bags"])
        labels.append(raw["labels"].numpy())
        probabilities.append(torch.softmax(logits.detach(), dim=1).cpu().numpy())
        if batch_index % int(config["training"]["log_every_batches"]) == 0 or batch_index == len(loader):
            print(
                f"epoch {epoch:02d} batch {batch_index:04d}/{len(loader):04d} "
                f"loss={loss_value:.4f} elapsed={time.time()-started:.1f}s",
                flush=True,
            )
    result = metrics(np.concatenate(labels), np.concatenate(probabilities))
    return {"loss": losses / len(loader.sampler), "accuracy": result["accuracy"], "macro_f1": result["macro_f1"]}


def save_checkpoint(path: Path, model: TypeClassifier, optimizer: torch.optim.Optimizer, scheduler: Any, epoch: int, best: float, stale: int, stage: str, history: list[dict[str, Any]], manifest_hash: str, config_hash: str) -> None:
    payload = {
        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(), "epoch": epoch,
        "best_metric": best, "epochs_without_improvement": stale,
        "stage": stage, "history": history,
        "manifest_sha256": manifest_hash, "config_sha256": config_hash,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def export_onnx(model: TypeClassifier, output: Path, config: dict[str, Any], device: torch.device) -> dict[str, Any]:
    class InstanceModel(nn.Module):
        def __init__(self, classifier: TypeClassifier):
            super().__init__()
            self.backbone = classifier.backbone
        def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
            logits, _ = self.backbone(spectrogram)
            # EfficientAT may retain a leading singleton ensemble axis. A
            # Python rank/shape branch is folded away by the legacy exporter
            # when traced with a one-item dummy and then fails for dynamic
            # batches. Reshape from the dynamic input batch dimension instead.
            return logits.reshape(spectrogram.shape[0], len(LABELS))
    wrapper = InstanceModel(model).eval().to(device)
    samples = round(float(config["instances"]["duration_s"]) * int(config["instances"]["source_sample_rate_hz"]))
    dummy = model.frontend(torch.zeros(1, samples, device=device)).unsqueeze(1)
    torch.onnx.export(
        wrapper, dummy, output, input_names=["mel_spectrogram"], output_names=["type_logits"],
        dynamic_axes={"mel_spectrogram": {0: "batch"}, "type_logits": {0: "batch"}},
        opset_version=int(config["export"]["onnx_opset"]), do_constant_folding=True, dynamo=False,
    )
    result: dict[str, Any] = {
        "path": str(output),
        "sha256": sha256(output),
        "input_shape": list(dummy.shape),
    }
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
        errors = []
        shapes: dict[str, list[int]] = {}
        for batch_size in (1, 4, 10):
            batch = dummy.repeat(batch_size, 1, 1, 1)
            with torch.no_grad():
                expected = wrapper(batch).cpu().numpy()
            actual = session.run(
                None,
                {"mel_spectrogram": batch.cpu().numpy()},
            )[0]
            if actual.shape != (batch_size, len(LABELS)):
                raise RuntimeError(
                    f"Unexpected ONNX output for batch {batch_size}: {actual.shape}"
                )
            errors.append(float(np.max(np.abs(expected - actual))))
            shapes[str(batch_size)] = list(actual.shape)
        error = max(errors)
        result.update(
            {
                "validated_output_shapes": shapes,
                "maximum_absolute_error": error,
                "passed": error <= 1e-5,
            }
        )
        if not result["passed"]:
            raise RuntimeError(f"ONNX parity failed: {error}")
    except ImportError:
        result.update({"maximum_absolute_error": None, "passed": None})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--efficientat-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    set_seeds(int(config["seed"]))
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_hash = sha256(args.dataset_root / "manifest.csv")
    config_hash = sha256(args.config)
    bags = load_bags(args.dataset_root)
    loaders = {
        split: make_loader(args.dataset_root, split_bags, config, split == "train", int(config["seed"]) + index)
        for index, (split, split_bags) in enumerate(bags.items())
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    model = TypeClassifier(
        load_backbone(args.efficientat_root, config), CompatibleMelSTFT(config),
        int(config["training"]["instance_forward_batch_size"]),
        float(config["instances"]["pooling_temperature"]),
    ).to(device)

    warmup = int(config["training"]["head_warmup_epochs"])
    total_epochs = int(config["training"]["epochs"])
    checkpoint = args.output_root / "last_checkpoint.pt"
    start_epoch, best, stale, history = 1, -math.inf, 0, []
    resume = torch.load(checkpoint, map_location=device, weights_only=False) if checkpoint.is_file() else None
    if resume:
        if resume["manifest_sha256"] != manifest_hash or resume["config_sha256"] != config_hash:
            raise RuntimeError("Checkpoint does not match the current dataset/config")
        start_epoch = int(resume["epoch"]) + 1
        best, stale, history = float(resume["best_metric"]), int(resume["epochs_without_improvement"]), list(resume["history"])
        model.load_state_dict(resume["model_state"])
        print(f"Resuming after epoch {resume['epoch']}", flush=True)

    fine_tuning = start_epoch > warmup
    patience = int(config["training"]["early_stopping_patience"])
    if resume and fine_tuning and stale >= patience:
        print(
            "The saved checkpoint already satisfied early stopping; skipping "
            "additional training and rebuilding final evaluation/export artifacts.",
            flush=True,
        )
        start_epoch = total_epochs + 1
    configure_trainable(model, fine_tuning, int(config["training"]["unfreeze_last_feature_blocks"]))
    optimizer = optimizer_for(model, config, fine_tuning)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=int(config["training"]["reduce_lr_patience"]),
        factor=0.5, min_lr=float(config["training"]["minimum_learning_rate"]),
    )
    if resume and resume["stage"] == ("finetune" if fine_tuning else "head"):
        optimizer.load_state_dict(resume["optimizer_state"])
        scheduler.load_state_dict(resume["scheduler_state"])

    for epoch in range(start_epoch, total_epochs + 1):
        should_finetune = epoch > warmup
        if should_finetune != fine_tuning:
            fine_tuning = should_finetune
            configure_trainable(model, True, int(config["training"]["unfreeze_last_feature_blocks"]))
            optimizer = optimizer_for(model, config, True)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", patience=int(config["training"]["reduce_lr_patience"]),
                factor=0.5, min_lr=float(config["training"]["minimum_learning_rate"]),
            )
            print("Unfroze the final EfficientAT feature blocks.", flush=True)
        train_result = training_epoch(model, loaders["train"], optimizer, device, config, epoch)
        validation = predict(model, loaders["val"], device, f"validation epoch {epoch}")
        selection_validation = evaluation_variant_subset(
            validation, config, "selection_variant"
        )
        val_labels, val_logits = frame_arrays(selection_validation)
        val_result = metrics(val_labels, softmax(val_logits))
        scheduler.step(val_result["macro_f1"])
        row = {
            "epoch": epoch, "stage": "finetune" if fine_tuning else "head",
            "train_loss": train_result["loss"], "train_accuracy": train_result["accuracy"],
            "train_macro_f1": train_result["macro_f1"],
            "val_accuracy": val_result["accuracy"], "val_macro_f1": val_result["macro_f1"],
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        improved = val_result["macro_f1"] > best + float(config["training"]["minimum_delta"])
        if improved:
            best, stale = float(val_result["macro_f1"]), 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_macro_f1": best}, args.output_root / "best_model.pt")
        else:
            stale += 1
        save_checkpoint(
            checkpoint, model, optimizer, scheduler, epoch, best, stale,
            "finetune" if fine_tuning else "head", history, manifest_hash, config_hash,
        )
        pd.DataFrame(history).to_csv(args.output_root / "training_log.csv", index=False)
        if fine_tuning and stale >= patience:
            print(f"Early stopping after {stale} epochs without improvement", flush=True)
            break

    best_payload = torch.load(args.output_root / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_payload["model_state"])
    validation = predict(model, loaders["val"], device, "final validation")
    test = predict(model, loaders["test"], device, "sealed test")
    validation.to_csv(args.output_root / "validation_predictions.csv", index=False)
    test.to_csv(args.output_root / "test_predictions.csv", index=False)
    calibration_validation = evaluation_variant_subset(
        validation, config, "calibration_variant"
    )
    temperature = fit_temperature(calibration_validation)
    abstention = select_abstention(
        calibration_validation,
        temperature,
        float(config["evaluation"]["target_selective_accuracy"]),
    )
    val_labels, _ = frame_arrays(validation)
    test_labels, _ = frame_arrays(test)
    evaluation = {
        "best_epoch": int(best_payload["epoch"]),
        "best_validation_macro_f1": float(best_payload["val_macro_f1"]),
        "selection_variant": str(
            config.get("evaluation", {}).get("selection_variant", "")
        ) or None,
        "calibration_variant": str(
            config.get("evaluation", {}).get("calibration_variant", "")
        ) or None,
        "calibration_rows": len(calibration_validation),
        "temperature": temperature,
        "abstention_threshold": abstention,
        "validation": metrics(val_labels, calibrated_probabilities(validation, temperature)),
        "test": metrics(test_labels, calibrated_probabilities(test, temperature)),
        "validation_selective": selective_metrics(validation, temperature, abstention),
        "test_selective": selective_metrics(test, temperature, abstention),
    }
    for source, subset in test.groupby("source_name"):
        subset_labels, _ = frame_arrays(subset)
        evaluation.setdefault("test_by_source", {})[source] = metrics(
            subset_labels, calibrated_probabilities(subset, temperature)
        )
    for split_name, frame in (("validation", validation), ("test", test)):
        for variant, subset in frame.groupby("variant_id"):
            subset_labels, _ = frame_arrays(subset)
            result = metrics(
                subset_labels, calibrated_probabilities(subset, temperature)
            )
            result["selective"] = selective_metrics(
                subset, temperature, abstention
            )
            evaluation.setdefault(f"{split_name}_by_variant", {})[variant] = result
    onnx_path = args.output_root / config["export"]["instance_onnx_name"]
    evaluation["onnx"] = export_onnx(model, onnx_path, config, device)
    (args.output_root / "label_map.json").write_text(
        json.dumps({"labels": LABELS, "temperature": temperature, "abstention_threshold": abstention}, indent=2) + "\n"
    )
    (args.output_root / "evaluation.json").write_text(json.dumps(evaluation, indent=2, sort_keys=True) + "\n")
    print(json.dumps(evaluation, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
