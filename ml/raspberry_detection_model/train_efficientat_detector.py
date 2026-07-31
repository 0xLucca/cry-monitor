#!/usr/bin/env python3
"""Train and evaluate the Raspberry Pi EfficientAT cry detector.

The detector receives five-second bags. Strongly annotated source windows produce
one centred two-second instance. Weak Donate-a-Cry bags produce overlapping
two-second instances and use linear-softmax multiple-instance pooling.
"""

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
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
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
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

EPSILON = 1e-7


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
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@dataclass(frozen=True)
class Bag:
    bag_id: str
    label: int
    split: str
    annotation_type: str
    source_name: str
    domain: str
    group_id: str
    parent_id: str
    sample_weight: float
    rows: tuple[dict[str, str], ...]


def load_bags(dataset_root: Path) -> dict[str, list[Bag]]:
    manifest_path = dataset_root / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("The dataset manifest is empty")

    grouped: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["bag_id"]].append(row)

    by_split: defaultdict[str, list[Bag]] = defaultdict(list)
    for bag_id, bag_rows in grouped.items():
        first = bag_rows[0]
        consistent = {
            (
                row["label"],
                row["split"],
                row["annotation_type"],
                row["source_name"],
                row["domain"],
                row["group_id"],
                row["parent_id"],
            )
            for row in bag_rows
        }
        if len(consistent) != 1:
            raise ValueError(f"Bag {bag_id} contains inconsistent metadata")
        split = first["split"]
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Bag {bag_id} has invalid split {split!r}")
        if split != "train" and first["evaluation_eligible"] not in {"1", "True"}:
            continue
        weight = sum(float(row["sample_weight"]) for row in bag_rows)
        by_split[split].append(
            Bag(
                bag_id=bag_id,
                label=int(first["label"]),
                split=split,
                annotation_type=first["annotation_type"],
                source_name=first["source_name"],
                domain=first["domain"],
                group_id=first["group_id"],
                parent_id=first["parent_id"],
                sample_weight=weight,
                rows=tuple(sorted(bag_rows, key=lambda row: int(row["view_index"]))),
            )
        )

    for split in ("train", "val", "test"):
        bags = by_split[split]
        if not bags or {bag.label for bag in bags} != {0, 1}:
            raise ValueError(f"{split} must contain both cry and non-cry bags")
        print(
            f"{split}: {len(bags)} bags "
            f"({sum(bag.label == 1 for bag in bags)} cry, "
            f"{sum(bag.label == 0 for bag in bags)} non-cry)",
            flush=True,
        )
    return dict(by_split)


def crop_with_padding(
    waveform: np.ndarray,
    start_sample: int,
    length: int,
) -> np.ndarray:
    output = np.zeros(length, dtype=np.float32)
    source_start = max(start_sample, 0)
    source_end = min(start_sample + length, len(waveform))
    if source_end > source_start:
        destination_start = source_start - start_sample
        output[destination_start : destination_start + source_end - source_start] = (
            waveform[source_start:source_end]
        )
    return output


class CryBagDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        root: Path,
        bags: list[Bag],
        config: dict[str, Any],
        *,
        training: bool,
    ) -> None:
        self.root = root
        self.bags = bags
        self.training = training
        self.source_rate = int(config["instances"]["source_sample_rate_hz"])
        self.instance_samples = round(
            float(config["instances"]["duration_s"]) * self.source_rate
        )
        self.hop_samples = round(float(config["instances"]["hop_s"]) * self.source_rate)
        self.max_instances = int(config["instances"]["max_instances_per_bag"])
        self.augmentation = config["augmentation"]

    def __len__(self) -> int:
        return len(self.bags)

    def _read(self, relative: str) -> np.ndarray:
        waveform, sample_rate = sf.read(
            self.root / relative,
            dtype="float32",
            always_2d=False,
        )
        if sample_rate != self.source_rate or waveform.ndim != 1:
            raise ValueError(
                f"{relative} must be mono at {self.source_rate} Hz; "
                f"received shape={waveform.shape}, rate={sample_rate}"
            )
        return waveform

    def _instances(self, bag: Bag) -> list[np.ndarray]:
        instances: list[np.ndarray] = []
        if bag.annotation_type == "strong_window":
            row = bag.rows[0]
            waveform = self._read(row["audio_path"])
            valid_centre = (
                float(row["valid_start_s"]) + float(row["valid_duration_s"]) / 2.0
            )
            start = round(valid_centre * self.source_rate) - self.instance_samples // 2
            instances.append(crop_with_padding(waveform, start, self.instance_samples))
        elif bag.annotation_type == "weak_bag":
            for row in bag.rows:
                waveform = self._read(row["audio_path"])
                last_start = max(0, len(waveform) - self.instance_samples)
                starts = list(range(0, last_start + 1, self.hop_samples))
                if not starts or starts[-1] != last_start:
                    starts.append(last_start)
                instances.extend(
                    crop_with_padding(waveform, start, self.instance_samples)
                    for start in starts
                )
        else:
            raise ValueError(f"Unsupported annotation type: {bag.annotation_type}")

        if len(instances) > self.max_instances:
            if self.training:
                selected = sorted(
                    np.random.choice(
                        len(instances), self.max_instances, replace=False
                    ).tolist()
                )
                instances = [instances[index] for index in selected]
            else:
                positions = (
                    np.linspace(0, len(instances) - 1, self.max_instances)
                    .round()
                    .astype(int)
                )
                instances = [instances[index] for index in positions]
        return instances

    def _augment(self, waveform: np.ndarray) -> np.ndarray:
        if not self.training or not self.augmentation["enabled"]:
            return waveform
        gain_db = np.random.uniform(
            -float(self.augmentation["gain_db"]),
            float(self.augmentation["gain_db"]),
        )
        waveform = waveform * (10.0 ** (gain_db / 20.0))
        if np.random.random() < float(self.augmentation["noise_probability"]):
            low = math.log10(float(self.augmentation["noise_std_min"]))
            high = math.log10(float(self.augmentation["noise_std_max"]))
            noise_std = 10.0 ** np.random.uniform(low, high)
            waveform = waveform + np.random.normal(
                0.0, noise_std, size=waveform.shape
            ).astype(np.float32)
        return np.clip(waveform, -1.0, 1.0).astype(np.float32, copy=False)

    def __getitem__(self, index: int) -> dict[str, Any]:
        bag = self.bags[index]
        instances = [self._augment(value) for value in self._instances(bag)]
        return {
            "waveforms": torch.from_numpy(np.stack(instances)),
            "label": float(bag.label),
            "weight": float(bag.sample_weight),
            "strong": bag.annotation_type == "strong_window",
            "bag": bag,
        }


def collate_bags(items: list[dict[str, Any]]) -> dict[str, Any]:
    maximum = max(item["waveforms"].shape[0] for item in items)
    samples = items[0]["waveforms"].shape[1]
    waveforms = torch.zeros(len(items), maximum, samples, dtype=torch.float32)
    mask = torch.zeros(len(items), maximum, dtype=torch.bool)
    for index, item in enumerate(items):
        count = item["waveforms"].shape[0]
        waveforms[index, :count] = item["waveforms"]
        mask[index, :count] = True
    return {
        "waveforms": waveforms,
        "mask": mask,
        "labels": torch.tensor([item["label"] for item in items]),
        "weights": torch.tensor([item["weight"] for item in items]),
        "strong": torch.tensor([item["strong"] for item in items]),
        "bags": [item["bag"] for item in items],
    }


class CompatibleMelSTFT(nn.Module):
    """Modern-PyTorch equivalent of EfficientAT's released preprocessing."""

    def __init__(self, config: dict[str, Any]) -> None:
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
        self.register_buffer(
            "window",
            torch.hann_window(self.win_length, periodic=False),
            persistent=False,
        )
        self.register_buffer(
            "preemphasis",
            torch.tensor([[[-0.97, 1.0]]], dtype=torch.float32),
            persistent=False,
        )
        mel_basis, _ = torchaudio.compliance.kaldi.get_mel_banks(
            int(model["num_mel_bins"]),
            self.n_fft,
            self.rate,
            float(model["mel_min_hz"]),
            float(model["mel_max_hz"]),
            vtln_low=100.0,
            vtln_high=-500.0,
            vtln_warp_factor=1.0,
        )
        self.register_buffer(
            "mel_basis",
            F.pad(mel_basis, (0, 1), mode="constant", value=0.0),
            persistent=True,
        )

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=waveforms.device.type, enabled=False):
            values = waveforms.float()
            if self.source_rate != self.rate:
                values = torchaudio.functional.resample(
                    values, self.source_rate, self.rate
                )
            values = F.conv1d(values.unsqueeze(1), self.preemphasis).squeeze(1)
            spectrum = torch.stft(
                values,
                self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                center=True,
                normalized=False,
                window=self.window,
                return_complex=True,
            )
            power = spectrum.abs().square()
            mel = torch.matmul(self.mel_basis, power)
            mel = torch.log(mel + 1e-5)
            if self.training and self.augment_enabled:
                if self.frequency_mask > 0:
                    mel = torchaudio.functional.mask_along_axis(
                        mel,
                        mask_param=self.frequency_mask,
                        mask_value=0.0,
                        axis=1,
                    )
                if self.time_mask > 0:
                    mel = torchaudio.functional.mask_along_axis(
                        mel,
                        mask_param=self.time_mask,
                        mask_value=0.0,
                        axis=2,
                    )
            return (mel + 4.5) / 5.0


def efficientat_width(name: str) -> float:
    widths = {
        "mn01": 0.1,
        "mn02": 0.2,
        "mn04": 0.4,
        "mn05": 0.5,
        "mn10": 1.0,
        "mn20": 2.0,
        "mn30": 3.0,
        "mn40": 4.0,
    }
    prefix = name[:4]
    if prefix not in widths:
        raise ValueError(f"Unsupported EfficientAT backbone: {name}")
    return widths[prefix]


def load_efficientat_backbone(
    efficientat_root: Path,
    config: dict[str, Any],
) -> nn.Module:
    if not (efficientat_root / "models" / "mn" / "model.py").is_file():
        raise FileNotFoundError(
            f"{efficientat_root} is not an EfficientAT source checkout"
        )
    root_text = str(efficientat_root.resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    name = str(config["model"]["backbone"])
    previous = Path.cwd()
    try:
        # EfficientAT reads label metadata during import and stores downloaded
        # weights in a relative "resources" folder.
        os.chdir(efficientat_root)
        from models.mn.model import get_model  # type: ignore[import-not-found]

        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            backbone = get_model(
                num_classes=1,
                pretrained_name=name,
                width_mult=efficientat_width(name),
                head_type="mlp",
                input_dim_f=int(config["model"]["num_mel_bins"]),
                input_dim_t=200,
                se_dims="c",
            )
        if "Dropping last layer." not in captured.getvalue():
            raise RuntimeError(
                "EfficientAT did not replace its AudioSet classifier as expected"
            )
        print(
            "Loaded AudioSet-pretrained features and initialized a new "
            "single-output cry head.",
            flush=True,
        )
    finally:
        os.chdir(previous)
    weights_path = (
        efficientat_root / "resources" / str(config["model"]["pretrained_weight_file"])
    )
    expected_digest = str(config["model"]["pretrained_weight_sha256"])
    actual_digest = sha256(weights_path)
    if actual_digest != expected_digest:
        raise RuntimeError(
            f"EfficientAT pretrained-weight digest mismatch: expected "
            f"{expected_digest}, received {actual_digest}"
        )
    print(f"Verified pretrained weights: {actual_digest}", flush=True)
    backbone.classifier[4].p = float(config["model"]["dropout"])
    return backbone


class CryDetector(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        preprocessor: CompatibleMelSTFT,
        forward_batch_size: int,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.preprocessor = preprocessor
        self.forward_batch_size = forward_batch_size

    @staticmethod
    def pool(instance_probabilities: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        probabilities = torch.zeros(
            mask.shape,
            dtype=instance_probabilities.dtype,
            device=instance_probabilities.device,
        )
        probabilities[mask] = instance_probabilities
        active = mask.to(probabilities.dtype)
        numerator = (probabilities.square() * active).sum(dim=1)
        denominator = (probabilities * active).sum(dim=1).clamp_min(EPSILON)
        return (numerator / denominator).clamp(EPSILON, 1.0 - EPSILON)

    def forward(
        self, waveforms: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat = waveforms[mask]
        spectrograms = self.preprocessor(flat).unsqueeze(1)
        logits: list[torch.Tensor] = []
        for chunk in spectrograms.split(self.forward_batch_size):
            chunk_logits, _ = self.backbone(chunk)
            logits.append(chunk_logits.reshape(-1))
        instance_logits = torch.cat(logits)
        instance_probabilities = torch.sigmoid(instance_logits)
        bag_probabilities = self.pool(instance_probabilities, mask)
        return bag_probabilities, instance_logits


def configure_trainable(
    model: CryDetector,
    *,
    fine_tuning: bool,
    last_blocks: int,
) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    for parameter in model.backbone.classifier.parameters():
        parameter.requires_grad = True
    if fine_tuning:
        for block in list(model.backbone.features.children())[-last_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True


def frozen_batchnorm_eval(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and not any(
            parameter.requires_grad for parameter in module.parameters()
        ):
            module.eval()


def build_optimizer(
    model: CryDetector,
    config: dict[str, Any],
    *,
    fine_tuning: bool,
) -> torch.optim.Optimizer:
    training = config["training"]
    classifier_ids = {
        id(parameter) for parameter in model.backbone.classifier.parameters()
    }
    head = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) in classifier_ids
    ]
    groups: list[dict[str, Any]] = [
        {"params": head, "lr": float(training["learning_rate_head"])}
    ]
    if fine_tuning:
        features = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad and id(parameter) not in classifier_ids
        ]
        groups.append(
            {
                "params": features,
                "lr": float(training["learning_rate_finetune"]),
            }
        )
    return torch.optim.AdamW(
        groups,
        weight_decay=float(training["weight_decay"]),
    )


def source_balanced_weights(bags: list[Bag]) -> torch.Tensor:
    counts = Counter((bag.label, bag.source_name) for bag in bags)
    label_counts = Counter(bag.label for bag in bags)
    weights = []
    for bag in bags:
        # Equalize the two classes, then equalize sources within each class.
        sources_for_label = sum(1 for label, _ in counts if label == bag.label)
        class_factor = len(bags) / (2.0 * label_counts[bag.label])
        source_factor = label_counts[bag.label] / (
            sources_for_label * counts[(bag.label, bag.source_name)]
        )
        weights.append(class_factor * source_factor)
    return torch.tensor(weights, dtype=torch.double)


def make_loader(
    root: Path,
    bags: list[Bag],
    config: dict[str, Any],
    *,
    training: bool,
    seed: int,
) -> DataLoader[dict[str, Any]]:
    dataset = CryBagDataset(root, bags, config, training=training)
    sampler = None
    shuffle = training
    generator = torch.Generator().manual_seed(seed)
    if training and config["training"]["use_source_balanced_sampler"]:
        requested_samples = int(
            config["training"].get("samples_per_epoch", len(bags))
        )
        sampler = WeightedRandomSampler(
            source_balanced_weights(bags),
            num_samples=requested_samples,
            replacement=True,
            generator=generator,
        )
        shuffle = False
    workers = int(config["training"]["num_workers"])
    return DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        collate_fn=collate_bags,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        **batch,
        "waveforms": batch["waveforms"].to(device, non_blocking=True),
        "mask": batch["mask"].to(device, non_blocking=True),
        "labels": batch["labels"].to(device, non_blocking=True),
        "weights": batch["weights"].to(device, non_blocking=True),
        "strong": batch["strong"].to(device, non_blocking=True),
    }


def weighted_bce(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    losses = F.binary_cross_entropy(probabilities, labels, reduction="none")
    return (losses * weights).sum() / weights.sum().clamp_min(EPSILON)


def detector_loss(
    bag_probabilities: torch.Tensor,
    instance_logits: torch.Tensor,
    batch: dict[str, Any],
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    labels = batch["labels"]
    weights = batch["weights"]
    mask = batch["mask"]
    bag_loss = weighted_bce(bag_probabilities, labels, weights)

    instance_labels = labels[:, None].expand_as(mask)[mask]
    instance_weights = weights[:, None].expand_as(mask)[mask]
    negative = labels[:, None].expand_as(mask)[mask] == 0
    strong = batch["strong"][:, None].expand_as(mask)[mask]

    zero = instance_logits.sum() * 0.0
    negative_loss = (
        F.binary_cross_entropy_with_logits(
            instance_logits[negative],
            instance_labels[negative],
            weight=instance_weights[negative],
        )
        if negative.any()
        else zero
    )
    strong_loss = (
        F.binary_cross_entropy_with_logits(
            instance_logits[strong],
            instance_labels[strong],
            weight=instance_weights[strong],
        )
        if strong.any()
        else zero
    )
    training = config["training"]
    total = (
        bag_loss
        + float(training["negative_instance_loss_weight"]) * negative_loss
        + float(training["strong_instance_loss_weight"]) * strong_loss
    )
    return total, {
        "bag_loss": float(bag_loss.detach()),
        "negative_instance_loss": float(negative_loss.detach()),
        "strong_instance_loss": float(strong_loss.detach()),
    }


def safe_auc(labels: np.ndarray, scores: np.ndarray, *, pr: bool) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    if pr:
        return float(average_precision_score(labels, scores))
    return float(roc_auc_score(labels, scores))


def classification_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    predictions = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "loss": float(
            -np.mean(
                labels * np.log(np.clip(scores, EPSILON, 1.0))
                + (1 - labels) * np.log(np.clip(1.0 - scores, EPSILON, 1.0))
            )
        ),
        "pr_auc": safe_auc(labels, scores, pr=True),
        "roc_auc": safe_auc(labels, scores, pr=False),
        "accuracy": float(accuracy_score(labels, predictions)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else float("nan"),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "threshold": float(threshold),
    }


@torch.no_grad()
def predict(
    model: CryDetector,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    *,
    label: str,
) -> pd.DataFrame:
    model.eval()
    output: list[dict[str, Any]] = []
    started = time.time()
    for batch_index, raw_batch in enumerate(loader, start=1):
        batch = move_batch(raw_batch, device)
        probabilities, _ = model(batch["waveforms"], batch["mask"])
        for bag, score, instances in zip(
            raw_batch["bags"],
            probabilities.detach().cpu().numpy(),
            raw_batch["mask"].sum(dim=1).numpy(),
        ):
            output.append(
                {
                    "bag_id": bag.bag_id,
                    "label": bag.label,
                    "score": float(score),
                    "split": bag.split,
                    "annotation_type": bag.annotation_type,
                    "source_name": bag.source_name,
                    "domain": bag.domain,
                    "group_id": bag.group_id,
                    "parent_id": bag.parent_id,
                    "instances": int(instances),
                }
            )
        if batch_index % 25 == 0 or batch_index == len(loader):
            print(
                f"{label}: {batch_index}/{len(loader)} batches, "
                f"{time.time() - started:.1f}s",
                flush=True,
            )
    return pd.DataFrame(output)


def operating_points(
    validation: pd.DataFrame,
    test: pd.DataFrame,
    recalls: Iterable[float],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    val_labels = validation["label"].to_numpy(dtype=np.int64)
    val_scores = validation["score"].to_numpy(dtype=np.float64)
    test_labels = test["label"].to_numpy(dtype=np.int64)
    test_scores = test["score"].to_numpy(dtype=np.float64)
    thresholds = np.unique(np.concatenate(([0.0], val_scores, [1.0])))
    for target in recalls:
        candidates = [
            threshold
            for threshold in thresholds
            if recall_score(
                val_labels,
                val_scores >= threshold,
                zero_division=0,
            )
            >= target
        ]
        threshold = float(max(candidates)) if candidates else 0.0
        val_metrics = classification_metrics(val_labels, val_scores, threshold)
        test_metrics = classification_metrics(test_labels, test_scores, threshold)
        rows.append(
            {
                "target_validation_recall": float(target),
                "threshold": threshold,
                **{f"val_{key}": value for key, value in val_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )
    return pd.DataFrame(rows)


def subgroup_metrics(
    predictions: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for grouping in ("source_name", "domain", "annotation_type"):
        for name, subset in predictions.groupby(grouping, sort=True):
            labels = subset["label"].to_numpy(dtype=np.int64)
            scores = subset["score"].to_numpy(dtype=np.float64)
            metrics = classification_metrics(labels, scores, threshold)
            rows.append(
                {
                    "grouping": grouping,
                    "group": name,
                    "samples": len(subset),
                    "positives": int(labels.sum()),
                    "negatives": int((labels == 0).sum()),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def train_epoch(
    model: CryDetector,
    loader: DataLoader[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: dict[str, Any],
    epoch: int,
) -> dict[str, float]:
    model.train()
    frozen_batchnorm_eval(model)
    total_loss = 0.0
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    started = time.time()
    log_every = int(config["training"]["log_every_batches"])
    for batch_index, raw_batch in enumerate(loader, start=1):
        batch = move_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        probabilities, instance_logits = model(batch["waveforms"], batch["mask"])
        loss, parts = detector_loss(probabilities, instance_logits, batch, config)
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}, batch {batch_index}: {parts}"
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            float(config["training"]["gradient_clip_norm"]),
        )
        optimizer.step()
        total_loss += float(loss.detach()) * len(raw_batch["bags"])
        labels.append(raw_batch["labels"].numpy())
        scores.append(probabilities.detach().cpu().numpy())
        if batch_index % log_every == 0 or batch_index == len(loader):
            print(
                f"epoch {epoch:02d} batch {batch_index:04d}/{len(loader):04d} "
                f"loss={float(loss.detach()):.4f} "
                f"bag={parts['bag_loss']:.4f} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )
    all_labels = np.concatenate(labels).astype(np.int64)
    all_scores = np.concatenate(scores)
    metrics = classification_metrics(all_labels, all_scores)
    metrics["loss"] = total_loss / len(loader.dataset)
    return {
        key: float(value) for key, value in metrics.items() if isinstance(value, float)
    }


def checkpoint_payload(
    model: CryDetector,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    *,
    epoch: int,
    best_metric: float,
    epochs_without_improvement: int,
    stage: str,
    manifest_sha256: str,
    config_sha256: str,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_metric": best_metric,
        "epochs_without_improvement": epochs_without_improvement,
        "stage": stage,
        "manifest_sha256": manifest_sha256,
        "config_sha256": config_sha256,
        "history": history,
    }


def atomic_torch_save(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def export_instance_onnx(
    model: CryDetector,
    output_path: Path,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    class InstanceModel(nn.Module):
        def __init__(self, detector: CryDetector) -> None:
            super().__init__()
            self.backbone = detector.backbone

        def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
            logits, _ = self.backbone(spectrogram)
            return torch.sigmoid(logits.reshape(-1, 1))

    wrapper = InstanceModel(model).eval().to(device)
    samples = round(
        float(config["instances"]["duration_s"])
        * int(config["instances"]["source_sample_rate_hz"])
    )
    dummy_waveform = torch.zeros(1, samples, device=device)
    with torch.no_grad():
        dummy = model.preprocessor(dummy_waveform).unsqueeze(1)
    with torch.no_grad():
        expected = wrapper(dummy).detach().cpu().numpy()
    torch.onnx.export(
        wrapper,
        dummy,
        output_path,
        input_names=["mel_spectrogram"],
        output_names=["cry_probability"],
        dynamic_axes={
            "mel_spectrogram": {0: "batch"},
            "cry_probability": {0: "batch"},
        },
        opset_version=int(config["export"]["onnx_opset"]),
        do_constant_folding=True,
        dynamo=False,
    )
    parity: dict[str, Any] = {
        "onnx_path": str(output_path),
        "onnx_sha256": sha256(output_path),
        "input": "EfficientAT-normalized log-mel spectrogram",
        "input_shape": list(dummy.shape),
        "preprocessing": {
            "source_sample_rate_hz": config["instances"]["source_sample_rate_hz"],
            "model_sample_rate_hz": config["model"]["sample_rate_hz"],
            "num_mel_bins": config["model"]["num_mel_bins"],
            "window_length_samples": config["model"]["window_length_samples"],
            "hop_length_samples": config["model"]["hop_length_samples"],
            "fft_length": config["model"]["fft_length"],
            "mel_min_hz": config["model"]["mel_min_hz"],
            "mel_max_hz": config["model"]["mel_max_hz"],
            "preemphasis": [-0.97, 1.0],
            "normalization": "(log_mel + 4.5) / 5.0",
        },
    }
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(output_path), providers=["CPUExecutionProvider"]
        )
        actual = session.run(
            ["cry_probability"],
            {"mel_spectrogram": dummy.detach().cpu().numpy()},
        )[0]
        maximum_error = float(np.max(np.abs(expected - actual)))
        parity["maximum_absolute_error"] = maximum_error
        parity["passed"] = maximum_error < 1e-4
        if not parity["passed"]:
            raise RuntimeError(f"ONNX parity failed: max error {maximum_error}")
    except ImportError:
        parity["passed"] = None
        parity["warning"] = "onnxruntime was unavailable; parity was not checked"
    return parity


def git_revision(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--efficientat-root", type=Path, required=True)
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Discard this output folder's checkpoints and start at epoch one.",
    )
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    if args.restart:
        for name in (
            "last_checkpoint.pt",
            "best_model.pt",
            "training_log.csv",
            "run_complete.json",
        ):
            (output_root / name).unlink(missing_ok=True)

    expected_revision = str(config["model"]["efficientat_commit"])
    actual_revision = git_revision(args.efficientat_root)
    if actual_revision != expected_revision:
        raise RuntimeError(
            f"EfficientAT revision mismatch: expected {expected_revision}, "
            f"received {actual_revision}"
        )
    manifest_path = args.dataset_root / "manifest.csv"
    manifest_digest = sha256(manifest_path)
    config_digest = sha256(args.config)
    (output_root / "resolved_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    run_metadata = {
        "dataset_root": str(args.dataset_root.resolve()),
        "manifest_sha256": manifest_digest,
        "config_path": str(args.config.resolve()),
        "config_sha256": config_digest,
        "efficientat_root": str(args.efficientat_root.resolve()),
        "efficientat_commit": actual_revision,
        "torch_version": torch.__version__,
        "torchaudio_version": torchaudio.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
    }
    (output_root / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run_metadata, indent=2), flush=True)

    seed = int(config["seed"])
    set_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bags = load_bags(args.dataset_root)
    train_loader = make_loader(
        args.dataset_root, bags["train"], config, training=True, seed=seed
    )
    val_loader = make_loader(
        args.dataset_root, bags["val"], config, training=False, seed=seed + 1
    )
    test_loader = make_loader(
        args.dataset_root, bags["test"], config, training=False, seed=seed + 2
    )

    print("Loading the AudioSet-pretrained EfficientAT backbone...", flush=True)
    backbone = load_efficientat_backbone(args.efficientat_root, config)
    model = CryDetector(
        backbone,
        CompatibleMelSTFT(config),
        int(config["training"]["instance_forward_batch_size"]),
    ).to(device)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"Model ready on {device}: {total_parameters:,} parameters",
        flush=True,
    )

    checkpoint_path = output_root / "last_checkpoint.pt"
    warmup_epochs = int(config["training"]["head_warmup_epochs"])
    start_epoch = 0
    best_metric = -math.inf
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    checkpoint = None
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["manifest_sha256"] != manifest_digest:
            raise RuntimeError("Checkpoint dataset manifest does not match this run")
        if checkpoint["config_sha256"] != config_digest:
            raise RuntimeError("Checkpoint configuration does not match this run")
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint["best_metric"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
        history = list(checkpoint["history"])
        print(f"Resuming after completed epoch {start_epoch}", flush=True)

    fine_tuning = start_epoch >= warmup_epochs
    configure_trainable(
        model,
        fine_tuning=fine_tuning,
        last_blocks=int(config["training"]["unfreeze_last_feature_blocks"]),
    )
    optimizer = build_optimizer(model, config, fine_tuning=fine_tuning)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=int(config["training"]["reduce_lr_patience"]),
        min_lr=float(config["training"]["minimum_learning_rate"]),
    )
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])
        expected_stage = "fine_tune" if fine_tuning else "head_warmup"
        if checkpoint["stage"] == expected_stage:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])

    epochs = int(config["training"]["epochs"])
    patience = int(config["training"]["early_stopping_patience"])
    monitor = str(config["training"]["monitor"]).removeprefix("val_")
    for epoch_index in range(start_epoch, epochs):
        epoch = epoch_index + 1
        should_fine_tune = epoch_index >= warmup_epochs
        if should_fine_tune != fine_tuning:
            fine_tuning = should_fine_tune
            configure_trainable(
                model,
                fine_tuning=True,
                last_blocks=int(config["training"]["unfreeze_last_feature_blocks"]),
            )
            optimizer = build_optimizer(model, config, fine_tuning=True)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=0.5,
                patience=int(config["training"]["reduce_lr_patience"]),
                min_lr=float(config["training"]["minimum_learning_rate"]),
            )
            print(
                f"Epoch {epoch}: unfreezing the last "
                f"{config['training']['unfreeze_last_feature_blocks']} "
                "EfficientAT feature blocks.",
                flush=True,
            )

        stage = "fine_tune" if fine_tuning else "head_warmup"
        print(f"\nEpoch {epoch}/{epochs} ({stage})", flush=True)
        train_metrics = train_epoch(
            model, train_loader, optimizer, device, config, epoch
        )
        validation = predict(
            model, val_loader, device, label=f"epoch {epoch} validation"
        )
        val_metrics = classification_metrics(
            validation["label"].to_numpy(dtype=np.int64),
            validation["score"].to_numpy(dtype=np.float64),
        )
        current = float(val_metrics[monitor])
        scheduler.step(current)
        row = {
            "epoch": epoch,
            "stage": stage,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
            **{
                f"learning_rate_{index}": group["lr"]
                for index, group in enumerate(optimizer.param_groups)
            },
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output_root / "training_log.csv", index=False)
        print(json.dumps(row, indent=2), flush=True)

        improved = current > best_metric + 1e-5
        if improved:
            best_metric = current
            epochs_without_improvement = 0
            atomic_torch_save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch_index,
                    "metric_name": config["training"]["monitor"],
                    "metric_value": best_metric,
                    "manifest_sha256": manifest_digest,
                    "config_sha256": config_digest,
                    "efficientat_commit": actual_revision,
                },
                output_root / "best_model.pt",
            )
            validation.to_csv(
                output_root / "best_validation_predictions.csv", index=False
            )
            print(
                f"New best {config['training']['monitor']}: {best_metric:.6f}",
                flush=True,
            )
        else:
            epochs_without_improvement += 1

        atomic_torch_save(
            checkpoint_payload(
                model,
                optimizer,
                scheduler,
                epoch=epoch_index,
                best_metric=best_metric,
                epochs_without_improvement=epochs_without_improvement,
                stage=stage,
                manifest_sha256=manifest_digest,
                config_sha256=config_digest,
                history=history,
            ),
            checkpoint_path,
        )
        if epochs_without_improvement >= patience:
            print(f"Early stopping after epoch {epoch}", flush=True)
            break

    best_path = output_root / "best_model.pt"
    if not best_path.is_file():
        raise RuntimeError("Training did not produce best_model.pt")
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    model.eval()
    validation = predict(model, val_loader, device, label="final validation")
    test = predict(model, test_loader, device, label="final test")
    validation.to_csv(output_root / "validation_predictions.csv", index=False)
    test.to_csv(output_root / "test_predictions.csv", index=False)

    points = operating_points(
        validation,
        test,
        config["training"]["target_validation_recalls"],
    )
    points.to_csv(output_root / "operating_points.csv", index=False)
    primary = points.iloc[0]
    threshold = float(primary["threshold"])
    subgroups = subgroup_metrics(test, threshold)
    subgroups.to_csv(output_root / "test_subgroup_metrics.csv", index=False)

    onnx_path = output_root / str(config["export"]["instance_onnx_name"])
    parity = export_instance_onnx(model, onnx_path, config, device)
    results = {
        "best_epoch": int(best["epoch"]) + 1,
        "best_validation_pr_auc": float(best["metric_value"]),
        "default_validation": classification_metrics(
            validation["label"].to_numpy(dtype=np.int64),
            validation["score"].to_numpy(dtype=np.float64),
        ),
        "default_test": classification_metrics(
            test["label"].to_numpy(dtype=np.int64),
            test["score"].to_numpy(dtype=np.float64),
        ),
        "primary_operating_point": primary.to_dict(),
        "onnx": parity,
    }
    (output_root / "evaluation.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_root / "run_complete.json").write_text(
        json.dumps(
            {
                "complete": True,
                "completed_at_unix": time.time(),
                "best_epoch": results["best_epoch"],
                "best_validation_pr_auc": results["best_validation_pr_auc"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\nTraining and evaluation complete.", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
