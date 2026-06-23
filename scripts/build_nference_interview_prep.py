from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "output" / "pdf" / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import (
    Flowable,
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf"
FIG = OUT / "figures"
ASSETS = OUT / "assets"
NOTEBOOK_EXTRACTION = OUT / "notebook_extraction"
PDF = OUT / "nference_interview_prep.pdf"
SOURCE_MD = OUT / "nference_interview_prep_source.md"

CLASSES = ["ARP", "DDoS", "DoS", "MQTT", "Normal", "Reconnaissance"]
TEST_COUNTS = {
    "DDoS": 55816,
    "DoS": 21451,
    "Normal": 1915,
    "Reconnaissance": 1367,
    "MQTT": 92,
    "ARP": 68,
}
ROUND_ACCURACY = [72.75, 74.28, 75.16, 75.98, 76.05, 75.87, 76.17, 76.41, 76.71, 77.07]
CONFUSION = np.array(
    [
        [40, 0, 0, 0, 27, 1],
        [0, 55093, 714, 0, 8, 1],
        [0, 19233, 2213, 0, 2, 3],
        [0, 0, 0, 6, 85, 1],
        [171, 0, 0, 0, 1723, 21],
        [22, 0, 0, 0, 97, 1248],
    ]
)
STAGE1_METRICS = {
    "ARP": (0.17, 0.59, 0.26),
    "DDoS": (0.74, 0.99, 0.85),
    "DoS": (0.76, 0.10, 0.18),
    "MQTT": (1.00, 0.06, 0.12),
    "Normal": (0.89, 0.90, 0.89),
    "Reconnaissance": (0.98, 0.91, 0.94),
}
DEFAULT_RF = {
    "ARP": (0.15, 0.32, 0.21, 68),
    "DDoS": (0.90, 0.97, 0.94, 55816),
    "DoS": (0.90, 0.73, 0.81, 21451),
    "MQTT": (0.97, 0.32, 0.48, 92),
    "Normal": (0.91, 0.93, 0.92, 1915),
    "Reconnaissance": (0.98, 0.93, 0.95, 1367),
}
TUNED_RF = {
    "ARP": (0.15, 0.35, 0.21, 68),
    "DDoS": (0.96, 0.98, 0.97, 55816),
    "DoS": (0.93, 0.89, 0.91, 21451),
    "MQTT": (0.89, 0.34, 0.49, 92),
    "Normal": (0.91, 0.92, 0.91, 1915),
    "Reconnaissance": (0.97, 0.93, 0.95, 1367),
}

NAVY = "#12355B"
TEAL = "#1D7A8C"
GREEN = "#2E8B57"
GOLD = "#D9A441"
RED = "#B5534B"
INK = "#17212B"
MUTED = "#5A6675"
BG = "#F7FAFC"
FED_BG = "#E8F3F7"
HYBRID_BG = "#F2F7EA"


def ensure_dirs() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    (ASSETS / "notebook_extracted").mkdir(parents=True, exist_ok=True)
    if (NOTEBOOK_EXTRACTION / "embedded_pngs").exists():
        for p in (NOTEBOOK_EXTRACTION / "embedded_pngs").glob("*.png"):
            shutil.copy2(p, ASSETS / "notebook_extracted" / p.name)


def box(ax, xy, wh, text, fc="white", ec=NAVY, fs=10, weight="regular", radius=0.04):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        linewidth=1.5,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight, wrap=True)
    return patch


def arrow(ax, start, end, color=NAVY, lw=1.7, style="-|>", ls="-", rad=0.0):
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=16,
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def save_fig(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def diagram_pipeline():
    fig, ax = plt.subplots(figsize=(11, 14))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(Rectangle((0.05, 0.31), 0.9, 0.62, facecolor=FED_BG, edgecolor="none"))
    ax.add_patch(Rectangle((0.05, 0.04), 0.9, 0.25, facecolor=HYBRID_BG, edgecolor="none"))
    ax.text(0.07, 0.91, "Stage 1: Federated CRNN", fontsize=15, weight="bold", color=NAVY)
    ax.text(0.07, 0.265, "Stage 2: Hybrid CRNN Embeddings + Random Forest", fontsize=15, weight="bold", color=GREEN)

    y = 0.84
    b1 = box(ax, (0.30, y), (0.40, 0.055), "CICIoMT2024 dataset\n40 devices, 18 attack scenarios", "#FFFFFF", TEAL, 10, "bold")
    b2 = box(ax, (0.28, y - 0.095), (0.44, 0.06), "Preprocessing\ndrop inf/NaN -> MinMaxScaler -> LabelEncoder", "#FFFFFF", TEAL, 9)
    arrow(ax, (0.50, y), (0.50, y - 0.035), TEAL)

    client_y = 0.59
    for i in range(5):
        x = 0.08 + i * 0.17
        box(ax, (x, client_y), (0.13, 0.09), f"Client {i+1}\nlocal CRNN\n1 epoch", "#FFFFFF", NAVY, 8.5)
        arrow(ax, (0.50, y - 0.095), (x + 0.065, client_y + 0.09), TEAL, lw=1.2)
    server = box(ax, (0.32, 0.44), (0.36, 0.075), "FedAvg Server\nuniformly average client weights", "#FFFFFF", NAVY, 10, "bold")
    for i in range(5):
        x = 0.08 + i * 0.17
        arrow(ax, (x + 0.065, client_y), (0.50, 0.515), NAVY, lw=1.2)
    arrow(ax, (0.69, 0.475), (0.88, 0.655), NAVY, ls="--", rad=-0.25)
    ax.text(0.72, 0.57, "repeat 10 rounds", fontsize=9, color=MUTED, rotation=42)

    b3 = box(ax, (0.29, 0.34), (0.42, 0.06), "Global CRNN\n77.07% test accuracy", "#FFFFFF", NAVY, 10, "bold")
    arrow(ax, (0.50, 0.44), (0.50, 0.40), NAVY)
    b4 = box(ax, (0.28, 0.205), (0.44, 0.055), "Feature extractor\n128-d Dense feature_layer", "#FFFFFF", GREEN, 10, "bold")
    b5 = box(ax, (0.28, 0.125), (0.44, 0.055), "Random Forest\nRandomizedSearchCV tuned", "#FFFFFF", GREEN, 10, "bold")
    b6 = box(ax, (0.27, 0.055), (0.46, 0.055), "Final model\n94.93% test accuracy, 6 classes", "#FFFFFF", GREEN, 10, "bold")
    arrow(ax, (0.50, 0.34), (0.50, 0.26), GREEN)
    arrow(ax, (0.50, 0.205), (0.50, 0.18), GREEN)
    arrow(ax, (0.50, 0.125), (0.50, 0.11), GREEN)
    ax.set_title("Two-Stage Privacy-Preserving Intrusion Detection Pipeline", fontsize=18, weight="bold", color=INK, pad=18)
    return save_fig(fig, "diagram_a_two_stage_pipeline.png")


def diagram_fedavg():
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("FedAvg: One Communication Round", fontsize=18, weight="bold", color=INK, pad=14)
    box(ax, (0.39, 0.76), (0.22, 0.11), "Server\ncurrent global weights", "#FFFFFF", NAVY, 11, "bold")
    xs = [0.08, 0.27, 0.46, 0.65, 0.84]
    for i, x in enumerate(xs):
        box(ax, (x - 0.07, 0.43), (0.14, 0.12), f"Client {i+1}\nlocal shard\ntrain 1 epoch", "#FFFFFF", TEAL, 9)
        arrow(ax, (0.50, 0.76), (x, 0.55), TEAL, lw=1.4)
        arrow(ax, (x, 0.43), (0.50, 0.29), NAVY, lw=1.4)
    box(ax, (0.34, 0.15), (0.32, 0.14), "Server aggregation\nw(t+1) = average(w1..w5)", "#FFFFFF", NAVY, 11, "bold")
    arrow(ax, (0.66, 0.22), (0.82, 0.78), NAVY, lw=1.7, ls="--", rad=-0.30)
    ax.text(0.77, 0.52, "redistribute and repeat", fontsize=10, color=MUTED, rotation=65)
    ax.text(
        0.5,
        0.04,
        "Raw traffic rows remain local in the simulation. Only model parameters move between clients and the server.",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    return save_fig(fig, "diagram_b_fedavg_round.png")


def diagram_paradigms():
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Federated Data/Query vs. Federated Learning", fontsize=19, weight="bold", color=INK, pad=16)
    ax.add_patch(Rectangle((0.04, 0.18), 0.43, 0.70, facecolor="#EEF6FA", edgecolor="#B7D7E2"))
    ax.add_patch(Rectangle((0.53, 0.18), 0.43, 0.70, facecolor="#EFF7EC", edgecolor="#C8E0BF"))
    ax.text(0.255, 0.83, "nference / nSights\nFederated DATA Platform", ha="center", va="center", fontsize=14, weight="bold", color=NAVY)
    ax.text(0.745, 0.83, "This Project\nFederated LEARNING (FedAvg)", ha="center", va="center", fontsize=14, weight="bold", color=GREEN)

    for label, y in [("Mayo Clinic", 0.68), ("Duke Health", 0.55), ("Vanderbilt", 0.42)]:
        box(ax, (0.075, y), (0.17, 0.08), label + "\ndata stays at site", "#FFFFFF", TEAL, 9)
        arrow(ax, (0.245, y + 0.04), (0.315, 0.55), TEAL, lw=1.2)
    box(ax, (0.305, 0.49), (0.135, 0.13), "Federated Query /\nAnalytics Layer\ncompute near data", "#FFFFFF", NAVY, 9, "bold")
    box(ax, (0.17, 0.26), (0.20, 0.08), "Aggregated\nReal-World Evidence", "#FFFFFF", NAVY, 10, "bold")
    arrow(ax, (0.37, 0.49), (0.27, 0.34), NAVY)
    ax.text(0.255, 0.205, "What's federated: the DATA and QUERY.", ha="center", fontsize=10, weight="bold", color=NAVY)

    for i, y in enumerate([0.70, 0.60, 0.50, 0.40, 0.30], 1):
        box(ax, (0.565, y), (0.16, 0.065), f"Client {i}\nlocal CRNN", "#FFFFFF", GREEN, 8.5)
        arrow(ax, (0.725, y + 0.032), (0.795, 0.51), GREEN, lw=1.1)
    box(ax, (0.785, 0.45), (0.135, 0.12), "Central Server\naverage WEIGHTS", "#FFFFFF", GREEN, 9, "bold")
    box(ax, (0.665, 0.22), (0.18, 0.075), "Updated\nGlobal Model", "#FFFFFF", GREEN, 10, "bold")
    arrow(ax, (0.84, 0.45), (0.755, 0.295), GREEN)
    ax.text(0.745, 0.205, "What's federated: the MODEL TRAINING.", ha="center", fontsize=10, weight="bold", color=GREEN)

    ax.text(
        0.5,
        0.075,
        "Both approaches reduce patient-level data centralization, but the mechanism differs. In an interview, name this distinction explicitly instead of implying nSights and FedAvg are the same thing.",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
        wrap=True,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#FFF8E8", edgecolor="#E6C66E"),
    )
    return save_fig(fig, "diagram_c_federated_paradigms.png")


def chart_label_distribution():
    items = sorted(TEST_COUNTS.items(), key=lambda x: x[1], reverse=True)
    labels = [i[0] for i in items]
    vals = [i[1] for i in items]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors_ = [NAVY, TEAL, GREEN, "#6B8E23", GOLD, RED]
    bars = ax.barh(labels[::-1], vals[::-1], color=colors_[::-1])
    ax.set_xlabel("Test-set samples")
    ax.set_title("CICIoMT2024 Test Label Distribution (Sampled)", fontsize=15, weight="bold")
    ax.grid(axis="x", alpha=0.25)
    for bar, val in zip(bars, vals[::-1]):
        ax.text(val + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.18)
    fig.tight_layout()
    return save_fig(fig, "chart_dataset_label_distribution.png")


def chart_round_accuracy():
    fig, ax = plt.subplots(figsize=(10, 5.4))
    rounds = np.arange(1, 11)
    ax.plot(rounds, ROUND_ACCURACY, marker="o", color=TEAL, linewidth=2.8)
    ax.fill_between(rounds, ROUND_ACCURACY, min(ROUND_ACCURACY) - 1, color=TEAL, alpha=0.12)
    ax.set_xticks(rounds)
    ax.set_ylim(71.5, 78)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Federated CRNN Accuracy Across 10 FedAvg Rounds", fontsize=15, weight="bold")
    ax.grid(alpha=0.25)
    for x, y in zip(rounds, ROUND_ACCURACY):
        ax.text(x, y + 0.12, f"{y:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    return save_fig(fig, "chart_federated_accuracy_rounds.png")


def chart_confusion():
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    im = ax.imshow(CONFUSION, cmap="Blues")
    ax.set_xticks(np.arange(len(CLASSES)), labels=CLASSES, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(CLASSES)), labels=CLASSES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Stage 1 Federated CRNN Confusion Matrix", fontsize=15, weight="bold")
    threshold = CONFUSION.max() * 0.45
    for i in range(CONFUSION.shape[0]):
        for j in range(CONFUSION.shape[1]):
            ax.text(j, i, f"{CONFUSION[i, j]:,}", ha="center", va="center", color="white" if CONFUSION[i, j] > threshold else INK, fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return save_fig(fig, "chart_stage1_confusion_matrix.png")


def chart_metrics():
    fig, ax = plt.subplots(figsize=(11, 5.8))
    x = np.arange(len(CLASSES))
    width = 0.24
    vals = np.array([STAGE1_METRICS[c] for c in CLASSES])
    ax.bar(x - width, vals[:, 0], width, label="Precision", color=NAVY)
    ax.bar(x, vals[:, 1], width, label="Recall", color=GOLD)
    ax.bar(x + width, vals[:, 2], width, label="F1", color=GREEN)
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x, CLASSES, rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Stage 1 Federated CRNN Class-Wise Metrics", fontsize=15, weight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, frameon=False, loc="upper left")
    fig.tight_layout()
    return save_fig(fig, "chart_stage1_class_metrics.png")


def chart_progression():
    stages = ["Federated\nCRNN", "Hybrid RF\nDefault", "Hybrid RF\nTuned"]
    vals = [77.07, 90.33, 94.93]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.bar(stages, vals, color=[TEAL, NAVY, GREEN], width=0.58)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy Progression Across Pipeline Stages", fontsize=15, weight="bold")
    ax.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", fontsize=11, weight="bold")
    fig.tight_layout()
    return save_fig(fig, "chart_accuracy_progression.png")


def generate_figures():
    return {
        "pipeline": diagram_pipeline(),
        "fedavg": diagram_fedavg(),
        "paradigms": diagram_paradigms(),
        "labels": chart_label_distribution(),
        "rounds": chart_round_accuracy(),
        "confusion": chart_confusion(),
        "metrics": chart_metrics(),
        "progression": chart_progression(),
    }


def write_source_md(figs):
    md = f"""# Context-Aware Federated Intrusion Detection for Decentralized Smart Healthcare

Prepared for: nference Intern Data Scientist interview

This editable source accompanies `{PDF.name}`. The PDF was generated by `scripts/build_nference_interview_prep.py`; this Markdown keeps the narrative, tables, figure links, and audit notes in an easy-to-edit form.

## Ground Truth And Extraction Notes

- Notebook parsed: `final_.ipynb`.
- Extracted audit files: `output/pdf/notebook_extraction/extraction_summary.md`, `output/pdf/notebook_stdout.txt`, and `output/pdf/assets/notebook_extracted/`.
- The notebook includes older exploratory outputs from a larger 716,083 / 161,418 split and a 5-round plot. The document uses the later sampled run confirmed by stdout: 358,042 training rows, 80,709 test rows, 10 rounds, 77.07% Stage 1 accuracy, 90.33% default hybrid RF accuracy, and 94.93% tuned hybrid RF accuracy.
- The confusion matrix and class-wise metric plots evaluate the Stage 1 federated CRNN softmax output, not the final tuned hybrid RF. The support counts match the Stage 1 diagnostic pass: ARP 68, DDoS 55,816, DoS 21,451, MQTT 92, Normal 1,915, Reconnaissance 1,367.

## Reusable Figures

- Diagram A: `{figs['pipeline']}`
- Diagram B: `{figs['fedavg']}`
- Diagram C: `{figs['paradigms']}`
- Label distribution: `{figs['labels']}`
- Federated accuracy by round: `{figs['rounds']}`
- Stage 1 confusion matrix: `{figs['confusion']}`
- Stage 1 class metrics: `{figs['metrics']}`
- Accuracy progression: `{figs['progression']}`

## Executive Summary

This project is a privacy-aware intrusion detection pipeline for Internet of Medical Things traffic. It simulates five clients, each training a local CRNN on its own shard, then aggregates weights with vanilla FedAvg for 10 communication rounds. The federated CRNN reaches 77.07% test accuracy. The stronger final model uses the CRNN's 128-dimensional pre-softmax `feature_layer` as a learned representation and trains a Random Forest on those embeddings. After RandomizedSearchCV tuning, the hybrid model reaches 94.93% test accuracy across six classes.

The interview story is not just "I trained a classifier." It is: I can reason about healthcare data locality, distributed learning, imbalanced clinical/security labels, experiment reproducibility, and the honest limits of privacy-preserving claims. That maps well to nference because the company builds AI platforms around healthcare data that should remain governed, privacy-preserved, and analytically useful.

Key nuance: nference's nSights is better understood as a federated data/query and AI platform for real-world evidence workflows, while this GitHub project implements federated learning via model-weight aggregation. Both reduce raw patient-level data centralization, but the technical mechanisms differ.

## Problem & Motivation

Smart healthcare environments connect monitors, wearables, infusion systems, imaging devices, and gateways. These IoMT devices create valuable operational data, but they also expand the attack surface. A centralized intrusion detector can work technically, yet the healthcare setting makes centralization uncomfortable: network traces may reveal institutional behavior, device usage, care workflows, and indirectly sensitive patient context.

Federated learning is attractive because each client can train on local data while a server coordinates model updates. In this project, the clients are simulated on one machine, but the architecture rehearses the core design question: how can multiple healthcare sites or device clusters learn a shared detector without pooling raw data?

## Dataset Deep-Dive

The dataset is CICIoMT2024, accessed through the preprocessed Kaggle mirror `adhil148912/ciciomt-processed-dataset`. The supplied project description identifies it as a realistic multi-protocol IoMT security benchmark with 40 devices and 18 attack scenarios across Wi-Fi, MQTT, and Bluetooth. The sampled notebook run uses 358,042 training rows and 80,709 test rows after preprocessing.

![Dataset label distribution]({figs['labels']})

The test set is extremely imbalanced: DDoS alone contributes 55,816 of 80,709 test samples, while ARP and MQTT have only 68 and 92 samples. This imbalance explains why overall accuracy can look strong even when minority-class recall remains weak.

## Architecture

![Two-stage pipeline]({figs['pipeline']})

Diagram A separates the federated CRNN training stage from the hybrid feature-extraction and Random Forest stage. The CRNN is:

| Step | Layer / Operation | Purpose |
|---|---|---|
| 1 | Reshape | Convert tabular feature vector into a sequence-like input. |
| 2 | Conv1D(32, kernel_size=3, ReLU) | Detect short local feature interactions. |
| 3 | MaxPooling1D | Compress local activations. |
| 4 | Dropout(0.3) | Regularize local feature learning. |
| 5 | Bidirectional LSTM(32) | Model dependencies over the reshaped feature sequence. |
| 6 | Dropout(0.3) | Reduce overfitting. |
| 7 | Dense(128, ReLU), `feature_layer` | Learn reusable 128-dimensional embeddings. |
| 8 | Dense(num_classes, softmax) | Stage 1 classifier over six labels. |

![FedAvg round]({figs['fedavg']})

In each FedAvg round, the server broadcasts global weights, each client trains locally for one epoch, clients upload updated weights, and the server averages them uniformly. Raw records do not move between clients and server in the simulation; only learned parameters move.

## Results

![Accuracy progression]({figs['progression']})

| Stage | Model | Key setup | Test accuracy |
|---|---|---|---|
| 1 | Federated CRNN | 5 clients, 10 rounds, 1 local epoch/round, Adam lr=0.001 | 77.07% |
| 2 | Hybrid RF default | Random Forest on 128-d CRNN embeddings, no hyperparameter tuning | 90.33% |
| 3 | Hybrid RF tuned | RandomizedSearchCV, 50 iterations x 3-fold CV, best RF params | 94.93% |

![Federated accuracy by round]({figs['rounds']})

Important evaluation note: the confusion matrix and class-wise precision/recall/F1 chart below evaluate the Stage 1 federated CRNN softmax output. They do not represent the final 94.93% tuned hybrid Random Forest. This was verified by matching supports in the diagnostic pass: 68 / 55,816 / 21,451 / 92 / 1,915 / 1,367 for ARP / DDoS / DoS / MQTT / Normal / Reconnaissance.

![Stage 1 confusion matrix]({figs['confusion']})

![Stage 1 class metrics]({figs['metrics']})

RandomizedSearchCV evaluated 50 candidates across 3-fold CV over `n_estimators` in {{50, 100, 150, 200}}, `max_depth` in {{10, 20, 30, None}}, `min_samples_split` in {{2, 5, 10}}, `min_samples_leaf` in {{1, 2, 4}}, and `criterion` in {{gini, entropy}}. Best parameters were `n_estimators=200`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `criterion='gini'`. Best CV accuracy was 95.61%, while final test accuracy was 94.93%.

## Honest Limitations

- Simulated FL: all five clients are shards on one machine.
- No differential privacy or secure aggregation: raw rows stay local, but model updates can still leak information under some attacks.
- No imbalance mitigation: the model does not implement class weighting, focal loss, resampling, calibrated thresholds, or per-class operating targets.
- CV/test gap to discuss: tuned RF CV accuracy is 95.61%, final test accuracy is 94.93%.
- Healthcare realism: IoMT traffic is relevant to healthcare infrastructure, but it is not EHR cohort construction, clinical normalization, or LLM-assisted chart abstraction.

## Company Profile & Fit

Current public positioning, verified on June 23, 2026: nference describes itself as an intelligence layer for clinical research, with nSights as a multimodal AI suite that uses longitudinal EHR to generate insights for clinical research, drug development, and predictive model development. Its public pages emphasize real-world data, real-world evidence, cohort design, reproducible data-science workflows, privacy-preserved access controls, and a secure workbench for data scientists.

The nference home and collaborations pages also emphasize healthcare partnerships, a federated AI network, patient privacy, regulatory compliance, and a "Data Under Glass" model where data remains within health-center premises. The June 9, 2026 news item describes MAIA as a federated AI program synthesizing biomedical knowledge from de-identified care patterns of over 30 million patients. The about page says nference partners with medical centers to turn rich, predominantly unstructured EMR data into technologies for personalized diagnostics and treatments.

![Federated paradigms comparison]({figs['paradigms']})

| JD signal | What this project demonstrates | What it does not demonstrate / better evidence |
|---|---|---|
| Python, Pandas, NumPy | Notebook loads parquet data, cleans values, scales features, encodes labels, and runs end-to-end ML experiments. | Production packaging is light; it is still primarily a research notebook. |
| scikit-learn | MinMaxScaler, LabelEncoder, Random Forest, RandomizedSearchCV, classification reports. | Does not show SQL-backed feature extraction. |
| Statistics and normalization | Uses scaling, class distributions, precision/recall/F1, CV vs. test reporting. | No clinical normalization vocabulary, unit harmonization, or EHR concept mapping. |
| Batch data pipelines | A repeatable notebook flow from data download to model training to evaluation. | Not an orchestrated Airflow/dbt/Spark pipeline. |
| Experiments and tracking | Compares three stages and reports round-by-round FL accuracy plus RF tuning. | No MLflow/W&B or formal experiment registry. |
| Git/reproducibility | Single notebook plus this generated PDF/source/assets package; clear run instructions. | Could be stronger with pinned requirements and modular scripts. |
| Healthcare privacy awareness | Federated design keeps raw client data local in simulation; limitations explicitly state no DP/secure aggregation. | No HIPAA implementation, BAAs, access-control model, or audit logging. |
| LLM workflows | None in this project; do not force the story. | Use mini-modern-llm and VoterPulse as stronger evidence for prompting, embeddings, retrieval, and LLM/RAG work. |
| Cohort building / EHR pipelines | Conceptual adjacency through healthcare data locality and privacy-aware analytics. | This is IoMT network security, not EHR cohort definition. Say that honestly. |

## Anticipated Interview Q&A

1. Why federated learning here? Because healthcare network data can be institutionally sensitive. Federated learning lets each simulated client train locally while the server aggregates weights, reducing the need to centralize raw IoMT traffic.
2. What is FedAvg mathematically? Each client starts from the global weights, trains locally, and returns updated weights. The server computes a weighted or uniform average of corresponding parameters. This notebook uses uniform averaging across five simulated clients.
3. Why a CRNN architecture? Conv1D can capture local feature interactions after reshaping the tabular vector, while the bidirectional LSTM can model longer dependencies across the sequence-like representation.
4. Why hybridize with Random Forest? The CRNN learns useful dense embeddings, while the RF can separate classes well in that learned feature space.
5. Why RandomizedSearchCV over GridSearchCV? Randomized search explores more combinations under a fixed budget and is usually more efficient than exhaustive grid search when only some hyperparameters dominate performance.
6. How would you fix minority-class performance? Start with class-weighted losses or focal loss, stratified/non-IID client analysis, oversampling or balanced RF variants, threshold tuning, and per-class recall targets.
7. Is this really privacy-preserving? It is privacy-preserving in architecture, but not formally private because there is no secure aggregation, differential privacy, or attack evaluation against model-update leakage.
8. How does this adapt to nference's EHR problem? The direct domain differs. The transferable ideas are data locality, reproducible pipelines, careful metrics, and privacy-aware distributed analytics.
9. What would you change if starting over? Modularize the notebook, add pinned dependencies, implement imbalance-aware training, evaluate non-IID client splits, add secure aggregation or DP experiments, and track runs with explicit seeds and artifacts.
10. What do you know about nference/nSights? nSights is nference's multimodal AI suite for longitudinal EHR-derived real-world insights, with emphasis on cohorts, reproducible workflows, privacy-preserved access, and federated AI/data collaboration.

## Smart Questions To Ask

- How does nference define the boundary between federated analytics, federated AI, and model training in current nSights workflows?
- For the Bangalore data scientist intern role, what does a typical EHR pipeline artifact look like?
- How are cleaning rules, cohort definitions, and clinical assumptions reviewed with clinicians or domain experts?
- What kinds of statistical normalization problems show up most often across health-system partners?
- Where are LLMs most useful today: cohort refinement, annotation, chart abstraction, retrieval, or analyst productivity?
- How does the team measure whether an AI-assisted workflow is reliable enough for clinical research use?
- What would make an intern project genuinely useful to the team by the end of the internship?

## Appendix

| Path | Purpose |
|---|---|
| `final_.ipynb` | Original project notebook and source of truth for code, stdout, and embedded images. |
| `output/pdf/notebook_extraction/` | Programmatic extraction of code cells, stdout, and embedded PNG outputs. |
| `output/pdf/figures/` | Generated diagrams and charts used in the PDF. |
| `output/pdf/assets/notebook_extracted/` | Raw embedded notebook PNGs copied for reuse/audit. |
| `output/pdf/nference_interview_prep_source.md` | Editable source notes and figure index. |
| `scripts/build_nference_interview_prep.py` | Reproducible PDF and figure generation script. |

Run `python3 scripts/build_nference_interview_prep.py` from the repository root to regenerate the figures, Markdown source, and final PDF.

## nference Sources Used

- nference home page, accessed June 23, 2026: https://nference.com/
- nSights product page, accessed June 23, 2026: https://nference.com/nsights
- Collaborations page, accessed June 23, 2026: https://nference.com/solutions
- About page, accessed June 23, 2026: https://nference.com/about-us
- News page, accessed June 23, 2026: https://nference.com/news
"""
    SOURCE_MD.write_text(md)


def register_fonts():
    candidates = [
        ("/System/Library/Fonts/Supplemental/Arial.ttf", "ArialCustom"),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "ArialCustom-Bold"),
    ]
    for path, name in candidates:
        if Path(path).exists():
            pdfmetrics.registerFont(TTFont(name, path))


class Rule(Flowable):
    def __init__(self, color=TEAL, width=1.2):
        super().__init__()
        self.color = colors.HexColor(color)
        self.width = width

    def wrap(self, availWidth, availHeight):
        self.availWidth = availWidth
        return availWidth, 8

    def draw(self):
        self.canv.setStrokeColor(self.color)
        self.canv.setLineWidth(self.width)
        self.canv.line(0, 4, self.availWidth, 4)


def make_styles():
    register_fonts()
    base_font = "ArialCustom" if "ArialCustom" in pdfmetrics.getRegisteredFontNames() else "Helvetica"
    bold_font = "ArialCustom-Bold" if "ArialCustom-Bold" in pdfmetrics.getRegisteredFontNames() else "Helvetica-Bold"
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleBig", fontName=bold_font, fontSize=27, leading=31, textColor=colors.HexColor(NAVY), alignment=TA_LEFT, spaceAfter=12))
    styles.add(ParagraphStyle(name="Subtitle", fontName=base_font, fontSize=13.5, leading=18, textColor=colors.HexColor(MUTED), spaceAfter=18))
    styles.add(ParagraphStyle(name="H1x", fontName=bold_font, fontSize=18, leading=22, textColor=colors.HexColor(NAVY), spaceBefore=8, spaceAfter=8))
    styles.add(ParagraphStyle(name="H2x", fontName=bold_font, fontSize=13.2, leading=16, textColor=colors.HexColor(TEAL), spaceBefore=8, spaceAfter=5))
    styles.add(ParagraphStyle(name="Bodyx", fontName=base_font, fontSize=9.7, leading=13.2, textColor=colors.HexColor(INK), spaceAfter=6))
    styles.add(ParagraphStyle(name="Small", fontName=base_font, fontSize=8.2, leading=10.5, textColor=colors.HexColor(MUTED), spaceAfter=4))
    styles.add(ParagraphStyle(name="Caption", fontName=base_font, fontSize=8.5, leading=11, textColor=colors.HexColor(MUTED), alignment=TA_CENTER, spaceBefore=4, spaceAfter=8))
    styles.add(ParagraphStyle(name="Callout", fontName=base_font, fontSize=9.2, leading=12.5, textColor=colors.HexColor(INK), backColor=colors.HexColor("#FFF8E8"), borderColor=colors.HexColor("#E6C66E"), borderWidth=0.7, borderPadding=7, spaceAfter=8))
    return styles


def P(text, style):
    return Paragraph(text, style)


def bullets(items, styles):
    return ListFlowable([ListItem(P(item, styles["Bodyx"]), bulletColor=colors.HexColor(TEAL)) for item in items], bulletType="bullet", start="circle", leftIndent=14)


def img(path, width=6.6 * inch):
    return Image(str(path), width=width, height=width * 0.62)


def img_tall(path, width=6.0 * inch):
    return Image(str(path), width=width, height=width * 1.14)


def img_custom(path, width, ratio):
    return Image(str(path), width=width, height=width * ratio)


def table(data, widths=None, font_size=8.0):
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 2.4),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8DEE6")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F9FC")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.setFont("Helvetica", 7.5)
    if doc.page > 1:
        canvas.drawString(0.62 * inch, 0.38 * inch, "Context-Aware Federated Intrusion Detection - nference interview prep")
        canvas.drawRightString(7.9 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(figs):
    styles = make_styles()
    doc = SimpleDocTemplate(
        str(PDF),
        pagesize=letter,
        rightMargin=0.58 * inch,
        leftMargin=0.58 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.58 * inch,
        title="nference Interview Prep",
        author="Shiva Shant",
    )
    story = []
    story += [
        Spacer(1, 0.35 * inch),
        P("Context-Aware Federated Intrusion Detection for Decentralized Smart Healthcare", styles["TitleBig"]),
        P("Privacy-preserving IoMT intrusion detection with a federated CRNN and tuned hybrid Random Forest", styles["Subtitle"]),
        Rule(GOLD, 2),
        Spacer(1, 0.18 * inch),
        P("<b>Prepared for:</b> nference Intern Data Scientist interview", styles["Bodyx"]),
        P("<b>Candidate:</b> Shiva Shant", styles["Bodyx"]),
        P("<b>Primary deliverable:</b> polished PDF plus editable source and reusable generated figures", styles["Bodyx"]),
        Spacer(1, 0.35 * inch),
        img_custom(figs["pipeline"], 6.6 * inch, 1.05),
        P("Diagram A. The project begins with preprocessed CICIoMT2024 traffic, trains a federated CRNN through FedAvg, reuses the 128-dimensional feature_layer embeddings, and improves final classification with a tuned Random Forest.", styles["Caption"]),
        PageBreak(),
    ]

    story += [P("Executive Summary", styles["H1x"]), Rule()]
    story += [
        P("The project is a privacy-aware intrusion detection pipeline for Internet of Medical Things traffic. It simulates five clients, each training a local CRNN on its own shard, then aggregates weights with vanilla FedAvg for 10 communication rounds. The federated CRNN reaches 77.07% test accuracy. The stronger final model uses the CRNN's 128-dimensional pre-softmax feature_layer as a learned representation and trains a Random Forest on those embeddings. After RandomizedSearchCV tuning, the hybrid model reaches 94.93% test accuracy across six classes.", styles["Bodyx"]),
        P("The interview story is not just 'I trained a classifier.' It is: I can reason about healthcare data locality, distributed learning, imbalanced clinical/security labels, experiment reproducibility, and the honest limits of privacy-preserving claims. That maps well to nference because the company builds AI platforms around healthcare data that should remain governed, privacy-preserved, and analytically useful.", styles["Bodyx"]),
        P("The key nuance to say clearly: nference's nSights is better understood as a federated data/query and AI platform for real-world evidence workflows, while this GitHub project implements federated learning via model-weight aggregation. Both reduce raw patient-level data centralization, but the technical mechanisms differ.", styles["Callout"]),
        P("30-second pitch", styles["H2x"]),
        P("I built a two-stage intrusion detection system for decentralized smart healthcare. Stage 1 trains a CRNN through FedAvg across five simulated clients, so raw IoMT traffic stays local. Stage 2 turns the trained CRNN into a feature extractor and trains a tuned Random Forest on the learned embeddings, improving accuracy from 77.07% to 94.93%. The project demonstrates healthcare-aware ML thinking, reproducible Python experimentation, and an honest understanding of what federated learning does and does not guarantee.", styles["Bodyx"]),
        PageBreak(),
    ]

    story += [P("Problem & Motivation", styles["H1x"]), Rule()]
    story += [
        P("Smart healthcare environments connect monitors, wearables, infusion systems, imaging devices, and gateways. These IoMT devices create valuable operational data, but they also expand the attack surface. A centralized intrusion detector can work technically, yet the healthcare setting makes centralization uncomfortable: network traces may reveal institutional behavior, device usage, care workflows, and indirectly sensitive patient context.", styles["Bodyx"]),
        P("Federated learning is attractive because each client can train on local data while a server coordinates model updates. In this project, the clients are simulated on one machine, but the architecture rehearses the core design question: how can multiple healthcare sites or device clusters learn a shared detector without pooling raw data?", styles["Bodyx"]),
        bullets([
            "<b>Security need:</b> classify attack traffic across ARP, DDoS, DoS, MQTT, Normal, and Reconnaissance classes.",
            "<b>Healthcare need:</b> respect local data control and privacy expectations.",
            "<b>ML need:</b> handle a heavily imbalanced benchmark where DDoS and DoS dominate minority classes such as ARP and MQTT.",
        ], styles),
        PageBreak(),
    ]

    story += [P("Dataset Deep-Dive", styles["H1x"]), Rule()]
    story += [
        P("The dataset is CICIoMT2024, accessed through the preprocessed Kaggle mirror `adhil148912/ciciomt-processed-dataset`. The supplied project description identifies it as a realistic multi-protocol IoMT security benchmark with 40 devices and 18 attack scenarios across Wi-Fi, MQTT, and Bluetooth. The sampled notebook run uses 358,042 training rows and 80,709 test rows after preprocessing.", styles["Bodyx"]),
        img_custom(figs["labels"], 6.7 * inch, 0.52),
        P("Label distribution. The test set is extremely imbalanced: DDoS alone contributes 55,816 of 80,709 test samples, while ARP and MQTT have only 68 and 92 samples. This imbalance explains why overall accuracy can look strong even when minority-class recall remains weak.", styles["Caption"]),
        P("The preprocessing path is intentionally simple: replace infinite values, drop missing rows, scale numerical features with MinMaxScaler, and encode labels with LabelEncoder. That makes the pipeline easy to explain in an interview, but it also means class imbalance handling is not yet engineered into the experiment.", styles["Bodyx"]),
        PageBreak(),
    ]

    story += [P("Architecture", styles["H1x"]), Rule()]
    story += [
        img_tall(figs["pipeline"], 5.75 * inch),
        P("Diagram A. Two visually distinct zones separate the federated CRNN training stage from the hybrid feature-extraction and Random Forest stage. This helps frame the project as a pipeline rather than a single model.", styles["Caption"]),
        PageBreak(),
        P("CRNN layer specification", styles["H2x"]),
        table([
            ["Step", "Layer / Operation", "Purpose"],
            ["1", "Reshape", "Convert tabular feature vector into a sequence-like input for Conv1D/LSTM layers."],
            ["2", "Conv1D(32, kernel_size=3, ReLU)", "Detect short local feature interactions in network-flow fields."],
            ["3", "MaxPooling1D", "Compress local activations and reduce sequence length."],
            ["4", "Dropout(0.3)", "Regularize local feature learning."],
            ["5", "Bidirectional LSTM(32)", "Model dependencies in both directions over the reshaped feature sequence."],
            ["6", "Dropout(0.3)", "Reduce overfitting before dense representation learning."],
            ["7", "Dense(128, ReLU), name='feature_layer'", "Learn reusable 128-dimensional embeddings."],
            ["8", "Dense(num_classes, softmax)", "Stage 1 classifier over six labels."],
        ], [0.55 * inch, 2.35 * inch, 4.1 * inch], 7.7),
        PageBreak(),
        img_custom(figs["fedavg"], 6.7 * inch, 0.58),
        P("Diagram B. In each FedAvg round, the server broadcasts global weights, each client trains locally for one epoch, clients upload updated weights, and the server averages them uniformly. This is the whiteboard version to use if asked to explain the federated loop.", styles["Caption"]),
        P("Mathematically, vanilla FedAvg updates the global model by averaging client parameters after local training. In this notebook the aggregation is uniform across five simulated clients, so the server computes a simple average of corresponding weights. Raw records do not move between clients and server in the simulation; only learned parameters move.", styles["Bodyx"]),
        PageBreak(),
    ]

    story += [P("Results", styles["H1x"]), Rule()]
    story += [
        img_custom(figs["progression"], 6.2 * inch, 0.55),
        P("Accuracy progression. The tuned hybrid model is the final reported model: Federated CRNN 77.07%, default hybrid RF 90.33%, tuned hybrid RF 94.93%.", styles["Caption"]),
        table([
            ["Stage", "Model", "Key setup", "Test accuracy"],
            ["1", "Federated CRNN", "5 clients, 10 rounds, 1 local epoch/round, Adam lr=0.001", "77.07%"],
            ["2", "Hybrid RF default", "Random Forest on 128-d CRNN embeddings, no hyperparameter tuning", "90.33%"],
            ["3", "Hybrid RF tuned", "RandomizedSearchCV, 50 iterations x 3-fold CV, best RF params", "94.93%"],
        ], [0.55 * inch, 1.45 * inch, 4.0 * inch, 1.0 * inch], 7.8),
        Spacer(1, 0.08 * inch),
        img_custom(figs["rounds"], 6.6 * inch, 0.52),
        P("Federated learning curve. Stage 1 improves from 72.75% in round 1 to 77.07% in round 10, with small late-round fluctuations that are normal in a simple FedAvg simulation.", styles["Caption"]),
        PageBreak(),
        P("Important evaluation note", styles["H2x"]),
        P("The confusion matrix and class-wise precision/recall/F1 chart below evaluate the Stage 1 federated CRNN softmax output. They do not represent the final 94.93% tuned hybrid Random Forest. This was verified by matching supports in the diagnostic pass: 68 / 55,816 / 21,451 / 92 / 1,915 / 1,367 for ARP / DDoS / DoS / MQTT / Normal / Reconnaissance.", styles["Callout"]),
        img_custom(figs["confusion"], 5.9 * inch, 0.82),
        P("Stage 1 confusion matrix. The CRNN identifies DDoS, Normal, and Reconnaissance strongly, but confuses many DoS samples as DDoS and struggles with minority ARP and MQTT cases.", styles["Caption"]),
        PageBreak(),
        img_custom(figs["metrics"], 6.7 * inch, 0.52),
        P("Stage 1 per-class metrics. Minority classes expose the real weakness: MQTT recall is 0.06 and DoS recall is 0.10, even though overall Stage 1 accuracy is 77.07%.", styles["Caption"]),
        P("Tuned Random Forest details", styles["H2x"]),
        P("RandomizedSearchCV evaluated 50 candidates across 3-fold CV over n_estimators in {50, 100, 150, 200}, max_depth in {10, 20, 30, None}, min_samples_split in {2, 5, 10}, min_samples_leaf in {1, 2, 4}, and criterion in {gini, entropy}. Best parameters were n_estimators=200, max_depth=None, min_samples_split=2, min_samples_leaf=1, criterion='gini'. Best CV accuracy was 95.61%, while final test accuracy was 94.93%.", styles["Bodyx"]),
        PageBreak(),
    ]

    story += [P("Honest Limitations", styles["H1x"]), Rule()]
    story += [
        bullets([
            "<b>Simulated FL:</b> all five clients are shards on one machine. There is no real network, site authentication, dropout, straggler handling, or production coordinator.",
            "<b>No differential privacy or secure aggregation:</b> raw rows stay local, but model updates can still leak information under some attacks. The correct claim is privacy-preserving architecture, not formal privacy proof.",
            "<b>No imbalance mitigation:</b> the model does not implement class weighting, focal loss, resampling, calibrated thresholds, or per-class operating targets.",
            "<b>CV/test gap to discuss:</b> tuned RF CV accuracy is 95.61%, final test accuracy is 94.93%. That gap is small, but still worth naming as a healthy reproducibility check.",
            "<b>Healthcare realism:</b> IoMT traffic is relevant to healthcare infrastructure, but it is not EHR cohort construction, clinical normalization, or LLM-assisted chart abstraction.",
        ], styles),
        P("Best next steps would be secure aggregation, DP-SGD or privacy accounting, client-level non-IID experiments, imbalance-aware objectives, threshold tuning for minority attacks, and deployment-style evaluation under site drift.", styles["Bodyx"]),
        PageBreak(),
    ]

    story += [P("Company Profile & Fit", styles["H1x"]), Rule()]
    story += [
        P("Current public positioning, verified on June 23, 2026: nference describes itself as an intelligence layer for clinical research, with nSights as a multimodal AI suite that uses longitudinal EHR to generate insights for clinical research, drug development, and predictive model development. Its public pages emphasize real-world data, real-world evidence, cohort design, reproducible data-science workflows, privacy-preserved access controls, and a secure workbench for data scientists.", styles["Bodyx"]),
        P("The nference home and collaborations pages also emphasize healthcare partnerships, a federated AI network, patient privacy, regulatory compliance, and a 'Data Under Glass' model where data remains within health-center premises. The June 9, 2026 news item describes MAIA as a federated AI program synthesizing biomedical knowledge from de-identified care patterns of over 30 million patients. The about page says nference partners with medical centers to turn rich, predominantly unstructured EMR data into technologies for personalized diagnostics and treatments.", styles["Bodyx"]),
        P("Sources used: nference home page, nSights page, collaborations page, about page, and news page, all accessed June 23, 2026. Some network-membership specifics supplied in the prompt, such as the exact 40M+ patient journey figure and named health-system network list, were treated as supplied context where not fully visible in the public pages retrieved.", styles["Small"]),
        img_custom(figs["paradigms"], 6.7 * inch, 0.62),
        P("Diagram C. The project is related to nference's privacy-aware data strategy, but the federation layer is different: nSights federates data/query access for real-world evidence workflows, while this project federates model training by averaging client weights.", styles["Caption"]),
        PageBreak(),
        P("JD-to-project mapping", styles["H2x"]),
        table([
            ["JD signal", "What this project demonstrates", "What it does not demonstrate / better evidence"],
            ["Python, Pandas, NumPy", "Notebook loads parquet data, cleans values, scales features, encodes labels, and runs end-to-end ML experiments.", "Production packaging is light; it is still primarily a research notebook."],
            ["scikit-learn", "MinMaxScaler, LabelEncoder, Random Forest, RandomizedSearchCV, classification reports.", "Does not show SQL-backed feature extraction."],
            ["Statistics and normalization", "Uses scaling, class distributions, precision/recall/F1, CV vs. test reporting.", "No clinical normalization vocabulary, unit harmonization, or EHR concept mapping."],
            ["Batch data pipelines", "A repeatable notebook flow from data download to model training to evaluation.", "Not an orchestrated Airflow/dbt/Spark pipeline."],
            ["Experiments and tracking", "Compares three stages and reports round-by-round FL accuracy plus RF tuning.", "No MLflow/W&B or formal experiment registry."],
            ["Git/reproducibility", "Single notebook plus this generated PDF/source/assets package; clear run instructions.", "Could be stronger with pinned requirements and modular scripts."],
            ["Healthcare privacy awareness", "Federated design keeps raw client data local in simulation; limitations explicitly state no DP/secure aggregation.", "No HIPAA implementation, BAAs, access-control model, or audit logging."],
            ["LLM workflows", "None in this project; do not force the story.", "Use mini-modern-llm and VoterPulse as stronger evidence for prompting, embeddings, retrieval, and LLM/RAG work."],
            ["Cohort building / EHR pipelines", "Conceptual adjacency through healthcare data locality and privacy-aware analytics.", "This is IoMT network security, not EHR cohort definition. Say that honestly."],
        ], [1.35 * inch, 2.8 * inch, 2.9 * inch], 6.8),
        PageBreak(),
    ]

    story += [P("Anticipated Interview Q&A", styles["H1x"]), Rule()]
    qas = [
        ("Why federated learning here?", "Because healthcare network data can be institutionally sensitive. Federated learning lets each simulated client train locally while the server aggregates weights, reducing the need to centralize raw IoMT traffic."),
        ("What is FedAvg mathematically?", "Each client starts from the global weights, trains locally, and returns updated weights. The server computes a weighted or uniform average of corresponding parameters. This notebook uses uniform averaging across five simulated clients."),
        ("Why a CRNN architecture?", "Conv1D can capture local feature interactions after reshaping the tabular vector, while the bidirectional LSTM can model longer dependencies across the sequence-like representation. It is a pragmatic architecture for structured flow features."),
        ("Why hybridize with Random Forest?", "The CRNN learns useful dense embeddings, but the RF can separate classes well in that learned feature space and is robust for tabular-style decision boundaries. The jump from 77.07% to 90.33% suggests the embeddings carry signal the RF uses effectively."),
        ("Why RandomizedSearchCV over GridSearchCV?", "The RF search space has multiple dimensions. Randomized search explores more combinations under a fixed budget and is usually more efficient than exhaustive grid search when only some hyperparameters dominate performance."),
        ("How would you fix minority-class performance?", "I would start with class-weighted losses or focal loss in the CRNN, stratified/non-IID client analysis, oversampling or balanced RF variants, threshold tuning, and per-class recall targets rather than optimizing accuracy alone."),
        ("Is this really privacy-preserving?", "It is privacy-preserving in architecture because raw client data does not leave local shards. It is not formally private because there is no secure aggregation, differential privacy, or attack evaluation against gradient/model-update leakage."),
        ("How does this adapt to nference's EHR problem?", "The direct domain differs: IoMT security rather than EHR cohort analytics. The transferable ideas are data locality, reproducible pipelines, careful metrics, and privacy-aware distributed analytics. For EHR, I would focus on cohort definitions, normalization, missingness, temporal windows, and clinical validation."),
        ("What would you change if starting over?", "I would modularize the notebook, add pinned dependencies, implement imbalance-aware training, evaluate non-IID client splits, add secure aggregation or DP experiments, and track runs with explicit seeds and artifacts."),
        ("What do you know about nference/nSights?", "nSights is nference's multimodal AI suite for longitudinal EHR-derived real-world insights. Public pages emphasize cohort construction, reproducible data-science workflows, privacy-preserved access, and federated AI/data collaboration with health systems."),
        ("Why did the final RF beat the neural softmax head?", "The CRNN feature_layer appears to learn useful representations, while the RF makes stronger non-linear partitions in that representation space. This is common when a neural feature extractor is paired with a tree ensemble for tabular-like data."),
        ("What metric would you optimize in production?", "Not raw accuracy alone. I would define class-specific recall/precision targets around operational risk, especially for rare attacks, then monitor macro F1, per-class recall, false-alarm cost, and site-level drift."),
    ]
    for q, a in qas[:6]:
        story += [P(q, styles["H2x"]), P(a, styles["Bodyx"])]
    story += [PageBreak()]
    for q, a in qas[6:]:
        story += [P(q, styles["H2x"]), P(a, styles["Bodyx"])]
    story += [PageBreak()]

    story += [P("Smart Questions To Ask", styles["H1x"]), Rule()]
    story += [
        bullets([
            "How does nference define the boundary between federated analytics, federated AI, and model training in current nSights workflows?",
            "For the Bangalore data scientist intern role, what does a typical EHR pipeline artifact look like: SQL cohort logic, Python notebooks, production jobs, or validation reports?",
            "How are cleaning rules, cohort definitions, and clinical assumptions reviewed with clinicians or domain experts?",
            "What kinds of statistical normalization problems show up most often across health-system partners?",
            "Where are LLMs most useful today: cohort refinement, annotation, chart abstraction, retrieval, or analyst productivity?",
            "How does the team measure whether an AI-assisted workflow is reliable enough for clinical research use?",
            "What would make an intern project genuinely useful to the team by the end of the internship?",
        ], styles),
        PageBreak(),
    ]

    story += [P("Appendix", styles["H1x"]), Rule()]
    story += [
        P("Repo structure", styles["H2x"]),
        table([
            ["Path", "Purpose"],
            ["final_.ipynb", "Original project notebook and source of truth for code, stdout, and embedded images."],
            ["output/pdf/notebook_extraction/", "Programmatic extraction of code cells, stdout, and embedded PNG outputs."],
            ["output/pdf/figures/", "Generated diagrams and charts used in the PDF."],
            ["output/pdf/assets/notebook_extracted/", "Raw embedded notebook PNGs copied for reuse/audit."],
            ["output/pdf/nference_interview_prep_source.md", "Editable source notes and figure index."],
            ["scripts/build_nference_interview_prep.py", "Reproducible PDF and figure generation script."],
        ], [2.25 * inch, 4.65 * inch], 7.6),
        P("How to run", styles["H2x"]),
        P("Run `python3 scripts/build_nference_interview_prep.py` from the repository root. The script generates figures, writes the editable Markdown source, and builds `output/pdf/nference_interview_prep.pdf`.", styles["Bodyx"]),
        P("Tech stack", styles["H2x"]),
        P("Notebook: TensorFlow/Keras, scikit-learn, pandas, NumPy, matplotlib, seaborn, Kaggle API, Google Colab, TPU v5e. Document build: Python, Matplotlib, ReportLab, Pillow-compatible image handling, and Poppler for render verification.", styles["Bodyx"]),
        P("Notebook cross-check", styles["H2x"]),
        P("The final document uses the sampled 358,042/80,709 run and the 10-round FL output. Older notebook cells from exploratory runs are preserved in the extraction audit but excluded from headline metrics.", styles["Bodyx"]),
    ]

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)


def main():
    ensure_dirs()
    figs = generate_figures()
    write_source_md(figs)
    build_pdf(figs)
    print(PDF)
    print(SOURCE_MD)
    for name, path in figs.items():
        print(name, path)


if __name__ == "__main__":
    main()
