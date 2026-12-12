# QPrint: Side-Channel Fingerprinting of Simulated Quantum AI Workloads Across Heterogeneous Devices



## Overview

Hybrid quantum machine learning (QML) models are often served on classical simulators running on shared, heterogeneous hardware. QPrint is a **passive, hierarchical side-channel attack** that uses only user-level runtime telemetry (latency, CPU and memory utilization, software energy estimates) to infer what such a service computes:

- **Level 1 (computational paradigm):** is the inference service purely classical, or does it include simulated quantum-circuit execution?
- **Level 2 (hidden properties):** for quantum workloads, what is the **qubit count** (1–5) and the **variational circuit family** (4 ansatz families)?

We evaluate a five-tier attacker capability ladder, from classifiers trained on other hardware to a zero-profiling attacker that prompts an open-weight LLM. We also evaluate six countermeasures against non-adaptive, adaptive, aggregating, and LLM attackers.

---

## Repository structure

```
.
├── models/                        # Victim models: classical and hybrid vision models, VQC classifiers, checkpoints
├── qprint_classical_classifiers/  # Tabular attackers: Random Forest, Extra Trees, Gradient Boosting / HGB, SVM (RBF)
├── qprint_quantum_classifiers/    # Level-2 VQC workloads (4 families x 1-5 qubits) and their telemetry collection
├── QPrint_defense/                # Countermeasure simulations and adaptive / LLM attacker evaluation
├── requirements.txt               # Python dependencies
└── .gitignore
```

| Folder | Purpose |
|---|---|
| `models/` | Victim workloads. Level 1: a four-layer CNN and YOLO26n-CLS, plus their hybrid counterparts QCNN and QYOLO (five-qubit PennyLane heads). Level 2: the 20 VQC classifiers. |
| `qprint_classical_classifiers/` | Training and leave-one-device-out evaluation of the tabular attackers on the telemetry features; feature-set ablations; per-device accuracy. |
| `qprint_quantum_classifiers/` | Definitions of the four VQC families, training on the 8×8 Digits task (digits 0 vs. 1), and per-inference telemetry collection. |
| `QPrint_defense/` | The six simulated countermeasures, the non-adaptive / adaptive / aggregated (k = 25) attackers, and the zero-shot LLM attacker before and after defenses. |

---

## Victim workloads

### Level 1: classical vs. hybrid vision models
| Model | Type | Quantum head |
|---|---|---|
| CNN (4 layers) | Classical | – |
| YOLO26n-CLS | Classical | – |
| QCNN | Hybrid | 5 qubits, Hadamard + RY encoding, alternating CNOT/CZ, 4 layers |
| QYOLO | Hybrid | 5 qubits, data re-uploading head on the pretrained YOLO26n-CLS backbone, ring CNOT, 4 layers |

Datasets: MNIST, Fashion-MNIST, CIFAR-10. Each device records 1,000 inferences per model and dataset (12,000 records per device; 120,000 in total over 10 devices).

### Level 2: VQC configurations
Four ansatz families × five qubit counts = **20 configurations**, each with 4 trainable layers, trained on 288 samples and run on 72 inference inputs.

| Family | Gates per inference (n qubits) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| RY-RZ Linear | 10n − 4 | 6 | 16 | 26 | 36 | 46 |
| RX-RY Ring | 18n (n ≥ 2) | 14 | 36 | 54 | 72 | 90 |
| Hardware-Efficient CZ | 18n − 4 | 14 | 32 | 50 | 68 | 86 |
| Data Re-uploading | 16n − 4 | 12 | 28 | 44 | 60 | 76 |

All circuits are simulated with PennyLane's statevector simulator; no physical QPU is used.

---

## Devices

26 devices spanning Intel, AMD, and ARM processors and five operating systems (Windows, Ubuntu, Raspberry Pi OS 64-bit, Rocky Linux, AlmaLinux):

- **Edge:** Raspberry Pi 3 and 4; Jetson Nano; Jetson AGX Xavier
- **Server:** Dell PowerEdge R750xa
- **Workstations and desktops:** Alienware Aurora R11, R15, R16, R18; Precision Tower 5810, Precision 5860, 3660, 3680 Towers; Pro Max Tower T2; OptiPlex 5000, 5090, 7020, 7040, 9010 AIO, 9020, 9020 SFF; Inspiron 3520, 7445; XPS 13; Lenovo ThinkStation P3 and P8

Memory tiers: low (< 8 GB, 6 devices), mid (8 to < 32 GB, 15), high (≥ 32 GB, 5). Level 2 uses all 26 devices; Level 1 uses the 10 devices that could complete every classical and hybrid workload.

---

## Telemetry features

| Category | Feature | Description |
|---|---|---|
| Latency | `execution_time_sec` | Inference execution time (s) |
| CPU | `cpu_usage_pct`, `cpu_clock_mhz`, `cpu_temp_c`, `cpu_cores_used` | Utilization, clock, temperature, active cores |
| Memory | `ram_usage_pct`, `memory_footprint_mb` | System RAM utilization, process memory footprint |
| Energy | `cpu_energy_kwh`, `gpu_energy_kwh`, `ram_energy_kwh`, `total_energy_kwh`, `watts_estimated` | CodeCarbon estimates (interval-averaged) |

Latency, CPU, and memory statistics come from `psutil`; energy comes from CodeCarbon. Level 1 uses 10 features (no `gpu_energy_kwh`, `watts_estimated`); Level 2 uses 11 (no `cpu_temp_c`). Dataset, model, device, and checkpoint identifiers are kept for auditing only and are **never** classifier inputs.

> **Collection-order caveat.** On every device, workloads ran sequentially in one process and in a fixed order. Process memory footprint drifts with run position (median within-device Spearman ρ = 0.99 at Level 2), so memory features can encode *when* a configuration ran rather than *what* it computed. Use the drift-robust feature sets (timing, CPU, energy) for any claim about genuine leakage. For new collections, run each configuration in a fresh process and in a randomized order.

---

## Evaluation protocol

- **Device-disjoint (leave-one-device-out):** in each fold, all records from one device form the test set; imputation, scaling, model selection, and threshold calibration use training devices only.
- **Classifiers:** Random Forest, Extra Trees, Gradient Boosting, histogram-based gradient boosting (HGB), RBF-SVM, and a fine-tuned DistilBERT on textual serializations of the features.
- **Metrics:** accuracy, macro precision / recall / F1, MCC, Cohen's κ, mutual information (bits).
- **Chance levels:** 50% (paradigm), 20% (qubit count), 25% (circuit family).

### Attacker capability ladder
| Attacker | Knowledge beyond the victim's telemetry |
|---|---|
| A0 Unseen device | Labelled profiles from other hardware |
| A1 Host calibration | + times a public reference circuit on the victim's host |
| A2 Repeated observations | + averages k = 25 inferences of the same victim |
| A3 Matched hardware | Labelled profiles from the victim's device type |
| A4 Zero-profiling LLM | No profiles; public gate counts, host description, one reference timing |

---

## Key results

| Attacker | Paradigm | Qubits | Family |
|---|---|---|---|
| A0 unseen, all features | 86.6 | 37.7 | 47.1 |
| A0 drift-robust features | 85.7 | 31.0 | 29.8 |
| A0 time only | 81.7 | 28.4 | 24.6 |
| A1 host calibration (time) | – | 54.9 | 35.8 |
| A2 + 25 observations | – | 59.2 | 40.1 |
| A3 matched hardware (time) | – | 76.1 | 50.2 |
| A4 zero-profiling LLM (best) | 71.2 | 40.5 | 25.6 |
| Chance | 50.0 | 20.0 | 25.0 |

- **Paradigm** leaks robustly; execution time alone gives 81.7%.
- **Qubit count** genuinely leaks through timing and survives the removal of drift-prone features.
- **Circuit family** leakage on unseen devices is mostly a collection-order artifact; it is recoverable only on matched hardware.
- **Countermeasures:** cluster padding hides qubit count at 44–68% latency overhead; hiding the paradigm costs several times the inference latency; zero-mean reporting noise is averaged away; bucketed padding defeats a non-adaptive classifier (60.0% → 29.5%) but leaves the LLM attacker's qubit-count accuracy statistically unchanged.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Main dependencies include PennyLane, PyTorch, scikit-learn, Hugging Face Transformers (DistilBERT), psutil, and CodeCarbon. The zero-shot LLM attacker uses locally hosted open-weight models (Qwen2.5 14B, Phi-4 14B, gpt-oss 20B) at temperature 0.

---

## Reproducing the pipeline

1. **Train the victim models** in `models/` and `qprint_quantum_classifiers/`.
2. **Collect telemetry** on each device by running the instrumented inference loops (Level 1: vision models; Level 2: 20 VQC configurations × 72 inputs).
3. **Merge per-device telemetry** into one table, keeping the device identifier only for grouping.
4. **Evaluate attackers** with leave-one-device-out cross-validation in `qprint_classical_classifiers/` (full-feature, drift-robust, and timing-only feature sets).
5. **Evaluate countermeasures** and adaptive / LLM attackers in `QPrint_defense/`.

See the scripts in each folder for exact entry points and arguments.

---

## Ethical considerations

All experiments ran on devices under the authors' control. No third-party system, service, or user was observed or probed, and no human subjects or personal data were involved. The attack relies on telemetry that operating systems and monitoring tools expose by default rather than on a vulnerability in a specific product. The countermeasure evaluation is provided to help platform operators assess and reduce exposure.


