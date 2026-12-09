# benchmark_ssl — SSL Pretraining Analysis & Signal Tests

Diagnostic tools for self-supervised pretraining on vanvliet cell tracking data.

## Project layout

```
benchmark_ssl/
├── src/                  # Python source (importable as src.*)
│   ├── data/             # Feature extraction, frame loading, SSL dataset
│   ├── distortions/      # Augmentation pipeline (6 distortion families)
│   ├── models/           # CellEmbedder, attention modules, ScaledCNN
│   ├── training/         # SSL pretrainer, multi-config trainer
│   ├── analysis/         # Pretext probes, KNN feature probes, diagnostics
│   ├── edge_probing/     # Edge probing harness (unified_edge_probe, etc.)
│   ├── cnn_encoder/      # CNN pretraining, convergence, cross-dataset eval
│   ├── etultra_dynaclr/  # DynaCLR feature adapter for the Et-Ultra fork
│   └── mini_trackastra/  # Mini trackastra pretext experiments
├── slurm/                # HPC submission scripts
├── configs/              # YAML configuration
├── tests/                # Unit and integration tests
└── docs/                 # REPRODUCTION.md, results_analysis.md, etultra_bridge.md
```

## Setup

```bash
uv sync
```

## Usage

All entry points are invoked via `python -m src.<module>`:

### 1. Edge-probe benchmark (GPU)
```bash
python -m src.edge_probing.unified_edge_probe --features all --probe both --epochs 200 --cv-folds 5
```
5-fold CV edge probe over the registered feature families (regionprops,
HOCT, CNN-NT-Xent, end-to-end CNN, DINOv2).

### 2. KNN feature probes (GPU)
```bash
python -m src.analysis.feature_probe_knn --protocol frame_cv
python -m src.analysis.feature_probe_knn --protocol loco
```
Frame-pair cross-validation and leave-one-condition-out probes over the
registered feature rows.

### 3. Pretext sample-efficiency test (GPU)
```bash
python -m src.analysis.pretext_sample_efficiency_test
```
Single pre-registered run testing whether corrected pretext pretraining
improves low-label downstream association.

### 4. SSL pretraining (GPU)
```bash
python -m src.training.ssl_pretrainer
python -m src.training.ssl_trainer
python -m src.training.ssl_trainer_multi
```
SimCLR-style NT-Xent pretraining of `CellEmbedder`, plus the multi-config
associaton-matrix variant. Each module documents its flags in `--help`.

### 5. HPC experiments
```bash
sbatch slurm/h100_conv_race.slurm        # H100 convergence race
sbatch slurm/cross_dataset_eval.slurm    # Cross-dataset evaluation
sbatch slurm/unified_edge_probe.slurm    # Unified edge probe (H100)
```

### 6. Run tests
```bash
pytest tests/
```

## Subpackage overview

| Subpackage | Key symbols | Purpose |
|---|---|---|
| `src.data` | `SSLDataset`, `collate_ssl`, `features_from_frame`, `load_experiment_frames`, `extract_*` | Data loading and feature extraction |
| `src.distortions` | `DistortionPipeline`, `AffineDistortion`, `JitterDistortion`, etc. | Augmentation pipeline (6 families) |
| `src.models` | `CellEmbedder`, `ScaledCNN`, `RotaryPositionalEncoding`, `SparseGatherAttention`, etc. | Model architectures |
| `src.training` | `ssl_pretrainer`, `ssl_trainer_multi`, `ssl_trainer` | SSL training scripts |
| `src.analysis` | `feature_probe`, `feature_probe_knn`, `knn_probe`, `knn_candidates`, `pretext_*`, `plot_ssl` | Feature probes, pretext diagnostics and plotting |
| `src.edge_probing` | `unified_edge_probe`, `harness.registry`, `harness.evaluation` | Edge probing framework |
| `src.cnn_encoder` | `cnn_ssl`, `h100_convergence`, `cross_dataset_eval` | CNN-specific experiments |
| `src.etultra_dynaclr` | `dynaclr_features`, `fork_registry_bridge` | DynaCLR feature adapter for the Et-Ultra fork |
| `src.mini_trackastra` | `end_to_end`, `end_to_end_bce` | Mini trackastra pretext experiments |

## Key findings (vanvliet)

- **7D regionprops**: gap=0.047 — insufficient for contrastive learning (confirmed by prior NT-Xent collapse)
- **DINOv2 patch features (384D)**: gap=0.29 — 6.2x improvement
- **Micro-SSL on hard pipeline** (affine+jitter+dropout): gap improved 0.04 → 0.36 (+0.32) in 200 steps
- **Generalization**: val gap +0.095 on held-out frames (genuine learning, not memorization)
- Fine-tuning convergence speedup expected from DINO+SSL pretraining

## Distortion Families

| Family | Effect | Preserves cell identity? |
|--------|--------|--------------------------|
| Affine | Rotation, scale, shear | Modifies shape features proportionally |
| Elastic | Non-linear local warp | Slightly perturbs features |
| Jitter | Per-cell random shift | Features unchanged (hardest for identity) |
| Dropout | Random cell removal | Teaches robustness to missing cells |
| Photometric | Intensity scale/shift | Only affects intensity features |
| Feature noise | Gaussian feature noise | Prevents shortcut memorization |

## Documentation

- `docs/REPRODUCTION.md` — complete reproduction guide for all experiments
- `docs/results_analysis.md` — analysis of historical results
- `docs/etultra_bridge.md` — DynaCLR → Et-Ultra feature-injection bridge

## References

- ASCENT (Han & Lu 2025): CVF — contrastive SSL for C. elegans neuron tracking
- Cell-DINO (Moutakanni et al. 2025): PLOS Comp Bio — DINOv2 SSL on cell microscopy
- Trackastra (Gallusser & Weigert 2024): ECCV — transformer-based cell tracking
