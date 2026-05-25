# MHN-KWS: Modern Hopfield Network for Noise-Robust Keyword Spotting

This project investigates the use of Modern Hopfield Networks (MHN) as a
feature-level denoising module for keyword spotting (KWS) systems.

## Key Findings

- MHN's attractor dynamics can denoise CNN features, improving robustness
  in high-noise environments (perturbation ratio > 0.71)
- At perturbation ratio 1.78, CNN+MHN achieves +7.0%p over CNN baseline
- Clean performance cost is minimal (-0.9%p with α=0.10)
- Performance is robust across β ∈ [32, 256]
- Class-mean prototypes (35 patterns) outperform per-sample storage (1750 patterns)

## Project Structure

```
├── src/
│   ├── data.py          # Dataset loading, mel-spectrogram caching, DataLoaders
│   ├── models.py        # MelCNN baseline & MelCNNWithMHN hybrid model
│   ├── hopfield.py      # Modern Hopfield Network memory module
│   ├── train.py         # CNN baseline training script
│   └── evaluate.py      # Noise injection & evaluation utilities
├── notebooks/
│   └── experiments.ipynb # Experiment notebook with all results
├── checkpoints/         # Saved model weights
├── report.md            # Project report
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install torch torchaudio matplotlib tqdm
```

### 2. Train CNN baseline

```bash
cd src
python train.py --epochs 100 --lr 0.01
```

### 3. Run experiments

See `notebooks/experiments.ipynb` for the full experimental pipeline:
- CNN baseline evaluation under noise
- MHN memory construction from CNN features
- Alpha/beta ablation studies
- CNN vs kNN vs CNN+MHN comparison

## Model Architecture

```
mel-spectrogram (1, 40, 101)
        ↓
   [CNN Encoder]  conv1 → conv2 → fc1 → ReLU
        ↓
   128-dim feature vector
        ↓
   [MHN Denoising]  retrieve → norm restore → alpha interpolation
        ↓
   fc2 → classification (35 classes)
```

## Results

### CNN vs CNN+MHN (α=0.1, β=64, prototype memory)

Feature-level noise experiment with perturbation ratio = ‖noise‖/‖signal‖:

| Perturbation ratio | CNN baseline | CNN+MHN | Δ |
|---|---|---|---|
| 0.00 (clean) | 89.8% | 88.9% | -0.9%p |
| 0.10 | 89.6% | 88.9% | -0.8%p |
| 0.18 | 89.7% | 88.8% | -0.9%p |
| 0.32 | 89.2% | 88.6% | -0.6%p |
| 0.56 | 87.9% | 87.8% | -0.1%p |
| **0.71 (crossover)** | **86.7%** | **86.7%** | **±0.0%p** |
| 1.00 | 82.8% | 83.9% | **+1.2%p** |
| 1.41 | 74.2% | 77.6% | **+3.4%p** |
| 1.78 | 63.7% | 70.7% | **+7.0%p** |

### Three-way comparison (CNN vs kNN vs CNN+MHN)

| Perturbation ratio | CNN | kNN | CNN+MHN |
|---|---|---|---|
| 0.00 (clean) | 89.8% | 86.8% | 88.9% |
| 0.56 | 87.9% | 85.7% | 87.8% |
| 1.00 | 82.8% | 83.4% | 83.9% |
| 1.41 | 74.2% | 79.2% | 77.6% |
| 1.78 | 63.7% | 72.5% | 70.7% |

### Beta robustness (α=0.10, prototype memory)

| Perturbation ratio | β=16 | β=32 | β=64 | β=128 | β=256 |
|---|---|---|---|---|---|
| 0.00 (clean) | 88.9% | 88.9% | 88.9% | 88.9% | 88.9% |
| 1.00 | 84.2% | 84.5% | 84.5% | 84.5% | 84.0% |
| 1.78 | 67.8% | 70.1% | 69.9% | 70.2% | 70.5% |

### Memory configuration (α=0.10, β=64)

| Memory | Patterns | Clean | p.r.=1.0 | p.r.=1.78 |
|---|---|---|---|---|
| per-class=1 | 35 | 89.0% | 82.5% | 65.3% |
| per-class=5 | 175 | 89.2% | 83.4% | 68.7% |
| per-class=10 | 350 | 89.4% | 83.7% | 68.1% |
| per-class=50 | 1,750 | 89.4% | 84.0% | 70.0% |
| **Prototype (mean)** | **35** | **88.9%** | **84.3%** | **70.7%** |

## Dataset

Google Speech Commands V2 (Warden, 2018)
- 35 keyword classes, ~85K training / ~11K test samples
- 1-second audio clips at 16kHz
- Mel-spectrogram: 40 mel bins, 25ms window, 10ms hop

## References

- Ramsauer et al. (2021). "Hopfield Networks is All You Need." ICLR 2021. arXiv:2008.02217v3
- Sainath & Parada (2015). "CNNs for Small-footprint Keyword Spotting." INTERSPEECH 2015
- Lucibello & Mézard (2024). "Exponential Capacity of Dense Associative Memories." PRL 132
- Warden (2018). "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition."
