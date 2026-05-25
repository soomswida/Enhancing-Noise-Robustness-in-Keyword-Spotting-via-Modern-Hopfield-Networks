"""
Noisy Evaluation Script for Keyword Spotting Models

Tests model robustness across different SNR levels by adding
Gaussian white noise to clean test mel-spectrograms.

Usage:
    python evaluate_noisy.py --model_path baseline_melcnn_90.pt --snr_db 10
    python evaluate_noisy.py --model_path baseline_melcnn_90.pt --snr_all
"""

import argparse
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from torchaudio.datasets import SPEECHCOMMANDS
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import os
import json

from model import MelCNN


# ============================================================
# 1. Dataset Setup
# ============================================================

class SubsetSC(SPEECHCOMMANDS):
    def __init__(self, subset: str = None):
        super().__init__("./", download=True)

        def load_list(filename):
            filepath = os.path.join(self._path, filename)
            with open(filepath) as fileobj:
                return [
                    os.path.normpath(os.path.join(self._path, line.strip()))
                    for line in fileobj
                ]

        if subset == "validation":
            self._walker = load_list("validation_list.txt")
        elif subset == "testing":
            self._walker = load_list("testing_list.txt")
        elif subset == "training":
            excludes = load_list("validation_list.txt") + load_list("testing_list.txt")
            excludes = set(excludes)
            self._walker = [w for w in self._walker if w not in excludes]


class CachedMelDataset(Dataset):
    """Pre-computes mel-spectrogram + dB conversion for all samples."""

    def __init__(self, base_dataset, mel_transform, db_transform,
                 sample_rate=16000, target_length=16000):
        self.features = []
        self.labels = []

        print(f"Pre-computing mel-spectrograms for {len(base_dataset)} samples...")
        for i in tqdm(range(len(base_dataset))):
            waveform, sr, label, *_ = base_dataset[i]

            if waveform.shape[-1] < target_length:
                waveform = F.pad(waveform, (0, target_length - waveform.shape[-1]))
            else:
                waveform = waveform[..., :target_length]

            mel = db_transform(mel_transform(waveform))
            self.features.append(mel)
            self.labels.append(label)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# ============================================================
# 2. Noise Injection
# ============================================================

def add_noise_snr(mel_spectrogram: torch.Tensor, snr_db: float) -> torch.Tensor:
    """
    Add Gaussian white noise to a mel-spectrogram at a specified SNR (dB).

    Since the mel-spectrogram is in dB scale (log domain), we:
      1. Convert back to power domain
      2. Add noise at the target SNR
      3. Convert back to dB

    Args:
        mel_spectrogram: (B, 1, n_mels, time) or (1, n_mels, time), in dB scale
        snr_db: target signal-to-noise ratio in dB.
                Higher = less noise. float('inf') = clean.

    Returns:
        noisy mel-spectrogram in dB scale, same shape as input
    """
    if snr_db == float("inf"):
        return mel_spectrogram.clone()

    # dB to power: P = 10^(dB/10)
    power = torch.pow(10.0, mel_spectrogram / 10.0)

    # Signal power per sample
    signal_power = power.mean()

    # Noise power from SNR: SNR = 10 * log10(P_signal / P_noise)
    # => P_noise = P_signal / 10^(SNR/10)
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))

    # Generate noise
    noise = torch.randn_like(power) * torch.sqrt(noise_power)

    # Add noise in power domain (clamp to avoid log of negative)
    noisy_power = (power + noise).clamp(min=1e-10)

    # Back to dB
    noisy_db = 10.0 * torch.log10(noisy_power)

    return noisy_db


# ============================================================
# 3. Evaluation Function
# ============================================================

def evaluate(model, test_loader, labels, snr_db, device):
    """
    Evaluate model accuracy on test set with noise at given SNR.

    Args:
        model: trained nn.Module
        test_loader: DataLoader yielding (mel, label_string) batches
        labels: sorted list of label strings
        snr_db: SNR in dB (float('inf') for clean)
        device: torch device

    Returns:
        dict with accuracy, correct count, total count, snr_db
    """
    model.eval()
    correct = 0
    total = 0

    label_to_index = {word: i for i, word in enumerate(labels)}

    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)

            if isinstance(target[0], str):
                target = torch.tensor([label_to_index[t] for t in target], device=device)
            else:
                target = target.to(device)

            # Add noise
            data = add_noise_snr(data, snr_db)

            # Forward
            output = model(data)
            pred = output.argmax(dim=-1)

            correct += pred.eq(target).sum().item()
            total += target.size(0)

    accuracy = correct / total
    return {
        "snr_db": snr_db if snr_db != float("inf") else "clean",
        "accuracy": accuracy,
        "accuracy_pct": f"{100 * accuracy:.1f}%",
        "correct": correct,
        "total": total,
    }


def evaluate_all_snr(model, test_loader, labels, device,
                     snr_levels=None):
    """
    Run evaluation across multiple SNR levels.

    Args:
        model: trained nn.Module
        test_loader: DataLoader
        labels: sorted list of label strings
        device: torch device
        snr_levels: list of SNR values in dB. Default: [clean, 15, 10, 5, 0]

    Returns:
        list of result dicts
    """
    if snr_levels is None:
        snr_levels = [float("inf"), 15, 10, 5, 0]

    results = []
    for snr in snr_levels:
        snr_label = "clean" if snr == float("inf") else f"{snr}dB"
        print(f"Evaluating at SNR = {snr_label}...", end=" ")

        result = evaluate(model, test_loader, labels, snr, device)
        results.append(result)

        print(f"Accuracy: {result['accuracy_pct']}")

    return results


def print_results_table(results):
    """Pretty-print results as a table."""
    print("\n" + "=" * 50)
    print(f"{'SNR':>10s}  {'Accuracy':>10s}  {'Correct':>8s} / {'Total':<8s}")
    print("-" * 50)
    for r in results:
        snr_str = str(r["snr_db"]) if r["snr_db"] == "clean" else f"{r['snr_db']}dB"
        print(f"{snr_str:>10s}  {r['accuracy_pct']:>10s}  {r['correct']:>8d} / {r['total']:<8d}")
    print("=" * 50)


# ============================================================
# 4. Collate (for cached dataset with string labels)
# ============================================================

def collate_fn_cached(batch):
    """Collate for CachedMelDataset — keeps labels as strings."""
    tensors, labels = [], []
    for mel, label in batch:
        tensors.append(mel)
        labels.append(label)
    tensors = torch.stack(tensors)
    return tensors, labels


# ============================================================
# 5. Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate KWS model under noise")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to saved model state dict (.pt)")
    parser.add_argument("--snr_db", type=float, default=None,
                        help="Single SNR level to test (dB)")
    parser.add_argument("--snr_all", action="store_true",
                        help="Test all standard SNR levels (clean, 15, 10, 5, 0 dB)")
    parser.add_argument("--n_mels", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--output_json", type=str, default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Dataset
    test_set = SubsetSC("testing")
    train_set = SubsetSC("training")
    labels = sorted(list(set(datapoint[2] for datapoint in train_set)))
    print(f"Labels ({len(labels)}): {labels[:5]}...")

    # Mel transform
    mel_transform = T.MelSpectrogram(
        sample_rate=16000, n_fft=400, hop_length=160,
        n_mels=args.n_mels, f_min=20, f_max=4000,
    )
    db_transform = T.AmplitudeToDB(stype="power", top_db=80)

    # Cache test set
    cached_test = CachedMelDataset(test_set, mel_transform, db_transform)
    test_loader = DataLoader(
        cached_test,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn_cached,
    )

    # Load model
    model = MelCNN(n_mels=args.n_mels, n_output=len(labels)).to(device)
    state_dict = torch.load(args.model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    print(f"Loaded model from {args.model_path}")

    # Evaluate
    if args.snr_all:
        results = evaluate_all_snr(model, test_loader, labels, device)
        print_results_table(results)
    elif args.snr_db is not None:
        result = evaluate(model, test_loader, labels, args.snr_db, device)
        print(f"SNR={args.snr_db}dB → Accuracy: {result['accuracy_pct']}")
        results = [result]
    else:
        # Default: clean only
        result = evaluate(model, test_loader, labels, float("inf"), device)
        print(f"Clean → Accuracy: {result['accuracy_pct']}")
        results = [result]

    # Optionally save
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output_json}")


if __name__ == "__main__":
    main()
