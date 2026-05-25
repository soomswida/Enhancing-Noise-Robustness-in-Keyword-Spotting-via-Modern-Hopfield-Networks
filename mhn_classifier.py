"""
Modern Hopfield Network for Keyword Spotting

MHN memory module based on Ramsauer et al. (2020),
"Hopfield Networks is All You Need", ICLR 2021, arXiv:2008.02217v3.

The module stores clean mel-spectrogram patterns and retrieves/classifies
noisy queries via energy minimization (attractor convergence).
"""

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


# ============================================================
# 1. Modern Hopfield Network Memory Module
# ============================================================

class ModernHopfieldMemory:
    """
    Continuous Modern Hopfield Network with fixed stored patterns.

    Energy function (Eq. 3, Ramsauer et al. 2020):
        E(xi) = -lse(beta, X^T xi) + 0.5 ||xi||^2 + beta^{-1} log N + 0.5 M^2

    Update rule (Eq. 4):
        xi_new = X softmax(beta X^T xi)

    Pattern separation (Theorem 4):
        Delta_i = min_{j != i} (x_i^T x_i - x_i^T x_j)
    """

    def __init__(self, beta=1.0, normalize=True):
        """
        Args:
            beta: inverse temperature. Higher = sharper retrieval.
                  Transformer attention corresponds to beta = 1/sqrt(d_k).
            normalize: L2-normalize patterns and queries.
                       Spherical variant for stability.
        """
        self.beta = beta
        self.normalize = normalize
        self.patterns = None    # (N, d) stored pattern vectors
        self.labels = None      # (N,) integer labels for each pattern
        self.M_squared = None   # max ||x_i||^2

    def store(self, patterns, labels):
        """
        Store patterns and their labels.

        Args:
            patterns: (N, d) tensor of feature vectors
            labels: (N,) tensor of integer labels
        """
        if self.normalize:
            patterns = F.normalize(patterns, dim=-1)
        self.patterns = patterns
        self.labels = labels
        self.M_squared = (patterns.norm(dim=-1) ** 2).max().item()
        print(f"Stored {patterns.shape[0]} patterns, dim={patterns.shape[1]}, "
              f"beta={self.beta}, normalize={self.normalize}")

    def energy(self, xi):
        """
        Energy function (Eq. 3).

        Args:
            xi: (B, d) or (d,) state vector(s)
        Returns:
            E: (B,) energy values
        """
        if xi.dim() == 1:
            xi = xi.unsqueeze(0)

        scores = xi @ self.patterns.T                                    # (B, N)
        lse = torch.logsumexp(self.beta * scores, dim=-1) / self.beta    # (B,)
        quad = 0.5 * (xi ** 2).sum(dim=-1)                              # (B,)

        N = self.patterns.shape[0]
        const = (1.0 / self.beta) * np.log(N) + 0.5 * self.M_squared

        return -lse + quad + const

    def update_step(self, xi):
        """
        One CCCP update step (Eq. 4):
            xi_new = X softmax(beta X^T xi)

        Args:
            xi: (B, d)
        Returns:
            xi_new: (B, d)
        """
        scores = self.beta * (xi @ self.patterns.T)    # (B, N)
        attn = F.softmax(scores, dim=-1)               # (B, N)
        xi_new = attn @ self.patterns                  # (B, d)
        return xi_new

    def retrieve(self, query, max_steps=10, tol=1e-5, return_trajectory=False):
        """
        Retrieve by iterating update rule until convergence.

        Args:
            query: (B, d) or (d,)
            max_steps: maximum iteration count
            tol: convergence threshold
            return_trajectory: if True, return list of intermediate states

        Returns:
            xi: (B, d) converged state
            steps: number of steps taken
            trajectory: (optional) list of (B, d) tensors
        """
        if query.dim() == 1:
            query = query.unsqueeze(0)

        xi = query.clone()
        if self.normalize:
            xi = F.normalize(xi, dim=-1)

        trajectory = [xi.clone()] if return_trajectory else None

        for step in range(max_steps):
            xi_new = self.update_step(xi)
            if self.normalize:
                xi_new = F.normalize(xi_new, dim=-1)

            delta = (xi_new - xi).norm(dim=-1).max().item()
            xi = xi_new

            if return_trajectory:
                trajectory.append(xi.clone())

            if delta < tol:
                break

        if return_trajectory:
            return xi, step + 1, trajectory
        return xi, step + 1

    def pattern_separation(self):
        """
        Compute Delta_i for each stored pattern (Theorem 4):
            Delta_i = min_{j != i} (x_i^T x_i - x_i^T x_j)

        Returns:
            deltas: (N,) pattern separation values
        """
        X = self.patterns
        inner = X @ X.T                             # (N, N)
        self_inner = inner.diag().unsqueeze(1)       # (N, 1)
        diffs = self_inner - inner                   # (N, N)
        diffs.fill_diagonal_(float('inf'))
        deltas = diffs.min(dim=-1).values            # (N,)
        return deltas


# ============================================================
# 2. MHN-based Keyword Spotting Classifier
# ============================================================

class MHNClassifier:
    """
    Keyword spotting via MHN retrieval.

    Stores clean mel-spectrogram features in MHN memory,
    retrieves nearest attractor for noisy queries,
    and classifies by the label of the nearest stored pattern.
    """

    def __init__(self, beta=8.0, normalize=True, max_steps=5):
        """
        Args:
            beta: MHN inverse temperature
            normalize: L2-normalize features
            max_steps: MHN retrieval iterations
        """
        self.mhn = ModernHopfieldMemory(beta=beta, normalize=normalize)
        self.max_steps = max_steps

    def store_from_dataset(self, cached_dataset, label_list,
                           max_per_class=None, device='cpu'):
        """
        Build MHN memory from a CachedMelDataset.

        Each mel-spectrogram is flattened into a 1D feature vector.

        Args:
            cached_dataset: CachedMelDataset instance
            label_list: sorted list of label strings (for string→index conversion)
            max_per_class: if set, store at most this many per class
                          (for few-shot experiments)
            device: torch device
        """
        label_to_idx = {word: i for i, word in enumerate(label_list)}

        patterns = []
        labels = []
        class_counts = {}

        print("Building MHN memory from dataset...")
        for i in tqdm(range(len(cached_dataset))):
            mel, label_str = cached_dataset[i]

            # Convert label
            if isinstance(label_str, str):
                label_idx = label_to_idx[label_str]
            else:
                label_idx = label_str.item() if isinstance(label_str, torch.Tensor) else int(label_str)

            # Optional: limit per class
            if max_per_class is not None:
                count = class_counts.get(label_idx, 0)
                if count >= max_per_class:
                    continue
                class_counts[label_idx] = count + 1

            # Flatten mel-spectrogram to 1D vector
            feature = mel.flatten()
            patterns.append(feature)
            labels.append(label_idx)

        patterns = torch.stack(patterns).to(device)
        labels = torch.tensor(labels, dtype=torch.long, device=device)

        self.mhn.store(patterns, labels)
        self._device = device

        # Report class distribution
        unique, counts = labels.unique(return_counts=True)
        print(f"Classes: {len(unique)}, "
              f"patterns per class: {counts.float().mean():.0f} "
              f"(min={counts.min()}, max={counts.max()})")

    def classify(self, mel_batch):
        """
        Classify a batch of mel-spectrograms.

        Args:
            mel_batch: (B, 1, n_mels, time) mel-spectrogram tensor

        Returns:
            predictions: (B,) predicted class indices
            retrieved: (B, d) retrieved patterns
            steps: number of MHN iterations used
        """
        B = mel_batch.shape[0]

        # Flatten each mel-spectrogram
        queries = mel_batch.view(B, -1).to(self._device)

        # MHN retrieve
        retrieved, steps = self.mhn.retrieve(
            queries, max_steps=self.max_steps
        )

        # Find nearest stored pattern for each retrieved state
        # Cosine similarity between retrieved states and all stored patterns
        if self.mhn.normalize:
            sim = retrieved @ self.mhn.patterns.T    # (B, N)
        else:
            sim = F.cosine_similarity(
                retrieved.unsqueeze(1),              # (B, 1, d)
                self.mhn.patterns.unsqueeze(0),      # (1, N, d)
                dim=-1
            )                                        # (B, N)

        nearest_idx = sim.argmax(dim=-1)             # (B,)
        predictions = self.mhn.labels[nearest_idx]   # (B,)

        return predictions, retrieved, steps

    def classify_majority_vote(self, mel_batch, top_k=5):
        """
        Classify by majority vote among top-k nearest stored patterns.

        Instead of just taking the single nearest pattern after MHN retrieval,
        this looks at the top-k most similar stored patterns to the
        retrieved state and takes a majority vote on their labels.

        Args:
            mel_batch: (B, 1, n_mels, time)
            top_k: number of nearest patterns to vote

        Returns:
            predictions: (B,) predicted class indices
        """
        B = mel_batch.shape[0]
        queries = mel_batch.view(B, -1).to(self._device)

        retrieved, steps = self.mhn.retrieve(
            queries, max_steps=self.max_steps
        )

        if self.mhn.normalize:
            sim = retrieved @ self.mhn.patterns.T
        else:
            sim = F.cosine_similarity(
                retrieved.unsqueeze(1),
                self.mhn.patterns.unsqueeze(0),
                dim=-1
            )

        # Top-k nearest
        topk_sim, topk_idx = sim.topk(top_k, dim=-1)    # (B, k)
        topk_labels = self.mhn.labels[topk_idx]          # (B, k)

        # Majority vote
        predictions = []
        for i in range(B):
            vote_labels = topk_labels[i]
            unique_labels, vote_counts = vote_labels.unique(return_counts=True)
            winner = unique_labels[vote_counts.argmax()]
            predictions.append(winner)

        return torch.stack(predictions)


# ============================================================
# 3. Evaluation wrapper (compatible with evaluate_noisy.py)
# ============================================================

def evaluate_mhn(classifier, test_loader, snr_db, device,
                 add_noise_fn=None):
    """
    Evaluate MHN classifier on test set with noise.

    Args:
        classifier: MHNClassifier instance
        test_loader: DataLoader yielding (mel, label) batches
        snr_db: SNR in dB (float('inf') for clean)
        device: torch device
        add_noise_fn: noise injection function (from evaluate_noisy.py)

    Returns:
        dict with accuracy, correct count, total count, snr_db
    """
    correct = 0
    total = 0

    for data, target in tqdm(test_loader, desc=f"SNR={snr_db}"):
        data = data.to(device)

        # Handle target type
        if isinstance(target, (list, tuple)) and isinstance(target[0], str):
            raise ValueError("MHN classifier expects integer labels. "
                             "Use collate_fn_cached that converts to indices.")
        target = target.to(device)

        # Add noise
        if add_noise_fn is not None:
            data = add_noise_fn(data, snr_db)

        # Classify
        predictions, _, _ = classifier.classify(data)

        correct += predictions.eq(target).sum().item()
        total += target.size(0)

    accuracy = correct / total
    return {
        "snr_db": snr_db if snr_db != float("inf") else "clean",
        "accuracy": accuracy,
        "accuracy_pct": f"{100 * accuracy:.1f}%",
        "correct": correct,
        "total": total,
    }


def evaluate_mhn_all_snr(classifier, test_loader, device,
                         add_noise_fn=None, snr_levels=None):
    """
    Run MHN evaluation across multiple SNR levels.
    """
    if snr_levels is None:
        snr_levels = [float("inf"), 15, 10, 5, 0]

    results = []
    for snr in snr_levels:
        result = evaluate_mhn(classifier, test_loader, snr, device, add_noise_fn)
        snr_label = result["snr_db"]
        print(f"SNR={snr_label}: {result['accuracy_pct']}")
        results.append(result)

    return results
