import torch
import torch.nn.functional as F


class ModernHopfieldMemory:
    """
    Ramsauer et al. (2020), "Hopfield Networks is All You Need"
    ICLR 2021, arXiv:2008.02217v3
    
    Continuous Modern Hopfield Network with fixed stored patterns.
    """
    
    def __init__(self, beta: float = 1.0, normalize: bool = True):
        """
        Args:
            beta: inverse temperature (Eq. 3, 4). 
                  Transformer attention corresponds to beta = 1/sqrt(d_k).
            normalize: whether to L2-normalize patterns and state.
                       Spherical variant; follows common practice in downstream tasks.
        """
        self.beta = beta
        self.normalize = normalize
        self.patterns = None   # X: (N, d)
        self.M_squared = None  # max ||x_i||^2 for the energy constant
    
    def store(self, patterns: torch.Tensor):
        """Store patterns X = (x_1, ..., x_N) as rows. Shape: (N, d)."""
        if self.normalize:
            patterns = F.normalize(patterns, dim=-1)
        self.patterns = patterns
        self.M_squared = (patterns.norm(dim=-1) ** 2).max().item()
    
    def energy(self, xi: torch.Tensor) -> torch.Tensor:
        """
        Energy function from Eq. 3 of Ramsauer et al. (2020).
        
            E(xi) = -lse(beta, X^T xi) + 0.5 * ||xi||^2
                    + beta^{-1} log N + 0.5 * M^2
        
        Args:
            xi: (B, d) or (d,)
        Returns:
            E: (B,) or scalar
        """
        assert self.patterns is not None, "Call store() first."
        
        # X^T xi: (B, N) where X is (N, d)
        scores = xi @ self.patterns.T  # (B, N)
        
        # lse(beta, z) = (1/beta) log sum exp(beta * z)
        lse = torch.logsumexp(self.beta * scores, dim=-1) / self.beta  # (B,)
        
        quad = 0.5 * (xi ** 2).sum(dim=-1)  # (B,)
        
        N = self.patterns.shape[0]
        const = (1.0 / self.beta) * torch.log(torch.tensor(float(N))) \
                + 0.5 * self.M_squared
        
        return -lse + quad + const
    
    def update_step(self, xi: torch.Tensor) -> torch.Tensor:
        """
        One CCCP update step from Eq. 4:
        
            xi_new = X softmax(beta * X^T xi)
        """
        scores = self.beta * (xi @ self.patterns.T)   # (B, N)
        attn = F.softmax(scores, dim=-1)              # (B, N)
        xi_new = attn @ self.patterns                 # (B, d)
        return xi_new
    
    def retrieve(
        self,
        query: torch.Tensor,
        max_steps: int = 10,
        tol: float = 1e-5,
        return_trajectory: bool = False,
    ):
        """
        Iterate update rule until convergence.
        
        Theorem 3 of Ramsauer et al. guarantees convergence typically in one step
        when stored patterns are well-separated (large Delta_i). We still allow
        multiple steps with a tolerance-based stopping criterion for robustness.
        """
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
    
    def pattern_separation(self) -> torch.Tensor:
        """
        Compute Delta_i for each stored pattern (Theorem 4):
        
            Delta_i = min_{j != i} (x_i^T x_i - x_i^T x_j)
        
        Returns:
            deltas: (N,)
        """
        X = self.patterns
        N = X.shape[0]
        
        inner = X @ X.T                             # (N, N)
        self_inner = inner.diag().unsqueeze(1)      # (N, 1), x_i^T x_i
        diffs = self_inner - inner                  # (N, N), x_i^T x_i - x_i^T x_j
        diffs.fill_diagonal_(float('inf'))          # exclude j = i
        deltas = diffs.min(dim=-1).values           # (N,)
        
        return deltas