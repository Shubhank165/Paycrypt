"""
Diffusion Model for Fraud Pattern Generation.

Alternative to GAN for generating high-quality synthetic fraud samples
using denoising diffusion probabilistic models (DDPM).
"""
from __future__ import annotations
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from paycrypt.core.interfaces import IGenerativeModel
from paycrypt.core.logging import get_logger
from paycrypt.core.models import Transaction

logger = get_logger(__name__)


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for diffusion timesteps."""

    def __init__(self, dim: int) -> None:
        """
        Initialize embeddings.

        Args:
            dim: Embedding dimension.
        """
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        Create timestep embeddings.

        Args:
            time: Timestep tensor.

        Returns:
            Positional embeddings.
        """
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class DenoisingNetwork(nn.Module):
    """
    U-Net style denoising network for diffusion model.

    Predicts noise to remove at each diffusion step.
    """

    def __init__(
        self,
        feature_dim: int = 45,
        time_dim: int = 64,
        hidden_dim: int = 256,
        condition_dim: int = 10,
    ) -> None:
        """
        Initialize denoising network.

        Args:
            feature_dim: Dimension of input/output features.
            time_dim: Dimension of time embeddings.
            hidden_dim: Hidden layer dimension.
            condition_dim: Dimension of condition embeddings.
        """
        super().__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.GELU(),
            nn.Linear(time_dim * 2, time_dim),
        )

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim + condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Time conditioning
        self.time_proj = nn.Linear(time_dim, hidden_dim)

        # Middle block
        self.middle = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Predict noise for denoising.

        Args:
            x: Noisy input features.
            t: Current timestep.
            condition: Optional conditioning vector.

        Returns:
            Predicted noise.
        """
        # Time embedding
        t_emb = self.time_mlp(t)

        # Concatenate condition if provided
        if condition is not None:
            x = torch.cat([x, condition], dim=-1)
        else:
            x = torch.cat([x, torch.zeros(x.size(0), 10, device=x.device)], dim=-1)

        # Encode
        h = self.encoder(x)

        # Add time information
        h = h + self.time_proj(t_emb)

        # Middle processing
        h = self.middle(h)

        # Decode to noise prediction
        noise_pred = self.decoder(h)

        return noise_pred


class FraudDiffusionModel(IGenerativeModel):
    """
    Diffusion model for generating synthetic fraud transactions.

    Uses DDPM (Denoising Diffusion Probabilistic Models) for
    high-quality sample generation.
    """

    def __init__(
        self,
        feature_dim: int = 45,
        hidden_dim: int = 256,
        time_dim: int = 64,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        learning_rate: float = 0.0001,
    ) -> None:
        """
        Initialize diffusion model.

        Args:
            feature_dim: Dimension of transaction features.
            hidden_dim: Hidden layer dimension.
            time_dim: Time embedding dimension.
            num_timesteps: Number of diffusion timesteps.
            beta_start: Starting noise schedule value.
            beta_end: Ending noise schedule value.
            learning_rate: Learning rate for training.
        """
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_timesteps = num_timesteps

        # Noise schedule
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # Model
        self.denoiser = DenoisingNetwork(
            feature_dim=feature_dim,
            time_dim=time_dim,
            hidden_dim=hidden_dim,
        )

        self.optimizer = torch.optim.AdamW(
            self.denoiser.parameters(),
            lr=learning_rate,
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.denoiser.to(self.device)
        self._move_schedule_to_device()

        # Feature statistics
        self._feature_mean: torch.Tensor | None = None
        self._feature_std: torch.Tensor | None = None

        logger.info(
            "diffusion_model_initialized",
            feature_dim=feature_dim,
            num_timesteps=num_timesteps,
        )

    def _move_schedule_to_device(self) -> None:
        """Move noise schedule tensors to device."""
        self.betas = self.betas.to(self.device)
        self.alphas = self.alphas.to(self.device)
        self.alphas_cumprod = self.alphas_cumprod.to(self.device)
        self.alphas_cumprod_prev = self.alphas_cumprod_prev.to(self.device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(self.device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(self.device)

    def _q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward diffusion process: add noise to data.

        Args:
            x_start: Original data.
            t: Timestep.
            noise: Optional noise to add.

        Returns:
            Noisy data at timestep t.
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t][:, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None]

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def _p_sample(
        self,
        x: torch.Tensor,
        t: int,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Reverse diffusion: denoise one step.

        Args:
            x: Noisy data.
            t: Current timestep.
            condition: Optional conditioning.

        Returns:
            Less noisy data.
        """
        batch_size = x.size(0)
        t_tensor = torch.full((batch_size,), t, device=self.device, dtype=torch.long)

        # Predict noise
        predicted_noise = self.denoiser(x, t_tensor, condition)

        # Get schedule values
        alpha = self.alphas[t]
        alpha_cumprod = self.alphas_cumprod[t]
        beta = self.betas[t]

        # Compute mean
        mean = (1 / torch.sqrt(alpha)) * (
            x - (beta / self.sqrt_one_minus_alphas_cumprod[t]) * predicted_noise
        )

        if t == 0:
            return mean

        # Add noise for non-final steps
        noise = torch.randn_like(x)
        variance = torch.sqrt(beta)
        return mean + variance * noise

    def train_step(
        self,
        real_samples: list[Transaction],
    ) -> dict[str, float]:
        """
        Perform one training step.

        Args:
            real_samples: Real fraud transactions.

        Returns:
            Training metrics.
        """
        from paycrypt.models.encoder import TransactionFeatureEncoder

        encoder = TransactionFeatureEncoder()
        x_start = encoder.encode_batch(real_samples).to(self.device)
        batch_size = x_start.size(0)

        # Update statistics
        if self._feature_mean is None:
            self._feature_mean = x_start.mean(dim=0)
            self._feature_std = x_start.std(dim=0) + 1e-8

        # Normalize
        x_start = (x_start - self._feature_mean) / self._feature_std

        # Sample random timesteps
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=self.device)

        # Add noise
        noise = torch.randn_like(x_start)
        x_noisy = self._q_sample(x_start, t, noise)

        # Predict noise
        self.optimizer.zero_grad()
        predicted_noise = self.denoiser(x_noisy, t)

        # Loss
        loss = F.mse_loss(predicted_noise, noise)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.denoiser.parameters(), 1.0)
        
        self.optimizer.step()

        return {"loss": loss.item()}

    @torch.no_grad()
    def generate(
        self,
        num_samples: int,
        condition: dict[str, Any] | None = None,
    ) -> list[Transaction]:
        """
        Generate synthetic fraud transactions.

        Args:
            num_samples: Number of samples to generate.
            condition: Optional conditioning parameters.

        Returns:
            List of synthetic transactions.
        """
        self.denoiser.eval()

        # Start from pure noise
        x = torch.randn(num_samples, self.feature_dim, device=self.device)

        # Encode condition if provided
        cond = None
        if condition:
            cond = self._encode_condition(condition, num_samples)

        # Reverse diffusion
        for t in reversed(range(self.num_timesteps)):
            x = self._p_sample(x, t, cond)

        # Denormalize
        if self._feature_mean is not None:
            x = x * self._feature_std + self._feature_mean

        # Convert to transactions
        transactions = self._features_to_transactions(
            x.cpu().numpy(),
            condition,
        )

        logger.info("diffusion_samples_generated", num_samples=num_samples)

        return transactions

    def _encode_condition(
        self,
        condition: dict[str, Any],
        batch_size: int,
    ) -> torch.Tensor:
        """Encode condition dictionary to tensor."""
        # Simple encoding - expand for more complex conditions
        cond = torch.zeros(batch_size, 10, device=self.device)

        fraud_type_map = {
            "card_not_present": 0,
            "account_takeover": 1,
            "synthetic_identity": 2,
            "transaction_laundering": 3,
        }

        if "fraud_type" in condition:
            idx = fraud_type_map.get(condition["fraud_type"], 0)
            cond[:, idx] = 1.0

        if "difficulty" in condition:
            diff_val = {"easy": 0.3, "medium": 0.6, "hard": 0.9}.get(
                condition["difficulty"], 0.6
            )
            cond[:, 5] = diff_val

        return cond

    def _features_to_transactions(
        self,
        features: np.ndarray,
        condition: dict[str, Any] | None = None,
    ) -> list[Transaction]:
        """Convert features to Transaction objects."""
        # Reuse implementation from FraudGAN
        from paycrypt.generative.fraud_gan import FraudGAN
        
        gan = FraudGAN.__new__(FraudGAN)
        return gan._features_to_transactions(features, condition)

    def get_latent_embeddings(
        self,
        transactions: list[Transaction],
    ) -> torch.Tensor:
        """
        Extract latent fraud pattern embeddings.

        Uses the intermediate denoiser features as embeddings.

        Args:
            transactions: Transactions to embed.

        Returns:
            Latent embeddings tensor.
        """
        from paycrypt.models.encoder import TransactionFeatureEncoder

        encoder = TransactionFeatureEncoder()
        features = encoder.encode_batch(transactions).to(self.device)

        if self._feature_mean is not None:
            features = (features - self._feature_mean) / self._feature_std

        # Use middle timestep for embedding
        t = torch.full(
            (features.size(0),),
            self.num_timesteps // 2,
            device=self.device,
            dtype=torch.long,
        )

        # Get denoiser hidden state
        self.denoiser.eval()
        with torch.no_grad():
            # Access intermediate representations
            h = self.denoiser.encoder(
                torch.cat([features, torch.zeros(features.size(0), 10, device=self.device)], dim=-1)
            )

        return h

    def get_state_dict(self) -> dict[str, Any]:
        """Get model state for serialization."""
        return {
            "denoiser": self.denoiser.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "feature_mean": self._feature_mean,
            "feature_std": self._feature_std,
            "config": {
                "feature_dim": self.feature_dim,
                "hidden_dim": self.hidden_dim,
                "num_timesteps": self.num_timesteps,
            },
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load model state from serialization."""
        self.denoiser.load_state_dict(state_dict["denoiser"])
        self.optimizer.load_state_dict(state_dict["optimizer"])
        self._feature_mean = state_dict.get("feature_mean")
        self._feature_std = state_dict.get("feature_std")
