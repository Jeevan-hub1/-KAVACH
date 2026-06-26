"""
Physics-Informed Loss for KAVACH (Stretch Goal).

Adds a soft constraint based on the 1-D radial diffusion equation
(Fokker-Planck) governing electron transport in the radiation belt.

This ensures the model's predictions are physically consistent,
not just statistically fit.

Reference: Camporeale et al. (2022) - "Data-Driven Discovery of 
Fokker-Planck Equation for Radiation Belts Electrons Using PINNs"
"""

import torch
import torch.nn as nn
import numpy as np


class PhysicsInformedLoss(nn.Module):
    """
    Combined loss = data_loss + lambda * physics_loss
    
    Physics constraint: the radial diffusion equation
        df/dt = L^2 * d/dL (D_LL / L^2 * df/dL) - f/tau
    
    Where:
        f = phase space density (related to flux)
        L = L-shell (radial distance in Earth radii)
        D_LL = radial diffusion coefficient
        tau = loss timescale
    
    We enforce this as a soft penalty: the residual of the PDE
    should be close to zero for physically consistent predictions.
    """
    
    def __init__(
        self,
        lambda_physics: float = 0.1,
        D_LL_base: float = 1e-4,  # Base diffusion coefficient (day^-1)
        tau_loss: float = 5.0,     # Loss timescale (days)
        L_shell: float = 6.6,     # GEO is at L ~ 6.6
    ):
        super().__init__()
        self.lambda_physics = lambda_physics
        self.D_LL_base = D_LL_base
        self.tau_loss = tau_loss
        self.L_shell = L_shell
    
    def radial_diffusion_residual(
        self,
        f_pred: torch.Tensor,  # predicted PSD time series [batch, time]
        Kp: torch.Tensor,      # Kp index [batch, time]
        dt: float = 1.0,       # time step in hours
    ) -> torch.Tensor:
        """
        Compute the residual of the radial diffusion equation.
        
        Simplified for single L-shell (GEO):
        df/dt ≈ -f/tau + source_term(Kp)
        
        The source term scales with Kp (enhanced diffusion during storms).
        """
        # Time derivative (finite difference)
        df_dt = (f_pred[:, 1:] - f_pred[:, :-1]) / dt  # [batch, time-1]
        
        # Kp-dependent diffusion coefficient
        # D_LL scales as 10^(0.506*Kp - 9.325) (Brautigam & Albert, 2000)
        D_LL = self.D_LL_base * 10 ** (0.506 * Kp[:, :-1])
        
        # Loss term
        loss_term = -f_pred[:, :-1] / self.tau_loss
        
        # Source term (simplified: diffusion drives enhancement)
        source_term = D_LL * f_pred[:, :-1] / (self.L_shell ** 2)
        
        # PDE residual: df/dt - source - loss should ≈ 0
        residual = df_dt - source_term - loss_term
        
        return residual
    
    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        Kp: torch.Tensor = None,
        quantile_loss_fn=None,
    ) -> torch.Tensor:
        """
        Combined loss = quantile_loss + lambda * physics_residual_loss
        
        Args:
            y_pred: model predictions [batch, time, quantiles]
            y_true: ground truth [batch, time]
            Kp: Kp index values [batch, time]
            quantile_loss_fn: the standard quantile loss function
        """
        # Standard data-fitting loss
        if quantile_loss_fn is not None:
            data_loss = quantile_loss_fn(y_pred, y_true)
        else:
            # Simple MSE fallback
            data_loss = nn.functional.mse_loss(y_pred[:, :, 1], y_true)  # median
        
        # Physics loss (only if Kp is provided)
        if Kp is not None and self.lambda_physics > 0:
            # Use median prediction for physics check
            f_pred = y_pred[:, :, 1] if y_pred.dim() == 3 else y_pred
            residual = self.radial_diffusion_residual(f_pred, Kp)
            physics_loss = torch.mean(residual ** 2)
        else:
            physics_loss = torch.tensor(0.0, device=y_pred.device)
        
        # Combined
        total_loss = data_loss + self.lambda_physics * physics_loss
        
        return total_loss


class ExtremeEventWeightedLoss(nn.Module):
    """
    Quantile loss with upweighting for extreme events.
    
    During storm periods (flux > threshold), loss is multiplied
    by a weight factor. This forces the model to prioritize
    getting storms right over quiet-time accuracy.
    """
    
    def __init__(
        self,
        quantiles: list = [0.1, 0.5, 0.9],
        storm_threshold: float = 4.0,  # log10(10000)
        storm_weight: float = 5.0,
    ):
        super().__init__()
        self.quantiles = quantiles
        self.storm_threshold = storm_threshold
        self.storm_weight = storm_weight
    
    def forward(
        self,
        y_pred: torch.Tensor,  # [batch, time, n_quantiles]
        y_true: torch.Tensor,  # [batch, time]
    ) -> torch.Tensor:
        """Weighted quantile loss."""
        losses = []
        
        for i, q in enumerate(self.quantiles):
            errors = y_true - y_pred[:, :, i]
            quantile_loss = torch.max(q * errors, (q - 1) * errors)
            losses.append(quantile_loss)
        
        # Stack and mean over quantiles
        loss = torch.stack(losses, dim=-1).mean(dim=-1)  # [batch, time]
        
        # Apply storm weighting
        storm_mask = (y_true >= self.storm_threshold).float()
        weights = 1.0 + (self.storm_weight - 1.0) * storm_mask
        
        weighted_loss = (loss * weights).mean()
        
        return weighted_loss
