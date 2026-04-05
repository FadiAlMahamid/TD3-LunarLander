import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ===================================================================
# --- The Actor Network (Deterministic Policy) ---
# ===================================================================
class ActorNetwork(nn.Module):
    """
    Deterministic policy network μ_θ for continuous action spaces.

    Maps a state vector sₜ directly to a continuous action vector aₜ = μ_θ(sₜ),
    bounded to [-1, 1] via tanh. Identical architecture to DDPG's actor —
    TD3's improvements are in the critic and training procedure, not
    the actor architecture.

    Architecture:
        Input (state_size) -> FC -> ReLU -> FC -> ReLU -> FC -> tanh
    """
    def __init__(self, state_size, action_size, hidden_size=256):
        """
        Initializes the actor network.

        Args:
            state_size (int): Dimension of the input state vector.
            action_size (int): Dimension of the continuous action vector.
            hidden_size (int): Number of neurons in hidden layers.
        """
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)

        self._init_weights()

    def _init_weights(self):
        """
        Applies weight initialization for RL stability.

        - Hidden layers: orthogonal init with gain sqrt(2) (standard for ReLU).
        - Output layer: small uniform init so initial actions are near zero.
        """
        for m in [self.fc1, self.fc2]:
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
            nn.init.constant_(m.bias, 0.0)

        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.fc3.bias, -3e-3, 3e-3)

    def forward(self, x):
        """
        Forward pass: sₜ → deterministic action aₜ = μ_θ(sₜ) in [-1, 1].

        Args:
            x (torch.Tensor): Batch of state vectors, shape (batch, state_size).

        Returns:
            torch.Tensor: Action vector bounded to [-1, 1], shape (batch, action_size).
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))
