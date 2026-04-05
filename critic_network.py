import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ===================================================================
# --- The Critic Network (Q-Value Function) ---
# ===================================================================
class CriticNetwork(nn.Module):
    """
    Action-value (Q) network for TD3.

    Approximates Q(sₜ, aₜ). Architecturally identical to DDPG's critic.
    TD3 uses two independent instances of this network (twin critics)
    to address overestimation bias — the minimum of the two Q-values
    is used as the TD target: y = rₜ + γ · min(Q₁⁻, Q₂⁻) · (1 − doneₜ).

    Architecture:
        Input (state_size + action_size) -> FC -> ReLU -> FC -> ReLU -> FC (1)
    """
    def __init__(self, state_size, action_size, hidden_size=256):
        """
        Initializes the critic network.

        Args:
            state_size (int): Dimension of the input state vector.
            action_size (int): Dimension of the continuous action vector.
            hidden_size (int): Number of neurons in hidden layers.
        """
        super(CriticNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size + action_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)

        self._init_weights()

    def _init_weights(self):
        """
        Applies weight initialization for RL stability.

        - Hidden layers: orthogonal init with gain sqrt(2).
        - Output layer: small uniform init so initial Q-values are near zero.
        """
        for m in [self.fc1, self.fc2]:
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
            nn.init.constant_(m.bias, 0.0)

        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.fc3.bias, -3e-3, 3e-3)

    def forward(self, state, action):
        """
        Forward pass: (sₜ, aₜ) → scalar Q-value.

        Args:
            state (torch.Tensor): Batch of state vectors, shape (batch, state_size).
            action (torch.Tensor): Batch of action vectors, shape (batch, action_size).

        Returns:
            torch.Tensor: Q-value estimates, shape (batch, 1).
        """
        x = torch.cat([state, action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
