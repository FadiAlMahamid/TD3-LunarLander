import torch
import numpy as np


# ===================================================================
# --- The Replay Buffer (Off-Policy Experience Storage) ---
# ===================================================================
class ReplayBuffer:
    """
    Fixed-size circular buffer for storing and sampling transitions.

    TD3 (like DDPG) is off-policy: it learns from past transitions stored
    in a replay buffer. This breaks temporal correlations between consecutive
    samples and improves data efficiency.

    Each transition is a tuple (sₜ, aₜ, rₜ, sₜ₊₁, done) stored in separate
    pre-allocated numpy arrays for memory efficiency.
    """
    def __init__(self, state_size, action_size, buffer_size=1000000):
        """
        Initializes the replay buffer with pre-allocated arrays.

        Args:
            state_size (int): Dimension of the state vector.
            action_size (int): Dimension of the action vector.
            buffer_size (int): Maximum number of transitions to store.
        """
        self.buffer_size = buffer_size
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((buffer_size, state_size), dtype=np.float32)
        self.actions = np.zeros((buffer_size, action_size), dtype=np.float32)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.next_states = np.zeros((buffer_size, state_size), dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)

    def store(self, state, action, reward, next_state, done):
        """
        Stores a single transition (sₜ, aₜ, rₜ, sₜ₊₁, done) in the buffer.

        Args:
            state (np.ndarray): The observation sₜ at time t.
            action (np.ndarray): The action aₜ taken at time t.
            reward (float): The immediate reward rₜ received.
            next_state (np.ndarray): The observation sₜ₊₁ at time t+1.
            done (bool): Whether the episode terminated at this step.
        """
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = float(done)

        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def sample(self, batch_size, device):
        """
        Samples a random mini-batch of transitions.

        Args:
            batch_size (int): Number of transitions to sample.
            device (torch.device): Device to place tensors on.

        Returns:
            dict: A dictionary with keys:
                - 'states':      (batch, state_size) float tensor
                - 'actions':     (batch, action_size) float tensor
                - 'rewards':     (batch, 1) float tensor
                - 'next_states': (batch, state_size) float tensor
                - 'dones':       (batch, 1) float tensor
        """
        indices = np.random.randint(0, self.size, size=batch_size)

        return {
            'states': torch.tensor(self.states[indices], dtype=torch.float32).to(device),
            'actions': torch.tensor(self.actions[indices], dtype=torch.float32).to(device),
            'rewards': torch.tensor(self.rewards[indices], dtype=torch.float32).unsqueeze(1).to(device),
            'next_states': torch.tensor(self.next_states[indices], dtype=torch.float32).to(device),
            'dones': torch.tensor(self.dones[indices], dtype=torch.float32).unsqueeze(1).to(device),
        }

    def __len__(self):
        """Returns the number of transitions stored in the buffer."""
        return self.size
