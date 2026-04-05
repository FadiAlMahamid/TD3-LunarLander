import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import copy
from actor_network import ActorNetwork
from critic_network import CriticNetwork
from replay_buffer import ReplayBuffer


# ===================================================================
# --- The TD3 Agent (Twin Delayed DDPG) ---
# ===================================================================
class TD3Agent:
    """
    TD3 agent for continuous action spaces (e.g., LunarLanderContinuous).

    Implements Twin Delayed DDPG (Fujimoto et al., 2018), which addresses
    three failure modes of DDPG:

    1. Twin critics (overestimation bias):
       DDPG's single critic tends to overestimate Q-values, which compounds
       through bootstrapping. TD3 trains two independent critics and uses
       the minimum of their Q-value estimates in the TD target:
           y = rₜ + γ · min(Q₁⁻(sₜ₊₁, a'), Q₂⁻(sₜ₊₁, a'))

    2. Delayed actor updates (coupling error):
       Updating the actor every step on a noisy critic leads to poor policy
       updates. TD3 updates the actor (and target networks) only every
       `policy_delay` critic updates, giving the critic time to stabilize.

    3. Target policy smoothing (exploitation of Q-function errors):
       Adding clipped noise to the target action prevents the critic from
       developing sharp, incorrect peaks in the Q-function:
           a' = μ⁻(sₜ₊₁) + clip(ε, −c, c)
       This acts as a regularizer — similar to expected SARSA over SARSA.

    Actor update (same as DDPG, but less frequent):
        max_θ  E[Q₁(s, μ_θ(s))]

    Critic update:
        minimize  E[(Qᵢ(s, a) − y)²]  for i = 1, 2
    """
    def __init__(self, state_size, action_size, lr_actor, lr_critic, gamma,
                 device, hidden_size=256, grad_clip_norm=0.5,
                 tau=0.005, buffer_size=1000000, batch_size=256,
                 exploration_noise=0.1, target_noise=0.2,
                 target_noise_clip=0.5, policy_delay=2):
        """
        Initializes the TD3 agent.

        Args:
            state_size (int): Dimension of the observation space.
            action_size (int): Dimension of the continuous action space.
            lr_actor (float): Learning rate for the actor network.
            lr_critic (float): Learning rate for both critic networks.
            gamma (float): Discount factor γ for future rewards.
            device (torch.device): Device to run computations on.
            hidden_size (int): Hidden layer size for all networks.
            grad_clip_norm (float): Maximum gradient norm for clipping.
            tau (float): Soft target update coefficient τ (Polyak averaging).
            buffer_size (int): Maximum replay buffer capacity.
            batch_size (int): Mini-batch size for each gradient step.
            exploration_noise (float): Std σ of Gaussian exploration noise.
            target_noise (float): Std σ of target policy smoothing noise.
            target_noise_clip (float): Clipping range for target noise ε.
            policy_delay (int): Actor update frequency (every N critic updates).
        """
        self.gamma = gamma
        self.device = device
        self.grad_clip_norm = grad_clip_norm
        self.tau = tau
        self.batch_size = batch_size
        self.action_size = action_size
        self.exploration_noise = exploration_noise
        self.target_noise = target_noise
        self.target_noise_clip = target_noise_clip
        self.policy_delay = policy_delay
        self.total_critic_updates = 0  # Tracks when to update the actor

        # --- Actor (Deterministic Policy) ---
        self.actor = ActorNetwork(state_size, action_size, hidden_size).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)

        # --- Twin Critics (Q₁, Q₂) ---
        # Two independent critics with separate parameters.
        # Using the minimum of their estimates reduces overestimation bias.
        self.critic1 = CriticNetwork(state_size, action_size, hidden_size).to(device)
        self.critic2 = CriticNetwork(state_size, action_size, hidden_size).to(device)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)

        # Single optimizer for both critics (standard TD3 practice)
        self.critic_optimizer = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=lr_critic
        )

        # Freeze target networks
        for p in self.actor_target.parameters():
            p.requires_grad = False
        for p in self.critic1_target.parameters():
            p.requires_grad = False
        for p in self.critic2_target.parameters():
            p.requires_grad = False

        # --- Replay Buffer ---
        self.buffer = ReplayBuffer(state_size, action_size, buffer_size)

    def choose_action(self, state, deterministic=False):
        """
        Selects an action using the deterministic policy, optionally with noise.

        Args:
            state (np.ndarray): The current observation vector.
            deterministic (bool): If True, return the policy action with no noise.

        Returns:
            np.ndarray: The action vector, clipped to [-1, 1], shape (action_size,).
        """
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action = self.actor(state_t).cpu().numpy()[0]

        if not deterministic:
            # aₜ = μ_θ(sₜ) + ε,  ε ~ N(0, σ)
            noise = np.random.normal(0, self.exploration_noise, size=self.action_size)
            action = action + noise
            action = np.clip(action, -1.0, 1.0)

        return action

    def store_step(self, state, action, reward, next_state, done):
        """
        Stores a single transition (sₜ, aₜ, rₜ, sₜ₊₁, done) in the replay buffer.

        Args:
            state (np.ndarray): The observation sₜ at time t.
            action (np.ndarray): The action aₜ taken at time t.
            reward (float): The immediate reward rₜ received.
            next_state (np.ndarray): The observation sₜ₊₁ at time t+1.
            done (bool): Whether the episode terminated at this step.
        """
        self.buffer.store(state, action, reward, next_state, done)

    def learn(self):
        """
        Performs one TD3 update step.

        Every call updates both critics. The actor and target networks are
        updated only every `policy_delay` calls (delayed update).

        Critic update:
            1. Compute smoothed target action: a' = μ⁻(sₜ₊₁) + clip(ε, −c, c)
            2. Compute clipped double-Q target: y = rₜ + γ · min(Q₁⁻, Q₂⁻) · (1 − doneₜ)
            3. Minimize MSE for both critics: L = MSE(Q₁, y) + MSE(Q₂, y)

        Actor update (every policy_delay steps):
            4. Maximize Q₁(s, μ_θ(s)) via deterministic policy gradient.
            5. Polyak average all target networks: θ⁻ ← τ · θ + (1 − τ) · θ⁻

        Returns:
            tuple: (critic_loss, actor_loss) as floats. actor_loss is 0.0
                   on steps where the actor is not updated.
        """
        if len(self.buffer) < self.batch_size:
            return 0.0, 0.0

        batch = self.buffer.sample(self.batch_size, self.device)
        states = batch['states']
        actions = batch['actions']
        rewards = batch['rewards']
        next_states = batch['next_states']
        dones = batch['dones']

        # --- 1. Target policy smoothing ---
        # Add clipped noise to the target action to prevent the critic from
        # exploiting narrow, incorrect peaks in the Q-function landscape.
        # a' = μ⁻(sₜ₊₁) + clip(ε, −c, c),  ε ~ N(0, σ)
        with torch.no_grad():
            noise = torch.randn_like(actions) * self.target_noise
            noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)

            next_actions = self.actor_target(next_states) + noise
            next_actions = next_actions.clamp(-1.0, 1.0)

            # --- 2. Clipped double-Q target ---
            # Take the minimum of the two target Q-values to reduce
            # overestimation bias that plagues single-critic methods.
            # y = rₜ + γ · min(Q₁⁻(sₜ₊₁, a'), Q₂⁻(sₜ₊₁, a')) · (1 − doneₜ)
            target_q1 = self.critic1_target(next_states, next_actions)
            target_q2 = self.critic2_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            td_target = rewards + self.gamma * target_q * (1.0 - dones)

        # --- 3. Critic loss: L = MSE(Q₁, y) + MSE(Q₂, y) ---
        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)
        critic_loss = F.mse_loss(current_q1, td_target) + F.mse_loss(current_q2, td_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            self.grad_clip_norm
        )
        self.critic_optimizer.step()

        self.total_critic_updates += 1
        actor_loss_val = 0.0

        # --- 4. Delayed actor update ---
        # Update the actor only every policy_delay critic updates.
        # This gives the critic time to converge before the actor chases it.
        if self.total_critic_updates % self.policy_delay == 0:
            # Actor loss: maximize Q₁(s, μ_θ(s))  →  ∇_θ J ≈ ∇_θ Q₁(s, μ_θ(s))
            # Only Q₁ is used (arbitrary choice — avoids favoring the min).
            actor_actions = self.actor(states)
            actor_loss = -self.critic1(states, actor_actions).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip_norm)
            self.actor_optimizer.step()

            actor_loss_val = actor_loss.item()

            # --- 5. Soft update all target networks: θ⁻ ← τ · θ + (1 − τ) · θ⁻ ---
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic1, self.critic1_target)
            self._soft_update(self.critic2, self.critic2_target)

        return critic_loss.item(), actor_loss_val

    def _soft_update(self, online, target):
        """
        Performs Polyak averaging to slowly update target network parameters.

        θ⁻ ← τ · θ + (1 − τ) · θ⁻

        Args:
            online (nn.Module): The online (trained) network.
            target (nn.Module): The target (slowly-tracked) network.
        """
        for p_online, p_target in zip(online.parameters(), target.parameters()):
            # θ⁻ ← τ · θ + (1 − τ) · θ⁻
            p_target.data.mul_(1.0 - self.tau)
            p_target.data.add_(self.tau * p_online.data)

    def save_model(self, filepath):
        """
        Saves a training checkpoint to file.

        Stores all networks, optimizers, and the critic update counter
        so training can be resumed with consistent delayed update timing.
        """
        checkpoint = {
            'actor': self.actor.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict(),
            'critic1_target': self.critic1_target.state_dict(),
            'critic2_target': self.critic2_target.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'total_critic_updates': self.total_critic_updates,
        }
        torch.save(checkpoint, filepath)

    def load_model(self, filepath):
        """
        Loads a training checkpoint from file.

        Args:
            filepath (str): Path to the saved checkpoint file.
        """
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        self.actor.load_state_dict(checkpoint['actor'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.critic1_target.load_state_dict(checkpoint['critic1_target'])
        self.critic2_target.load_state_dict(checkpoint['critic2_target'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.total_critic_updates = checkpoint.get('total_critic_updates', 0)

        self.actor.train()
        self.critic1.train()
        self.critic2.train()
