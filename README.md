# TD3 for LunarLanderContinuous-v3

A complete implementation of **Twin Delayed DDPG** (Fujimoto et al., 2018), which addresses three failure modes of DDPG for continuous control. Applied to the LunarLanderContinuous-v3 environment.

## Overview

TD3 identifies three sources of error in DDPG — overestimation bias, coupling error, and Q-function exploitation — and proposes one targeted fix for each:

| Improvement | Failure Mode | Fix |
|---|---|---|
| **Twin Critics** | Q-value overestimation compounds through bootstrapping | Use `min(Q₁⁻, Q₂⁻)` in TD target |
| **Delayed Actor Updates** | Actor follows noisy critic gradients too eagerly | Update actor every `d` critic steps |
| **Target Policy Smoothing** | Critic develops sharp, incorrect Q-peaks | Add clipped noise to target action |

## Project Structure

```
TD3-LunarLander/
├── config.yaml          # All hyperparameters and settings
├── training_script.py   # Main training loop and entry point
├── pg_agent.py          # TD3 agent (twin critics, delayed updates, smoothing)
├── actor_network.py     # Deterministic actor μ_θ(s) with tanh output
├── critic_network.py    # Q-value critic Q(s, a) — two independent copies
├── replay_buffer.py     # Off-policy experience replay buffer
├── environment.py       # Gymnasium LunarLanderContinuous-v3 wrapper
├── utils.py             # Config loading, plotting, deployment
└── README.md
```

## How TD3 Works

### 1. Network Architecture

Same actor and critic architecture as DDPG:

- **Actor** (`actor_network.py`): `Input(8) → FC(256) → ReLU → FC(256) → ReLU → FC(2) → tanh`
- **Critic** (`critic_network.py`): `Input([s ∥ a], dim=10) → FC(256) → ReLU → FC(256) → ReLU → FC(1)`
- **Key difference**: TD3 creates **two independent critic networks** (Q₁ and Q₂) with separate parameters but a shared optimizer

### 2. Twin Critics (Overestimation Bias)

DDPG's single critic tends to overestimate Q-values because the max operator in bootstrapping propagates and amplifies approximation errors. TD3 fixes this with clipped double-Q learning:

```
y = rₜ + γ · min(Q₁⁻(sₜ₊₁, a'), Q₂⁻(sₜ₊₁, a')) · (1 − doneₜ)
```

- Both critics are trained on the same target: `L = MSE(Q₁, y) + MSE(Q₂, y)`
- The `min` operator provides a pessimistic estimate, counteracting overestimation
- Actor loss uses only Q₁: `L_actor = −E[Q₁(s, μ_θ(s))]` (arbitrary choice to avoid favoring the minimum)

### 3. Delayed Actor Updates (Coupling Error)

Updating the actor at every step on a noisy, still-converging critic leads to poor policy updates that compound errors. TD3 delays actor updates:

- Critic updates happen every learning step
- Actor and target networks update only every `policy_delay=2` critic steps
- This gives the critic time to stabilize before the actor follows
- Implementation: tracks `total_critic_updates` counter, checks `% policy_delay == 0`

### 4. Target Policy Smoothing (Q-Function Exploitation)

DDPG's target action `a' = μ⁻(sₜ₊₁)` can exploit narrow peaks in the Q-function where the critic has inaccurate estimates. TD3 smooths the target policy:

```
ε ~ N(0, σ_target)
a' = clamp(μ⁻(sₜ₊₁) + clamp(ε, −c, c), −1, 1)
```

- `σ_target = 0.2`: noise standard deviation
- `c = 0.5`: clipping range for the noise
- Acts as a regularizer — similar to Expected SARSA over SARSA
- Prevents the critic from developing sharp, incorrect peaks that the actor could exploit

### 5. Training Flow

Same step-based off-policy training as DDPG with delayed updates (`training_script.py`):

1. **Warmup** (10,000 steps): random actions, fill replay buffer
2. **Learning** (after warmup): every environment step triggers:
   - **Always**: Sample batch of 256, compute smoothed target action, update both critics (gradient clip on combined parameters, norm ≤ 0.5)
   - **Every `policy_delay` steps**: Update actor via Q₁, Polyak average all three target networks (actor, critic₁, critic₂)

### Key Formulas

```
Exploration:              aₜ = clamp(μ_θ(sₜ) + ε, −1, 1),  ε ~ N(0, σ)
Target smoothing:         a' = clamp(μ⁻(sₜ₊₁) + clamp(ε, −c, c), −1, 1),  ε ~ N(0, σ_target)
Clipped double-Q target:  y = rₜ + γ · min(Q₁⁻(sₜ₊₁, a'), Q₂⁻(sₜ₊₁, a')) · (1 − doneₜ)
Critic loss:              L_critic = E[(Q₁(sₜ, aₜ) − y)²] + E[(Q₂(sₜ, aₜ) − y)²]
Actor loss:               L_actor = −E[Q₁(sₜ, μ_θ(sₜ))]
Polyak averaging:         θ⁻ ← τ · θ + (1 − τ) · θ⁻
```

## Key Differences from DDPG

| Aspect | DDPG | TD3 |
|---|---|---|
| **Critics** | 1 critic | 2 independent critics (Q₁, Q₂) |
| **Q-target** | `Q⁻(sₜ₊₁, μ⁻(sₜ₊₁))` | `min(Q₁⁻(sₜ₊₁, a'), Q₂⁻(sₜ₊₁, a'))` |
| **Target action** | `a' = μ⁻(sₜ₊₁)` (clean) | `a' = μ⁻(sₜ₊₁) + clip(ε, −c, c)` (smoothed) |
| **Actor updates** | Every learning step | Every `policy_delay=2` critic steps |
| **Target updates** | Every learning step | Every `policy_delay=2` critic steps |
| **Actor loss** | `−E[Q(s, μ(s))]` | `−E[Q₁(s, μ(s))]` (Q₁ only) |
| **Critic loss** | `MSE(Q, y)` | `MSE(Q₁, y) + MSE(Q₂, y)` |
| **Learning rates** | Actor: 1e-4, Critic: 1e-3 | Both: 3e-4 (symmetric) |
| **Gradient clipping** | Separate per network | Combined for both critics |
| **Overestimation** | Prone (single Q) | Mitigated (min of twin Q) |

## Requirements

- Python 3.10+
- PyTorch
- Gymnasium with Box2D support
- NumPy, PyYAML, Matplotlib

## Installation

```bash
pip install torch gymnasium[box2d] numpy pyyaml matplotlib
```

## Running

```bash
# Set mode in config.yaml, then:
python training_script.py
```

Execution modes (set `mode` in `config.yaml`):
- `"new"` — train from scratch
- `"resume"` — load checkpoint and continue training
- `"deploy"` — visualize trained agent

## Configuration

All hyperparameters are in `config.yaml`. Key settings:

- **TD3-specific**: `target_noise: 0.2`, `target_noise_clip: 0.5`, `policy_delay: 2`
- **Actor**: `lr_actor: 0.0003`, `hidden_size: 256`
- **Critic**: `lr_critic: 0.0003` (shared optimizer for both Q₁, Q₂)
- **Target networks**: `tau: 0.005`
- **Replay**: `buffer_size: 1000000`, `batch_size: 256`, `warmup_steps: 10000`
- **Exploration**: `exploration_noise: 0.1`
- **Training**: `gamma: 0.99`, `grad_clip_norm: 0.5`
- **Schedule**: `total_timesteps: 1000000`, `target_reward: 200`

## References

- Fujimoto, S., et al. (2018). "Addressing Function Approximation Error in Actor-Critic Methods." *ICML*.
- Lillicrap, T. P., et al. (2016). "Continuous Control with Deep Reinforcement Learning." *ICLR*. (DDPG — the base algorithm TD3 improves upon.)
