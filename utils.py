import yaml
import numpy as np
import matplotlib.pyplot as plt

from environment import create_env


# ===================================================================
# --- Helper Function: log_progress ---
# ===================================================================
def log_progress(episode, num_episodes, global_step, all_rewards, moving_avg_window, target_reward):
    """
    Logs training progress and checks for early stopping.

    Args:
        episode (int): Current episode count (total completed episodes).
        num_episodes (int): Not used directly (kept for interface consistency).
        global_step (int): Total environment timesteps completed so far.
        all_rewards (list): Accumulated per-episode rewards.
        moving_avg_window (int): Window size for reward averaging.
        target_reward (float): Average reward threshold for early stopping.

    Returns:
        bool: True if the target reward has been reached (early stop).
    """
    avg_reward = np.mean(all_rewards[-moving_avg_window:]) if len(all_rewards) >= moving_avg_window \
        else np.mean(all_rewards)
    print(
        f"Episode {episode:4d} | "
        f"Step {global_step:>8d} | "
        f"Avg Reward (Last {moving_avg_window}): {avg_reward:.2f}"
    )

    if len(all_rewards) >= moving_avg_window and avg_reward >= target_reward:
        print(f"\nTarget reward of {target_reward} reached! Stopping training early.")
        return True

    return False


# ===================================================================
# --- Helper Function: save_checkpoint ---
# ===================================================================
def save_checkpoint(episode, agent, all_rewards, all_critic_losses, all_actor_losses,
                    model_filepath, history_filepath, plot_filepath,
                    moving_avg_window, target_reward=200):
    """
    Saves model weights, training history, and a plot to disk.

    Args:
        episode (int): Current episode count.
        agent: The TD3 agent to save.
        all_rewards (list): Accumulated per-episode rewards.
        all_critic_losses (list): Accumulated per-episode critic losses.
        all_actor_losses (list): Accumulated per-episode actor losses.
        model_filepath (str): Path to save model weights.
        history_filepath (str): Path to save training history.
        plot_filepath (str): Path to save the training plot.
        moving_avg_window (int): Window size for the plot moving average.
        target_reward (float): The solved threshold to display on the reward plot.
    """
    print(f"  [Checkpoint] Saving model at episode {episode}...")
    agent.save_model(model_filepath)
    np.savez(history_filepath,
             rewards=np.array(all_rewards, dtype=np.float32),
             critic_losses=np.array(all_critic_losses, dtype=np.float32),
             actor_losses=np.array(all_actor_losses, dtype=np.float32))
    plot_results(all_rewards, all_critic_losses, all_actor_losses,
                 save_path=plot_filepath,
                 moving_avg_window=moving_avg_window, target_reward=target_reward)


# ===================================================================
# --- Helper Function: load_config ---
# ===================================================================
def load_config(config_path="config.yaml"):
    """
    Loads configuration from a YAML file.

    Args:
        config_path (str): Path to the YAML configuration file.

    Returns:
        dict: The parsed configuration dictionary.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


# ===================================================================
# --- Helper Function: plot_results ---
# ===================================================================
def plot_results(episode_rewards, critic_losses, actor_losses, save_path,
                 moving_avg_window=50, target_reward=200):
    """
    Generates and saves a training progress plot showing rewards and losses.

    Args:
        episode_rewards (list): List of total rewards per episode.
        critic_losses (list): List of average critic losses per episode.
        actor_losses (list): List of average actor losses per episode.
        save_path (str): The full path where the plot will be saved.
        moving_avg_window (int): The window size for calculating moving averages.
        target_reward (float): The solved threshold to display on the reward plot.
    """
    print(f"\nPlotting results to {save_path}...")
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 9))

    # --- Plot 1: Rewards (per episode) ---
    rewards = np.array(episode_rewards, dtype=np.float32)
    ax1.scatter(np.arange(len(rewards)), rewards, s=1, alpha=0.15,
                color='steelblue', label='Per-Episode Reward')
    if len(rewards) >= moving_avg_window:
        moving_avg = np.convolve(rewards, np.ones(moving_avg_window) / moving_avg_window, mode='valid')
        ax1.plot(np.arange(moving_avg_window - 1, len(rewards)), moving_avg,
                 color='darkorange', linewidth=2, label=f'Moving Avg ({moving_avg_window})')

    ax1.axhline(y=target_reward, color='green', linestyle='--', linewidth=1, label=f'Solved threshold ({target_reward})')
    ax1.set_title("TD3: Training Rewards (LunarLanderContinuous-v3)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Reward")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')

    # --- Plot 2: Critic Loss (per episode) ---
    c_losses = np.array(critic_losses, dtype=np.float32)
    if len(c_losses) > 0:
        ax2.scatter(np.arange(len(c_losses)), c_losses, s=1, alpha=0.15,
                    color='steelblue', label='Per-Episode Critic Loss')
        if len(c_losses) >= moving_avg_window:
            loss_avg = np.convolve(c_losses, np.ones(moving_avg_window) / moving_avg_window, mode='valid')
            ax2.plot(np.arange(moving_avg_window - 1, len(c_losses)), loss_avg,
                     color='darkorange', linewidth=2, label=f'Moving Avg ({moving_avg_window})')

    ax2.set_title("TD3: Critic Loss (LunarLanderContinuous-v3)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Critic Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left')

    # --- Plot 3: Actor Loss (per episode) ---
    a_losses = np.array(actor_losses, dtype=np.float32)
    if len(a_losses) > 0:
        ax3.scatter(np.arange(len(a_losses)), a_losses, s=1, alpha=0.15,
                    color='steelblue', label='Per-Episode Actor Loss')
        if len(a_losses) >= moving_avg_window:
            loss_avg = np.convolve(a_losses, np.ones(moving_avg_window) / moving_avg_window, mode='valid')
            ax3.plot(np.arange(moving_avg_window - 1, len(a_losses)), loss_avg,
                     color='darkorange', linewidth=2, label=f'Moving Avg ({moving_avg_window})')

    ax3.set_title("TD3: Actor Loss (LunarLanderContinuous-v3)")
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Actor Loss")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    print("Plot saved successfully.")


# ===================================================================
# --- The Deployment / Visualization Function ---
# ===================================================================
def deploy(env_name, agent, num_trials=5):
    """
    Visualizes a trained agent controlling the lunar lander.

    The agent uses its deterministic policy (no exploration noise) for
    consistent, reliable behavior during evaluation.

    Args:
        env_name (str): The Gymnasium environment ID.
        agent: The trained TD3 agent.
        num_trials (int): Number of episodes to play for visualization.
    """
    print("\nDeploying TD3 Agent...")
    env, _, _ = create_env(env_name, render_mode="human")

    for trial in range(num_trials):
        state, _ = env.reset()
        terminal = False
        total_reward = 0.0
        step = 0

        print(f"--- Trial {trial + 1} ---")

        while not terminal:
            action = agent.choose_action(state, deterministic=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            terminal = terminated or truncated
            state = next_state
            total_reward += reward
            step += 1

        print(f"Trial {trial + 1} finished | Steps: {step} | Return: {total_reward:.2f}")

    env.close()
    print("Deployment finished.")
