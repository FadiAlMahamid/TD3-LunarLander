import torch
import numpy as np
import os

from pg_agent import TD3Agent
from environment import create_env
from utils import load_config, plot_results, deploy, log_progress, save_checkpoint


# ===================================================================
# --- The Training Function ---
# ===================================================================
def train(env, agent, total_timesteps, warmup_steps,
          all_rewards, all_critic_losses, all_actor_losses,
          start_step, print_every, moving_avg_window, target_reward,
          checkpoint_every, model_filepath, history_filepath, plot_filepath):
    """
    Executes the step-based training loop for TD3.

    TD3 is off-policy: each environment step produces a transition stored
    in a replay buffer. After warmup, every step triggers one critic update
    (and every policy_delay steps, one actor + target update).

    Args:
        env (gym.Env): The training environment.
        agent (TD3Agent): The TD3 agent.
        total_timesteps (int): Total environment steps to train for.
        warmup_steps (int): Random exploration steps before learning begins.
        all_rewards (list): List to accumulate per-episode reward history.
        all_critic_losses (list): List to accumulate per-episode critic losses.
        all_actor_losses (list): List to accumulate per-episode actor losses.
        start_step (int): Global step to start from (for resuming).
        print_every (int): Frequency (in episodes) to log progress.
        moving_avg_window (int): Window size for reward averaging.
        target_reward (float): Average reward threshold for early stopping.
        checkpoint_every (int): Frequency (in episodes) to save a checkpoint. 0 to disable.
        model_filepath (str): Path to save model weights.
        history_filepath (str): Path to save training history.
        plot_filepath (str): Path to save the training plot.

    Returns:
        tuple: (all_rewards, all_critic_losses, all_actor_losses)
    """
    print(f"Starting training from step {start_step}/{total_timesteps}...")

    state, _ = env.reset()
    episode_reward = 0.0
    episode_critic_losses = []
    episode_actor_losses = []
    episode_count = len(all_rewards)
    last_print_episode = episode_count
    last_checkpoint_episode = episode_count

    for global_step in range(start_step, total_timesteps):
        # --- Action Selection ---
        if global_step < warmup_steps:
            # Random actions during warmup to fill the buffer with diverse data
            # aₜ ~ Uniform(action_space)
            action = env.action_space.sample()
        else:
            # aₜ = μ_θ(sₜ) + ε,  ε ~ N(0, σ)
            action = agent.choose_action(state)

        # --- Environment Step ---
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Store `terminated` (not `done`) so the critic bootstraps through
        # truncations. Truncation means the time limit was hit, not a true
        # terminal state, so Q(sₜ₊₁) should still contribute to the TD target.
        agent.store_step(state, action, reward, next_state, terminated)

        episode_reward += reward
        state = next_state

        # --- Learning Step ---
        if global_step >= warmup_steps:
            critic_loss, actor_loss = agent.learn()
            if critic_loss > 0:
                episode_critic_losses.append(critic_loss)
                episode_actor_losses.append(actor_loss)

        # --- Episode Boundary ---
        if done:
            episode_count += 1
            all_rewards.append(episode_reward)

            avg_c = np.mean(episode_critic_losses) if episode_critic_losses else 0.0
            avg_a = np.mean(episode_actor_losses) if episode_actor_losses else 0.0
            all_critic_losses.append(avg_c)
            all_actor_losses.append(avg_a)

            episode_reward = 0.0
            episode_critic_losses = []
            episode_actor_losses = []
            state, _ = env.reset()

            # --- Periodic Logging ---
            if episode_count - last_print_episode >= print_every:
                last_print_episode = episode_count
                should_stop = log_progress(episode_count, 0, global_step + 1,
                                           all_rewards, moving_avg_window, target_reward)
                if should_stop:
                    break

            # --- Periodic Checkpoint ---
            if checkpoint_every > 0 and episode_count - last_checkpoint_episode >= checkpoint_every:
                last_checkpoint_episode = episode_count
                save_checkpoint(episode_count, agent, all_rewards,
                                all_critic_losses, all_actor_losses,
                                model_filepath, history_filepath, plot_filepath,
                                moving_avg_window, target_reward)

    print("Training finished.")
    return all_rewards, all_critic_losses, all_actor_losses


# ===================================================================
# --- Main Execution ---
# ===================================================================
def main():
    """
    Entry point for the TD3 LunarLanderContinuous-v3 training script.

    Supports three execution modes (set in config.yaml):
        - "new":    Train from scratch.
        - "resume": Load a checkpoint and continue training.
        - "deploy": Load a trained model and visualize the agent.
    """
    print("--- Starting TD3 on LunarLanderContinuous-v3 ---")

    # --- 1. Load Configuration ---
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(os.path.join(SCRIPT_DIR, "config.yaml"))

    # Environment
    env_name = cfg["environment"]["name"]
    seed = cfg["seed"]

    # Training
    train_cfg = cfg["training"]
    mode = train_cfg["mode"]
    total_timesteps = train_cfg["total_timesteps"]
    target_reward = train_cfg["target_reward"]
    print_every = train_cfg["print_every"]
    checkpoint_every = train_cfg.get("checkpoint_every", 0)
    moving_avg_window = train_cfg["plot_window"]
    deploy_trials = train_cfg.get("deploy_trials", 5)

    # Agent
    agent_cfg = cfg["agent"]
    lr_actor = agent_cfg["lr_actor"]
    lr_critic = agent_cfg["lr_critic"]
    gamma = agent_cfg["gamma"]
    tau = agent_cfg["tau"]
    buffer_size = agent_cfg["buffer_size"]
    batch_size = agent_cfg["batch_size"]
    warmup_steps = agent_cfg["warmup_steps"]
    exploration_noise = agent_cfg["exploration_noise"]
    target_noise = agent_cfg["target_noise"]
    target_noise_clip = agent_cfg["target_noise_clip"]
    policy_delay = agent_cfg["policy_delay"]
    hidden_size = agent_cfg["hidden_size"]
    grad_clip_norm = agent_cfg["grad_clip_norm"]

    # Paths
    paths_cfg = cfg["paths"]
    folder_name = paths_cfg["folder_name"]
    results_dir = os.path.join(SCRIPT_DIR, paths_cfg["results_dir"], folder_name)
    model_filepath = os.path.join(results_dir, paths_cfg["model_filename"])
    history_filepath = os.path.join(results_dir, paths_cfg["history_filename"])
    plot_filepath = os.path.join(results_dir, paths_cfg["plot_filename"])

    # --- 2. Set Seed for Reproducibility ---
    np.random.seed(seed)
    torch.manual_seed(seed)

    # --- 3. Set Device ---
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # --- 4. Save Location Setup ---
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    # --- 5. Initialization ---
    env, state_size, action_size = create_env(env_name)

    agent = TD3Agent(
        state_size=state_size,
        action_size=action_size,
        lr_actor=lr_actor,
        lr_critic=lr_critic,
        gamma=gamma,
        device=device,
        hidden_size=hidden_size,
        grad_clip_norm=grad_clip_norm,
        tau=tau,
        buffer_size=buffer_size,
        batch_size=batch_size,
        exploration_noise=exploration_noise,
        target_noise=target_noise,
        target_noise_clip=target_noise_clip,
        policy_delay=policy_delay,
    )

    # --- 6. Run ---
    episode_rewards = []
    episode_critic_losses = []
    episode_actor_losses = []

    if mode == 'new':
        try:
            episode_rewards, episode_critic_losses, episode_actor_losses = train(
                env=env,
                agent=agent,
                total_timesteps=total_timesteps,
                warmup_steps=warmup_steps,
                all_rewards=episode_rewards,
                all_critic_losses=episode_critic_losses,
                all_actor_losses=episode_actor_losses,
                start_step=0,
                print_every=print_every,
                moving_avg_window=moving_avg_window,
                target_reward=target_reward,
                checkpoint_every=checkpoint_every,
                model_filepath=model_filepath,
                history_filepath=history_filepath,
                plot_filepath=plot_filepath,
            )
        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")
        finally:
            print(f"Saving model and history to {results_dir}...")
            agent.save_model(model_filepath)
            np.savez(
                history_filepath,
                rewards=np.array(episode_rewards, dtype=np.float32),
                critic_losses=np.array(episode_critic_losses, dtype=np.float32),
                actor_losses=np.array(episode_actor_losses, dtype=np.float32),
            )
            plot_results(episode_rewards, episode_critic_losses, episode_actor_losses,
                         save_path=plot_filepath,
                         moving_avg_window=moving_avg_window, target_reward=target_reward)

    elif mode == 'resume':
        start_step = 0
        if os.path.exists(model_filepath):
            print(f"Loading model from {model_filepath}...")
            agent.load_model(model_filepath)
            if os.path.exists(history_filepath):
                print(f"Loading history from {history_filepath}...")
                with np.load(history_filepath) as data:
                    episode_rewards = data['rewards'].tolist()
                    episode_critic_losses = data['critic_losses'].tolist()
                    episode_actor_losses = data['actor_losses'].tolist()
                print(f"Resuming with {len(episode_rewards)} episodes completed")
            else:
                print("Warning: Model found but no history file.")
        else:
            print(f"No model found at {model_filepath}. Starting from scratch.")

        try:
            episode_rewards, episode_critic_losses, episode_actor_losses = train(
                env=env,
                agent=agent,
                total_timesteps=total_timesteps,
                warmup_steps=0,
                all_rewards=episode_rewards,
                all_critic_losses=episode_critic_losses,
                all_actor_losses=episode_actor_losses,
                start_step=start_step,
                print_every=print_every,
                moving_avg_window=moving_avg_window,
                target_reward=target_reward,
                checkpoint_every=checkpoint_every,
                model_filepath=model_filepath,
                history_filepath=history_filepath,
                plot_filepath=plot_filepath,
            )
        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")
        finally:
            print(f"Saving model and history to {results_dir}...")
            agent.save_model(model_filepath)
            np.savez(
                history_filepath,
                rewards=np.array(episode_rewards, dtype=np.float32),
                critic_losses=np.array(episode_critic_losses, dtype=np.float32),
                actor_losses=np.array(episode_actor_losses, dtype=np.float32),
            )
            plot_results(episode_rewards, episode_critic_losses, episode_actor_losses,
                         save_path=plot_filepath,
                         moving_avg_window=moving_avg_window, target_reward=target_reward)

    else:  # deploy
        if os.path.exists(model_filepath):
            print(f"Loading model from {model_filepath}...")
            agent.load_model(model_filepath)
            deploy(env_name, agent, num_trials=deploy_trials)
        else:
            print(f"No model found at {model_filepath}. Cannot deploy.")

    env.close()
    print("\n--- Program Finished ---")

if __name__ == "__main__":
    main()
