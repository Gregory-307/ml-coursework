# Flappy Bird DQN Training Script (Gymnasium Version v8 - Multi-Metric Interval Saving)
# Uses Dueling DQN, Soft Updates, SmoothL1Loss, Strict Hyperparameters from Medium snippets.
# Adapted for 'flappy-bird-gymnasium' environment. Loads pre-trained model. Multiple plots.
# MODIFIED: Saves current, best single, best avg10, and best avg100 models every 500 episodes.
# High-threshold gradient clipping included.

import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim

import gymnasium as gym
try:
    import flappy_bird_gymnasium # Important: Register the environment
except ImportError:
    print("ERROR: 'flappy_bird_gymnasium' not found. Please install it: pip install flappy-bird-gymnasium")
    sys.exit(1)


from collections import deque
import random
import numpy as np
from itertools import count
import math
import matplotlib.pyplot as plt
import matplotlib # For backend selection if needed

import os
import sys
import time # For timing
import copy # For saving best model state_dict cleanly

# Set matplotlib backend if needed
try:
    matplotlib.use('Agg')
    print("Using Matplotlib 'Agg' backend.")
except ImportError:
    print("Matplotlib not found or backend setting failed.")
except Exception as e:
    print(f"Could not set Matplotlib backend: {e}. Plotting might require manual backend setup.")


# --- MemoryRecall Module ---
class MemoryRecall():
    """Replay buffer to store and sample experiences."""
    def __init__(self, memory_size: int) -> None:
        self.memory_size = memory_size
        self.memory = deque(maxlen=self.memory_size)

    def cache(self, experience: tuple):
        self.memory.append(experience)

    def recall(self, batch_size: int) -> list:
        return random.sample(self.memory, batch_size)

    def __len__(self) -> int:
        return len(self.memory)


# --- DQN Model Module ---
class DQN(nn.Module):
    """Dueling Deep Q-Network model with ReLU6 activation."""
    def __init__(self, input_dim: int, output_dim: int, network_type: str = 'DuelingDQN', *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.network_type = network_type
        self.layer1 = nn.Linear(input_dim, 64)
        self.layer2 = nn.Linear(64, 128)
        self.layer3 = nn.Linear(128, 256)
        self.layer4 = nn.Linear(256, 512)
        self.layer5 = nn.Linear(512, 512)
        if self.network_type == 'DuelingDQN':
            self.state_values_head = nn.Linear(512, 1)
            self.advantages_head = nn.Linear(512, output_dim)
        else:
            self.output_head = nn.Linear(512, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu6(self.layer1(x))
        x = F.relu6(self.layer2(x))
        x = F.relu6(self.layer3(x))
        x = F.relu6(self.layer4(x))
        features = F.relu6(self.layer5(x))
        if self.network_type == 'DuelingDQN':
            state_values = self.state_values_head(features)
            advantages = self.advantages_head(features)
            q_values = state_values + (advantages - torch.max(advantages, dim=1, keepdim=True)[0])
            return q_values
        else:
            q_values = self.output_head(features)
            return q_values


# --- Agent Module ---
class Agent():
    """ DQN Agent adapted for Gymnasium, saving multiple model types at intervals."""
    def __init__(self, BATCH_SIZE: int, MEMORY_SIZE: int, GAMMA: float,
                 input_dim: int, action_dim: int,
                 EPS_START: float, EPS_END: float, EPS_DECAY_VALUE: float,
                 lr: float, TAU: float, network_type: str = 'DuelingDQN',
                 min_replay_buffer_fill: int = 1000,
                 gradient_clip_norm: float = 100.0) -> None:

        # Store hyperparameters
        self.BATCH_SIZE = BATCH_SIZE
        self.GAMMA = GAMMA
        self.MEMORY_SIZE = MEMORY_SIZE
        self.EPS_START = EPS_START
        self.EPS_END = EPS_END
        self.EPS_DECAY_VALUE = EPS_DECAY_VALUE
        self.LR = lr
        self.TAU = TAU
        self.NETWORK_TYPE = network_type
        self.MIN_REPLAY_BUFFER_FILL = min_replay_buffer_fill
        self.GRADIENT_CLIP_NORM = gradient_clip_norm

        self.action_dim = action_dim
        self.eps = self.EPS_START

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        # --- Tracking for saving best models ---
        self.best_single_episode_reward = -float('inf')
        self.best_single_model_state_dict = None

        self.best_avg_10_reward = -float('inf')
        self.best_avg_10_model_state_dict = None

        self.best_avg_100_reward = -float('inf')
        self.best_avg_100_model_state_dict = None
        # --- END MODIFIED ---

        self.episode_rewards = deque(maxlen=max(100, MEMORY_SIZE)) # Keep at least 100 for averages, or more if memory is large
        self.episode_steps = deque(maxlen=max(100, MEMORY_SIZE))
        self.episode_avg_loss = deque(maxlen=max(100, MEMORY_SIZE))
        self.episode_epsilon = deque(maxlen=max(100, MEMORY_SIZE))


        self.total_steps_done = 0

        self.memory = MemoryRecall(memory_size=self.MEMORY_SIZE)

        self.policy_net = DQN(input_dim=input_dim, output_dim=action_dim, network_type=self.NETWORK_TYPE).to(self.device)
        self.target_net = DQN(input_dim=input_dim, output_dim=action_dim, network_type=self.NETWORK_TYPE).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=self.LR, amsgrad=True)
        self.loss_fn = nn.SmoothL1Loss()

    def load_model(self, policy_path: str):
        """Loads pre-trained weights into policy and target networks."""
        print(f"Attempting to load model from: {policy_path}")
        try:
            state_dict = torch.load(policy_path, map_location=self.device)
            self.policy_net.load_state_dict(state_dict)
            self.target_net.load_state_dict(state_dict) # Also sync target net
            self.policy_net.eval() # Set to eval mode after loading
            self.target_net.eval()
            print(f"Successfully loaded weights into policy and target networks from {policy_path}")
            # Resetting best scores when loading a model, as the loaded model might be a new baseline
            self.best_single_episode_reward = -float('inf')
            self.best_single_model_state_dict = None
            self.best_avg_10_reward = -float('inf')
            self.best_avg_10_model_state_dict = None
            self.best_avg_100_reward = -float('inf')
            self.best_avg_100_model_state_dict = None
            print("Best score trackers have been reset after loading model.")
        except FileNotFoundError:
            print(f"Warning: Model file not found at {policy_path}. Training from scratch.")
        except Exception as e:
            print(f"Warning: Error loading model from {policy_path}: {e}. Training from scratch.")


    @torch.no_grad()
    def select_action(self, state: np.ndarray) -> int:
        """Selects action using epsilon-greedy with exponential decay per call."""
        self.eps = max(self.EPS_END, self.eps * self.EPS_DECAY_VALUE) # Epsilon decay per step/action
        self.total_steps_done += 1
        if random.random() > self.eps: # Exploit
            self.policy_net.eval() # Ensure policy_net is in eval mode for inference
            state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.policy_net(state_tensor)
            action = torch.argmax(q_values, dim=1).item()
        else: # Explore
            action = random.randrange(self.action_dim)
        return action

    def optimize_model(self) -> float | None:
        """Performs one optimization step and returns the loss value, or None."""
        if len(self.memory) < self.MIN_REPLAY_BUFFER_FILL:
            return None
        self.policy_net.train() # Ensure policy_net is in train mode for optimization
        experiences = self.memory.recall(self.BATCH_SIZE)
        states, next_states, actions, rewards, dones = zip(*experiences)

        state_batch = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        action_batch = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(-1)
        reward_batch = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        done_batch = torch.tensor(dones, dtype=torch.float32, device=self.device) # gymnasium uses bool, convert to float

        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, next_states)),
                                      device=self.device, dtype=torch.bool)
        non_final_next_states = None
        if non_final_mask.any(): # Check if there are any non-final next states
            non_final_next_states = torch.tensor(np.array([s for s in next_states if s is not None]),
                                                 dtype=torch.float32, device=self.device)

        current_q_values = self.policy_net(state_batch).gather(1, action_batch)

        next_state_values = torch.zeros(self.BATCH_SIZE, device=self.device)
        if non_final_next_states is not None and non_final_next_states.size(0) > 0: # Ensure non_final_next_states is not empty
            with torch.no_grad():
                next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1)[0]

        expected_q_values = reward_batch + (self.GAMMA * next_state_values * (1.0 - done_batch))

        loss = self.loss_fn(current_q_values, expected_q_values.unsqueeze(1))

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.GRADIENT_CLIP_NORM)
        self.optimizer.step()

        self.soft_update_target_network()
        return loss.item()


    def soft_update_target_network(self):
        """Soft update target network."""
        target_net_state_dict = self.target_net.state_dict()
        policy_net_state_dict = self.policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*self.TAU + target_net_state_dict[key]*(1-self.TAU)
        self.target_net.load_state_dict(target_net_state_dict)

    def generate_plots(self, filename="gym_training_plots_v8.png"):
        """Generates and saves a multi-panel plot of training metrics."""
        if not self.episode_rewards:
            print("No episode data to plot.")
            return

        print(f"Generating plot: {filename}")
        fig, axs = plt.subplots(2, 2, figsize=(15, 12), constrained_layout=True) # Increased fig size
        fig.suptitle('Training Progress Analysis (v8)', fontsize=16)

        # Convert deques to numpy arrays for plotting
        rewards_np = np.array(list(self.episode_rewards))
        steps_np = np.array(list(self.episode_steps))
        # Filter out NaNs from avg_loss before converting to numpy array
        valid_losses_list = [l for l in list(self.episode_avg_loss) if not (isinstance(l, float) and math.isnan(l))]
        avg_loss_np = np.array(valid_losses_list) if valid_losses_list else np.array([])
        epsilon_np = np.array(list(self.episode_epsilon))

        episodes_axis = np.arange(1, len(rewards_np) + 1)
        loss_episode_axis = np.arange(1, len(avg_loss_np) + 1)


        def plot_moving_average(ax, data, window_size, label_suffix='', color='blue', **kwargs):
            if len(data) >= window_size:
                # Pad with NaNs at the beginning to align the moving average plot correctly
                moving_avg = np.convolve(data, np.ones(window_size)/window_size, mode='valid')
                # The axis for moving average should start after window_size-1 elements
                avg_axis = np.arange(window_size -1, len(data))
                ax.plot(avg_axis + 1, moving_avg, label=f'{window_size}-ep Moving Avg{label_suffix}', linewidth=1.5, color=color, **kwargs)


        # Plot 1: Total Reward per Episode
        ax = axs[0, 0]
        ax.plot(episodes_axis, rewards_np, label='Episode Reward', alpha=0.5, linewidth=1, color='grey')
        plot_moving_average(ax, rewards_np, 10, color='orange')
        plot_moving_average(ax, rewards_np, 100, color='red')
        ax.set_title('Total Reward per Episode')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Total Reward')
        ax.legend()
        ax.grid(True)

        # Plot 2: Steps per Episode
        ax = axs[0, 1]
        ax.plot(episodes_axis, steps_np, label='Steps Survived', alpha=0.5, linewidth=1, color='grey')
        plot_moving_average(ax, steps_np, 10, label_suffix=' Steps', color='orange')
        plot_moving_average(ax, steps_np, 100, label_suffix=' Steps', color='red')
        ax.set_title('Steps per Episode (Duration)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Steps')
        ax.legend()
        ax.grid(True)

        # Plot 3: Average Training Loss per Episode
        ax = axs[1, 0]
        if len(avg_loss_np) > 0:
            ax.plot(loss_episode_axis, avg_loss_np, label='Avg Loss per Ep', alpha=0.5, linewidth=1, color='grey')
            plot_moving_average(ax, avg_loss_np, 10, label_suffix=' Loss', color='orange')
            plot_moving_average(ax, avg_loss_np, 100, label_suffix=' Loss', color='red')
        else:
            ax.text(0.5, 0.5, 'No loss data recorded or all NaN', horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
        ax.set_title('Average Training Loss per Episode')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Avg SmoothL1Loss')
        ax.legend()
        ax.grid(True)

        # Plot 4: Epsilon Decay
        ax = axs[1, 1]
        ax.plot(episodes_axis, epsilon_np, label='Epsilon Value (end of ep)', linewidth=1.5, color='purple')
        ax.set_title('Epsilon Decay per Episode')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Epsilon')
        ax.set_ylim(0, self.EPS_START * 1.1 if self.EPS_START > 0 else 1.1) # Adjusted ylim
        ax.legend()
        ax.grid(True)

        try:
            plt.savefig(filename)
            print(f"Plot successfully saved to {filename}")
        except Exception as e:
            print(f"Warning: Failed to save plot '{filename}'. Error: {e}")
        plt.close(fig)


    def train(self, episodes: int, env: gym.Env, save_interval: int = 500, log_interval: int = 10):
        """Main training loop, saves multiple model types at specified intervals."""
        print(f"Starting training for {episodes} episodes...")
        print(f"Models and plots will be saved every {save_interval} episodes.")

        for episode in range(episodes):
            start_time = time.time()
            state, info = env.reset()
            current_episode_reward = 0
            steps_in_episode = 0
            episode_losses = []

            while True:
                steps_in_episode += 1
                action = self.select_action(state) # Epsilon decays here
                next_state, reward, terminated, truncated, info = env.step(action)
                current_episode_reward += reward
                done = terminated or truncated
                next_state_to_store = next_state if not done else None

                self.memory.cache((state, next_state_to_store, action, reward, done))
                state = next_state

                loss_value = self.optimize_model()
                if loss_value is not None:
                    episode_losses.append(loss_value)

                if done:
                    break

            # --- End of Episode ---
            self.episode_rewards.append(current_episode_reward)
            self.episode_steps.append(steps_in_episode)
            avg_loss_this_episode = np.mean(episode_losses) if episode_losses else float('nan')
            self.episode_avg_loss.append(avg_loss_this_episode)
            self.episode_epsilon.append(self.eps) # Store epsilon at end of episode

            episode_time = time.time() - start_time

            # --- Update Best Model Trackers ---
            if current_episode_reward > self.best_single_episode_reward:
                self.best_single_episode_reward = current_episode_reward
                self.best_single_model_state_dict = copy.deepcopy(self.policy_net.state_dict())
                print(f"--- New Best Single Reward: {self.best_single_episode_reward:.2f} at ep {episode+1} ---")

            rewards_list = list(self.episode_rewards) # Convert deque to list for slicing
            if len(rewards_list) >= 10:
                current_avg_10 = np.mean(rewards_list[-10:])
                if current_avg_10 > self.best_avg_10_reward:
                    self.best_avg_10_reward = current_avg_10
                    self.best_avg_10_model_state_dict = copy.deepcopy(self.policy_net.state_dict())
                    print(f"--- New Best Avg10 Reward: {self.best_avg_10_reward:.2f} at ep {episode+1} (current avg10: {current_avg_10:.2f}) ---")

            if len(rewards_list) >= 100:
                current_avg_100 = np.mean(rewards_list[-100:])
                if current_avg_100 > self.best_avg_100_reward:
                    self.best_avg_100_reward = current_avg_100
                    self.best_avg_100_model_state_dict = copy.deepcopy(self.policy_net.state_dict())
                    print(f"--- New Best Avg100 Reward: {self.best_avg_100_reward:.2f} at ep {episode+1} (current avg100: {current_avg_100:.2f}) ---")

            # Logging
            if (episode + 1) % log_interval == 0 or episode == episodes - 1:
                log_avg_rew_10 = np.mean(rewards_list[-10:]) if len(rewards_list) >=10 else float('nan')
                log_avg_rew_100 = np.mean(rewards_list[-100:]) if len(rewards_list) >= 100 else float('nan')
                print(f"Ep: {episode+1}/{episodes} | Steps: {steps_in_episode} | LastRew: {current_episode_reward:.2f} | "
                      f"Avg10: {log_avg_rew_10:.2f} | Avg100: {log_avg_rew_100:.2f} | "
                      f"BestSingle: {self.best_single_episode_reward:.2f} | BestAvg10: {self.best_avg_10_reward:.2f} | BestAvg100: {self.best_avg_100_reward:.2f} | "
                      f"AvgLoss: {avg_loss_this_episode:.4f} | Eps: {self.eps:.6f} | Mem: {len(self.memory)} | Time: {episode_time:.2f}s")

            # Periodic Saving of multiple models
            if (episode + 1) % save_interval == 0 or episode == episodes - 1:
                print(f"\n--- Saving models at episode {episode+1} ---")
                base_filename = f"{self.NETWORK_TYPE}_gym_v8_ep{episode+1}"

                # Save Current Model
                current_model_filename = f"{base_filename}_current.pt"
                torch.save(self.policy_net.state_dict(), current_model_filename)
                print(f"Saved Current Model to {current_model_filename}")

                # Save Best Single Episode Model (so far)
                if self.best_single_model_state_dict:
                    best_single_filename = f"{base_filename}_best_single_rew{self.best_single_episode_reward:.0f}.pt"
                    torch.save(self.best_single_model_state_dict, best_single_filename)
                    print(f"Saved Best Single Model to {best_single_filename} (Reward: {self.best_single_episode_reward:.2f})")
                else:
                    print("No Best Single Model to save yet.")

                # Save Best Avg10 Model (so far)
                if self.best_avg_10_model_state_dict:
                    best_avg10_filename = f"{base_filename}_best_avg10_rew{self.best_avg_10_reward:.2f}.pt"
                    torch.save(self.best_avg_10_model_state_dict, best_avg10_filename)
                    print(f"Saved Best Avg10 Model to {best_avg10_filename} (Avg Reward: {self.best_avg_10_reward:.2f})")
                else:
                    print("No Best Avg10 Model to save yet (need at least 10 episodes).")

                # Save Best Avg100 Model (so far)
                if self.best_avg_100_model_state_dict:
                    best_avg100_filename = f"{base_filename}_best_avg100_rew{self.best_avg_100_reward:.2f}.pt"
                    torch.save(self.best_avg_100_model_state_dict, best_avg100_filename)
                    print(f"Saved Best Avg100 Model to {best_avg100_filename} (Avg Reward: {self.best_avg_100_reward:.2f})")
                else:
                    print("No Best Avg100 Model to save yet (need at least 100 episodes).")

                # Generate and Save Plots
                plot_filename = f"{base_filename}_plots.png"
                self.generate_plots(filename=plot_filename)
                print(f"--- Model and plot saving complete for episode {episode+1} ---\n")


        print(f"\nTraining complete.")
        print(f"Final Best Single Episode Reward: {self.best_single_episode_reward:.2f}")
        print(f"Final Best Avg10 Reward: {self.best_avg_10_reward:.2f}")
        print(f"Final Best Avg100 Reward: {self.best_avg_100_reward:.2f}")

        final_plot_filename = f"{self.NETWORK_TYPE}_gym_v8_final_plots_ep{episodes}.png"
        self.generate_plots(filename=final_plot_filename)


# --- Main Execution ---
if __name__ == "__main__":

    # --- Configuration ---
    ENV_NAME = 'FlappyBird-v0' # Make sure this is 'FlappyBird-v0' for flappy-bird-gymnasium
    BATCH_SIZE = 32           # DQN Replay Batch Size
    MEMORY_SIZE = 100000      # Max size of the Replay Buffer (reduced from 100k for faster start if needed)
    GAMMA = 0.99              # Discount factor for future rewards
    EPS_START = 1.0           # Starting value of epsilon (for exploration)
    EPS_END = 0.05            # Minimum value of epsilon
    EPS_DECAY_VALUE = 0.999995 # Epsilon decay rate per step/action
    LR = 1e-4                 # Learning rate for the AdamW optimizer (adjusted from 1e-4)
    TAU = 0.005               # Soft update parameter for target network
    NETWORK_TYPE = 'DuelingDQN'# Type of DQN: 'DQN' or 'DuelingDQN'
    MIN_REPLAY_BUFFER_FILL = 1000 # Min experiences in buffer before training starts
    GRADIENT_CLIP_NORM = 100  # Gradient clipping norm (reduced from 100 for stability)

    NUM_EPISODES = 6000      # Total number of episodes to train for
    SAVE_INTERVAL = 500       # MODIFIED: Save models and plots every 500 episodes
    LOG_INTERVAL = 10         # Print logs every 10 episodes

    # LOAD_MODEL_PATH = "DuelingDQN_gym_v8_ep500_current.pt" # Example: Load a specific checkpoint
    LOAD_MODEL_PATH = None # Set to a path to load a model, or None to train from scratch

    # --- Environment Setup ---
    try:
        # env = gym.make(ENV_NAME, render_mode='human') # For rendering
        env = gym.make(ENV_NAME) # For no rendering / faster training
        print(f"Successfully created Gymnasium environment: {ENV_NAME}")
    except Exception as e:
        print(f"ERROR: Failed to create Gymnasium environment '{ENV_NAME}'.")
        print(f"Ensure 'gymnasium' and 'flappy-bird-gymnasium' are installed correctly.")
        print(f"Error details: {e}")
        sys.exit(1)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    print(f"State dimension: {state_dim}") # Should be 12 for FlappyBird-v0
    print(f"Number of actions: {action_dim}") # Should be 2 for FlappyBird-v0

    # --- Agent Initialization ---
    agent = Agent(
        BATCH_SIZE=BATCH_SIZE,
        MEMORY_SIZE=MEMORY_SIZE,
        GAMMA=GAMMA,
        input_dim=state_dim,
        action_dim=action_dim,
        EPS_START=EPS_START,
        EPS_END=EPS_END,
        EPS_DECAY_VALUE=EPS_DECAY_VALUE,
        lr=LR,
        TAU=TAU,
        network_type=NETWORK_TYPE,
        min_replay_buffer_fill=MIN_REPLAY_BUFFER_FILL,
        gradient_clip_norm=GRADIENT_CLIP_NORM
    )

    # --- Load Pre-trained Model (if specified) ---
    if LOAD_MODEL_PATH and os.path.isfile(LOAD_MODEL_PATH):
        agent.load_model(LOAD_MODEL_PATH)
    elif LOAD_MODEL_PATH: # Path specified but file not found
        print(f"Warning: Specified model file not found: {LOAD_MODEL_PATH}. Training from scratch.")
    else: # No path specified
        print("No model path specified. Training from scratch.")

    # --- Start Training ---
    try:
        agent.train(episodes=NUM_EPISODES, env=env,
                    save_interval=SAVE_INTERVAL, log_interval=LOG_INTERVAL)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving final models and plots...")
        # Save checkpoint model upon interruption
        interrupted_filename_base = f"{agent.NETWORK_TYPE}_gym_v8_interrupted_ep{len(agent.episode_rewards)}"

        torch.save(agent.policy_net.state_dict(), f"{interrupted_filename_base}_current.pt")
        if agent.best_single_model_state_dict:
             torch.save(agent.best_single_model_state_dict, f"{interrupted_filename_base}_best_single_rew{agent.best_single_episode_reward:.0f}.pt")
        if agent.best_avg_10_model_state_dict:
            torch.save(agent.best_avg_10_model_state_dict, f"{interrupted_filename_base}_best_avg10_rew{agent.best_avg_10_reward:.2f}.pt")
        if agent.best_avg_100_model_state_dict:
            torch.save(agent.best_avg_100_model_state_dict, f"{interrupted_filename_base}_best_avg100_rew{agent.best_avg_100_reward:.2f}.pt")

        agent.generate_plots(filename=f"{interrupted_filename_base}_plots.png")
        print(f"Interrupted models and final plots saved.")
        print(f"Best single reward achieved during run: {agent.best_single_episode_reward:.2f}")
        print(f"Best avg10 reward achieved during run: {agent.best_avg_10_reward:.2f}")
        print(f"Best avg100 reward achieved during run: {agent.best_avg_100_reward:.2f}")
    finally:
        env.close()
        print("Environment closed.")