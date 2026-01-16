import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt
import os
import json # For saving config

# Explicitly import flappy_bird_gymnasium to register the environment
try:
    import flappy_bird_gymnasium
    print("Successfully imported flappy_bird_gymnasium package.")
except ImportError:
    print("ERROR: flappy_bird_gymnasium package not found. Please install it: pip install flappy-bird-gymnasium")
    exit()

from gymnasium.envs.registration import registry
import pprint

print("Registered environments containing 'AirRaid' (case-insensitive):")
air_raid_envs = {k: v for k, v in registry.items() if "airraid" in k.lower()}
if not air_raid_envs:
    print("No environments found containing 'AirRaid'.")
else:
    pprint.pprint(air_raid_envs)
print("-" * 30)

# Define the Q-Network
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim1=512, hidden_dim2=256):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dim2, action_dim)

    def forward(self, state):
        x = self.relu1(self.fc1(state))
        x = self.relu2(self.fc2(x))
        q_values = self.fc3(x)
        return q_values

# Define the Replay Buffer
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        # FlappyBird-v0 observations are already float64 in [0,1] range (approx)
        experience = (np.array(state, dtype=np.float32),
                      action,
                      reward,
                      np.array(next_state, dtype=np.float32),
                      done)
        self.buffer.append(experience)

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)

# Epsilon-greedy action selection function
def select_action(state_tensor, epsilon, q_network, n_actions, device):
    if random.random() < epsilon:
        return random.randrange(n_actions)  # Explore
    else:
        with torch.no_grad():  # Exploit
            # Ensure state_tensor is on the correct device and has batch dimension
            if state_tensor.ndim == 1:
                state_tensor = state_tensor.unsqueeze(0)
            state_tensor = state_tensor.to(device)
            q_values = q_network(state_tensor)
            return torch.argmax(q_values).item()

# Training step function
def train_step(q_network, target_network, replay_buffer, batch_size, gamma, optimizer, device, min_replay_buffer_fill):
    if len(replay_buffer) < min_replay_buffer_fill:
        return None  # Not enough samples in buffer yet

    experiences = replay_buffer.sample(batch_size)
    # States have been converted to np.float32 in ReplayBuffer.add
    states, actions, rewards, next_states, dones = zip(*experiences)

    states_tensor = torch.tensor(np.array(states), dtype=torch.float32).to(device)
    actions_tensor = torch.tensor(actions, dtype=torch.int64).unsqueeze(-1).to(device)
    rewards_tensor = torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1).to(device)
    next_states_tensor = torch.tensor(np.array(next_states), dtype=torch.float32).to(device)
    dones_tensor = torch.tensor(dones, dtype=torch.float32).unsqueeze(-1).to(device)

    # Get current Q values from policy network for the actions taken
    current_q_values = q_network(states_tensor).gather(1, actions_tensor)

    # Get next Q values from target network
    with torch.no_grad():
        # .max(1) returns (values, indices), we only need values [0]
        #next_max_q_values = target_network(next_states_tensor).max(1)[0].unsqueeze(-1)
        best_actions_next_state = q_network(next_states_tensor).argmax(1, keepdim=True)
        next_q_values_for_best_actions = target_network(next_states_tensor).gather(1, best_actions_next_state)
    
    target_q_values = rewards_tensor + (1 - dones_tensor) * gamma * next_q_values_for_best_actions

    # Compute target Q values: R + gamma * Q_target(s', argmax_a' Q_target(s', a'))
    # If done, target is just the reward
    #target_q_values = rewards_tensor + (1 - dones_tensor) * gamma * next_max_q_values

    # Compute loss (Mean Squared Error)
    loss = nn.MSELoss()(current_q_values, target_q_values)

    # Optimize the model
    optimizer.zero_grad()
    loss.backward()
    # Optional: Gradient clipping (helps prevent exploding gradients)
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=1.0)
    optimizer.step()

    return loss.item()

def run_dqn_training_session(config, device, load_model_path=None, save_file_prefix="model_run"):
    """
    Runs a DQN training session with the given configuration.
    Saves models, plots, and config. Returns key metrics.
    """
    env_name = config.get("env_name", "FlappyBird-v0")
    print(f"\n--- Training Session: {save_file_prefix} ---")
    print(f"Using environment: {env_name}")
    env = gym.make(env_name)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    print(f"State dimension: {state_dim}, Action space dimension: {action_dim}")

    # Create results directory for this run if it doesn't exist
    results_dir = f"sweep_results/{save_file_prefix}"
    os.makedirs(results_dir, exist_ok=True)
    print(f"Saving results to: {results_dir}")
    
    # Save the configuration for this run
    with open(os.path.join(results_dir, "config.json"), 'w') as f:
        json.dump(config, f, indent=4)

    q_network = QNetwork(state_dim, action_dim, 
                         hidden_dim1=config.get("hidden_dim1", 512), 
                         hidden_dim2=config.get("hidden_dim2", 256)).to(device)
    target_network = QNetwork(state_dim, action_dim,
                              hidden_dim1=config.get("hidden_dim1", 512),
                              hidden_dim2=config.get("hidden_dim2", 256)).to(device)

    if load_model_path:
        try:
            q_network.load_state_dict(torch.load(load_model_path, map_location=device))
            print(f"Successfully loaded pre-trained model from {load_model_path}")
        except FileNotFoundError:
            print(f"Model file {load_model_path} not found. Training from scratch.")
        except Exception as e:
            print(f"Error loading model from {load_model_path}: {e}. Training from scratch.")
    else:
        print("Training from scratch (no model loaded).")

    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()

    replay_buffer = ReplayBuffer(config["replay_buffer_capacity"])
    optimizer = optim.Adam(q_network.parameters(), lr=config["learning_rate"])

    total_steps = 0
    episode_rewards = []
    best_avg_reward_so_far = -float('inf')
    best_avg_reward_model_state_dict = None
    best_single_episode_reward = -float('inf')
    best_single_episode_model_state_dict = None

    print(f"Starting training for {config['num_episodes']} episodes...")
    for episode in range(config["num_episodes"]):
        current_state, info = env.reset()
        current_state_tensor = torch.tensor(current_state, dtype=torch.float32).to(device)
        episode_reward = 0
        # episode_loss_values = [] # Not strictly needed if only avg_loss per ep is printed

        for step in range(config["max_steps_per_episode"]):
            epsilon = max(config["epsilon_end"], config["epsilon_start"] - (config["epsilon_start"] - config["epsilon_end"]) * (total_steps / config["epsilon_decay_steps"]))
            action = select_action(current_state_tensor, epsilon, q_network, action_dim, device)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            replay_buffer.add(current_state, action, reward, next_state, done)
            current_state = next_state
            current_state_tensor = torch.tensor(current_state, dtype=torch.float32).to(device)
            episode_reward += reward
            
            loss_value = train_step(q_network, target_network, replay_buffer, config["batch_size"], config["gamma"], optimizer, device, config["min_replay_buffer_fill"])
            # if loss_value is not None: episode_loss_values.append(loss_value) # If detailed loss tracking is needed
            
            total_steps += 1
            if total_steps % config["target_update_frequency"] == 0:
                target_network.load_state_dict(q_network.state_dict())
            if done:
                break
        
        episode_rewards.append(episode_reward)
        # avg_loss = np.mean(episode_loss_values) if episode_loss_values else 0

        if episode_reward > best_single_episode_reward:
            best_single_episode_reward = episode_reward
            best_single_episode_model_state_dict = q_network.state_dict().copy()
        
        current_avg_100_rw = -float('inf')
        if len(episode_rewards) >= 100:
            current_avg_100_rw = np.mean(episode_rewards[-100:])
            if current_avg_100_rw > best_avg_reward_so_far:
                best_avg_reward_so_far = current_avg_100_rw
                best_avg_reward_model_state_dict = q_network.state_dict().copy()
        elif episode_rewards:
            current_avg_100_rw = np.mean(episode_rewards)
            
        if (episode + 1) % 10 == 0 or episode == config["num_episodes"] - 1 : # Print every 10 episodes or last
            print(f"Ep: {episode+1}/{config['num_episodes']}, Rw: {episode_reward:.2f}, Avg100Rw: {current_avg_100_rw:.2f} (BestAvg: {best_avg_reward_so_far:.2f}, BestSingle: {best_single_episode_reward:.2f}), Eps: {epsilon:.3f}, Steps: {total_steps}")

    env.close()
    print(f"Training finished for {save_file_prefix}.")
    
    final_model_path = os.path.join(results_dir, f"{save_file_prefix}_final.pth")
    torch.save(q_network.state_dict(), final_model_path)
    print(f"Final model saved to {final_model_path}")

    if best_avg_reward_model_state_dict is not None:
        best_avg_path = os.path.join(results_dir, f"{save_file_prefix}_best_avg_reward.pth")
        torch.save(best_avg_reward_model_state_dict, best_avg_path)
        print(f"Best 100-ep avg model (avg reward {best_avg_reward_so_far:.2f}) saved to {best_avg_path}")

    if best_single_episode_model_state_dict is not None:
        best_single_path = os.path.join(results_dir, f"{save_file_prefix}_best_single_ep.pth")
        torch.save(best_single_episode_model_state_dict, best_single_path)
        print(f"Best single ep model (reward {best_single_episode_reward:.2f}) saved to {best_single_path}")

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards, label='Episode Reward')
    if len(episode_rewards) >= 100:
        moving_avg_100 = np.convolve(episode_rewards, np.ones(100)/100, mode='valid')
        plt.plot(np.arange(len(moving_avg_100)) + 99, moving_avg_100, label='100-ep Moving Avg')
    plt.title(f'Episode Rewards ({save_file_prefix})')
    plt.xlabel('Episode'); plt.ylabel('Total Reward'); plt.legend()

    plt.subplot(1, 2, 2)
    ep_epsilon_values = []
    temp_steps_for_plot = 0
    avg_steps_per_ep = total_steps / config["num_episodes"] if config["num_episodes"] > 0 else config["max_steps_per_episode"]
    for _ in range(len(episode_rewards)):
        approx_steps_at_ep_end = min(total_steps, temp_steps_for_plot + avg_steps_per_ep)
        ep_epsilon_values.append(max(config["epsilon_end"], config["epsilon_start"] - (config["epsilon_start"] - config["epsilon_end"]) * (approx_steps_at_ep_end / config["epsilon_decay_steps"])))
        temp_steps_for_plot += avg_steps_per_ep
        
    plt.plot(ep_epsilon_values, label='Epsilon (approx. at episode end)')
    plt.title(f'Epsilon Decay ({save_file_prefix})'); plt.xlabel('Episode'); plt.ylabel('Epsilon'); plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(results_dir, f"{save_file_prefix}_training_plot.png")
    plt.savefig(plot_path)
    print(f"Plot saved to {plot_path}")
    plt.close() # Close plot to free memory

    return {
        "episode_rewards": episode_rewards,
        "best_avg_reward": best_avg_reward_so_far,
        "best_single_episode_reward": best_single_episode_reward,
        "final_model_path": final_model_path,
        "plot_path": plot_path
    }

def main():
    # These printouts about AirRaid can be removed or kept for context if desired
    # print("Registered environments containing 'AirRaid' (case-insensitive):")
    # air_raid_envs = {k: v for k, v in registry.items() if "airraid" in k.lower()}
    # if not air_raid_envs: print("No environments found containing 'AirRaid'.")
    # else: pprint.pprint(air_raid_envs)
    # print("-" * 30)

    default_config = {
        "env_name": "FlappyBird-v0",
        "hidden_dim1": 512,
        "hidden_dim2": 256,
        "learning_rate": 5e-5,
        "gamma": 0.99,
        "replay_buffer_capacity": 50000,
        "batch_size": 128,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay_steps": 1000000,
        "target_update_frequency": 5000,
        "num_episodes": 60000, 
        "max_steps_per_episode": 2000,
        "min_replay_buffer_fill": 1000
    }
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Path to load a pre-trained model for a single run
    # For sweeps, this would typically be None for each trial
    load_model_from_path = "flappybird_dqn_final.pth" # Or None
    
    # Define a prefix for saved files for this specific run
    run_prefix = "flappybird_dqn_run" 
    if load_model_from_path and os.path.exists(load_model_from_path):
        run_prefix += "_continued"
    else:
        load_model_from_path = None # Ensure it's None if file doesn't exist
        run_prefix += "_from_scratch"


    run_dqn_training_session(default_config, device, 
                             load_model_path=load_model_from_path, # Pass the specific path
                             save_file_prefix=run_prefix)

if __name__ == "__main__":
    main() 