import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import time

# Ensure the FlappyBird environment is registered
try:
    import flappy_bird_gymnasium
    print("Successfully imported flappy_bird_gymnasium package.")
except ImportError:
    print("ERROR: flappy_bird_gymnasium package not found. Please install it: pip install flappy-bird-gymnasium")
    exit()

# Define the Q-Network (should be identical to the one used for training)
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

def play_game(model_path, num_episodes=5, render_fps=30):
    env_name = "FlappyBird-v0"
    env = gym.make(env_name, render_mode="human")
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the trained Q-Network
    q_network = QNetwork(state_dim, action_dim).to(device)
    try:
        q_network.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Successfully loaded model from {model_path}")
    except FileNotFoundError:
        print(f"ERROR: Model file not found at {model_path}. Please train the model first.")
        env.close()
        return
    except Exception as e:
        print(f"ERROR: Could not load model from {model_path}: {e}")
        env.close()
        return
        
    q_network.eval() # Set the network to evaluation mode

    print(f"\nStarting playback for {num_episodes} episodes...")
    episode_rewards = []

    for episode in range(num_episodes):
        current_state, info = env.reset()
        current_state_tensor = torch.tensor(current_state, dtype=torch.float32).to(device)
        episode_reward = 0
        done = False
        steps = 0

        while not done:
            env.render() # Render the environment
            
            with torch.no_grad(): # No need to calculate gradients during playback
                if current_state_tensor.ndim == 1:
                    current_state_tensor = current_state_tensor.unsqueeze(0)
                q_values = q_network(current_state_tensor)
                action = torch.argmax(q_values).item()
            
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            current_state = next_state
            current_state_tensor = torch.tensor(current_state, dtype=torch.float32).to(device)
            
            episode_reward += reward
            steps += 1
            
            # Control rendering speed
            if render_fps > 0:
                time.sleep(1.0 / render_fps)
            
            if done:
                print(f"Episode {episode + 1} finished after {steps} steps. Reward: {episode_reward:.2f}")
                episode_rewards.append(episode_reward)
                break
    
    env.close()
    print("\nPlayback finished.")
    if episode_rewards:
        print(f"Average reward over {num_episodes} episodes: {np.mean(episode_rewards):.2f}")

if __name__ == "__main__":
    model_file = r"sweep_results\flappybird_dqn_run_continued\flappybird_dqn_run_continued_best_single_ep.pth" # Or flappybird_dqn_best.pth
    play_game(model_file, num_episodes=5, render_fps=30) 