import gymnasium as gym
import numpy as np
import pprint

print("Checking for complex environments from the OpenAI Gym table...")

# Try environments with large discrete state spaces and discrete actions
discrete_envs = [
    # Complex discrete state spaces
    "Taxi-v3",          # Discrete(500) state space, Discrete(6) actions
    "FrozenLake8x8-v0", # Discrete(64) state space, Discrete(4) actions
    "Blackjack-v0",     # Tuple(Discrete(32), Discrete(11), Discrete(2)) state space
    "NChain-v0",        # Discrete(5) state space but interesting dynamics
    "CliffWalking-v0"   # Discrete(48) state space
]

# Try environments with continuous state spaces (ordered by complexity)
continuous_envs = [
    # Most complex continuous state spaces available
    "BipedalWalker-v3",         # Box(24,) state space - Very complex
    "LunarLander-v2",           # Box(8,) state space - Moderately complex
    "Acrobot-v1",               # Box(6,) state space - Moderately complex
    "MountainCar-v0",           # Box(2,) state space - Less complex
    "CartPole-v1"               # Box(4,) state space - Less complex
]

print("\n=== Testing Environments with Large Discrete State Spaces ===")
for env_name in discrete_envs:
    try:
        env = gym.make(env_name)
        print(f"\nSUCCESS: Created {env_name}")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        obs, _ = env.reset()
        print(f"Sample observation: {obs}")
        env.close()
    except Exception as e:
        print(f"\nError creating {env_name}: {e}")

print("\n=== Testing Environments with Continuous State Spaces ===")
for env_name in continuous_envs:
    try:
        env = gym.make(env_name)
        print(f"\nSUCCESS: Created {env_name}")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        obs, _ = env.reset()
        print(f"Observation shape: {obs.shape}")
        print(f"Sample observation: {obs}")
        env.close()
    except Exception as e:
        print(f"\nError creating {env_name}: {e}")

print("\n=== SUMMARY OF AVAILABLE COMPLEX ENVIRONMENTS ===")
print("From most to least complex (based on state/action spaces and dynamics):")
print("1. BipedalWalker-v3 - If available (Box(24,) obs space, continuous actions)")
print("2. LunarLander-v2 - If available (Box(8,) obs space, Discrete(4) actions)")
print("3. Taxi-v3 - If available (Discrete(500) obs space, Discrete(6) actions)")
print("4. Acrobot-v1 - If available (Box(6,) obs space, Discrete(3) actions)")
print("5. Others...")
print("\nFor EXCELLENT complexity, choose the most complex environment that's available and has a discrete action space (for DQN).") 