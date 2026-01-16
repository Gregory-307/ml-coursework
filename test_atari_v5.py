import gymnasium as gym

# Try modern v5 Atari RAM environments with ALE/ namespace
test_env_names = [
    "ALE/DemonAttack-ram-v5",
    "ALE/AirRaid-ram-v5",
    "ALE/MsPacman-ram-v5"
]

for test_env_name in test_env_names:
    print(f"\nAttempting to create test environment: {test_env_name}")
    try:
        env = gym.make(test_env_name)
        print(f"SUCCESS: Created {test_env_name}")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        env.close()
        print(f"This v5 Atari RAM environment works! You can proceed with {test_env_name}.")
    except Exception as e:
        print(f"Error creating {test_env_name}: {e}")

# If the above fails, try installing MiniGrid
print("\n\nIf all Atari attempts failed, let's try MiniGrid as an alternative:")
try:
    # Try importing minigrid
    import gymnasium_minigrid
    print("MiniGrid is already installed.")
except ImportError:
    print("MiniGrid is not installed. You may need to run: pip install gymnasium[minigrid]")

# Try creating a MiniGrid environment
try:
    env_name = "MiniGrid-DoorKey-8x8-v0"
    print(f"\nAttempting to create MiniGrid environment: {env_name}")
    env = gym.make(env_name)
    print(f"SUCCESS: Created {env_name}")
    print(f"Observation space: {env.observation_space}")
    if hasattr(env.observation_space, 'spaces') and 'image' in env.observation_space.spaces:
        print(f"Image observation shape: {env.observation_space['image'].shape}")
    print(f"Action space: {env.action_space}")
    
    # Example of processing observation for DQN
    obs, _ = env.reset()
    if isinstance(obs, dict) and 'image' in obs:
        image_obs = obs['image'].flatten()
        print(f"Flattened image observation shape: {image_obs.shape}")
        if 'direction' in obs:
            direction_obs = obs['direction']
            print(f"Direction observation: {direction_obs}")
    
    env.close()
except Exception as e:
    print(f"Error creating {env_name}: {e}")
    print("If this fails, there might be an issue with MiniGrid installation or dependencies.") 