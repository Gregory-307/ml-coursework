import gymnasium as gym

try:
    # Try MsPacman first
    env_name = "MsPacman-ram-v0"
    print(f"Attempting to create environment: {env_name}")
    env = gym.make(env_name)
    print(f"SUCCESS: Created {env_name}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    env.close()
except Exception as e:
    print(f"Error creating {env_name}: {e}")
    
    # Try DemonAttack as alternative
    try:
        env_name = "DemonAttack-ram-v0"
        print(f"\nAttempting to create alternative environment: {env_name}")
        env = gym.make(env_name)
        print(f"SUCCESS: Created {env_name}")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        env.close()
    except Exception as e:
        print(f"Error creating {env_name}: {e}")
        print("Consider trying another environment or re-checking your Atari setup.") 