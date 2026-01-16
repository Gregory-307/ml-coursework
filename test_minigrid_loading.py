import gymnasium as gym
import gymnasium_minigrid # Explicitly import to help with registration

try:
    env_name = "MiniGrid-DoorKey-16x16-v0" # A good "excellent" candidate
    print(f"Attempting to create MiniGrid environment: {env_name}")
    env = gym.make(env_name)
    print(f"SUCCESS: Successfully created MiniGrid environment: {env_name}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Try a reset and a step
    obs, info = env.reset()
    print(f"Reset observation: {type(obs)}")
    if isinstance(obs, dict):
        for key, value in obs.items():
            if hasattr(value, 'shape'):
                print(f"  {key}: {type(value)}, shape {value.shape}")
            else:
                print(f"  {key}: {type(value)}, value {value}")

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print("Step successful.")
    
    env.close()
    print(f"This MiniGrid environment ({env_name}) works! This is your best path forward.")
except ImportError as ie:
    print(f"IMPORT ERROR: Failed to create MiniGrid environment '{env_name}': {ie}")
    print("It's possible that 'gymnasium_minigrid' needs to be explicitly imported first.")
    print("Try adding 'import gymnasium_minigrid' to the script.")
except Exception as e:
    print(f"ERROR: Failed to create MiniGrid environment '{env_name}': {e}")
    print("Proceed to Step 2 (Fallback to Acrobot-v1).") 