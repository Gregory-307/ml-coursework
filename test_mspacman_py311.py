import gymnasium as gym
import numpy as np

env_name = "MsPacman-ram-v0"
print(f"Attempting to create environment: {env_name} (in Python 3.11 environment)")

try:
    env = gym.make(env_name)
    print(f"SUCCESS: Created {env_name}")
    print(f"Observation space: {env.observation_space}")
    assert env.observation_space.shape == (128,), f"Observation space shape is not (128,), got {env.observation_space.shape}"
    print(f"Action space: {env.action_space}")
    assert env.action_space.n == 9, f"Action space size is not 9, got {env.action_space.n}"
    
    obs, info = env.reset()
    print(f"Reset observation type: {type(obs)}")
    print(f"Reset observation shape: {obs.shape}")
    print(f"Reset observation dtype: {obs.dtype}")
    print(f"Sample observation (first 10 bytes): {obs[:10]}")
    
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print("Step successful.")
    
    env.close()
    print(f"\n✅ {env_name} works correctly in your Python 3.11 environment!")
    print("This environment meets the 'excellent' complexity criteria.")

except ImportError as ie:
    print(f"\n❌ IMPORT ERROR creating {env_name}: {ie}")
    print("Ensure all dependencies like ale-py and AutoROM were installed correctly by gymnasium[atari,accept-rom-license].")
except AssertionError as ae:
    print(f"\n❌ ASSERTION ERROR for {env_name}: {ae}")
    print("The environment was created, but its properties (obs/action space) don't match expectations for MsPacman-ram-v0.")
except Exception as e:
    print(f"\n❌ FAILED to create {env_name}: {e}")
    print("There was an issue loading the environment. Double-check the installation within your rl_env_py311 conda environment.") 