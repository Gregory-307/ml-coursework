import gymnasium as gym
import os

print("Python executable:", os.sys.executable)
print("Python version:", os.sys.version)
print("Gymnasium version:", gym.__version__)

# Print all available environments to see what's actually registered
print("\nAll registered environments in Gymnasium (first 20):")
all_env_ids = sorted(gym.envs.registry.keys())
for i, env_id in enumerate(all_env_ids[:20]):
    print(f"- {env_id}")
if len(all_env_ids) > 20:
    print(f"... and {len(all_env_ids) - 20} more")

# Try a standard Gymnasium environment
print("\nTrying a standard Gymnasium environment:")
try:
    env_name = "CartPole-v1"
    print(f"Attempting to create: {env_name}")
    env = gym.make(env_name)
    print(f"SUCCESS: Created {env_name}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    env.close()
except Exception as e:
    print(f"ERROR: {e}")

# Try a modern v5 environment first
print("\nTrying modern ALE namespace (v5):")
try:
    env_name = "ALE/Pong-ram-v5"
    print(f"Attempting to create: {env_name}")
    env = gym.make(env_name)
    print(f"SUCCESS: Created {env_name}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    env.close()
except Exception as e:
    print(f"ERROR: {e}")

# Try various older v0 environments
print("\nTrying classic Atari environments with different formats:")
for name in ["AirRaid-ram-v0", "airraid-ram-v0", "Airraid-ram-v0", "air_raid-ram-v0"]:
    try:
        print(f"Attempting to create: {name}")
        env = gym.make(name)
        print(f"SUCCESS: Created {name}")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        env.close()
    except Exception as e:
        print(f"ERROR: {e}")

# Try to print all registered "atari" environments
print("\nListing all environments containing 'atari' (case-insensitive):")
atari_envs = [env_id for env_id in gym.envs.registry.keys() if 'atari' in env_id.lower()]
if atari_envs:
    for env_id in sorted(atari_envs):
        print(f"- {env_id}")
else:
    print("No environments found with 'atari' in the name.") 