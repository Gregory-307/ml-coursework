import gymnasium as gym
import numpy as np

# Attempt to import the specific package to ensure environment registration
try:
    import flappy_bird_gymnasium
    print("Successfully imported flappy_bird_gymnasium package.")
except ImportError:
    print("WARNING: Failed to import flappy_bird_gymnasium package.")
    print("Ensure 'pip install flappy-bird-gymnasium' was successful in your py310_homework6 environment.")

env_name = "FlappyBird-v0"
print(f"\nAttempting to create environment: {env_name}")

try:
    env = gym.make(env_name)
    print(f"SUCCESS: Created {env_name}")
    
    obs_space = env.observation_space
    act_space = env.action_space
    
    print(f"Observation space: {obs_space}")
    print(f"  Shape: {obs_space.shape}")
    print(f"  Low: {obs_space.low[:10]}... (first 10)") # Show a sample of low values
    print(f"  High: {obs_space.high[:10]}... (first 10)") # Show a sample of high values
    print(f"  Dtype: {obs_space.dtype}")
    
    print(f"Action space: {act_space}")
    print(f"  Size: {act_space.n}")
    
    obs, info = env.reset()
    print(f"Reset observation type: {type(obs)}")
    print(f"Reset observation shape: {obs.shape}")
    print(f"Reset observation dtype: {obs.dtype}")
    print(f"Sample observation (first 10 values): {obs[:10]}")
    
    env.close()
    print(f"\n✅ {env_name} details confirmed.")

except Exception as e:
    print(f"\n❌ FAILED to create or inspect {env_name}: {e}")
    print("Ensure FlappyBird-v0 is correctly installed or accessible in your py310_homework6 environment.")
    print("You might need to run: pip install gymnasium[classic_control] or pip install flappy-bird-gymnasium") 