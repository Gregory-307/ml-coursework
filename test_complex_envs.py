import gymnasium as gym
import numpy as np

# List of potentially complex environments to try
test_env_names = [
    # Classic control but harder than CartPole
    "Acrobot-v1",  # Challenging control problem
    
    # Box2D environments (more complex physics)
    "LunarLander-v2",  # Your spec sheet mentioned this as "ok" complexity
    "BipedalWalker-v3",  # Your spec sheet mentioned this as "good" (though continuous actions)
    
    # Atari (regular observations, not RAM)
    "ALE/MsPacman-v5",  # Try regular observation space instead of RAM
    
    # MuJoCo environments  
    "Ant-v4",
    "Humanoid-v4",
    
    # Toy Text environments with larger state/action spaces
    "Taxi-v3",
    "CliffWalking-v0"
]

print("Checking available complex environments in Gymnasium:")
print("-" * 50)

for env_name in test_env_names:
    print(f"\nAttempting to create environment: {env_name}")
    try:
        env = gym.make(env_name)
        print(f"SUCCESS: Created {env_name}")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        
        # Try to get a sample observation
        obs, _ = env.reset()
        print(f"Observation type: {type(obs)}")
        if isinstance(obs, np.ndarray):
            print(f"Observation shape: {obs.shape}")
            print(f"Observation sample: {obs[:5]}...")  # Show first few values
        
        env.close()
        print(f"⭐ {env_name} is available and could be used for your project.")
    except Exception as e:
        print(f"Error creating {env_name}: {e}")

print("\n\nSummary of available environments:")
print("-" * 50)
print("Try using one of the successful environments above that has a discrete action space.")
print("Order from most to least complex would typically be:")
print("1. Any successful Atari environment (even with visual observations)")
print("2. MuJoCo environments (though many have continuous actions)")
print("3. BipedalWalker/LunarLander (physics-based)")
print("4. Acrobot (classic control but challenging)")
print("5. Taxi/CliffWalking (simple but discrete)") 