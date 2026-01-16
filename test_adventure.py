import gymnasium as gym

# Try Adventure-ram-v0 environment
env_name = "Adventure-ram-v0"
print(f"Attempting to create environment: {env_name}")
try:
    env = gym.make(env_name)
    print(f"SUCCESS: Created {env_name}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Try to get a sample observation
    obs, _ = env.reset()
    print(f"Observation type: {type(obs)}")
    print(f"Observation shape: {obs.shape}")
    print(f"Observation sample: {obs[:10]}...")  # Show first few values
    
    env.close()
    print(f"⭐ {env_name} is available and can be used for your project (EXCELLENT complexity).")
except Exception as e:
    print(f"Error creating {env_name}: {e}")
    
    # Try Venture-ram-v0 as alternative
    try:
        alt_env_name = "Venture-ram-v0"
        print(f"\nTrying alternative RAM environment: {alt_env_name}")
        env = gym.make(alt_env_name)
        print(f"SUCCESS: Created {alt_env_name}")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        env.close()
        print(f"⭐ {alt_env_name} is available and can be used for your project (EXCELLENT complexity).")
    except Exception as e:
        print(f"Error creating {alt_env_name}: {e}")
        
        # Try a different RAM environment
        try:
            alt_env_name2 = "Asteroids-ram-v0"
            print(f"\nTrying alternative RAM environment: {alt_env_name2}")
            env = gym.make(alt_env_name2)
            print(f"SUCCESS: Created {alt_env_name2}")
            print(f"Observation space: {env.observation_space}")
            print(f"Action space: {env.action_space}")
            env.close()
            print(f"⭐ {alt_env_name2} is available and can be used for your project (EXCELLENT complexity).")
        except Exception as e:
            print(f"Error creating {alt_env_name2}: {e}")
            print("Most RAM-based environments are still not working. Consider upgrading your setup or choosing a different but still complex environment.") 