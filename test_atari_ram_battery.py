import gymnasium as gym
import numpy as np

# Specific AirRaid RAM variants from Farama documentation
# Source: https://ale.farama.org/environments/air_raid/
airraid_ram_variants_from_doc = [
    "AirRaid-ram-v0",               # Target
    "AirRaid-ramDeterministic-v0",
    "AirRaid-ramNoFrameskip-v0",
    "AirRaid-ram-v4",
    "ALE/AirRaid-ram-v5"            # v5 uses ALE prefix
]

# Add a few other common RAM environments for sanity check if AirRaid fails
other_common_ram_envs = [
    "Pong-ram-v0",
    "Breakout-ram-v0",
    "SpaceInvaders-ram-v0",
    "MsPacman-ram-v0",
    "DemonAttack-ram-v0"
]

target_envs = airraid_ram_variants_from_doc + other_common_ram_envs

print(f"Attempting to load specific Atari RAM variants based on documentation.")
print(f"Please ensure you are running this in your Python 3.10 conda environment (py310_homework6).")
print("-" * 70)

working_envs_matching_spec = []

for env_name in target_envs:
    print(f"\nAttempting to create: {env_name}")
    try:
        env = gym.make(env_name)
        print(f"  SUCCESS: Created {env_name}")
        obs_space = env.observation_space
        act_space = env.action_space
        print(f"  Observation space: {obs_space}")
        print(f"  Action space: {act_space}")

        matches_spec = False
        if isinstance(obs_space, gym.spaces.Box) and obs_space.shape == (128,):
            print("    ✅ Matches RAM observation spec (Box(128,))")
            if isinstance(act_space, gym.spaces.Discrete):
                print(f"    ✅ Action space is Discrete({act_space.n})")
                # Check if action space is 6 for AirRaid variants, or just accept any discrete for others
                if "AirRaid" in env_name and act_space.n == 6:
                    matches_spec = True
                    print("      ✅ Action space matches AirRaid spec (Discrete(6))")
                elif "AirRaid" not in env_name: # For other RAM envs, any discrete action space is fine for now
                    matches_spec = True 
                else:
                    print(f"      ⚠️ Action space for AirRaid variant is Discrete({act_space.n}), expected Discrete(6)")
            else:
                print(f"    ⚠️ Action space is NOT Discrete, got {type(act_space)}")
        else:
            print("    ⚠️ Does NOT match RAM observation spec (Box(128,))")

        obs, info = env.reset()
        print(f"  Reset successful. Observation type: {type(obs)}, shape: {obs.shape}, dtype: {obs.dtype}")
        env.close()
        
        if matches_spec:
            working_envs_matching_spec.append(env_name)
            print(f"  ---> ⭐ {env_name} is a working RAM environment matching key specs.")
        elif isinstance(obs_space, gym.spaces.Box) and obs_space.shape == (128,):
             print(f"  ---> {env_name} works and is RAM-based, but action space might not be ideal for AirRaid spec.")
        else:
            print(f"  ---> {env_name} works, but is NOT a RAM Box(128,) environment.")
            
    except Exception as e:
        print(f"  ❌ FAILED to create {env_name}: {e}")

print("-" * 70)
if not working_envs_matching_spec:
    print("\n🔴🔴🔴 NO Atari RAM environments matching Box(128,) obs and Discrete action space (with Discrete(6) for AirRaid variants) could be loaded. 🔴🔴🔴")
else:
    print("\n🟢🟢🟢 Successfully loaded the following Atari RAM environments matching key specs: 🟢🟢🟢")
    for env_id in working_envs_matching_spec:
        print(f"  - {env_id} (Action Space: {gym.make(env_id).action_space.n})") # Re-make to get action space for summary
    if "AirRaid-ram-v0" in working_envs_matching_spec:
        print("\nRECOMMENDATION: Use AirRaid-ram-v0!")
    elif any("AirRaid" in env_id and gym.make(env_id).action_space.n == 6 for env_id in working_envs_matching_spec):
        recommended = [env_id for env_id in working_envs_matching_spec if "AirRaid" in env_id and gym.make(env_id).action_space.n == 6][0]
        print(f"\nRECOMMENDATION: Use {recommended} as it's an AirRaid RAM variant with Discrete(6) actions.")
    elif working_envs_matching_spec: # If no AirRaid variants worked, suggest any working RAM env
        print(f"\nRECOMMENDATION: AirRaid variants with Discrete(6) did not work. Consider {working_envs_matching_spec[0]} (Action space: {gym.make(working_envs_matching_spec[0]).action_space.n}) and adjust action_dim in your DQN.")
    else:
        print("No suitable RAM environments found.") 