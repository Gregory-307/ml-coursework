# minigridtest_with_registry_check.py
import gymnasium as gym
import numpy as np
# No need to import importlib.util for this specific test anymore

# --- Start: Debugging - List all registered environments ---
try:
    from gymnasium.envs.registration import registry
    import pprint
    print("--- Currently Registered Environments ---")
    # Filter to show only minigrid related envs if the list is very long,
    # otherwise, it's good to see a broader list to confirm Gymnasium itself is okay.
    minigrid_registered_envs = {k: v for k, v in registry.items() if "minigrid" in str(k).lower()} # Check key as string
    if minigrid_registered_envs:
        print("Found MiniGrid related environments in registry:")
        pprint.pprint(minigrid_registered_envs)
    else:
        print("No 'MiniGrid' specific environments found in the registry by keyword 'minigrid'.")
        print("Printing a sample of all registered environments (up to 50):")
        all_registered_envs_list = list(registry.keys())
        if all_registered_envs_list:
            pprint.pprint(all_registered_envs_list[:50])
        else:
            print("Registry appears to be empty or inaccessible.")
    print("--- End of Registry Print ---")
except Exception as e:
    print(f"Could not print registry: {e}")
# --- End: Debugging ---


try:
    # Attempt to import the minigrid package to ensure its environments are registered.
    print("\nAttempting to import 'gymnasium_minigrid'...")
    import gymnasium_minigrid # This import should trigger registration
    print("Successfully imported 'gymnasium_minigrid'.")
except ImportError:
    print("CRITICAL WARNING: Could not import 'gymnasium_minigrid'.")
    print("Ensure it was installed correctly via 'pip install gymnasium-minigrid'.")
    print("The MiniGrid environments will NOT be registered, and gym.make() will fail.")
    exit() # Stop if minigrid package itself can't be imported
except Exception as e_import:
    print(f"An unexpected error occurred during 'import gymnasium_minigrid': {e_import}")
    exit()


env_name_to_test = "MiniGrid-DoorKey-16x16-v0" # Target environment
print(f"\nAttempting to create MiniGrid environment: {env_name_to_test}")

try:
    env = gym.make(env_name_to_test)
    print(f"SUCCESS: Created MiniGrid environment: {env_name_to_test}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    obs, info = env.reset()
    if isinstance(obs, dict) and 'image' in obs: # MiniGrid uses Dict observation space
        print(f"Initial observation keys: {list(obs.keys())}") # Use list() for cleaner print
        print(f"Image observation shape: {obs['image'].shape}")
        if 'direction' in obs:
             print(f"Direction observation: {obs['direction']}")
        if 'mission' in obs: # Some minigrid envs have a mission string
            print(f"Mission: {obs['mission']}")
    else:
        print(f"Observation type: {type(obs)}, value: {obs}")

    env.close()
    print(f"\nThis MiniGrid environment ({env_name_to_test}) should be suitable for your 'excellent' complexity task IF it loads.")
except gym.error.NameNotFound as e_not_found:
    print(f"ERROR (NameNotFound): Failed to create MiniGrid '{env_name_to_test}': {e_not_found}")
    print("   This means the environment ID is not registered as typed, or the registration process failed.")
    print("   >>> Please CAREFULLY EXAMINE the 'Currently Registered Environments' printout above. <<<")
    print("   Look for environments that start with 'MiniGrid-' and verify the exact name and version (e.g., '-v0').")
    print("   Common issues: case sensitivity, slight name variations (e.g., 'DoorKey' vs 'DoorKey'), or version.")
except Exception as e:
    print(f"ERROR (Other): Failed to create MiniGrid '{env_name_to_test}': {type(e).__name__} - {e}")
    print("   An unexpected error occurred. Check the error message and the registry printout.")