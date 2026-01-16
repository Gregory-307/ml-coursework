# test_battery_of_envs.py
import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import registry
import pprint

print("--- Starting Environment Suite Registration Test ---")
print(f"Using Gymnasium version: {gym.__version__}") # Should be 0.28.1 or similar

# Attempt to import each suite to trigger registration
imported_suites = {}

print("\nAttempting to import 'gym_sokoban'...")
try:
    import gym_sokoban
    print("SUCCESS: 'gym_sokoban' imported.")
    imported_suites['sokoban'] = True
except ImportError:
    print("FAILED to import 'gym_sokoban'. Ensure 'pip install gym-sokoban' was successful.")
    imported_suites['sokoban'] = False
except Exception as e:
    print(f"Error importing 'gym_sokoban': {e}")
    imported_suites['sokoban'] = False

print("\nAttempting to import 'ple' (for PyGame Learning Environment)...")
try:
    import ple
    print("SUCCESS: 'ple' (PyGame Learning Environment base) imported.")
    # Note: gym-ple registers envs by importing gym_ple.ple_env
    try:
        import gym_ple.ple_env # This is often what registers the envs
        print("SUCCESS: 'gym_ple.ple_env' imported, PLE envs should be registered.")
        imported_suites['ple'] = True
    except ImportError:
        print("WARNING: Could import 'ple' but not 'gym_ple.ple_env'. PLE envs might not register with Gymnasium.")
        imported_suites['ple'] = False # Mark as false if the critical part fails
except ImportError:
    print("FAILED to import 'ple'. Ensure 'pip install gym-ple' was successful.")
    imported_suites['ple'] = False
except Exception as e:
    print(f"Error importing 'ple' or 'gym_ple.ple_env': {e}")
    imported_suites['ple'] = False

print("\nAttempting to import 'flappy_bird_gymnasium'...")
try:
    import flappy_bird_gymnasium
    print("SUCCESS: 'flappy_bird_gymnasium' imported.")
    imported_suites['flappy'] = True
except ImportError:
    print("FAILED to import 'flappy_bird_gymnasium'. Ensure 'pip install flappy-bird-gymnasium' was successful.")
    imported_suites['flappy'] = False
except Exception as e:
    print(f"Error importing 'flappy_bird_gymnasium': {e}")
    imported_suites['flappy'] = False


print("\n--- Full List of Currently Registered Gymnasium Environments ---")
all_registered_envs = sorted(list(registry.keys()))
if not all_registered_envs:
    print("CRITICAL: Gymnasium registry is empty or inaccessible!")
else:
    pprint.pprint(all_registered_envs)
print("--- End of Full Registry Print ---")


# Now, let's try to make an example from each successfully imported suite
print("\n--- Attempting to Create Environments from Successfully Imported Suites ---")

if imported_suites.get('sokoban'):
    # Common Sokoban IDs: 'Sokoban-v0', 'Sokoban-v1', 'Sokoban-v2'.
    # Check the registry output above for exact available names.
    sokoban_env_name = 'Sokoban-v0' # Default test
    print(f"\nTesting Sokoban environment: {sokoban_env_name}")
    try:
        env = gym.make(sokoban_env_name)
        print(f"  SUCCESS: Created {sokoban_env_name}")
        print(f"    Observation: {env.observation_space}, Action: {env.action_space}")
        env.close()
    except Exception as e:
        print(f"  FAILED to create {sokoban_env_name}: {e}")

if imported_suites.get('ple'):
    # PLE environments are typically like 'FlappyBird-PLE-v0', 'Catcher-PLE-v0', 'Pixelcopter-PLE-v0' etc.
    # Check the registry output.
    ple_env_name = 'FlappyBird-PLE-v0' # Example
    print(f"\nTesting PLE environment: {ple_env_name}")
    try:
        env = gym.make(ple_env_name)
        print(f"  SUCCESS: Created {ple_env_name}")
        print(f"    Observation: {env.observation_space}, Action: {env.action_space}")
        env.close()
    except Exception as e:
        print(f"  FAILED to create {ple_env_name}: {e}")

if imported_suites.get('flappy'):
    flappy_env_name = 'FlappyBird-v0' # As per flappy-bird-gymnasium docs
    print(f"\nTesting Flappy Bird Gymnasium environment: {flappy_env_name}")
    try:
        env = gym.make(flappy_env_name)
        print(f"  SUCCESS: Created {flappy_env_name}")
        print(f"    Observation: {env.observation_space}, Action: {env.action_space}")
        env.close()
    except Exception as e:
        print(f"  FAILED to create {flappy_env_name}: {e}")

print("\n--- Test Battery Complete ---")
print("Review the full registry list and the make attempts above.")
print("If environments from these new suites appear in the registry AND can be made, assess their complexity.")
print("If they don't appear or can't be made despite successful package import, the registration issue in your Gymnasium setup is systemic.")