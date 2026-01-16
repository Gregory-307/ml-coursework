import gymnasium as gym
import importlib.util # To check if ale_py is installed

print("--- ALE/Atari Installation Check ---")

# 1. Check if ale-py is installed and importable
ale_py_spec = importlib.util.find_spec("ale_py")
if ale_py_spec is None:
    print("❌ CRITICAL: 'ale_py' package not found. It was not installed correctly with 'pip install gymnasium[atari]'.")
    print("   Please re-run the installation and check for errors.")
else:
    print(f"✅ 'ale_py' package seems to be installed.")
    import ale_py
    print(f"   ale_py version: {ale_py.__version__}")

    # 2. Check if ale_py itself can recognize ROMs (basic check)
    #    This step also implicitly checks if AutoROM did its job.
    print("\nAttempting to check for a common ROM (Pong) via ale_py.roms...")
    try:
        from ale_py.roms import Pong
        print("✅ Successfully imported 'Pong' ROM via 'ale_py.roms.Pong'.")
        print("   This suggests ROMs are installed and discoverable by ale_py.")
    except ImportError as e:
        print(f"❌ FAILED to import 'Pong' ROM via 'ale_py.roms.Pong': {e}")
        print("   This strongly indicates an issue with ROM installation (AutoROM did not complete successfully) or ale_py's ability to find them.")
        print("   Ensure 'pip install gymnasium[atari,accept-rom-license]' completed and 'AutoROM' downloaded ROMs.")
    except Exception as e_gen:
        print(f"❌ An unexpected error occurred while checking ROMs: {e_gen}")


# 3. Attempt to make a standard v5 Atari environment (which uses the ALE namespace)
env_name_v5 = "ALE/Pong-ram-v5" # Using Pong as a very standard test
print(f"\nAttempting to create Gymnasium environment: {env_name_v5}")
try:
    env = gym.make(env_name_v5)
    print(f"✅ SUCCESS: Created {env_name_v5}!")
    print(f"   Observation space: {env.observation_space}")
    print(f"   Action space: {env.action_space}")
    env.close()
    print("\n--- Conclusion: Basic ALE/Atari setup appears FUNCTIONAL via v5 environment. ---")
    print("You should now be able to use 'ALE/<GameName>-ram-v5' environments.")
except Exception as e:
    print(f"❌ FAILED to create {env_name_v5}: {e}")
    if "Namespace ALE not found" in str(e):
        print("   This error confirms that the 'ale-py' environments are not being registered correctly with Gymnasium.")
        print("   The installation of 'ale-py' or its integration might be broken.")
    elif "No ROM provided" in str(e) or "ROM file does not exist" in str(e):
        print("   This error points to missing ROMs for the game. 'AutoROM' may not have worked.")
    else:
        print(f"   An unexpected error occurred: {type(e).__name__} - {e}")
    print("\n--- Conclusion: Basic ALE/Atari setup appears NON-FUNCTIONAL. ---")
