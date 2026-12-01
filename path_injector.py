import sys
import os

# 1. Determines the root directory of __file__ project is the path of this script
# (path_injector.py)
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))

# 2. Defines submodule directory

# 3. Defines submodules to add to PATH
SUBMODULES = [
    'third_party.fms-extras',
    'third_party.foundation-model-stack',
    'third_party.MeshAnythingV2'
]

# 4. Add the path of each submodule
for submodule in SUBMODULES:
    submodule_path = submodule
    # Verify that the directory exists before adding it
    if os.path.isdir(submodule_path):
        sys.path.append(submodule_path)
    else:
        # This message is useful for debugging if the submodule is not cloned
        print(f"Warning: Submodule path not found: {submodule_path}. Run 'git submodule update'.")

# 5. Adds project root to PATH for internal imports
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)