import sys
import os

# 1. Determina la directory radice del progetto
# __file__ è il percorso di questo script (path_injector.py)
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))

# 2. Definisce la directory dei sottomoduli
#THIRD_PARTY_DIR = os.path.join(PROJECT_ROOT, 'third_party')

# 3. Definisce i sottomoduli da aggiungere al PATH
SUBMODULES = [
    'third_party.fms-extras',
    'third_party.foundation-model-stack',
    'third_party.MeshAnythingV2'
]

# 4. Aggiunge il percorso di ogni sottomodulo
for submodule in SUBMODULES:
    #submodule_path = os.path.join(THIRD_PARTY_DIR, submodule)
    submodule_path = submodule
    # Verifica che la directory esista prima di aggiungerla
    if os.path.isdir(submodule_path):
        sys.path.append(submodule_path)
    else:
        # Questo messaggio è utile per il debug se il sottomodulo non è clonato
        print(f"Warning: Submodule path not found: {submodule_path}. Run 'git submodule update'.")

# 5. Aggiunge la radice del progetto al PATH per importazioni interne
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)