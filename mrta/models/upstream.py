"""External, unmodified upstream modules; exact source identities are enforced."""
import importlib.util
import sys
from pathlib import Path
from mrta.digest import sha256

HASHES={'ABD/networks/unet.py':'773cf459d0b350098b5ea5eddf78c3d35b7d5fd0accd7d109276b3e0f14be44a',
        'EMCAD/lib/pvtv2.py':'b1a13ebde46c3967c068eb5520070739eb0a883bfa723d86ed731534eef3b22d',
        'EMCAD/lib/decoders.py':'ab1b857dfdd5e9ae6f23f19f798d1cca3701a3cff004ffc97a87f7390f14312b'}

def load_source(path,expected,name):
    path=Path(path)
    if sha256(path)!=expected: raise ValueError('Upstream source hash mismatch: '+str(path))
    if name in sys.modules: return sys.modules[name]
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); sys.modules[name]=module
    old=sys.dont_write_bytecode; sys.dont_write_bytecode=True
    try: spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name,None); raise
    finally: sys.dont_write_bytecode=old
    return module

def upstream(root,relative):
    return load_source(Path(root)/'source_context'/relative,HASHES[relative],'_mrta_'+relative.replace('/','_').replace('.','_'))
