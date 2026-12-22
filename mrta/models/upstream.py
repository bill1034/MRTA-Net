import importlib.util
import sys
from pathlib import Path

SOURCES = {'ABD/networks/unet.py', 'EMCAD/lib/pvtv2.py', 'EMCAD/lib/decoders.py'}

def load_source(path,name):
    path=Path(path)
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
    if relative not in SOURCES: raise ValueError("Unknown upstream module")
    return load_source(Path(root)/'source_context'/relative,'_mrta_'+relative.replace('/','_').replace('.','_'))
