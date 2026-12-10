import contextlib
import importlib
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
import types


@contextlib.contextmanager
def sam_import_scope(repo, method):
    repo=Path(repo).resolve()
    roots = ({'args','lib','models','sam2_configs','utils','refer'} if method=='rs2sam2'
             else {'mmseg','refseg','sam2','configs_RSRefSeg2','utils'})
    saved={key:value for key,value in list(sys.modules.items()) if key.split('.')[0] in roots}
    old_path=sys.path[:]
    for key in saved: del sys.modules[key]
    try:
        sys.path.insert(0,str(repo))
        if method=='rs2sam2':
            for name in ['lib','models']:
                directory=repo/name
                if not directory.is_dir(): raise FileNotFoundError(directory)
                if not (directory/'__init__.py').is_file():
                    package=types.ModuleType(name)
                    package.__package__=name
                    package.__path__=[str(directory)]
                    package.__spec__=ModuleSpec(name,loader=None,is_package=True)
                    package.__spec__.submodule_search_locations=package.__path__
                    sys.modules[name]=package
        importlib.invalidate_caches()
        yield
    finally:
        for key in list(sys.modules):
            if key.split('.')[0] in roots: del sys.modules[key]
        sys.modules.update(saved)
        sys.path[:]=old_path
        importlib.invalidate_caches()
