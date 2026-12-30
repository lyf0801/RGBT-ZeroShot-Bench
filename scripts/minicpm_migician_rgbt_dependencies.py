"""Read-only relocated dependency view for the two existing RGB-T launchers.

Resolve every link hop lexically and map the old/new home prefix BEFORE following
it. Never modify shared thermal environments or fall back to arbitrary packages.
"""
import fcntl,hashlib,json,os
from collections import deque
from pathlib import Path

HOME_PREFIXES=('../..','../..')

def relocate(path,home):
    path=Path(os.path.normpath(path));home=Path(home)
    for prefix in HOME_PREFIXES:
        try:tail=path.relative_to(prefix)
        except ValueError:continue
        return home/tail
    return path

def resolve_package(path,home):
    """Resolve directory and file symlinks, rejecting loops/dangling targets."""
    pending=deque(relocate(Path(path).absolute(),home).parts[1:]);current=Path('/');hops=0
    while pending:
        part=pending.popleft()
        if part in ('','.'):continue
        if part=='..':current=current.parent;continue
        candidate=current/part
        if candidate.is_symlink():
            hops+=1
            if hops>80:raise RuntimeError('Dependency symlink loop: '+str(path))
            target=Path(os.readlink(candidate))
            target=relocate(target if target.is_absolute() else candidate.parent/target,home)
            pending=deque([*target.parts[1:],*pending]);current=Path('/')
        else:current=candidate
    if not current.exists():raise FileNotFoundError(f'Broken dependency after home remapping: {path} -> {current}')
    return current

def package_view(root,slug):
    root=Path(root);home=root.parents[1]
    if slug not in ('minicpm45','migician'):raise ValueError('Unexpected dependency owner')
    source=root/f'.venvs/{slug}_t_zenith/lib/python3.12/site-packages'
    if not source.is_dir():raise FileNotFoundError(source)
    targets={}
    for entry in sorted(source.iterdir()):
        if entry.name=='__pycache__' or entry.name.endswith(('.pyc','.pth')):continue
        targets[entry.name]=resolve_package(entry,home)
    for name in ['numpy','numpy.libs','torch','transformers','PIL']:
        if name not in targets:raise FileNotFoundError('Missing original dependency '+name)
    # Stable layout key for both physical mounts; linked contents remain read-only.
    layout={name:os.path.relpath(path,root) for name,path in targets.items()}
    key=hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()[:20]
    owner=root/f'.venvs/{slug}_rgbt_dependencies';owner.mkdir(parents=True,exist_ok=True)
    view=owner/key
    with (owner/'.build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        view.mkdir(exist_ok=True)
        for name,target in targets.items():
            link=view/name;relative=os.path.relpath(target,view)
            if link.is_symlink():
                if os.readlink(link)!=relative:raise RuntimeError('Unexpected dependency view link '+str(link))
            elif link.exists():raise RuntimeError('Unexpected dependency view contents '+str(link))
            else:link.symlink_to(relative,target_is_directory=target.is_dir())
        manifest=view/'dependency_layout.json'
        if manifest.exists() and json.loads(manifest.read_text())!=layout:raise RuntimeError('Dependency layout identity differs')
        if not manifest.exists():manifest.write_text(json.dumps(layout,indent=2)+'\n')
    return view
