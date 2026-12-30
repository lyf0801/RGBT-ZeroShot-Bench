"""Read-only relocated original PR1 dependencies; never modify existing links.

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

def package_views(root):
    root=Path(root);home=root.parents[1];views=[]
    sources=['.venvs/pr1_t_zenith/lib/python3.12/site-packages','.venvs/pr1/lib/python3.12/site-packages','.venvs/egm/lib/python3.12/site-packages']
    for index,relative_source in enumerate(sources):
        source=home/'miniconda3/envs/pytorch2.3.1/lib/python3.10/site-packages' if relative_source=='@BASE@' else root/relative_source
        if not source.is_dir():raise FileNotFoundError(source)
        targets={entry.name:resolve_package(entry,home) for entry in sorted(source.iterdir()) if entry.name!='__pycache__' and not entry.name.endswith(('.pyc','.pth'))}
        layout={name:os.path.relpath(path,root) for name,path in targets.items()}
        key=hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()[:20]
        owner=root/'.venvs/pr1_rgbt_dependencies';owner.mkdir(parents=True,exist_ok=True);view=owner/(str(index)+'_'+key)
        with (owner/'.build.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);view.mkdir(exist_ok=True)
            for name,target in targets.items():
                link=view/name;relative=os.path.relpath(target,view)
                if link.is_symlink():
                    if os.readlink(link)!=relative:raise RuntimeError('Dependency link changed '+str(link))
                elif link.exists():raise RuntimeError('Unexpected dependency path '+str(link))
                else:link.symlink_to(relative,target_is_directory=target.is_dir())
        views.append(view)
    return views
