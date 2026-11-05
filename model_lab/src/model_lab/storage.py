"""Move only this project's bulk artifacts to a dedicated storage root."""
import json
import os
import shutil
from pathlib import Path
from .io import sha256,write_json


def tree_hashes(root):
    root=Path(root)
    result={}
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('Artifact migration refuses nested symlinks')
        if p.is_file():result[p.relative_to(root).as_posix()]=sha256(p)
    return result


def attach_directory(source,target):
    """Copy, verify, preserve the old directory, then install a link."""
    source,target=Path(source),Path(target)
    if source.is_symlink():
        if source.resolve()!=target.resolve():raise ValueError('Existing link targets another storage directory')
        return {'path':str(source),'status':'already_configured'}
    target.mkdir(parents=True,exist_ok=True)
    source.parent.mkdir(parents=True,exist_ok=True)
    if source.exists():
        if not source.is_dir():raise ValueError('Expected an artifact directory')
        existing=tree_hashes(source)
        for rel,digest in existing.items():
            dest=target/rel
            if dest.exists() and (not dest.is_file() or sha256(dest)!=digest):
                raise ValueError(f'Storage collision at {rel}')
        for rel in existing:
            dest=target/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():shutil.copy2(source/rel,dest)
        if any(sha256(target/rel)!=digest for rel,digest in existing.items()):
            raise ValueError('Artifact migration verification failed')
        backup=source.with_name(source.name+'.before-data-mount')
        if backup.exists():raise FileExistsError('Migration backup already exists')
        source.rename(backup)
        try:source.symlink_to(target,target_is_directory=True)
        except OSError:
            backup.rename(source)
            raise
        return {'path':str(source),'status':'copied_verified_linked','files':len(existing),'backup':str(backup)}
    source.symlink_to(target,target_is_directory=True)
    return {'path':str(source),'status':'linked_empty'}


def configure(project,storage,mount='/mnt/data'):
    project=Path(project).resolve();storage=Path(storage).absolute();mount=Path(mount).resolve()
    if not (project/'model_lab/pyproject.toml').is_file():raise ValueError('Not a LoRA-Heist project')
    if not mount.is_mount():raise ValueError('Requested data mount is not mounted')
    if not storage.is_relative_to(mount) or storage==mount:raise ValueError('Storage root must be below data mount')
    if not storage.parent.is_dir() or not os.access(storage.parent,os.W_OK):
        raise PermissionError('Create the ashad directory with the current SSH user as owner first')
    storage.mkdir(exist_ok=True)
    if storage.resolve()!=storage or storage.stat().st_dev!=mount.stat().st_dev:
        raise ValueError('Storage root resolves outside requested filesystem')
    for name in ('models/hub','cache/datasets','cache/xet','cache/torch','tmp','datasets/raw','datasets/generated','runs','releases'):
        (storage/name).mkdir(parents=True,exist_ok=True)
    links=[]
    for local,remote in (('model_lab/runs','runs'),('model_lab/releases','releases'),
                         ('model_lab/data/raw','datasets/raw'),('model_lab/data/generated','datasets/generated')):
        links.append(attach_directory(project/local,storage/remote))
    report={'schema_version':1,'storage_root':str(storage),'data_filesystem_device':storage.stat().st_dev,
            'free_bytes':shutil.disk_usage(storage).free,'links':links,
            'shared_home_huggingface_cache_moved':False}
    write_json(project/'reports/evidence/storage.json',report)
    return report
