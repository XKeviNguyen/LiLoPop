#!/usr/bin/env python3
"""Fetches and verifies the pinned offline translation model and its engine.

Usage: scripts/prepare-translation.py [output] [download-cache]

Everything is pinned by SHA-256 in packaging/translation-models.json; a
mismatch fails. Nothing is downloaded at run time.
"""
import fnmatch
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.request

REPO = Path(__file__).resolve().parent.parent


def manifest():
    return json.loads((REPO / 'packaging/translation-models.json').read_text())


def verify(item, path):
    if path.stat().st_size == item['size']:
        with path.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() == item['sha256']:
                return
    raise RuntimeError(f"Checksum mismatch: {item['file']}")


def fetch(item, path):
    if not path.exists():
        temporary = path.with_name(path.name + '.part')
        with urllib.request.urlopen(item['url'], timeout=60) as source, temporary.open('wb') as out:
            shutil.copyfileobj(source, out)
        temporary.replace(path)
    verify(item, path)


def extract(archive, patterns, destination):
    """Writes only the wanted libraries, each under the name it is loaded by."""
    destination.mkdir(parents=True)
    with tarfile.open(archive) as source:
        members = {os.path.basename(member.name): member for member in source.getmembers()}
        for pattern in patterns:
            names = fnmatch.filter(members, pattern)
            if not names:
                raise RuntimeError(f'Missing from the engine archive: {pattern}')
            for name in names:
                member = members[name]
                while member.issym():
                    member = members[os.path.basename(member.linkname)]
                if not member.isfile():
                    raise RuntimeError(f'Unsafe archive member: {name}')
                with source.extractfile(member) as data, (destination / name).open('wb') as out:
                    shutil.copyfileobj(data, out)
                (destination / name).chmod(0o755)


def stage_bundle(output, destination):
    """Copy only manifest-owned assets; old cache entries cannot enter a package."""
    destination.mkdir(parents=True)
    items = manifest()
    shutil.copyfile(output / items['model']['destination'],
                    destination / items['model']['destination'])
    engine = output / items['engine']['destination']
    staged = destination / items['engine']['destination']
    staged.mkdir()
    for path in engine.iterdir():
        if any(fnmatch.fnmatch(path.name, pattern) for pattern in items['engine']['keep']):
            shutil.copy(path, staged / path.name)
    shutil.copyfile(output / 'worker.py', destination / 'worker.py')


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / 'target/share/lcrt/translation'
    cache = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / 'target/translation-artifacts'
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    if platform.machine() != 'x86_64':
        raise RuntimeError('Offline translation packaging currently supports Ubuntu AMD64')
    items = manifest()
    model = output / items['model']['destination']
    fetch(items['model'], model)
    print(f'model: verified {model}', flush=True)
    archive = cache / items['engine']['file']
    fetch(items['engine'], archive)
    engine = output / items['engine']['destination']
    shutil.rmtree(engine, ignore_errors=True)
    extract(archive, items['engine']['keep'], engine)
    print(f'engine: verified {engine}', flush=True)
    shutil.copyfile(REPO / 'scripts/offline-translate.py', output / 'worker.py')


if __name__ == '__main__':
    main()
