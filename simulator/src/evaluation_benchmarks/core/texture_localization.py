"""Local copies of the textures a loaded stage references, so the renderer can read them.

RTX's texture loader cannot read image files through a worker's asset view (overlayfs over the shared disk) and
draws fallbacks, while the same file on local disk renders. `localize_textures` copies every referenced image
to a local mirror and points the stage's session layer at the copies. Appearance only: physics and scoring do not
depend on it.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path


class TextureCopyError(RuntimeError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.exr', '.hdr', '.tga', '.bmp', '.dds', '.tif', '.tiff', '.ktx'}


def localize_textures(stage, asset_root, mirror, out_file):
    """Render-only appearance fix (2026-11-03 material probe): RTX's texture loader can't read image files through
    the gpud asset view (overlayfs over EFS) and draws fallbacks, while the same file on local disk renders. Copy every
    image file an attribute of the stage references under `asset_root` to `mirror` (local disk) and author, in the
    session layer, the attribute's value as the mirror path. Shader texture inputs and light textures alike; MDL
    module-internal defaults are untouched (they load). Returns the receipt; the full mapping goes to `out_file`."""
    import os
    import shutil
    import tempfile
    from pxr import Sdf, Usd
    asset_root = str(Path(asset_root).resolve())
    mirror = Path(mirror)
    remaps, files, missing = [], {}, []
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in stage.Traverse():
            for attr in prim.GetAttributes():
                if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                    continue
                v = attr.Get()
                if not isinstance(v, Sdf.AssetPath) or not v.path:
                    continue
                if Path(v.path).suffix.lower() not in IMAGE_SUFFIXES:
                    continue  # non-image assets (e.g. MDL modules) are not texture inputs
                if not v.resolvedPath:
                    missing.append(dict(attribute=str(attr.GetPath()), authored_path=v.path,
                                        reason='image asset path does not resolve'))
                    continue
                src = v.resolvedPath
                if not src.startswith(asset_root + '/'):
                    missing.append(dict(attribute=str(attr.GetPath()), authored_path=v.path,
                                        reason='image resolves outside pinned asset root', resolved_path=src))
                    continue
                rel = src[len(asset_root) + 1:]
                if rel not in files:
                    if not Path(src).is_file():
                        missing.append(rel)
                        continue
                    source_sha = sha256_file(src)
                    dst = mirror / source_sha / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.is_file() or sha256_file(dst) != source_sha:
                        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
                            temporary = Path(tmp.name)
                        try:
                            shutil.copyfile(src, temporary)
                            if sha256_file(temporary) != source_sha:
                                raise TextureCopyError(f'texture changed while copying: {src}')
                            os.replace(temporary, dst)
                        finally:
                            temporary.unlink(missing_ok=True)
                    content_sha = sha256_file(dst)
                    if content_sha != source_sha:
                        raise TextureCopyError(f'texture cache content differs from source: {dst}')
                    files[rel] = dict(bytes=dst.stat().st_size, source_sha256=source_sha,
                                      content_sha256=content_sha, local_path=str(dst))
                dst = Path(files[rel]['local_path'])
                attr.Set(Sdf.AssetPath(str(dst)))
                remaps.append([str(attr.GetPath()), v.path, rel])
    raw = json.dumps(dict(asset_root=asset_root, mirror=str(mirror), remaps=remaps, files=files, missing=missing),
                     separators=(',', ':')).encode()
    Path(out_file).write_bytes(gzip.compress(raw, mtime=0))
    return dict(why='RTX does not load image files through the gpud asset view (overlayfs over EFS); local copies do',
                attributes_remapped=len(remaps), files=len(files), bytes=sum(f['bytes'] for f in files.values()), missing=missing,
                mapping_file=Path(out_file).name, mapping_sha256=hashlib.sha256(Path(out_file).read_bytes()).hexdigest(),
                appearance_only=True, layer='session')
