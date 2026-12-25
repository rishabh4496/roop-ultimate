"""Pack the MIT-licensed ICT-FaceKit Light meshes into one local file for the 3D scaffold.

    python tools/pack_ict_facekit.py                                    downloads them (about 130 MB) and packs
    python tools/pack_ict_facekit.py <ICT-FaceKit checkout>/FaceXModel <output.npz>           works offline

Needs git for the first form, and numpy. Reads the .obj text files directly (no openmesh, no compiler). Keeps face,
head and neck only: vertices 0..11247.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SHELL, IDENTITIES = 11248, 100
SOURCE, COMMIT = "https://github.com/ICT-VGL/ICT-FaceKit.git", "da5f95a607f5e6b37755b38d3385d7f2853732e5"
TARGET = Path(__file__).resolve().parents[1] / "app" / "models" / "ict_facekit_shell_v1.npz"
CREDIT = ("ICT-FaceKit Light, https://github.com/ICT-VGL/ICT-FaceKit, "
          "Copyright (c) 2020 USC Institute for Creative Technologies, MIT License")


def read_vertices(path):
    """All vertex positions of one .obj, in centimetres."""
    with open(path, encoding="utf-8") as lines:
        return np.array([line.split()[1:4] for line in lines if line.startswith("v ")], np.float64)


def read_topology(path):
    """(uv coordinates, triangles, their uv corners) of the shell; four-sided faces are split."""
    uv, faces, uv_faces = [], [], []
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            if line.startswith("vt "):
                uv.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f "):
                corners = [[int(x) - 1 for x in c.split("/")[:2]] for c in line.split()[1:]]
                if max(c[0] for c in corners) < SHELL:
                    for i in range(1, len(corners) - 1):
                        three = corners[0], corners[i], corners[i + 1]
                        faces.append([c[0] for c in three])
                        uv_faces.append([c[1] for c in three])
    uv_faces = np.array(uv_faces)
    used, compact = np.unique(uv_faces, return_inverse=True)
    return (np.array(uv, np.float32)[used], np.array(faces, np.int32),
            compact.reshape(uv_faces.shape).astype(np.int32))


def pack(folder, out):
    folder, out = Path(folder), Path(out)
    indices = json.loads((folder / "vertex_indices.json").read_text(encoding="utf-8"))
    names = indices["expressions"]
    neutral_file = folder / "generic_neutral_mesh.obj"
    neutral = read_vertices(neutral_file)[:SHELL]
    files = [folder / f"identity{i:03d}.obj" for i in range(IDENTITIES)] + [folder / f"{n}.obj" for n in names]
    with ProcessPoolExecutor(8) as pool:
        meshes = list(pool.map(read_vertices, files))
    if {len(m) for m in meshes} != {26719}:
        raise SystemExit("these are not the ICT-FaceKit Light meshes")
    deltas = np.stack([(m[:SHELL] - neutral) for m in meshes]).astype(np.float16)
    uv, faces, uv_faces = read_topology(neutral_file)
    digest = hashlib.sha256()
    for path in [neutral_file, folder / "vertex_indices.json", *files]:
        digest.update(path.read_bytes())
    out.parent.mkdir(parents=True, exist_ok=True)
    half = out.with_name("half_" + out.name)          # stopped in the middle, no damaged file is left under the real name
    np.savez_compressed(half, v_mean=neutral.astype(np.float32), faces=faces, uv_coords=uv, uv_faces=uv_faces,
                        id_deltas=deltas[:IDENTITIES], exp_deltas=deltas[IDENTITIES:],
                        lm_68_idx=np.array(indices["idx_to_landmark_verts"], np.int32),
                        expression_names=np.array(names), source_sha256=digest.hexdigest(),
                        notice=CREDIT + "\n\n" + (folder.parent / "LICENSE").read_text(encoding="utf-8"))
    half.replace(out)
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB, {len(faces)} triangles, "
          f"sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")


def download(folder):
    """The one published version this was written for."""
    for step in (["init", "-q", folder], ["-C", folder, "fetch", "-q", "--depth", "1", SOURCE, COMMIT],
                 ["-C", folder, "checkout", "-q", "FETCH_HEAD"]):
        subprocess.run(["git", *step], check=True)
    return Path(folder) / "FaceXModel"


if __name__ == "__main__":
    if len(sys.argv) == 3:
        pack(*sys.argv[1:])
    elif len(sys.argv) == 1:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            try:
                folder = download(temporary)
            except (OSError, subprocess.CalledProcessError) as e:
                raise SystemExit(f"ICT-FaceKit could not be downloaded; this needs git and a connection to GitHub ({e})")
            pack(folder, TARGET)
    else:
        raise SystemExit(__doc__)
