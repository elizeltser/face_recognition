"""Persistence for scan state: scanned_files.csv, faces.csv, clusters.json + .npz."""

import csv
import json
import os
import time
from pathlib import Path

import numpy as np

SCAN_META_FILE = "scan_meta.json"
SCANNED_FILES_CSV = "scanned_files.csv"
FACES_CSV = "faces.csv"
CLUSTERS_JSON = "clusters.json"
CLUSTERS_NPZ = "clusters_embeddings.npz"

SCANNED_FILES_FIELDS = ["photo_path", "size", "mtime", "status", "num_faces", "error_msg"]
FACES_FIELDS = [
    "photo_path", "face_index", "person_id", "det_score", "cluster_sim",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
]


def _atomic_write_text(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def load_scan_meta(output_dir: Path) -> dict | None:
    path = output_dir / SCAN_META_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save_scan_meta(output_dir: Path, meta: dict):
    meta = dict(meta)
    meta["last_scan_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _atomic_write_text(output_dir / SCAN_META_FILE, json.dumps(meta, indent=2))


def load_scanned_files(output_dir: Path) -> dict[str, dict]:
    path = output_dir / SCANNED_FILES_CSV
    index = {}
    if not path.exists():
        return index
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            index[row["photo_path"]] = row
    return index


def save_scanned_files(output_dir: Path, index: dict[str, dict]):
    path = output_dir / SCANNED_FILES_CSV
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCANNED_FILES_FIELDS)
        writer.writeheader()
        for photo_path in sorted(index):
            writer.writerow(index[photo_path])
    os.replace(tmp, path)


def load_faces(output_dir: Path) -> list[dict]:
    path = output_dir / FACES_CSV
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save_faces(output_dir: Path, rows: list[dict]):
    path = output_dir / FACES_CSV
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FACES_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_clusters(output_dir: Path):
    """Returns (meta_dict, reps_dict[person_id -> list[np.ndarray]])."""
    json_path = output_dir / CLUSTERS_JSON
    npz_path = output_dir / CLUSTERS_NPZ

    if not json_path.exists():
        meta = {"next_person_id": 0, "threshold": None, "clusters": {}}
    else:
        meta = json.loads(json_path.read_text())

    reps: dict[int, list[np.ndarray]] = {}
    if npz_path.exists():
        with np.load(npz_path) as data:
            for key in data.files:
                arr = data[key]
                reps[int(key)] = [arr[i] for i in range(arr.shape[0])]

    return meta, reps


def save_clusters(output_dir: Path, meta: dict, reps: dict[int, list[np.ndarray]]):
    json_path = output_dir / CLUSTERS_JSON
    npz_path = output_dir / CLUSTERS_NPZ

    _atomic_write_text(json_path, json.dumps(meta, indent=2))

    arrays = {str(pid): np.stack(vecs) for pid, vecs in reps.items() if vecs}
    tmp_path = npz_path.with_name(npz_path.name + ".tmp.npz")
    with open(tmp_path, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp_path, npz_path)
