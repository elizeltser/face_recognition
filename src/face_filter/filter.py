"""Filter mode orchestration."""

import csv
import hashlib
import os
import shutil
from pathlib import Path

from face_filter import state
from face_filter.thumbnails import PersonFolderRegistry

MANIFEST_FILENAME = ".filter_manifest.csv"
MANIFEST_FIELDS = ["dest_filename", "source_relpath", "size", "mtime"]


def run_filter(names: list[str], dest: str, results: str):
    results_dir = Path(results).resolve()
    dest_dir = Path(dest).resolve()

    meta = state.load_scan_meta(results_dir)
    if meta is None:
        raise SystemExit(f"error: no scan results found in {results_dir}. Run scan mode first.")
    source_root = Path(meta["source_root"])

    face_rows = state.load_faces(results_dir)
    photos_by_pid: dict[int, set[str]] = {}
    for row in face_rows:
        photos_by_pid.setdefault(int(row["person_id"]), set()).add(row["photo_path"])

    discovered_dir = results_dir / "discovered_faces"
    registry = PersonFolderRegistry(discovered_dir)

    wanted = {name.strip().lower() for name in names}
    matched_pids: set[int] = set()
    matched_names: set[str] = set()
    for folder_name, pid in registry.all_entries():
        key = folder_name.strip().lower()
        if key in wanted:
            matched_pids.add(pid)
            matched_names.add(key)

    unmatched = wanted - matched_names
    for name in sorted(unmatched):
        print(f"warning: no discovered_faces folder matches name '{name}'")

    if not matched_pids:
        print("No matching people found. Nothing to copy.")
        return

    rel_paths: set[str] = set()
    for pid in matched_pids:
        rel_paths |= photos_by_pid.get(pid, set())

    dest_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(dest_dir)

    copied = skipped = missing = 0
    used_dest_names = {row["dest_filename"] for row in manifest.values()}
    relpath_to_manifest_row = {row["source_relpath"]: row for row in manifest.values()}

    for rel_path in sorted(rel_paths):
        existing_row = relpath_to_manifest_row.get(rel_path)
        if existing_row is not None:
            existing_dest = dest_dir / existing_row["dest_filename"]
            if existing_dest.exists() and existing_dest.stat().st_size == int(existing_row["size"]):
                skipped += 1
                continue

        src_abs = source_root / rel_path
        if not src_abs.exists():
            print(f"warning: source photo missing, skipping: {src_abs}")
            missing += 1
            continue

        base_name = Path(rel_path).name
        if base_name not in used_dest_names or _claims_same_source(manifest, base_name, rel_path):
            target_name = base_name
        else:
            digest = hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:8]
            stem, suffix = os.path.splitext(base_name)
            target_name = f"{stem}__{digest}{suffix}"

        dest_path = dest_dir / target_name
        shutil.copy2(src_abs, dest_path)
        used_dest_names.add(target_name)
        st = dest_path.stat()
        manifest[target_name] = {
            "dest_filename": target_name, "source_relpath": rel_path,
            "size": st.st_size, "mtime": st.st_mtime,
        }
        relpath_to_manifest_row[rel_path] = manifest[target_name]
        copied += 1

    _save_manifest(dest_dir, manifest)

    print()
    print(f"Filter complete: {len(matched_names)} name(s) matched {len(matched_pids)} "
          f"folder(s), {len(rel_paths)} distinct photo(s) targeted.")
    print(f"  copied: {copied}, already present: {skipped}, missing source: {missing}")
    print(f"  destination: {dest_dir}")


def _claims_same_source(manifest, dest_filename, rel_path) -> bool:
    row = manifest.get(dest_filename)
    return row is not None and row["source_relpath"] == rel_path


def _load_manifest(dest_dir: Path) -> dict[str, dict]:
    path = dest_dir / MANIFEST_FILENAME
    manifest = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                manifest[row["dest_filename"]] = row
    return manifest


def _save_manifest(dest_dir: Path, manifest: dict[str, dict]):
    path = dest_dir / MANIFEST_FILENAME
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for name in sorted(manifest):
            writer.writerow(manifest[name])
    os.replace(tmp, path)
