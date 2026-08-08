"""Scan mode orchestration."""

from pathlib import Path

from face_filter import state
from face_filter.clustering import ClusterStore
from face_filter.config import CHECKPOINT_EVERY, DEFAULT_REP_MAX, DEFAULT_THRESHOLD
from face_filter.detector import FaceDetector
from face_filter.imageio_utils import load_image_bgr, walk_images
from face_filter.thumbnails import PersonFolderRegistry, crop_face, save_thumbnail


def run_scan(source: str, output: str, threshold: float = DEFAULT_THRESHOLD,
             rep_max: int = DEFAULT_REP_MAX, thumb_max: int = 8):
    source_root = Path(source).resolve()
    output_dir = Path(output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not source_root.is_dir():
        raise SystemExit(f"error: --source is not a directory: {source_root}")

    meta = state.load_scan_meta(output_dir)
    if meta is not None and meta.get("source_root") != str(source_root):
        raise SystemExit(
            f"error: {output_dir} was previously scanned against a different "
            f"source root ({meta.get('source_root')}). Use a different --output "
            f"directory, or scan the same --source again."
        )
    if meta is None:
        meta = {"source_root": str(source_root), "threshold": threshold}

    scanned_index = state.load_scanned_files(output_dir)
    face_rows = state.load_faces(output_dir)
    cluster_meta, reps = state.load_clusters(output_dir)

    if cluster_meta.get("threshold") is not None and cluster_meta["threshold"] != threshold:
        print(f"warning: --threshold={threshold} differs from the threshold "
              f"({cluster_meta['threshold']}) used to build existing clusters; "
              f"proceeding, but matching quality against old clusters may be affected.")

    cluster_store = ClusterStore(
        reps=reps,
        next_person_id=cluster_meta.get("next_person_id", 0),
        threshold=threshold,
        rep_max=rep_max,
    )

    discovered_dir = output_dir / "discovered_faces"
    registry = PersonFolderRegistry(discovered_dir)

    print("Loading face detection model (first run may download ~300MB)...")
    detector = FaceDetector()

    faces_by_path: dict[str, list[dict]] = {}
    for row in face_rows:
        faces_by_path.setdefault(row["photo_path"], []).append(row)

    stats = {"skipped": 0, "new": 0, "changed": 0, "unsupported": 0, "error": 0,
              "no_faces": 0, "faces_found": 0, "clusters_created": 0}
    clusters_before = len(reps)

    all_files = list(walk_images(source_root))
    total = len(all_files)
    processed_since_checkpoint = 0

    try:
        for i, abs_path in enumerate(all_files):
            rel_path = abs_path.relative_to(source_root).as_posix()
            st = abs_path.stat()
            size, mtime = st.st_size, st.st_mtime

            prev = scanned_index.get(rel_path)
            if prev is not None and int(prev["size"]) == size and \
                    abs(float(prev["mtime"]) - mtime) < 1e-6 and \
                    prev["status"] in ("ok", "no_faces"):
                stats["skipped"] += 1
                continue

            is_new = prev is None
            if not is_new:
                faces_by_path.pop(rel_path, None)

            try:
                image_bgr = load_image_bgr(abs_path)
            except Exception as exc:
                scanned_index[rel_path] = {
                    "photo_path": rel_path, "size": size, "mtime": mtime,
                    "status": "error", "num_faces": 0, "error_msg": str(exc)[:300],
                }
                stats["error"] += 1
                continue

            try:
                faces = detector.detect(image_bgr)
            except Exception as exc:
                scanned_index[rel_path] = {
                    "photo_path": rel_path, "size": size, "mtime": mtime,
                    "status": "error", "num_faces": 0, "error_msg": str(exc)[:300],
                }
                stats["error"] += 1
                continue

            if not faces:
                scanned_index[rel_path] = {
                    "photo_path": rel_path, "size": size, "mtime": mtime,
                    "status": "no_faces", "num_faces": 0, "error_msg": "",
                }
                faces_by_path.pop(rel_path, None)
                stats["no_faces"] += 1
                stats["new" if is_new else "changed"] += 1
                continue

            new_rows = []
            for face_index, face in enumerate(faces):
                embedding = face.normed_embedding
                pid, sim = cluster_store.match_or_create(embedding)
                if sim is None:
                    stats["clusters_created"] += 1

                bbox = [int(round(v)) for v in face.bbox]
                new_rows.append({
                    "photo_path": rel_path,
                    "face_index": face_index,
                    "person_id": pid,
                    "det_score": float(face.det_score),
                    "cluster_sim": "" if sim is None else round(sim, 4),
                    "bbox_x1": bbox[0], "bbox_y1": bbox[1],
                    "bbox_x2": bbox[2], "bbox_y2": bbox[3],
                })

                folder = registry.folder_for(pid)
                if registry.thumb_count(pid) < thumb_max:
                    crop = crop_face(image_bgr, bbox)
                    if crop.size > 0:
                        thumb_path = folder / f"face_{registry.thumb_count(pid):02d}.jpg"
                        save_thumbnail(crop, thumb_path)
                        registry.note_thumb_saved(pid)

            faces_by_path[rel_path] = new_rows
            scanned_index[rel_path] = {
                "photo_path": rel_path, "size": size, "mtime": mtime,
                "status": "ok", "num_faces": len(faces), "error_msg": "",
            }
            stats["faces_found"] += len(faces)
            stats["new" if is_new else "changed"] += 1

            processed_since_checkpoint += 1
            if processed_since_checkpoint >= CHECKPOINT_EVERY:
                _checkpoint(output_dir, meta, scanned_index, faces_by_path,
                            cluster_store, threshold)
                processed_since_checkpoint = 0

            if (i + 1) % 100 == 0 or (i + 1) == total:
                print(f"  processed {i + 1}/{total} files...")
    finally:
        _checkpoint(output_dir, meta, scanned_index, faces_by_path,
                    cluster_store, threshold)

    print()
    print("Scan complete.")
    print(f"  files: {stats['new']} new, {stats['changed']} changed, "
          f"{stats['skipped']} skipped (unchanged), {stats['error']} errors")
    print(f"  no-face photos: {stats['no_faces']}")
    print(f"  faces detected: {stats['faces_found']}")
    print(f"  clusters: {clusters_before} existing, {stats['clusters_created']} new "
          f"({len(cluster_store.reps)} total)")
    print(f"  label people by renaming folders under: {discovered_dir}")


def _checkpoint(output_dir, meta, scanned_index, faces_by_path, cluster_store, threshold):
    state.save_scan_meta(output_dir, meta)
    state.save_scanned_files(output_dir, scanned_index)
    all_rows = [row for rows in faces_by_path.values() for row in rows]
    state.save_faces(output_dir, all_rows)
    cluster_meta = {
        "next_person_id": cluster_store.next_person_id,
        "threshold": threshold,
        "clusters": {
            str(pid): {"num_reps": len(vecs)} for pid, vecs in cluster_store.reps.items()
        },
    }
    state.save_clusters(output_dir, cluster_meta, cluster_store.reps)
