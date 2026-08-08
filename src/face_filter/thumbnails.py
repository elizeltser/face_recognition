"""Face crop thumbnails and the discovered_faces/person_* folder registry."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from face_filter.config import (
    PERSON_FOLDER_PREFIX,
    PERSON_ID_MARKER,
    THUMB_CROP_MARGIN,
    THUMB_JPEG_QUALITY,
    THUMB_MAX_SIDE,
)


def crop_face(image_bgr: np.ndarray, bbox) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * THUMB_CROP_MARGIN, bh * THUMB_CROP_MARGIN
    x1 = max(0, int(x1 - mx))
    y1 = max(0, int(y1 - my))
    x2 = min(w, int(x2 + mx))
    y2 = min(h, int(y2 + my))
    return image_bgr[y1:y2, x1:x2]


def save_thumbnail(crop_bgr: np.ndarray, dest_path: Path):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    longest = max(im.size)
    if longest > THUMB_MAX_SIDE:
        scale = THUMB_MAX_SIDE / longest
        new_size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
        im = im.resize(new_size, Image.LANCZOS)
    im.save(dest_path, "JPEG", quality=THUMB_JPEG_QUALITY)


class PersonFolderRegistry:
    """Maps person_id <-> discovered_faces/<folder> using the immutable
    .person_id marker file inside each folder (never the folder name)."""

    def __init__(self, discovered_faces_dir: Path):
        self.root = discovered_faces_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self._folder_by_pid: dict[int, Path] = {}
        self._thumb_count_by_pid: dict[int, int] = {}
        self._load()

    def _load(self):
        for entry in sorted(self.root.iterdir()):
            if not entry.is_dir():
                continue
            marker = entry / PERSON_ID_MARKER
            if not marker.exists():
                print(f"warning: {entry} has no {PERSON_ID_MARKER} marker, skipping")
                continue
            try:
                pid = int(marker.read_text().strip())
            except (ValueError, OSError):
                print(f"warning: {entry} has an unreadable {PERSON_ID_MARKER}, skipping")
                continue
            if pid in self._folder_by_pid:
                print(f"warning: duplicate person_id {pid} in {entry} "
                      f"(already mapped to {self._folder_by_pid[pid]}), skipping")
                continue
            self._folder_by_pid[pid] = entry
            self._thumb_count_by_pid[pid] = len(list(entry.glob("face_*.jpg")))

    def folder_for(self, pid: int) -> Path:
        """Return this person's folder, creating (or self-healing) it if needed."""
        folder = self._folder_by_pid.get(pid)
        if folder is not None and folder.exists():
            return folder

        if folder is not None and not folder.exists():
            folder.mkdir(parents=True, exist_ok=True)
        else:
            candidate = self.root / f"{PERSON_FOLDER_PREFIX}{pid:06d}"
            folder = candidate
            suffix = 0
            while folder.exists():
                suffix += 1
                folder = self.root / f"{PERSON_FOLDER_PREFIX}{pid:06d}_dup{suffix}"
            folder.mkdir(parents=True)
            (folder / PERSON_ID_MARKER).write_text(f"{pid}\n")

        self._folder_by_pid[pid] = folder
        self._thumb_count_by_pid.setdefault(pid, 0)
        return folder

    def thumb_count(self, pid: int) -> int:
        return self._thumb_count_by_pid.get(pid, 0)

    def note_thumb_saved(self, pid: int):
        self._thumb_count_by_pid[pid] = self._thumb_count_by_pid.get(pid, 0) + 1

    def all_entries(self):
        """Yield (folder_name, person_id) for every registered folder."""
        for pid, folder in self._folder_by_pid.items():
            yield folder.name, pid
