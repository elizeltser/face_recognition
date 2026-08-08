"""Thin wrapper around insightface's FaceAnalysis app."""

import numpy as np
from insightface.app import FaceAnalysis

from face_filter.config import DEFAULT_CTX_ID, DEFAULT_DET_SIZE, DEFAULT_MODEL_PACK


class FaceDetector:
    def __init__(self, model_pack=DEFAULT_MODEL_PACK, ctx_id=DEFAULT_CTX_ID,
                 det_size=DEFAULT_DET_SIZE):
        try:
            self._app = FaceAnalysis(name=model_pack)
            self._app.prepare(ctx_id=ctx_id, det_size=det_size)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize insightface model pack '{model_pack}'. "
                f"This usually means the model files could not be downloaded "
                f"(~300MB, requires internet on first run). Original error: {exc}"
            ) from exc

    def detect(self, image_bgr: np.ndarray):
        """Return a list of insightface Face objects for the given BGR image."""
        return self._app.get(image_bgr)
