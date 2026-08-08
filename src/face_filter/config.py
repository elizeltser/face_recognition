"""Default configuration values for face_filter."""

DEFAULT_OUTPUT_DIR = "face_filter_data"

DEFAULT_THRESHOLD = 0.45  # cosine similarity; higher = stricter match
DEFAULT_REP_MAX = 5       # representative embeddings kept per cluster
DEFAULT_THUMB_MAX = 8     # thumbnail crops saved per person folder

DEFAULT_MODEL_PACK = "buffalo_l"
DEFAULT_DET_SIZE = (640, 640)
DEFAULT_CTX_ID = -1  # CPU

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CHECKPOINT_EVERY = 500  # files between periodic state saves during scan

THUMB_MAX_SIDE = 256
THUMB_JPEG_QUALITY = 90
THUMB_CROP_MARGIN = 0.20  # fraction of bbox size added on each side

PERSON_FOLDER_PREFIX = "person_"
PERSON_ID_MARKER = ".person_id"
