"""
Configuration file for PDF RAG POC
"""

import os

# ---------------------------------------------------
# Project Directories
# ---------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")

PDF_DIR = os.path.join(DATA_DIR, "pdfs")

EXTRACTED_DIR = os.path.join(DATA_DIR, "extracted")

CHUNK_DIR = os.path.join(DATA_DIR, "chunks")

CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")

LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(CHUNK_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ---------------------------------------------------
# Chunking Configuration
# ---------------------------------------------------

MAX_WORDS_PER_CHUNK = 400

CHUNK_OVERLAP = 50

# ---------------------------------------------------
# Embedding Model
# ---------------------------------------------------

EMBEDDING_MODEL = "BAAI/bge-m3"

# ---------------------------------------------------
# ChromaDB
# ---------------------------------------------------

COLLECTION_NAME = "annual_reports"

TOP_K_RESULTS = 5

# ---------------------------------------------------
# Ollama Configuration
# ---------------------------------------------------

OLLAMA_HOST = "http://localhost:11434"

LLM_MODEL = "qwen3:8b"

LLM_TEMPERATURE = 0

LLM_TIMEOUT = 120


# Maximum acceptable semantic distance
#MAX_DISTANCE = 0.55
#MAX_DISTANCE = 0.7
MAX_DISTANCE = 1.2

# Maximum words allowed in the LLM context
MAX_CONTEXT_WORDS = 1200

# Conversation Memory
MAX_HISTORY = 5

# ---------------------------------------------------
# Audio Processing
# ---------------------------------------------------

AUDIO_DIR = os.path.join(DATA_DIR, "audio")

os.makedirs(AUDIO_DIR, exist_ok=True)

SUPPORTED_AUDIO_FORMATS = [
    ".mp3",
    ".wav",
    ".m4a",
    ".flac"
]

# Faster-Whisper model
# Faster-Whisper model
#WHISPER_MODEL = "base"
WHISPER_MODEL = "small"

# Language
AUDIO_LANGUAGE = None

# CPU / GPU
DEVICE = "cpu"

# Precision
COMPUTE_TYPE = "int8"

INITIAL_SEARCH_K = 20

RERANK_TOP_K = 5

RETRY_SEARCH_K = 40

RETRY_RERANK_K = 10

WHISPER_BEAM_SIZE = 5

VIDEO_DIR = "data/videos"

TEMP_AUDIO_DIR = "data/temp_audio"

SUPPORTED_VIDEO = [
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
]

JUDGE_THRESHOLD = 70

VIDEO_FRAME_DIR = os.path.join(
    DATA_DIR,
    "video_frames"
)

VIDEO_FRAME_INTERVAL = 10
VISION_MODEL = "gemma3:4b"

VIDEO_FRAME_JSON = os.path.join(
    DATA_DIR,
    "extracted",
    "video_frames.json"
)
