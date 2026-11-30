import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "vectorstore"
COURSES = {
    "data_mining": "Data Mining",
    "robotics": "Robotics and ROS 2",
    "artificial_intelligence": "Artificial Intelligence",
}
ALL_COURSES = "All Courses"
LLM_MODEL = os.getenv("RAG_LLM", "llama3.2:3b")
EMBED_MODEL = os.getenv("RAG_EMBEDDINGS", "nomic-embed-text")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
MIN_SCORE = 0.35
MAX_REWRITES = 2
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_FILES = 20
UPLOAD_COURSE = "Uploaded documents"
NO_ANSWER = "I couldn't find sufficient information in the selected course materials to answer this question."
