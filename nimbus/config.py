"""Project-wide constants. No credentials ever live here."""

from __future__ import annotations

# The data folder you mount in Colab (decision D1). Overridable with the DATA_DIR env var.
COLAB_DATA_DIR = "/content/drive/MyDrive/Colab Notebooks/nimbusdesk_data/Mini_Project/nimbusdesk_data"

MANIFEST_NAME = "manifest.json"

# Corpus-level expectation for the 30-PDF expanded pack (decision: corpus = expanded pack).
# These are counts per manifest folder, not per-file rules: no file name is special-cased.
EXPECTED_PDFS_PER_FOLDER: dict[str, int] = {
    "access_policies": 8,
    "service_agreements": 8,
    "support_guides": 8,
    "internal_memos": 6,
}
EXPECTED_TOTAL_PDFS = sum(EXPECTED_PDFS_PER_FOLDER.values())

# QA-only companion files. They are never ingested as knowledge sources.
QA_FILES: dict[str, str] = {
    "sample_questions.json": "50 sample questions for evaluation",
    "instructor_answer_key.json": "answer key, read only by the evaluation scorer",
    "reference_originals.json": "authoring originals for the parser comparison",
}

# Outputs from earlier work that may sit in the pack root. The app never reads them as inputs.
PRIOR_OUTPUT_FILES = ("parents.json", "children.json", "quarantine.json", "processing_manifest.json")

# Vector index (decision D5, D16).
EMBEDDING_MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"
EMBEDDING_DIM = 384
PINECONE_INDEX_NAME = "nimbusdesk-support-knowledge-384"
PINECONE_METRIC = "cosine"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
NAMESPACE_PREFIX = "nimbus-"

# LLM defaults (decision D15): LangChain ChatOpenAI pointed at OpenRouter.
DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

# Endpoints used only to validate a key (read-only calls).
PINECONE_API_URL = "https://api.pinecone.io"
PINECONE_API_VERSION = "2025-01"
LLAMA_CLOUD_API_URL = "https://api.cloud.llamaindex.ai"
