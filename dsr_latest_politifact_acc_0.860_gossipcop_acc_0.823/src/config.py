import os
from pathlib import Path

WORKSPACE_ROOT = Path(os.environ.get("DSR_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[3]))).expanduser().resolve()
MILKZ = WORKSPACE_ROOT
DEFAULT_DEVICE = os.environ.get("DSR_DEVICE", "cuda:0")
SRC = Path(__file__).resolve().parent
REPO = SRC.parent
PROJECT_ROOT = str(SRC)
RUNTIME_ROOT = Path(os.environ.get("DSR_RUNTIME_ROOT", str(REPO / "artifacts/runtime"))).expanduser().resolve()
DEFAULT_RUN = RUNTIME_ROOT / "dsr_v2_20261023"
DATASET_NAME = os.environ.get("DSR_DATASET", "fakeddit")
if DATASET_NAME not in ("fakeddit", "politifact", "gossipcop"):
    raise ValueError("Unknown dataset: " + DATASET_NAME)
DATA_STORAGE = Path(os.environ.get("DSR_DATA_STORAGE", str(REPO / "data/fakeddit_inputs"))).expanduser().resolve()
FROZEN_BASE = DATA_STORAGE / "processed/unified_json_balanced_v2_edgefix_evidence"
FROZEN_MANIFEST = FROZEN_BASE / "fakeddit_split_train_val_test_seed3407.json"
_default_base = FROZEN_BASE if DATASET_NAME == "fakeddit" else REPO / "data/fakenewsnet" / DATASET_NAME
BASE = Path(os.environ.get("DSR_DATA_ROOT", str(_default_base))).expanduser().resolve()
DATA_ROOT = str(BASE)
_manifest = os.environ.get("DSR_MANIFEST")
MANIFEST = Path(_manifest).expanduser().resolve() if _manifest else (
    FROZEN_MANIFEST if DATASET_NAME == "fakeddit" and BASE == FROZEN_BASE else None
)
FROZEN_FAKEDDIT = DATASET_NAME == "fakeddit" and BASE == FROZEN_BASE and MANIFEST == FROZEN_MANIFEST
FROZEN_FAKEDDIT_CLASS_SIZE = 6338
_default_run = DEFAULT_RUN if FROZEN_FAKEDDIT else RUNTIME_ROOT / DATASET_NAME
RUN = Path(os.environ.get("DSR_RUN", os.environ.get("DSR_V2_RUN", str(_default_run)))).expanduser().resolve()
_bki_default = DEFAULT_RUN / "bki" if FROZEN_FAKEDDIT else RUN / "bki"
BKI_ROOT = Path(os.environ.get("DSR_BKI_ROOT", str(_bki_default))).expanduser().resolve()
BKI_OUTPUT_ROOT = Path(os.environ.get("DSR_BKI_ROOT", str(RUN / "bki"))).expanduser().resolve()
CACHE_PATH = str(BKI_ROOT / "cache.pt")
EVIDENCE_PATHS_DIR = str(RUN / "evidence")
# Approved experiment variant: verified cached background knowledge; no zero fallback.
BACKGROUND_KNOWLEDGE_MODE = "cached"
BACKGROUND_INPUT_TOKENS = 512
PRETRAINED = Path(os.environ.get("DSR_PRETRAINED_ROOT", str(REPO / "pretrained_models"))).expanduser().resolve()
PRETRAINED_DIR = str(PRETRAINED)
LLM_PATH = str(PRETRAINED / "Qwen2.5-7B-Instruct")
ROBERTA_PATH = str(PRETRAINED / "roberta-base")
CLIP_PATH = str(PRETRAINED / "clip-vit-base-patch32")
QWEN_VL_PATH = str(PRETRAINED / "Qwen2-VL-7B-Instruct")
CHECKPOINT_DIR = str(RUN / "training")
LOG_DIR = str(RUN / "logs")
IMAGE_ROOT = Path(os.environ["DSR_IMAGE_ROOT"]).expanduser().resolve() if os.environ.get("DSR_IMAGE_ROOT") else None


def resolve_data_reference(path):
    p = Path(path)
    try:
        relative = p.relative_to(SRC / "data")
    except ValueError:
        return p.resolve()
    return (DATA_STORAGE / relative).resolve()


def resolve_image_path(path):
    p = Path(path)
    if p.is_absolute():
        return resolve_data_reference(p)
    if IMAGE_ROOT is not None:
        return (IMAGE_ROOT / p).resolve()
    if FROZEN_FAKEDDIT:
        return (SRC / p).resolve()
    root = REPO if p.parts and p.parts[0] == "data" else BASE
    return (root / p).resolve()


NODE_TYPES = {n: i for i, n in enumerate(["PAD", "news", "post", "user", "image", "topic"])}
RELATIONS = ["mention_by", "reply_to", "authorship", "mention_topic", "mention_image", "user_topic", "user_image", "cooccurrence"]
EDGE_TYPES = {"PAD": 0, "ROOT": 1}
for r in RELATIONS:
    EDGE_TYPES[r] = len(EDGE_TYPES)
    EDGE_TYPES[r + ":reverse"] = len(EDGE_TYPES)
def edge_types_for(evidence_format="sidecar"):
    if evidence_format == "sidecar":
        return dict(EDGE_TYPES)
    if evidence_format != "legacy":
        raise ValueError("Unknown evidence format")
    vocabulary = dict(EDGE_TYPES)
    for relation in ("reply_or_repost", "news_image"):
        vocabulary[relation] = len(vocabulary)
    return vocabulary

# --- Global Constraints for Turing GPUs ---
SETTINGS = {
    "version": "dsr-v2-20261023", "seed": 3407, "topics": 32,
    "lda_max_features": 20000, "lda_iterations": 10, "topic_threshold": 0.15,
    "topics_per_text": 2, "topic_words": 12, "max_hops": 5, "max_nodes": 6,
    "beam_width": 5, "candidate_limit": 40, "pagerank_alpha": 0.85,
    "beam_ranking": "mean_semantic_score_then_pagerank_then_ids",
    "path_layers": 2, "path_heads": 8, "path_ffn": 2048, "path_dropout": 0.1,
    "vlm": "Qwen2-VL-7B-Instruct", "encoder": "Qwen2.5-7B-Instruct",
    "max_pixels": 262144, "background_words": 100, "background_max_tokens": 256,
    "pooling": "last_layer_mean_background_tokens_excluding_padding_and_special",
    "encoding_max_tokens": 512, "node_text_tokens": int(os.environ.get("DSR_NODE_TEXT_TOKENS", "128") if os.environ.get("DSR_INPUT_POLICY_DATASET", DATASET_NAME) == DATASET_NAME else "128"), "news_text_tokens": 512,
    "request_retries": 1, "minimum_free_gib": 5.0
}

#DATA_ROOT = os.path.join(PROJECT_ROOT, "data/processed/unified_json_smoke20_embedded")
#EVIDENCE_PATHS_DIR = os.path.join(PROJECT_ROOT, "data/processed/evidence_paths_smoke20")

if os.environ.get("DSR_TEXT_ENCODING") == "chunked" and os.environ.get("DSR_INPUT_POLICY_DATASET", DATASET_NAME) == DATASET_NAME:
    SETTINGS.update(text_encoding="chunked", text_chunk_tokens=int(os.environ.get("DSR_TEXT_CHUNK_TOKENS", "512")),
                    text_chunk_batch_size=int(os.environ.get("DSR_TEXT_CHUNK_BATCH_SIZE", "1")))
    if not 3 <= SETTINGS["text_chunk_tokens"] <= 512 or SETTINGS["text_chunk_batch_size"] < 1:
        raise ValueError("Invalid chunked text encoding settings")


if DATASET_NAME == "gossipcop" and os.environ.get("DSR_INPUT_POLICY") == "legacy-repaired-v1":
    SETTINGS.update(input_policy="legacy-repaired-v1", legacy_full_text=True)
    BACKGROUND_INPUT_TOKENS = None
elif DATASET_NAME == "gossipcop" and os.environ.get("DSR_INPUT_POLICY") == "legacy-data-repaired-v1":
    SETTINGS["input_policy"] = "legacy-data-repaired-v1"
elif DATASET_NAME == "gossipcop" and os.environ.get("DSR_INPUT_POLICY") == "legacy-data-repaired-v2":
    SETTINGS.update(input_policy="legacy-data-repaired-v2", legacy_full_text=True,
                    text_encoding="chunked", text_chunk_tokens=512, text_chunk_batch_size=1,
                    background_retry_policy="neutral-full-context-v2")
    BACKGROUND_INPUT_TOKENS = None
