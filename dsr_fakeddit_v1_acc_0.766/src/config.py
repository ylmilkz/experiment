import os
from pathlib import Path

MILKZ = Path("/root/nas/milkz").resolve()
SRC = Path(__file__).resolve().parent
REPO = SRC.parent
PROJECT_ROOT = str(SRC)
RUNTIME_ROOT = REPO / "artifacts/runtime"
DEFAULT_RUN = RUNTIME_ROOT / "dsr_v2_20261023"
RUN = Path(os.environ.get("DSR_RUN", os.environ.get("DSR_V2_RUN", str(DEFAULT_RUN)))).resolve()
DATA_STORAGE = REPO / "data/fakeddit_inputs"
BASE = DATA_STORAGE / "processed/unified_json_balanced_v2_edgefix_evidence"
DATA_ROOT = str(BASE)
MANIFEST = BASE / "fakeddit_split_train_val_test_seed3407.json"
BASE_DIGEST = "1a5dc928a049e9fc19dc85e2a38ac5b4a1673ef9ab6c2a441133af668fd18d8e"
BKI_ROOT = Path(os.environ.get("DSR_BKI_ROOT", str(DEFAULT_RUN / "bki"))).resolve()
CACHE_PATH = str(BKI_ROOT / "cache.pt")
EVIDENCE_PATHS_DIR = str(RUN / "evidence")
# Approved experiment variant: verified cached background knowledge; no zero fallback.
BACKGROUND_KNOWLEDGE_MODE = "cached"
PRETRAINED = REPO / "pretrained_models"
PRETRAINED_DIR = str(PRETRAINED)
LLM_PATH = str(PRETRAINED / "Qwen2.5-7B-Instruct")
ROBERTA_PATH = str(PRETRAINED / "roberta-base")
CLIP_PATH = str(PRETRAINED / "clip-vit-base-patch32")
QWEN_VL_PATH = str(PRETRAINED / "Qwen2-VL-7B-Instruct")
CHECKPOINT_DIR = str(RUN / "training")
LOG_DIR = str(RUN / "logs")

def resolve_data_reference(path):
    p = Path(path)
    try:
        relative = p.relative_to(SRC / "data")
    except ValueError:
        return p.resolve()
    return (DATA_STORAGE / relative).resolve()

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
    "encoding_max_tokens": 512, "node_text_tokens": 128, "news_text_tokens": 512,
    "request_retries": 1, "minimum_free_gib": 5.0
}

#DATA_ROOT = os.path.join(PROJECT_ROOT, "data/processed/unified_json_smoke20_embedded")
#EVIDENCE_PATHS_DIR = os.path.join(PROJECT_ROOT, "data/processed/evidence_paths_smoke20")
