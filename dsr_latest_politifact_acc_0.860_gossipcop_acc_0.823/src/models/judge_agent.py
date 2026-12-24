from pathlib import Path
import os
import sys
import torch
from torch import nn
# --- Dynamic Path Configuration ---
# Add project root to sys.path to import config.py and local modules
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config import PRETRAINED, RUN, SETTINGS, DEFAULT_DEVICE, edge_types_for
from models.encoders import FeatureEncoders, PathEncoder
from models.dialectic import HypothesisAggregator, ConflictFusion, ARCHITECTURE

from models.prompt import JUDGE_SYSTEM_PROMPT

class JudgeAgent(nn.Module):
    def __init__(self, device=DEFAULT_DEVICE, bki_enabled=True, lora_r=16, lora_alpha=32, llm_path=None, evidence_format="sidecar"):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import get_peft_model, prepare_model_for_kbit_training, LoraConfig, TaskType
        if llm_path is not None and Path(llm_path).resolve() != PRETRAINED / SETTINGS["encoder"]:
            raise ValueError("Judge model differs from configured weights")
        device = str(device)
        self.bki_enabled = bki_enabled
        self.evidence_format = evidence_format
        vocabulary = edge_types_for(evidence_format)
        self.architecture = ARCHITECTURE if evidence_format == "sidecar" else dict(ARCHITECTURE, evidence_format=evidence_format, edge_types=vocabulary)
        # --- 1. Base Encoders (Text/Image/User) ---
        self.feature_encoders = FeatureEncoders(device)
        # --- 2. Path Encoder (Sequence to Vector) ---
        self.path_encoder = PathEncoder(edge_type_count=len(vocabulary))
        # --- 3. Hypothesis-aware Path Aggregation ---
        self.hypothesis_aggregator = HypothesisAggregator()
        # Dimension alignment and explicit conflict signal
        self.fusion = ConflictFusion()
        # --- 4. Load 4-bit Quantized LLM ---
        # FP16 compute for Turing GPUs
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        # Pin model to specific GPU
        llm = AutoModelForCausalLM.from_pretrained(PRETRAINED / SETTINGS["encoder"], quantization_config=quant, dtype=torch.float16, device_map={"": device}, local_files_only=True, cache_dir=RUN / "cache/hf")
        # [Critical Fix] Disable cache for gradient checkpointing compatibility
        llm.config.use_cache = False
        # Enable gradient checkpointing with non-reentrant mode to resolve DDP conflicts
        # Required for custom inputs_embeds
        llm = prepare_model_for_kbit_training(llm, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
        # --- 5. LoRA Configuration ---
        config = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self.llm = get_peft_model(llm, config)
        self.dimension = self.llm.config.hidden_size
        if self.dimension != ARCHITECTURE["judge_dimension"]:
            raise ValueError("Unexpected Judge hidden dimension")
        # --- 7. Classification Head ---
        self.classifier = nn.Sequential(nn.Linear(self.dimension, 512), nn.ReLU(), nn.Dropout(0.1), nn.Linear(512, 2))
        self.aux_classifier = nn.Linear(1536, 2)
        tok = AutoTokenizer.from_pretrained(PRETRAINED / SETTINGS["encoder"], local_files_only=True)
        # --- 8. Pre-compute System Prompt Embeddings ---
        ids = tok(JUDGE_SYSTEM_PROMPT, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            # Registered as buffer for DDP synchronization
            self.register_buffer("system_prompt_embeds", self.llm.get_input_embeddings()(ids))
        for module in (self.feature_encoders, self.path_encoder, self.hypothesis_aggregator, self.fusion, self.aux_classifier, self.classifier):
            module.to(device)

    def encode_paths_batch(self, data, query):
        """Encode heterogeneous graph paths into vectors and node attention."""
        nodes = self.feature_encoders.forward_nodes(data)
        b, k, l, d = nodes.shape
        device = nodes.device
        args = [data[name].to(device).view(b * k, l) for name in ("mask", "node_type_ids", "edge_type_ids", "position_ids")]
        q = query.unsqueeze(1).expand(b, k, d).reshape(b * k, d)
        vec, weights = self.path_encoder(nodes.reshape(b * k, l, d), *args, q)
        return vec.reshape(b, k, d), weights.reshape(b, k, l)

    def encode_inputs(self, news_input_ids, news_attention_mask, fake_path_data, real_path_data, internal_embs):
        # 1. Feature Encoding
        query = self.feature_encoders.forward_news(news_input_ids, news_attention_mask)
        fake, fa = self.encode_paths_batch(fake_path_data, query)
        real, ra = self.encode_paths_batch(real_path_data, query)
        # 2. Hypothesis concatenation and masked path attention
        ef, fw, fake_aware = self.hypothesis_aggregator(fake, fake_path_data["path_mask"], 1)
        er, rw, real_aware = self.hypothesis_aggregator(real, real_path_data["path_mask"], 0)
        # 3. Auxiliary Classification (Evidence Supervision)
        aux_f, aux_r = self.aux_classifier(fake_aware), self.aux_classifier(real_aware)
        # 4. LLM Input Construction (Project & Align)
        tokens, info = self.fusion(er, ef, internal_embs.to(query.device),
                                   real_path_data["path_mask"].any(-1), fake_path_data["path_mask"].any(-1), self.bki_enabled)
        # Concatenate: [System Prompt, Verifier, Debunker, Conflict, Background]
        embeds = torch.cat([self.system_prompt_embeds.expand(query.shape[0], -1, -1), tokens.to(self.system_prompt_embeds.dtype)], dim=1)
        weights = {"fake": fw.detach().cpu(), "real": rw.detach().cpu(), "fake_nodes": fa.detach().cpu(), "real_nodes": ra.detach().cpu(),
                   "conflict_gate": info["conflict_gate"].detach().cpu(), "real_present": info["real_present"].detach().cpu(),
                   "fake_present": info["fake_present"].detach().cpu()}
        return embeds, aux_f, aux_r, weights

    def forward(self, news_input_ids, news_attention_mask, fake_path_data, real_path_data, internal_embs):
        """
        Forward pass with Dialectical reasoning.
        Combines Internal Knowledge, Fake Evidence, Real Evidence and their conflict signal.
        """
        inputs, af, ar, weights = self.encode_inputs(news_input_ids, news_attention_mask, fake_path_data, real_path_data, internal_embs)
        # 5. LLM Reasoning Pass
        with self.llm._enable_peft_forward_hooks():
            outputs = self.llm.get_base_model().model(inputs_embeds=inputs, use_cache=False)
        # 6. Final Logits Extraction
        # Cast back to float32 before classifier for stability
        hidden = outputs.last_hidden_state[:, -1].to(next(self.classifier.parameters()).dtype)
        return self.classifier(hidden), af, ar, weights

def move_batch(obj, device):
    from collections.abc import Mapping
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, Mapping):
        return {k: move_batch(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_batch(v, device) for v in obj]
    return obj
