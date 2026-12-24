import torch
from torch import nn

ARCHITECTURE = {"name": "dsr-hypothesis-conflict-v1", "path_dimension": 768, "hypothesis_dimension": 768,
                "hypothesis_path_dimension": 1536, "aligned_dimension": 768, "judge_dimension": 3584,
                "path_aggregation": "equation6_linear_softmax", "conflict": "sigmoid_linear_elementwise_product",
                "missing_branch_policy": "zero_evidence_and_zero_conflict_if_either_missing",
                "auxiliary": "per_path_role_cross_entropy"}

class HypothesisAggregator(nn.Module):
    def __init__(self, dimension=768):
        super().__init__()
        self.dimension = dimension
        self.hypothesis_embedding = nn.Embedding(2, dimension)
        nn.init.normal_(self.hypothesis_embedding.weight, std=0.02)
        self.path_attention = nn.Linear(2 * dimension, 1, bias=False)

    def forward(self, paths, mask, hypothesis):
        if hypothesis not in (0, 1):
            raise ValueError("Hypothesis index must be real=0 or fake=1")
        mask = mask.to(paths.device).bool()
        if mask.shape != paths.shape[:2]:
            raise ValueError("Path/mask shape mismatch")
        h = self.hypothesis_embedding.weight[hypothesis].to(paths.dtype).view(1, 1, -1).expand(paths.shape[0], paths.shape[1], -1)
        aware = torch.cat([paths, h], -1) * mask.unsqueeze(-1)
        pooled = aware.new_zeros(paths.shape[0], 2 * self.dimension)
        weights = paths.new_zeros(mask.shape)
        active = mask.any(-1)
        if active.any():
            logits = self.path_attention(aware[active]).squeeze(-1).float()
            w = torch.softmax(logits.masked_fill(~mask[active], -torch.inf), -1).to(aware.dtype)
            pooled[active] = (aware[active] * w.unsqueeze(-1)).sum(1).to(pooled.dtype)
            weights[active] = w.to(weights.dtype)
        return pooled, weights, aware

class ConflictFusion(nn.Module):
    def __init__(self, path_dimension=768, judge_dimension=3584):
        super().__init__()
        self.dimension = path_dimension
        self.evidence_alignment = nn.Linear(2 * path_dimension, path_dimension)
        # Project LLM internal knowledge hidden states
        self.background_alignment = nn.Linear(3584, path_dimension)
        self.conflict_gate = nn.Linear(path_dimension, path_dimension)
        # Project 768-dim evidence to LLM latent space
        self.judge_projection = nn.Linear(path_dimension, judge_dimension, bias=False)

    def forward(self, verifier, debunker, background, real_present, fake_present, bki_enabled=True):
        dtype = self.evidence_alignment.weight.dtype
        rp = real_present.to(verifier.device).bool().unsqueeze(-1)
        fp = fake_present.to(debunker.device).bool().unsqueeze(-1)
        er = self.evidence_alignment(verifier.to(dtype)) * rp
        ef = self.evidence_alignment(debunker.to(dtype)) * fp
        gate = torch.sigmoid(self.conflict_gate(er * ef)) * (rp & fp)
        bg = self.background_alignment(background.to(dtype)) if bki_enabled else torch.zeros_like(er)
        components = torch.stack([er, ef, gate, bg], dim=1)
        return self.judge_projection(components), {"conflict_gate": gate, "verifier": er, "debunker": ef, "background": bg,
                                                 "real_present": rp.squeeze(-1), "fake_present": fp.squeeze(-1)}
