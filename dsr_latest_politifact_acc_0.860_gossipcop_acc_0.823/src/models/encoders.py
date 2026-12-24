import torch
from torch import nn
from config import SETTINGS, NODE_TYPES, EDGE_TYPES, PRETRAINED, DEFAULT_DEVICE

# Target dimension alignment (RoBERTa default)
EMBED_DIM = 768

def mean_pool(hidden, attention_mask):
    m = attention_mask.to(hidden.dtype).unsqueeze(-1)
    return (hidden * m).sum(1) / m.sum(1).clamp_min(1)

class FeatureEncoders(nn.Module):
    def __init__(self, device=DEFAULT_DEVICE, freeze_backbones=True):
        super().__init__()
        if not freeze_backbones:
            raise ValueError("This experiment requires frozen text and vision backbones")
        from transformers import AutoModel, CLIPVisionModel
        # 1. Text Encoder (RoBERTa)
        self.text_encoder = AutoModel.from_pretrained(PRETRAINED / "roberta-base", local_files_only=True)
        # 2. Image Encoder (CLIP)
        self.image_encoder = CLIPVisionModel.from_pretrained(PRETRAINED / "clip-vit-base-patch32", local_files_only=True)
        # Freeze backbones to save VRAM
        self.text_encoder.requires_grad_(False)
        self.image_encoder.requires_grad_(False)
        # [Crucial Fix] CLIP ViT-Base pooler_output is 768-dim.
        self.image_projector = nn.Linear(768, 768)
        # 3. User Encoder (Metadata MLP)
        self.user_encoder = nn.Sequential(nn.Linear(8, 64), nn.LayerNorm(64), nn.ReLU(), nn.Linear(64, 768))
        self.text_encoder.eval()
        self.image_encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.text_encoder.eval()
        self.image_encoder.eval()
        return self

    def forward_news(self, ids, mask):
        """
        Encode the news title/content to serve as the Query for the Attention mechanism.
        Output shape: [Batch, 768]
        """
        # Use masked mean pooling for the sentence representation
        return mean_pool(self.text_encoder(input_ids=ids, attention_mask=mask).last_hidden_state, mask)


    def forward_text_chunks(self, chunks):
        device = next(self.text_encoder.parameters()).device
        dimension = self.text_encoder.config.hidden_size
        sums = torch.zeros(chunks["unique_count"], dimension, device=device, dtype=torch.float32)
        counts = torch.zeros(chunks["unique_count"], 1, device=device, dtype=torch.float32)
        entries = chunks["entries"]
        width = SETTINGS.get("text_chunk_batch_size", 1)
        for start in range(0, len(entries), width):
            batch = entries[start:start + width]
            length = max(len(x["input_ids"]) for x in batch)
            ids = torch.full((len(batch), length), chunks["pad_token_id"], device=device, dtype=torch.long)
            attention = torch.zeros_like(ids)
            content = torch.zeros_like(ids)
            for index, entry in enumerate(batch):
                size = len(entry["input_ids"])
                ids[index, :size] = torch.tensor(entry["input_ids"], device=device)
                attention[index, :size] = 1
                content[index, :size] = torch.tensor(entry["content_mask"], device=device)
            with torch.no_grad():
                hidden = self.text_encoder(input_ids=ids, attention_mask=attention).last_hidden_state.float()
                weights = content.float().unsqueeze(-1)
                values = (hidden * weights).sum(1)
                sizes = weights.sum(1)
            owners = torch.tensor([x["owner"] for x in batch], device=device)
            sums.index_add_(0, owners, values)
            counts.index_add_(0, owners, sizes)
        mapping = torch.tensor(chunks["mapping"], device=device)
        return (sums / counts.clamp_min(1))[mapping]

    def forward_nodes(self, data):
        """
        Core logic: Reconstruct 4D node tensors from the heterogeneous dictionary batch.
        Input: path_data_dict (from collate_fn)
        Output: node_embeddings [Batch, Max_Paths, Max_Nodes, 768]
        """
        device = next(self.user_encoder.parameters()).device
        dtype = next(self.user_encoder.parameters()).dtype
        # Unpack data from batch dictionary
        mask = data["mask"].to(device)
        # 1. Initialize a zero container for typed node features
        out = torch.zeros(*mask.shape, 768, device=device, dtype=dtype)
        # 2. Inject text features (RoBERTa)
        if data["text_indices"]:
            ti = {k: v.to(device) for k, v in data["text_inputs"].items()} if data["text_inputs"] else None
            # Forward pass through RoBERTa (Flattened) -> [N_txt, 768]
            # Pool only non-padding text tokens
            text_values = self.forward_text_chunks(data["text_chunks"]) if data.get("text_chunks") else mean_pool(self.text_encoder(**ti).last_hidden_state, ti["attention_mask"])
            # List of (b, p, n, flat_idx)
            bi, pi, ni, fi = zip(*data["text_indices"])
            # Scatter calculated text vectors into the 4D node_embeddings container
            out[bi, pi, ni] = text_values[list(fi)].to(dtype)
        # 3. Inject image features (CLIP)
        if data["img_indices"]:
            pixels = data["image_inputs"]["pixel_values"].to(device=device, dtype=next(self.image_encoder.parameters()).dtype)
            # Forward pass through CLIP Vision (Flattened) -> [N_img, 768]
            # Project 768 -> 768 (Alignment layer)
            image_values = self.image_projector(self.image_encoder(pixel_values=pixels).pooler_output)
            # List of (b, p, n, flat_idx)
            bi, pi, ni, fi = zip(*data["img_indices"])
            # Scatter visual vectors into the 4D container
            out[bi, pi, ni] = image_values[list(fi)].to(dtype)
        if data["user_indices"]:
            bi, pi, ni = zip(*data["user_indices"])
            # Shape transition: [N_user, 8] -> [N_user, 768]
            features = data["user_tensor"].to(device=device, dtype=dtype)
            out[bi, pi, ni] = self.user_encoder(features[bi, pi, ni]).to(dtype)
        return out * mask.unsqueeze(-1)

class PathEncoder(nn.Module):
    """
    Compresses a sequence of node embeddings [Seq_Len, Dim] into a path vector [Dim].
    Uses typed Transformer encoding followed by news-conditioned attention pooling.
    """
    def __init__(self, dimension=EMBED_DIM, edge_type_count=None):
        super().__init__()
        self.dimension = dimension
        self.type_embedding = nn.Embedding(len(NODE_TYPES), dimension, padding_idx=0)
        self.edge_embedding = nn.Embedding(len(EDGE_TYPES) if edge_type_count is None else edge_type_count, dimension, padding_idx=0)
        self.position_embedding = nn.Embedding(SETTINGS["max_nodes"], dimension)
        layer = nn.TransformerEncoderLayer(d_model=dimension, nhead=SETTINGS["path_heads"], dim_feedforward=SETTINGS["path_ffn"], dropout=SETTINGS["path_dropout"], activation="gelu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, SETTINGS["path_layers"], enable_nested_tensor=False)

    def forward(self, values, mask, node_types, edge_types, positions, news_query):
        mask = mask.bool()
        active = mask.any(-1)
        vectors = values.new_zeros(values.shape[0], self.dimension)
        attention = values.new_zeros(mask.shape)
        if active.any():
            z = values[active] + self.type_embedding(node_types[active]) + self.edge_embedding(edge_types[active]) + self.position_embedding(positions[active])
            am = mask[active]
            z = z * am.unsqueeze(-1)
            # Transformer forward pass
            hidden = self.transformer(z, src_key_padding_mask=~am)
            # Calculate attention scores for pooling
            scores = (hidden.float() * news_query[active].float().unsqueeze(1)).sum(-1)
            # Mask padding nodes before attention normalization
            # Softmax to get weights [B*NP, L]
            weights = torch.softmax(scores.masked_fill(~am, -torch.inf), -1).to(hidden.dtype)
            # Perform weighted sum to get the final path representation
            vectors[active] = (hidden * weights.unsqueeze(-1)).sum(1).to(vectors.dtype)
            attention[active] = weights.to(attention.dtype)
        return vectors, attention

