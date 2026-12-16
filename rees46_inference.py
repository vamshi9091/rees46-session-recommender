"""CPU inference for a completed REES46_next_item_colab run."""
import json
from pathlib import Path

import torch
from torch import nn

def init_embedding(embedding, std=0.05):
    nn.init.normal_(embedding.weight, mean=0.0, std=std)
    with torch.no_grad():
        embedding.weight[0].zero_()   # padding row stays zero


class GRU4Rec(nn.Module):
    """A GRU encodes the ordered session prefix; item embeddings score candidates."""

    def __init__(self, vocab_size, embedding_dim, hidden, dropout):
        super().__init__()
        self.item_embedding = nn.Embedding(vocab_size + 1, embedding_dim, padding_idx=0)
        init_embedding(self.item_embedding)
        self.dropout = nn.Dropout(dropout)
        self.project = nn.Identity() if hidden == embedding_dim else nn.Linear(hidden, embedding_dim)
        self.gru = nn.GRU(embedding_dim, hidden, batch_first=True)

    def encode(self, sequence):
        outputs, _ = self.gru(self.dropout(self.item_embedding(sequence)))
        lengths = sequence.ne(0).sum(dim=1).clamp(min=1) - 1
        rows = torch.arange(sequence.shape[0], device=sequence.device)
        return self.project(outputs[rows, lengths])


class SASRec(nn.Module):
    """A causal self-attention encoder represents the current session prefix."""

    def __init__(self, vocab_size, embedding_dim, hidden, dropout, max_len, heads, layers):
        super().__init__()
        self.item_embedding = nn.Embedding(vocab_size + 1, embedding_dim, padding_idx=0)
        init_embedding(self.item_embedding)
        self.position_embedding = nn.Embedding(max_len, embedding_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=heads, dim_feedforward=hidden,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)

    def encode(self, sequence):
        batch_size, length = sequence.shape
        positions = torch.arange(length, device=sequence.device).unsqueeze(0).expand(batch_size, -1)
        padding_mask = sequence.eq(0)
        causal_mask = torch.triu(torch.ones(length, length, device=sequence.device, dtype=torch.bool), diagonal=1)
        embedded = self.item_embedding(sequence) + self.position_embedding(positions)
        outputs = self.encoder(embedded, mask=causal_mask, src_key_padding_mask=padding_mask)
        lengths = sequence.ne(0).sum(dim=1).clamp(min=1) - 1
        rows = torch.arange(batch_size, device=sequence.device)
        return outputs[rows, lengths]


class Recommender:
    def __init__(self, folder, architecture):
        folder = Path(folder)
        settings = json.loads((folder / "model_settings.json").read_text())
        self.vocab = json.loads((folder / "item_vocabulary.json").read_text())
        self.products = {idx: int(pid) for pid, idx in self.vocab.items()}
        self.width = settings["max_len"]
        config = settings["best"][architecture]
        args = (len(self.vocab), config["embedding_dim"], config["hidden_size"], config["dropout"])
        if architecture == "GRU4Rec":
            self.model = GRU4Rec(*args)
        elif architecture == "SASRec":
            self.model = SASRec(*args, self.width, settings["sasrec_heads"], settings["sasrec_layers"])
        else:
            raise ValueError("Choose GRU4Rec or SASRec.")
        weights = torch.load(folder / f"{architecture}.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights)
        self.model.eval()

    @torch.inference_mode()
    def recommend(self, session_product_ids):
        # Keep repeated views in order. Ignore unknown IDs as in validation.
        seen = [self.vocab[str(pid)] for pid in session_product_ids if str(pid) in self.vocab]
        recent = seen[-self.width:]
        history = torch.zeros((1, self.width), dtype=torch.long)
        history[0, :len(recent)] = torch.tensor(recent, dtype=torch.long)
        vector = torch.nan_to_num(self.model.encode(history))
        scores = (vector @ self.model.item_embedding.weight.T)[0]
        scores[[0, *seen]] = -torch.inf
        values, indices = scores.topk(min(10, len(self.vocab)))
        return [self.products[i] for i in indices[values.isfinite()].tolist()]

