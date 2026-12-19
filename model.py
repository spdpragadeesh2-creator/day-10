import json
import math
import re
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<q>", "<a>", "<eos>"]


class PersonalTokenizer:
    """Custom word-and-punctuation tokenizer built solely from the user's dataset."""

    TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[.'-][A-Za-z0-9]+)*|[^\w\s]")

    def __init__(self, vocab: Optional[Dict[str, int]] = None) -> None:
        if vocab is None:
            self.token_to_id: Dict[str, int] = {
                tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)
            }
        else:
            self.token_to_id = dict(vocab)

        self.id_to_token: Dict[int, str] = {
            idx: tok for tok, idx in self.token_to_id.items()
        }
        self._build_lowercase_lookup()

    def _build_lowercase_lookup(self) -> None:
        self.lower_to_id: Dict[str, int] = {}
        for tok, idx in self.token_to_id.items():
            if tok in SPECIAL_TOKENS:
                continue
            low = tok.lower()
            # Prefer an exact lowercase token if one exists in the vocabulary.
            if low not in self.lower_to_id or tok == low:
                self.lower_to_id[low] = idx

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def q_id(self) -> int:
        return self.token_to_id["<q>"]

    @property
    def a_id(self) -> int:
        return self.token_to_id["<a>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        return cls.TOKEN_PATTERN.findall(text.strip())

    def build_vocab(self, texts: List[str]) -> None:
        for text in texts:
            for token in self.tokenize(text):
                if token not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[token] = idx
                    self.id_to_token[idx] = token
        self._build_lowercase_lookup()

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for token in self.tokenize(text):
            if token in self.token_to_id:
                ids.append(self.token_to_id[token])
            else:
                ids.append(self.lower_to_id.get(token.lower(), self.unk_id))
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        tokens: List[str] = []
        special_set = set(SPECIAL_TOKENS)
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "<unk>")
            if skip_special_tokens and tok in special_set:
                continue
            tokens.append(tok)

        if not tokens:
            return ""

        no_space_before = {".", ",", "!", "?", ";", ":", ")", "]", "}"}
        no_space_after = {"(", "[", "{"}

        parts: List[str] = [tokens[0]]
        for tok in tokens[1:]:
            if tok in no_space_before or parts[-1] in no_space_after:
                parts.append(tok)
            else:
                parts.append(" " + tok)
        return "".join(parts)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.token_to_id}, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "PersonalTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(vocab=data["vocab"])


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention implemented from scratch."""

    def __init__(
        self, d_model: int, n_heads: int, max_seq_len: int, dropout: float
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask)

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Prevent attending to future tokens.
        mask = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # Prevent attending to <pad> tokens when padding mask is provided.
        if key_padding_mask is not None:
            # key_padding_mask: True for valid tokens, False for <pad>
            pad_mask = key_padding_mask[:, None, None, :]
            scores = scores.masked_fill(~pad_mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = attn_weights @ v
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.resid_dropout(self.out_proj(out))


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout1(self.act(self.fc1(x)))
        return self.dropout2(self.fc2(x))


class TransformerBlock(nn.Module):
    """A single decoder-only Transformer block with Pre-LayerNorm."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_seq_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), key_padding_mask=key_padding_mask)
        x = x + self.ffn(self.ln2(x))
        return x


class SmallLanguageModel(nn.Module):
    """Small decoder-only Transformer language model built from scratch."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 512,
        max_seq_len: int = 128,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.dropout_rate = dropout
        self.pad_id = pad_id

        # Token and positional embeddings.
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.embed_dropout = nn.Dropout(dropout)

        # Stack of Transformer blocks.
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, d_ff, max_seq_len, dropout)
                for _ in range(n_layers)
            ]
        )

        # Final normalization and linear output layer projecting to vocabulary logits.
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Explicitly initialize all model weights randomly.
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        _, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}"
            )

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embed_dropout(x)

        for block in self.blocks:
            x = block(x, key_padding_mask=attention_mask)

        x = self.final_ln(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        eos_id: int,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        self.eval()
        generated = prompt_ids.clone()

        for _ in range(max_new_tokens):
            context = generated[:, -self.max_seq_len :]
            logits = self(context)
            next_token_logits = logits[:, -1, :]

            if temperature <= 0.0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_token_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)
            if int(next_token.item()) == eos_id:
                break

        return generated

    def get_config(self) -> Dict[str, int | float]:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "d_ff": self.d_ff,
            "max_seq_len": self.max_seq_len,
            "dropout": self.dropout_rate,
            "pad_id": self.pad_id,
        }
