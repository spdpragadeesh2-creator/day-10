import json
import os
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model import PersonalTokenizer, SmallLanguageModel


DATASET_PATH = "personal_slm_dataset.jsonl"
SAVE_DIR = "saved_model"
MODEL_PATH = os.path.join(SAVE_DIR, "model.pt")
VOCAB_PATH = os.path.join(SAVE_DIR, "vocab.json")


class PersonalQADataset(Dataset):
    """Dataset of tokenized (question, answer) pairs for causal LM training."""

    def __init__(
        self, pairs: List[Tuple[str, str]], tokenizer: PersonalTokenizer, max_seq_len: int
    ) -> None:
        self.samples: List[Tuple[List[int], List[int]]] = []
        self.pad_id = tokenizer.pad_id

        for question, answer in pairs:
            q_ids = tokenizer.encode(question)
            a_ids = tokenizer.encode(answer)

            # Sequence layout: <bos> <q> ...question... <a> ...answer... <eos>
            prompt_ids = [tokenizer.bos_id, tokenizer.q_id] + q_ids + [tokenizer.a_id]
            full_ids = prompt_ids + a_ids + [tokenizer.eos_id]

            if len(full_ids) - 1 > max_seq_len:
                full_ids = full_ids[: max_seq_len + 1]

            input_ids = full_ids[:-1]
            target_ids = full_ids[1:]

            # Compute cross-entropy loss only on the answer tokens and <eos>.
            prompt_target_len = max(0, len(prompt_ids) - 1)
            masked_targets = [
                -100 if i < prompt_target_len else tok
                for i, tok in enumerate(target_ids)
            ]
            self.samples.append((input_ids, masked_targets))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.samples[idx]


def collate_batch(
    batch: List[Tuple[List[int], List[int]]], pad_id: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(inp) for inp, _ in batch)
    batch_inputs: List[List[int]] = []
    batch_targets: List[List[int]] = []
    batch_masks: List[List[bool]] = []

    for inp, tgt in batch:
        pad_len = max_len - len(inp)
        batch_inputs.append(inp + [pad_id] * pad_len)
        batch_targets.append(tgt + [-100] * pad_len)
        batch_masks.append([True] * len(inp) + [False] * pad_len)

    return (
        torch.tensor(batch_inputs, dtype=torch.long),
        torch.tensor(batch_targets, dtype=torch.long),
        torch.tensor(batch_masks, dtype=torch.bool),
    )


def load_jsonl_dataset(path: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            question = record["question"].strip()
            answer = record["answer"].strip()
            pairs.append((question, answer))
    if not pairs:
        raise ValueError(f"No training samples found in {path}")
    return pairs


def train() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pairs = load_jsonl_dataset(DATASET_PATH)
    all_texts = [text for pair in pairs for text in pair]

    tokenizer = PersonalTokenizer()
    tokenizer.build_vocab(all_texts)

    max_seq_len = 128
    dataset = PersonalQADataset(pairs, tokenizer, max_seq_len=max_seq_len)
    dataloader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, tokenizer.pad_id),
    )

    model = SmallLanguageModel(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=512,
        max_seq_len=max_seq_len,
        dropout=0.1,
        pad_id=tokenizer.pad_id,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device}")
    print(f"Dataset samples: {len(dataset)}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 200
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_batches = 0

        for input_ids, target_ids, attention_mask in dataloader:
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            attention_mask = attention_mask.to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask=attention_mask)
            loss = criterion(logits.view(-1, tokenizer.vocab_size), target_ids.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_batches += 1

        avg_loss = total_loss / max(1, total_batches)
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f}")

    os.makedirs(SAVE_DIR, exist_ok=True)
    tokenizer.save(VOCAB_PATH)
    torch.save(
        {
            "model_config": model.get_config(),
            "model_state_dict": model.state_dict(),
        },
        MODEL_PATH,
    )
    print(f"\nSaved vocabulary to: {VOCAB_PATH}")
    print(f"Saved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
