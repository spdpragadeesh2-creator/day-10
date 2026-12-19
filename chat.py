import os
import sys

import torch

from model import PersonalTokenizer, SmallLanguageModel


SAVE_DIR = "saved_model"
MODEL_PATH = os.path.join(SAVE_DIR, "model.pt")
VOCAB_PATH = os.path.join(SAVE_DIR, "vocab.json")


def load_model_and_tokenizer(device: torch.device):
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VOCAB_PATH):
        raise FileNotFoundError(
            "Trained model or vocabulary not found. Run 'python train.py' first."
        )

    tokenizer = PersonalTokenizer.load(VOCAB_PATH)
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    config = checkpoint["model_config"]

    model = SmallLanguageModel(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer


def answer_question(
    model: SmallLanguageModel,
    tokenizer: PersonalTokenizer,
    question: str,
    device: torch.device,
    max_new_tokens: int = 64,
) -> str:
    q_ids = tokenizer.encode(question.strip())
    prompt = [tokenizer.bos_id, tokenizer.q_id] + q_ids + [tokenizer.a_id]

    # Ensure prompt fits within the model's maximum context window.
    if len(prompt) >= model.max_seq_len:
        prompt = prompt[-(model.max_seq_len - 1) :]

    prompt_tensor = torch.tensor([prompt], dtype=torch.long, device=device)
    output_ids = model.generate(
        prompt_tensor,
        eos_id=tokenizer.eos_id,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )

    generated_ids = output_ids[0, len(prompt) :].tolist()
    if tokenizer.eos_id in generated_ids:
        generated_ids = generated_ids[: generated_ids.index(tokenizer.eos_id)]

    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model, tokenizer = load_model_and_tokenizer(device)
    except FileNotFoundError as exc:
        print(exc)
        sys.exit(1)

    print("Personal Small Language Model (offline mode)")
    print("Ask a question about me. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        response = answer_question(model, tokenizer, question, device)
        print(f"SLM: {response}\n")


if __name__ == "__main__":
    main()
