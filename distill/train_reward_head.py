"""Reference head-only fine-tuning with a verifiable binary reward."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from release_data import first_error_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-model", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True,
                        help="Separate labeled training solutions; do not use ProcessBench evaluation files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output file already exists. Choose a new path.")
    if min(args.epochs, args.batch_size, args.max_length) < 1 or not args.learning_rate > 0:
        parser.error("Epochs, batch size, max length and learning rate must be positive.")
    try:
        problems = json.loads(args.train_data.read_text(encoding="utf-8"))
        records = list(first_error_records(problems))
        if not records:
            raise ValueError("No verified training steps found")
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from step4_build_student_model import DistillPRM
    from step5_train_distillpRM import DistillPRMDataset, collate_fn

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = DistillPRMDataset(records, tokenizer, max_length=args.max_length)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, pad_token_id=tokenizer.pad_token_id),
    )

    model = DistillPRM(model_name_or_path=args.student_model).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint.get("model", checkpoint))
    del checkpoint
    model.requires_grad_(False).eval()
    model.score_head.requires_grad_(True).train()
    optimizer = torch.optim.AdamW(model.score_head.parameters(), lr=args.learning_rate)

    for epoch in range(args.epochs):
        correct_probability = 0.0
        for batch in loader:
            with torch.no_grad():
                hidden = model.get_last_token_hidden(
                    batch["input_ids"].to(device), batch["attention_mask"].to(device),
                ).float()
            score = torch.sigmoid(model.score_head(hidden)).squeeze(-1)
            labels = batch["hard_label"].to(device)
            # Expected binary reward of a Bernoulli correctness decision.
            reward = labels * score + (1 - labels) * (1 - score)
            optimizer.zero_grad()
            (1 - reward.mean()).backward()
            optimizer.step()
            correct_probability += reward.detach().sum().item()
        print(f"Epoch {epoch + 1}: mean expected reward {correct_probability / len(dataset):.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete checkpoint without replacing an existing output.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory, "checkpoint.pt")
        torch.save({"model": model.state_dict(), "stage": "reference-reward-head"}, temporary)
        os.link(temporary, args.output)


if __name__ == "__main__":
    main()
