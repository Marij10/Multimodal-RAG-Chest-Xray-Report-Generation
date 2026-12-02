"""Train the explicit image-report cross-attention reranker.

This script reuses the repository's MedDataset and its existing batch format.
The original retriever is loaded first and frozen.  The new reranker is then
trained with the same target indices, but it scores query-image/candidate-
report pairs directly.
"""

import argparse
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm, trange
from transformers import get_cosine_schedule_with_warmup

try:
    import wandb
except ImportError:  # wandb is optional for this training script.
    wandb = None

from data import MedDataset
from multi_model import CrossAttentionReranker
from utils import get_img_patch_token_size, load_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json(path: str):
    with open(path, "r") as handle:
        return json.load(handle)


def load_pickle(path: str):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def trainable_state_dict(model: torch.nn.Module):
    """Save only the newly trainable layers, not the frozen CLIP/T5 weights."""
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    examples = 0

    for batch in tqdm(data_loader, desc="validation", leave=False):
        query_images = batch["query_image_inputs"].to(device)
        targets = batch["targets"].to(device).long()

        scores = model(
            query_images=query_images,
            candidate_report_inputs=batch["pos_neg_report_inputs"],
        )
        loss = F.cross_entropy(scores, targets)
        predictions = scores.argmax(dim=1)

        loss_sum += loss.item()
        correct += (predictions == targets).sum().item()
        examples += targets.numel()

    if examples == 0:
        return 0.0, 0.0
    return loss_sum / max(len(data_loader), 1), correct / examples


def train_one_epoch(
    model,
    data_loader,
    optimizer,
    scheduler,
    device,
    gradient_accumulation_steps: int,
    epoch: int,
):
    model.train()
    loss_sum = 0.0
    correct = 0
    examples = 0
    optimizer.zero_grad(set_to_none=True)

    progress = tqdm(data_loader, desc=f"epoch {epoch}")
    for step, batch in enumerate(progress):
        query_images = batch["query_image_inputs"].to(device)
        targets = batch["targets"].to(device).long()

        # Scores have shape [number_of_queries, number_of_candidates].
        scores = model(
            query_images=query_images,
            candidate_report_inputs=batch["pos_neg_report_inputs"],
        )
        loss = F.cross_entropy(scores, targets)
        scaled_loss = loss / gradient_accumulation_steps
        scaled_loss.backward()

        should_update = (
            (step + 1) % gradient_accumulation_steps == 0
            or (step + 1) == len(data_loader)
        )
        if should_update:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        predictions = scores.argmax(dim=1)
        loss_sum += loss.item()
        correct += (predictions == targets).sum().item()
        examples += targets.numel()
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{correct / max(examples, 1):.3f}",
        )

    return loss_sum / max(len(data_loader), 1), correct / max(examples, 1)


def build_loaders(args, device):
    train_data = load_json(args.train_path)
    valid_data = load_json(args.valid_path)
    train_pos = load_pickle(args.train_pos_path)
    train_neg = load_pickle(args.train_neg_path)
    valid_pos = load_pickle(args.valid_pos_path)
    valid_neg = load_pickle(args.valid_neg_path)

    tokenizer, base_model, image_processor = load_model(args, device)
    base_model.to(device)

    if args.pretrained_model_path:
        checkpoint = torch.load(
            args.pretrained_model_path, map_location=device
        )
        state = checkpoint.get("model", checkpoint)
        missing, unexpected = base_model.load_state_dict(
            state, strict=False
        )
        print(
            f"Loaded base retriever checkpoint: "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )

    image_patch_token_size = (
        args.image_patch_token_size
        if args.image_patch_token_size > 0
        else get_img_patch_token_size(args.clip_model_name)
    )

    train_dataset = MedDataset(
        image_processor,
        tokenizer,
        train_data,
        train_pos,
        train_neg,
        image_patch_token_size,
    )
    valid_dataset = MedDataset(
        image_processor,
        tokenizer,
        train_data,
        valid_pos,
        valid_neg,
        image_patch_token_size,
        valid_data,
    )

    train_loader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=args.train_batch_size,
        num_workers=args.num_workers,
        collate_fn=train_dataset.Collector,
        drop_last=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        sampler=SequentialSampler(valid_dataset),
        batch_size=args.valid_batch_size,
        num_workers=args.num_workers,
        collate_fn=valid_dataset.Collector,
        drop_last=False,
    )
    return base_model, train_loader, valid_loader, image_patch_token_size


def main(args):
    set_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    if wandb is not None and args.wandb_name:
        wandb.init(name=args.wandb_name, config=vars(args))

    base_model, train_loader, valid_loader, patch_count = build_loaders(
        args, device
    )

    reranker = CrossAttentionReranker(
        base_retriever=base_model,
        image_patch_token_size=patch_count,
        num_attention_heads=args.cross_attention_heads,
        dropout=args.cross_attention_dropout,
        strip_image_placeholders=not args.no_strip_image_placeholders,
    ).to(device)

    if args.train_backbone:
        reranker.unfreeze_backbone()
        print("WARNING: CLIP/T5 backbone is trainable.")
    else:
        print("CLIP/T5 backbone is frozen.")

    trainable = [p for p in reranker.parameters() if p.requires_grad]
    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable),
    )
    for name, parameter in reranker.named_parameters():
        if parameter.requires_grad:
            print("  trainable:", name, tuple(parameter.shape))

    updates_per_epoch = max(
        (len(train_loader) + args.gradient_accumulation_steps - 1)
        // args.gradient_accumulation_steps,
        1,
    )
    total_updates = updates_per_epoch * args.num_train_epochs
    warmup_updates = int(args.warmup_ratio * total_updates)

    optimizer = optim.AdamW(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.98),
        eps=1e-6,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_updates,
        num_training_steps=total_updates,
    )

    output_path = Path(args.out_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    epochs_without_improvement = 0

    for epoch in trange(args.num_train_epochs, desc="training"):
        train_loss, train_acc = train_one_epoch(
            reranker,
            train_loader,
            optimizer,
            scheduler,
            device,
            args.gradient_accumulation_steps,
            epoch,
        )
        valid_loss, valid_acc = evaluate(
            reranker, valid_loader, device
        )
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f} valid_loss={valid_loss:.4f} "
            f"valid_acc={valid_acc:.4f}"
        )

        if wandb is not None and args.wandb_name:
            wandb.log(
                {
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "valid_loss": valid_loss,
                    "valid_acc": valid_acc,
                    "learning_rate": scheduler.get_last_lr()[0],
                }
            )

        if valid_acc > best_accuracy:
            best_accuracy = valid_acc
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "best_accuracy": best_accuracy,
                    "image_patch_token_size": patch_count,
                    "model": trainable_state_dict(reranker),
                },
                output_path,
            )
            print(f"Saved reranker checkpoint to {output_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.early_stop:
                print("Early stopping.")
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the image-report cross-attention reranker."
    )
    parser.add_argument("--out_path", required=True)
    parser.add_argument("--train_path", required=True)
    parser.add_argument("--valid_path", required=True)
    parser.add_argument("--train_pos_path", required=True)
    parser.add_argument("--train_neg_path", required=True)
    parser.add_argument("--valid_pos_path", required=True)
    parser.add_argument("--valid_neg_path", required=True)
    parser.add_argument("--wandb_name", default=None)
    parser.add_argument(
        "--t5_model_name", default="OpenMatch/t5-ance"
    )
    parser.add_argument(
        "--clip_model_name",
        default="openai/clip-vit-base-patch32",
    )
    parser.add_argument("--pretrained_model_path", default=None)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--valid_batch_size", type=int, default=8)
    parser.add_argument(
        "--gradient_accumulation_steps", type=int, default=1
    )
    parser.add_argument("--num_train_epochs", type=int, default=3)
    # Kept for compatibility with the repository's original train.sh.
    parser.add_argument("--early_stop", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=None)
    # The original script calls this argument warmup_steps but uses it as a
    # fraction of total updates.  Accept it as an alias for compatibility.
    parser.add_argument("--warmup_steps", type=float, default=None)
    parser.add_argument("--cross_attention_heads", type=int, default=8)
    parser.add_argument(
        "--cross_attention_dropout", type=float, default=0.1
    )
    parser.add_argument("--image_patch_token_size", type=int, default=-1)
    parser.add_argument(
        "--no_strip_image_placeholders",
        action="store_true",
        help="Use this only if reports are tokenized without image slots.",
    )
    parser.add_argument(
        "--train_backbone",
        action="store_true",
        help="Also fine-tune the existing CLIP/T5 retriever.",
    )
    parsed_args = parser.parse_args()
    if parsed_args.warmup_ratio is None:
        parsed_args.warmup_ratio = (
            parsed_args.warmup_steps
            if parsed_args.warmup_steps is not None
            else 0.1
        )
    main(parsed_args)
