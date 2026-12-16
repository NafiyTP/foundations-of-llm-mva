"""Part 3: training.

The three functions at the top are unit-tested. The training script below them is yours to write and organize as
you like (here, in a notebook, or in other files); the grader only sees the checkpoints it produces, saved with
alien.checkpoint.save_checkpoint.
"""

import argparse
import json
import os
import time

import torch

from .checkpoint import save_checkpoint, load_checkpoint
from .data import build_vocabulary, encode, find_codon_length, load_split
from .model import ModelConfig, TransformerLM, count_parameters


def get_batch(data: torch.Tensor, batch_size: int, generator: torch.Generator | None = None):
    """A batch of batch_size sequences drawn at random (with replacement) from the rows of data, of shape (N, T).
    Returns (x, y), each of shape (batch_size, T - 1): x is the sequence without its last codon, y without its
    first codon, so that y[:, t] is the codon that follows x[:, t]. Use `generator` for the random draw."""
    N, T = data.shape

    indices = torch.randint(0, N, size=(batch_size,), generator=generator)
    x = data[indices, :-1]
    y = data[indices, 1:]
    return x, y


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy loss, for logits of shape (N, V) and targets of shape (N,) (token ids).
    Do not use F.cross_entropy or F.log_softmax. It must be stable for large logits."""

    res = logits[torch.arange(logits.shape[0]), targets]

    loss = -torch.mean(res - torch.logsumexp(logits, dim=-1))
    return loss


def amino_acid_accuracy(logits: torch.Tensor, targets: torch.Tensor, amino_acid_of: torch.Tensor) -> float:
    """Accuracy at the level of amino acids, for logits of shape (N, V) and targets of shape (N,).

    amino_acid_of[i] is the amino acid (an integer from 0 to A - 1) of codon i. The probability of an amino acid is
    the sum of the probabilities (softmax of the logits) of its codons. A prediction is correct when the most
    probable amino acid is the amino acid of the target codon."""
    probs = torch.softmax(logits, dim=-1)

    M = torch.nn.functional.one_hot(amino_acid_of).float()
    aa_probs = (probs @ M).argmax(dim=-1)

    accuracy = ((aa_probs == amino_acid_of[targets]).float()).mean().item()
    return accuracy


# based on the preset you are choosing.
#   python -m alien.train --preset generic
#   python -m alien.train --preset focused --seed 0

PRESETS = {
    "generic": dict(cfg=dict(d_model=128, n_layers=2, n_heads=4, d_mlp=512, attn_window=0),
                    steps=50_000, lr=1e-3, wd=1.0, batch_size=64, n_train=None),
    "focused": dict(cfg=dict(d_model=16, n_layers=1, n_heads=4, d_mlp=512, attn_window=2),
                    steps=100_000, lr=1e-3, wd=1.0, batch_size=64, n_train=2000),
}
AMINO_PATH = "logs/amino_acids.json"


@torch.no_grad()
def evaluate(model, data, vocab_size, amino_acid_of, bs=128):
    loss_sum, acc_sum, tokens = 0.0, 0.0, 0
    for i in range(0, data.shape[0], bs):
        batch = data[i : i + bs]
        logits = model(batch[:, :-1])[:, 1:].reshape(-1, vocab_size)
        targets = batch[:, 2:].reshape(-1)
        n = targets.shape[0]
        loss_sum += cross_entropy(logits, targets).item() * n
        acc_sum += amino_acid_accuracy(logits, targets, amino_acid_of) * n
        tokens += n
    return loss_sum / tokens, acc_sum / tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=list(PRESETS), default="generic")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--wd", type=float)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--n_train", type=int)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--patience_after_gen", type=int, default=50)
    parser.add_argument("--init", default=None)
    parser.add_argument("--wd_after", type=float, default=None)
    parser.add_argument("--loss_max", type=float, default=None)
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    for k in ["steps", "lr", "wd", "batch_size", "n_train"]:
        if getattr(args, k) is None:
            setattr(args, k, preset[k])

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Données
    train_lines = load_split("train")
    valid_lines = load_split("valid")
    codon_length = find_codon_length(train_lines)
    vocabulary = build_vocabulary(train_lines, codon_length)
    vocab_size = len(vocabulary)

    train_all = encode(train_lines, vocabulary, codon_length).to(device)
    valid_data = encode(valid_lines, vocabulary, codon_length).to(device)
    train_data = train_all if args.n_train is None else train_all[: args.n_train]
    train_eval = train_all[:2000]

    if os.path.exists(AMINO_PATH):
        with open(AMINO_PATH) as f:
            amino_acid_of = torch.tensor(json.load(f)["amino_acid_of"], device=device)
    else:
        assert args.preset == "generic", f"{AMINO_PATH} manquant : faire la Part 4 d'abord"
        amino_acid_of = torch.arange(vocab_size, device=device)

    # 2. Modèle
    cfg = ModelConfig(vocab_size=vocab_size, **preset["cfg"])
    model = TransformerLM(cfg).to(device)
    if args.init is not None:
        model.load_state_dict(load_checkpoint(args.init)[0].state_dict())
    print(f"Nombre de paramètres : {count_parameters(model)}")
    assert count_parameters(model) <= 1_000_000

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    generator = torch.Generator().manual_seed(args.seed)

    os.makedirs("logs", exist_ok=True)
    log_path = f"logs/{args.preset}_seed{args.seed}.json"
    hist = {"step": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
            "memorization_step": None, "generalization_step": None}
    best_acc = -1.0
    best_val_loss = float("inf")
    memorized_saved = False
    patience_count = 0
    t0 = time.time()

    # 3. Entraînement
    model.train()
    for step in range(args.steps + 1):
        if step % args.eval_interval == 0:
            model.eval()
            tr_loss, tr_acc = evaluate(model, train_eval, vocab_size, amino_acid_of)
            va_loss, va_acc = evaluate(model, valid_data, vocab_size, amino_acid_of)
            model.train()
            for k, v in zip(["step", "train_loss", "train_acc", "val_loss", "val_acc"],
                            [step, tr_loss, tr_acc, va_loss, va_acc]):
                hist[k].append(v)
            print(f"Step {step:6d} | Train loss: {tr_loss:.4f}, acc: {tr_acc:.4f} | "
                  f"Valid loss: {va_loss:.4f}, acc: {va_acc:.4f} | {time.time() - t0:.0f}s", flush=True)

            if args.preset == "generic":
                if va_loss < best_val_loss:
                    best_val_loss = va_loss
                    save_checkpoint(model, "checkpoints/generic", step, vocabulary)
            else:
                if hist["memorization_step"] is None and tr_acc >= 0.99:
                    hist["memorization_step"] = step
                if not memorized_saved and tr_acc >= 0.995 and va_acc <= 0.10:
                    save_checkpoint(model, "checkpoints/focused_memorized", step, vocabulary)
                    memorized_saved = True
                if hist["generalization_step"] is None and va_acc >= 0.99:
                    hist["generalization_step"] = step
                    if args.wd_after is not None:
                        for g in optimizer.param_groups:
                            g["weight_decay"] = args.wd_after
                if hist["generalization_step"] is not None:
                    if args.loss_max is not None:
                        better = va_loss <= args.loss_max and (va_acc > best_acc or (va_acc == best_acc and va_loss < best_val_loss))
                    else:
                        better = va_acc >= 0.99 and va_loss < best_val_loss
                    if better:
                        best_acc = va_acc
                        best_val_loss = va_loss
                        patience_count = 0
                        save_checkpoint(model, "checkpoints/focused_final", step, vocabulary)
                    else:
                        patience_count += 1

            with open(log_path, "w") as f:
                json.dump(hist, f)
            if patience_count >= args.patience_after_gen:
                break

        if step == args.steps:
            break

        X, Y = get_batch(train_data, args.batch_size, generator)
        optimizer.zero_grad()
        pred = model(X)
        loss = cross_entropy(pred.reshape(-1, vocab_size), Y.reshape(-1))
        loss.backward()
        optimizer.step()

    if args.preset == "focused":
        print(f"memorization_step = {hist['memorization_step']} | "
              f"generalization_step = {hist['generalization_step']} | memorized sauvegardé : {memorized_saved}")