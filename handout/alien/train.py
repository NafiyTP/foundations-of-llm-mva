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

from .checkpoint import save_checkpoint
from .data import build_vocabulary, encode, find_codon_length, load_split
from .model import ModelConfig, TransformerLM, count_parameters


def get_batch(data: torch.Tensor, batch_size: int, generator: torch.Generator | None = None):
    """A batch of batch_size sequences drawn at random (with replacement) from the rows of data, of shape (N, T).
    Returns (x, y), each of shape (batch_size, T - 1): x is the sequence without its last codon, y without its
    first codon, so that y[:, t] is the codon that follows x[:, t]. Use `generator` for the random draw."""
    N,T = data.shape 

    indices = torch.randint(0,N, size=(batch_size,), generator=generator)
    x= data[indices, :-1]
    y = data[indices,1:]
    return x,y


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy loss, for logits of shape (N, V) and targets of shape (N,) (token ids).
    Do not use F.cross_entropy or F.log_softmax. It must be stable for large logits."""
    
    res = logits[torch.arange(logits.shape[0]), targets]
    
    loss = -torch.mean(  res-torch.logsumexp(logits, dim=-1))
    return loss 


def amino_acid_accuracy(logits: torch.Tensor, targets: torch.Tensor, amino_acid_of: torch.Tensor) -> float:
    """Accuracy at the level of amino acids, for logits of shape (N, V) and targets of shape (N,).

    amino_acid_of[i] is the amino acid (an integer from 0 to A - 1) of codon i. The probability of an amino acid is
    the sum of the probabilities (softmax of the logits) of its codons. A prediction is correct when the most
    probable amino acid is the amino acid of the target codon."""
    probs = torch.softmax(logits,dim = -1)

    

    M = torch.nn.functional.one_hot(amino_acid_of).float()
    aa_probs = (probs @ M).argmax(dim=-1) 
    
    accuracy = ((aa_probs == amino_acid_of[targets]).float()).mean().item()
    return accuracy 






if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1.Loading / encoding of data
    train_lines = load_split("train")
    valid_lines = load_split("valid")
    codon_length = find_codon_length(train_lines)
    vocabulary = build_vocabulary(train_lines, codon_length)

    train_data = encode(train_lines, vocabulary, codon_length).to(device)
    valid_data = encode(valid_lines, vocabulary, codon_length).to(device)
    train_eval = train_data[:2000]

    vocab_size = len(vocabulary)
    model = TransformerLM(ModelConfig(vocab_size=vocab_size)).to(device)
    print(f"Nombre de paramètres : {count_parameters(model)}")

    batch_size = 16
    eval_batch_size = 128
    num_steps = 100000
    eval_interval = 100
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    generator = torch.Generator(device=device).manual_seed(42)
    best_val_loss = float('inf')
    amino_acid_of = torch.arange(vocab_size, device=device)  # we are not given one for the moment 
    patience = 5 
    patience_count = 0
    # 3. Training loop
    model.train()
    train_loss =[]
    train_acc =[]
    val_loss =[]
    val_acc =[]
    for step in range(num_steps + 1):
        if step % eval_interval == 0:
            model.eval()
            with torch.no_grad():
                #Evaluation on train eval
                train_loss_sum, train_acc_sum, train_tokens = 0.0, 0.0, 0
                for i in range(0, train_eval.shape[0], eval_batch_size):
                    batch = train_eval[i : i + eval_batch_size]
                    logits = model(batch[:, :-1])[:, 1:].reshape(-1, vocab_size)
                    targets = batch[:, 1:][:, 1:].reshape(-1)
                    n = targets.shape[0]
                    train_loss_sum += cross_entropy(logits, targets).item() * n
                    train_acc_sum += amino_acid_accuracy(logits, targets, amino_acid_of) * n
                    train_tokens += n

                # Evaluation of valid data
                val_loss_sum, val_acc_sum, val_tokens = 0.0, 0.0, 0
                for i in range(0, valid_data.shape[0], eval_batch_size):
                    batch = valid_data[i : i + eval_batch_size]
                    logits = model(batch[:, :-1])[:, 1:].reshape(-1, vocab_size)
                    targets = batch[:, 1:][:, 1:].reshape(-1)
                    n = targets.shape[0]
                    val_loss_sum += cross_entropy(logits, targets).item() * n
                    val_acc_sum += amino_acid_accuracy(logits, targets, amino_acid_of) * n
                    val_tokens += n
               

            print(
                f"Step {step:4d} | "
                f"Train loss: {train_loss_sum / train_tokens:.4f}, acc: {train_acc_sum / train_tokens:.4f} | "
                f"Valid loss: {val_loss_sum / val_tokens:.4f}, acc: {val_acc_sum / val_tokens:.4f}"
            )
            train_acc.append(train_acc_sum / train_tokens)
            train_loss.append(train_loss_sum / train_tokens)
            val_acc.append(val_acc_sum / val_tokens)
            val_loss.append(val_loss_sum / val_tokens)
            
            if val_loss_sum / val_tokens < best_val_loss:
                patience_count = 0
                best_val_loss = val_loss_sum / val_tokens 
                save_checkpoint(model, "checkpoints/generic/", step, vocabulary)
            else:
                patience_count +=1
                if patience_count>=patience:
                   
                    break
                 
            model.train()

        if step == num_steps:
           
            break


        X, Y = get_batch(train_data, batch_size, generator)
        optimizer.zero_grad()

        pred = model(X)
        loss = cross_entropy(
            pred[:, 1:].reshape(-1, vocab_size),
            Y[:, 1:].reshape(-1),
        )
        loss.backward()
        optimizer.step()
    historiques = { "train_loss" : train_loss, "train_acc":train_acc, "val_loss":val_loss, "val_acc": val_acc}
    with open("checkpoints/generic/historiques.json", "w") as f:
        json.dump(historiques,f)