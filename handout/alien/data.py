"""Part 1: reading the genome.

The corpus is a list of lines of letters, one sequence per line. The functions below find the codons and turn the
lines into tensors of token ids. Token id i is the i-th codon of the vocabulary, sorted in alphabetical order.
"""

import torch
from huggingface_hub import hf_hub_download

REPO = "dlouapre/alien-genome"


def load_split(split: str) -> list[str]:
    """The lines of `train.txt` or `valid.txt` (split = "train" or "valid"), downloaded from the Hugging Face Hub.
    Provided."""
    path = hf_hub_download(REPO, f"{split}.txt", repo_type="dataset")
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]

def find_codon_length(lines: list[str]) -> int:
    """The length of the codons (in letters) in which the lines are written.

    You may assume that every line is a whole number of codons and starts with a codon, that codons all have the
    same length (at most 10 letters), that the codons in use are at most a tenth of all the strings of that length
    that the alphabet allows, and that the corpus holds at least a few thousand codons."""
    len_sequence = len(lines[0])
    alphabet_len = len(set("".join(lines)))
    for i in range(1,11):
        seen = set()

        if len_sequence%i != 0:
            continue
        else:
            for v in lines:
                for j in range(0,len_sequence, i):
                    seen.add(v[j:j+i])
            if len(seen) > 0.1*alphabet_len ** i:
                continue 
            else:
                return i 


def split_into_codons(line: str, codon_length: int) -> list[str]:
    """The codons of one line, in order."""
    assert len(line) % codon_length ==0 
    output = []

    for j in range(0,len(line),codon_length):
        output.append(line[j:j+codon_length])
    return output 



def build_vocabulary(lines: list[str], codon_length: int) -> list[str]:
    """All the distinct codons that appear in the lines, sorted in alphabetical order."""
    seen = set()
    seq_len = len(lines[0])
    for v in lines:
        for j in range(0,seq_len,codon_length):
                seen.add(v[j:j+codon_length])
    output = sorted(seen)
    return output 


def encode(lines: list[str], vocabulary: list[str], codon_length: int) -> torch.Tensor:
    """A tensor of token ids of shape (number of lines, codons per line), dtype torch.long. All lines have the
    same length. The token id of a codon is its index in `vocabulary`."""
    indexes = {}
    for i in range(len(vocabulary)): # they're all distinct
        indexes[vocabulary[i]] = i 

    # we assume all codons of our lines are inside the vocabulary.
    seq_len = len(lines[0]) # all of the same length 
    output = torch.zeros(size= (len(lines), seq_len//codon_length), dtype= torch.long)
    for i in range(len(lines)):
        line = lines[i]
        for j in range(0,seq_len, codon_length):
            index = indexes[line[j:j+codon_length]]
            output[i][j//codon_length] = index 
    return output 
            


