"""Parts 4 and 6: reading the trained models.

All functions take and return numpy arrays (use tensor.detach().cpu().numpy() to convert a tensor).
"""

import numpy as np


def find_synonyms(vectors: np.ndarray) -> list[tuple[int, int]]:
    """Pairs of rows that are each other's most similar row, by cosine similarity after subtracting the mean row.

    vectors has shape (n, d), with one row per codon (for example rows of the embedding matrix). Returns the
    sorted list of pairs (i, j) with i < j such that j is the most similar row to i and i is the most similar row
    to j (a row is never compared with itself)."""
    n,d = vectors.shape
    vectors = vectors - np.mean(vectors,axis=0, keepdims=True)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    cosine = vectors @ vectors.T

    np.fill_diagonal(cosine,float('-inf'))

    best = np.argmax(cosine, axis=1)
    output = []
    for i in range(n):

        if best[int(best[i])] ==i and int(best[i])>i:
            output.append((min(i,best[i]), max(i,best[i])))
    return output 
    



def fourier_energy(rows: np.ndarray) -> np.ndarray:
    """Share of the energy of each frequency k = 1 .. (p-1)/2, for rows of shape (p, d) given in their order
    x = 0 .. p-1 (p odd).

    Subtract the mean row, then compute F[k] = sum_x rows[x] exp(-2 i pi k x / p), a vector of d complex numbers.
    The energy of frequency k is |F[k]|^2 + |F[p-k]|^2, summed over the d dimensions (k and p - k describe the
    same circle). Returns the (p-1)/2 energies divided by their sum."""
    p = rows.shape[0]
    centered = rows-np.mean(rows,axis =0)
    F=  np.fft.fft(centered,axis=0)
    energies = np.array([
        np.sum(np.abs(F[k])**2 + np.abs(F[p-k])**2)
        for k in range(1, (p+1)//2)
    ])
    return energies / np.sum(energies)



def find_rule(sequences: np.ndarray, p: int) -> tuple[int, int, int]:
    """The coefficients (a, b, c), each in 0 .. p-1, of the rule x_t = (a x_{t-1} + b x_{t-2} + c) mod p that every
        sequence follows. sequences has shape (n, T) and holds integers mod p. You may assume that the rule exists and
        is unique."""
    sequences = np.asarray(sequences, dtype=np.int64)
    x0 = sequences[:, :-2].ravel()
    x1 = sequences[:, 1:-1].ravel()
    x2 = sequences[:, 2:].ravel()
    m = min(len(x2), 2000)
    for a in range(p):
        for b in range(p):
            c = (x2[0] - a * x1[0] - b * x0[0]) % p
            if np.all((a * x1[:m] + b * x0[:m] + c - x2[:m]) % p == 0):
                if np.all((a * x1 + b * x0 + c - x2) % p == 0):
                    return int(a), int(b), int(c)
    raise ValueError("aucune regle trouvee")



        
                    
