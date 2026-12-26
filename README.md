# Ground states of Kitaev's quantum double models for every finite group

Zenodo: [doi:10.5281/zenodo.25608422](https://doi.org/10.5281/zenodo.25608422) (all versions).

Yitzchak Shmalo

## Abstract

We determine all infinite-volume ground states of Kitaev's quantum double model on the square lattice for an arbitrary finite group G. They are the mixtures, over the irreducible representations Q = (C, π) of the quantum double D(G), of states in an irreducible representation of the quasi-local algebra whose number of violated constraints takes the smallest value possible there, namely [C ≠ {1}] + [π ≠ triv]. This answers for non-abelian G a question left open after the abelian classification of Cha, Naaijkens and Nachtergaele, and recorded recently by Polo Ojito and Prodan. We also determine when two constraints of the same kind can be violated together. In a ground state two vertex constraints are never violated together. Two face constraints are never violated together when G is abelian, while for every non-abelian G there are pure ground states with exactly two violated faces placed arbitrarily far apart. We state what this suggests for experiments on devices that realize non-abelian topological order.

## Files

- [`main.pdf`](main.pdf), `main.tex`: the paper and its source.
- `checks/check_s3.py`: finite checks of Lemmas 3.1, 4.1, 4.2, 5.1 and 7.1 for G = S3 on small cell complexes. The proofs do not use it.

## Running the check

```
python3 checks/check_s3.py
```

It needs Python 3 and NumPy, runs in under a minute and ends with `all checks passed`. NumPy built on Apple Accelerate may print floating-point warnings from matrix products; the assertions test the values themselves.
