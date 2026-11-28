import random


def controls(sequences, n=500, seed=0):
    """(real, shuffled): two lists of `id`/`sequence` rows drawn from `sequences`.

    real is `n` proteins unchanged (normally the test split); shuffled is the same proteins with
    residues permuted, so length and composition match and only residue order differs. Use `n`
    equal to the size of the generated set being compared.
    """
    rng = random.Random(seed)
    chosen = rng.sample(list(sequences), min(n, len(sequences)))

    real = [{"id": f"real_{i}", "sequence": sequence}
            for i, sequence in enumerate(chosen)]
    shuffled = [{"id": f"shuffled_{i}", "sequence": "".join(rng.sample(sequence, len(sequence)))}
                for i, sequence in enumerate(chosen)]
    return real, shuffled
