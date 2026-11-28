import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader

FAMILIES = ("AcyP", "HPr", "HU")
AA = "ACDEFGHIKLMNPQRSTVWY"
special_tokens = ["<PAD>", "<BOS>", "<EOS>"]
total_tokens = list(special_tokens) + list(AA)
IGNORE_INDEX = -1  # what F.cross_entropy(ignore_index=...) must be given for the generative task

class ProteinDataset(Dataset):
    """Protein sequences and their families, tokenized for next-token prediction.

    Attributes: vocab, fam_to_idx, df (raw CSV), tokens (N x max_length), tokens_shifted
    (targets: tokens shifted left by one, IGNORE_INDEX past the end), labels (N), lengths.

    ``dataset[i]`` returns ``(x, x_shifted, y, length)`` where ``length`` counts residues only.
    """

    def __init__(self, path_to_data):
        self.vocab = dict(zip(total_tokens, range(len(total_tokens))))
        self.fam_to_idx = dict(zip(FAMILIES, range(len(FAMILIES))))

        self.df = pd.read_csv(path_to_data)
        self.max_length = 127 + 2    #Longest sequence + <BOS> / <EOS>

        self.tokens, self.tokens_shifted, self.labels, self.lengths = [], [], [], []
        for sequence, label in self.df[["sequence", "family"]].values:
            tokens = self.encode(sequence)
            length = len(sequence)
            shifted_tokens = self.shift_tokens(tokens, length)
            self.tokens.append(tokens)
            self.tokens_shifted.append(shifted_tokens)
            self.labels.append(self.fam_to_idx[label])
            self.lengths.append(length)

        self.tokens = torch.stack(self.tokens)
        self.tokens_shifted = torch.stack(self.tokens_shifted)
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def encode(self, sequence):
        """Convert a string of residues to a tensor of token ids."""
        tokens = [self.vocab[residue] for residue in sequence]
        # Integer ids: nn.Embedding and F.cross_entropy both refuse a float tensor. <PAD> is id 0,
        # so the zeros are already the padding and only <BOS>/<EOS>/the residues are written in.
        x = torch.zeros(self.max_length, dtype=torch.long)
        x[0] = self.vocab["<BOS>"]
        x[1:len(tokens)+1] = torch.tensor(tokens, dtype=torch.long)
        x[len(tokens)+1] = self.vocab["<EOS>"]
        return x

    def decode(self, tokens):
        """Convert a tensor of token ids to a string of residues.

        Special tokens and IGNORE_INDEX are dropped, so decoding x or x_shifted gives the protein.
        """
        idx_to_vocab = {index: token for token, index in self.vocab.items()}
        residues = set(AA)
        return "".join(idx_to_vocab[int(token)] for token in tokens
                       if idx_to_vocab.get(int(token)) in residues)

    def shift_tokens(self, tokens : torch.Tensor, length : int):
        """Shift tokens to the left by one for the generative task."""
        shifted_tokens = torch.ones_like(tokens) * IGNORE_INDEX
        shifted_tokens[:length + 1] = tokens[1:length + 2] 
        return shifted_tokens

    @property
    def vocab_size(self):
        """Size of a model's embedding table and output layer."""
        return len(self.vocab)

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        label = self.labels[index]
        length = self.lengths[index]
        x = self.tokens[index]
        x_shifted = self.tokens_shifted[index]
        return x, x_shifted, label, length

    def __repr__(self):
        return f"ProteinDataset(num_samples={len(self)}, vocab_size={self.vocab_size}, num_classes={len(self.fam_to_idx)}, max_length={self.max_length})"