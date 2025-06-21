import numpy as np
import random
import torch


def _onehotencode(s, vocab=None):
    """ Function to one-hot encode a sring.

    :param s: {str} String to encode in one-hot fashion
    :param vocab: vocabulary to use fore encoding, if None, default AAs are used
    :return: one-hot encoded string as a np.array
    """
    if not vocab:
        vocab = ['A', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'Q', 'R', 'S', 'T', 'V', 'W',
                 'Y']##C and P omitted

    # generate translation dictionary for one-hot encoding
    to_one_hot = dict()
    for i, a in enumerate(vocab):
        v = np.zeros(len(vocab))
        v[i] = 1
        to_one_hot[a] = v

    result = []
    for l in s:
        result.append(to_one_hot[l])
    result = np.array(result)
    return np.reshape(result, (1, result.shape[0], result.shape[1])), to_one_hot, vocab

class ScoreHandlerOneHot:
    def __init__(self, window=0, step=2):
        self.sequences = None
        self.scores = None
        self.X = list()
        self.Y = list()
        self.window = window
        self.step = step
        _, self.to_one_hot, self.vocab = _onehotencode('A')
        #self.vocab += ['B', ' ']  # Add 'B' for start and ' ' for padding

    def load_sequences(self, filename):
        """ Method to load peptide sequences and scores from a csv file """
        self.sequences = []
        self.scores = []
        with open(filename) as f:
            next(f)  # Skip header line
            for line in f:
                seq, score = line.strip().split(',')
                self.sequences.append(seq)
                self.scores.append(float(score))

    def one_hot_encode(self):
        """ One-hot encode the entire padded sequence """
        for s in self.sequences:
            self.X.append([self.to_one_hot[char] for char in s])

        self.X = np.array(self.X)
        self.Y = np.array(self.scores)

        print("\nData shape:\nX: " + str(self.X.shape) + "\nY: " + str(self.Y.shape))

    def encode_sequences(self, sequences):
        X = []
        for s in sequences:
            X.append([self.to_one_hot[char] for char in s])

        X = np.array(X)
        return X

def seed_everything(seed=42):
    """
    Seed all relevant random number generators for reproducibility.
    
    Parameters:
    - seed (int): The seed value to use.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # If using multi-GPU.
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
