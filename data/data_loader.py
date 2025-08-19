import torch
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
from collections import Counter

SPECIALS = ['<pad>', '<unk>', '<start>', '<end>']
PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = range(len(SPECIALS))
UNK_IDX = 1 

def tokenizer(text):
    text = text.lower()
    return list(text)

def build_vocab(texts, max_vocab=5000):
    counter = Counter()
    for text in texts:
        counter.update(tokenizer(text))
    
    vocab = {tok: idx for idx, tok in enumerate(SPECIALS)}
    
    for token, _ in counter.most_common(max_vocab - len(SPECIALS)):
        vocab[token] = len(vocab)
    
    return vocab

def numericalize(tokens, vocab):
    return [vocab.get(token, UNK_IDX) for token in tokens]

class FriendsTextDataset(Dataset):
    def __init__(self, path, vocab=None, max_len=32):

        df = pd.read_csv(path)
        if 'text' not in df.columns:
            raise ValueError("CSV must contain a 'text' column.")
        self.texts = df['text'].dropna().tolist()

        self.max_len = max_len
        self.vocab = build_vocab(self.texts) if vocab is None else vocab

        self.data = []
        for line in self.texts:
            tokens = ["<start>"] + tokenizer(line)[:max_len-2] + ["<end>"] 
            ids = numericalize(tokens, self.vocab)
            if len(ids) < max_len:
                ids += [PAD_IDX] * (max_len - len(ids))
            self.data.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def collate_batch(batch):
    return torch.stack(batch, dim=0)

def get_loaders(path="data/dataset/friends.csv", batch_size=16, max_len=32, train_split=0.9, seed=42):
    torch.manual_seed(seed)

    dataset = FriendsTextDataset(path=path, max_len=max_len)
    vocab = dataset.vocab

    train_len = int(train_split * len(dataset))
    val_len = len(dataset) - train_len

    train_set, val_set = random_split(dataset, [train_len, val_len])

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    return train_loader, val_loader, vocab
    
class CharTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.idx2tok = {idx: tok for tok, idx in vocab.items()}
        self.eos_token_id = vocab['<end>']
        self.sos_token_id = vocab['<start>']
        self.pad_token_id = vocab['<pad>']
        self.unk_token_id = vocab['<unk>']

    def encode(self, text: str):
        tokens = ['<start>'] + tokenizer(text) + ['<end>']
        indices = [self.vocab.get(token, self.unk_token_id) for token in tokens]
        return torch.tensor(indices, dtype=torch.long).unsqueeze(0)

    def decode(self, indices: torch.Tensor, skip_prompt_len: int = 0):
        indices = indices.squeeze(0).tolist()
        result = []
        for idx in indices[skip_prompt_len:]:
            if idx == self.eos_token_id:
                break
            if idx != self.pad_token_id:
                result.append(self.idx2tok.get(idx, '<unk>'))
        return ''.join(result) if result else '<empty>'