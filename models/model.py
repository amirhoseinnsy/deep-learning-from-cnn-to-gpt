import torch
import torch.nn as nn
import math
from data.data_loader import CharTokenizer
import torch.nn.functional as F


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size=1000, n_embd=1024):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, n_embd)

    def forward(self, x):
        return self.embedding(x)


class PositionalEncoding(nn.Module):
    def __init__(self, n_embd=1024, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, n_embd)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, n_embd, 2).float() *
                             (-math.log(10000.0) / n_embd))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class GPTModel(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_decoder_layers, block_size):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, n_embd))
        self.decoder_blocks = nn.ModuleList([
            nn.ModuleDict({
                'masked_attn': nn.MultiheadAttention(n_embd, n_head, dropout=0.1, batch_first=True),
                'norm1': nn.LayerNorm(n_embd),
                'ff': nn.Sequential(
                    nn.Linear(n_embd, 4 * n_embd),
                    nn.ReLU(),
                    nn.Linear(4 * n_embd, n_embd)
                ),
                'norm2': nn.LayerNorm(n_embd)
            }) for _ in range(n_decoder_layers)
        ])
        self.ln_final = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        batch_size, seq_len = idx.size()
        device = idx.device

        tok_emb = self.tok_emb(idx)
        pos_emb = self.pos_emb[:, :seq_len, :]
        x = tok_emb + pos_emb

        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()

        for block in self.decoder_blocks:
            attn_out, _ = block['masked_attn'](x, x, x, attn_mask=mask)
            x = block['norm1'](x + attn_out)
            ff_out = block['ff'](x)
            x = block['norm2'](x + ff_out)

        x = self.ln_final(x)
        return self.head(x)

    def generate(self, idx, max_new_tokens, num_beams=3,
                 eos_token_id=None, length_penalty=1.0,
                 pad_token_id=0):
        device = idx.device

        beams = [(idx, 0.0, idx.size(1))]
        finished = []

        for step in range(max_new_tokens):
            new_beams = []
            for seq, score, length in beams:
                if eos_token_id is not None and seq[0, -1].item() == eos_token_id:
                    finished.append((seq, score / (length**length_penalty)))
                    continue

                seq_cond = seq[:, -self.block_size:]
                with torch.inference_mode():
                    logits = self(seq_cond)[:, -1, :]               
                    log_probs = torch.log_softmax(logits, dim=-1)    

                    log_probs[0, pad_token_id] = -float('inf')

                    if eos_token_id is not None and step < 3:
                        log_probs[0, eos_token_id] -= 10.0

                    top_lp, top_idx = torch.topk(log_probs, num_beams, dim=-1)
                    for lp, token in zip(top_lp[0], top_idx[0]):
                        new_seq = torch.cat([seq, token.view(1,1)], dim=1)
                        new_beams.append((new_seq, score + lp.item(), length + 1))

            beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:num_beams]
            if not beams:
                break

        for seq, score, length in beams:
            finished.append((seq, score / (length**length_penalty)))

        best_seq = sorted(finished, key=lambda x: x[1], reverse=True)[0][0]
        return best_seq

@torch.no_grad()
def generate(
    model: nn.Module,
    start_token: int,
    max_new_tokens: int,
    block_size: int,
    temperature: float = 0.1,
    top_k: int = None,
    device: torch.device = None
):
    if device is None:
        device = next(model.parameters()).device

    input_ids = torch.tensor([[start_token]], dtype=torch.long, device=device)

    model.eval()
    for _ in range(max_new_tokens):
        seq_len = input_ids.size(1)
        if seq_len > block_size:
            input_ids = input_ids[:, -block_size:]
            seq_len = block_size

        logits = model(input_ids)               
        logits = logits[:, -1, :]            

        logits = logits / temperature

        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            min_topk = v[:, -1].unsqueeze(1)
            logits = torch.where(
                logits < min_topk,
                torch.full_like(logits, -float('Inf')),
                logits
            )

        probs = F.softmax(logits, dim=-1)        
        next_id = torch.multinomial(probs, num_samples=1) 

        input_ids = torch.cat([input_ids, next_id], dim=1) 

    return input_ids

@torch.no_grad()
def generate_beam(
    model: nn.Module,
    start_id: int,
    eos_id: int,
    max_new_tokens: int,
    block_size: int,
    beam_width: int = 5,
    length_penalty: float = 1.0,
    device: torch.device = None
):

    if device is None:
        device = next(model.parameters()).device

    beams = [(torch.tensor([start_id], device=device), 0.0)]

    for _ in range(max_new_tokens):
        candidates = []
        for seq, score in beams:
            if seq[-1].item() == eos_id:
                candidates.append((seq, score))
                continue

            inp = seq.unsqueeze(0)
            if inp.size(1) > block_size:
                inp = inp[:, -block_size:]

            logits = model(inp)[:, -1, :]
            log_probs = F.log_softmax(logits, dim=-1).squeeze(0)
            topk_lp, topk_ids = torch.topk(log_probs, beam_width)

            for lp, tok_id in zip(topk_lp.tolist(), topk_ids.tolist()):
                new_seq = torch.cat([seq, torch.tensor([tok_id], device=device)])
                candidates.append((new_seq, score + lp))

        beams = sorted(
            candidates,
            key=lambda x: x[1] / ((len(x[0]) ** length_penalty) if length_penalty > 0 else 1.0),
            reverse=True
        )[:beam_width]

    best_seq = beams[0][0].unsqueeze(0)
    return best_seq
