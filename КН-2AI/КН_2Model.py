import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd,n_head,context_length,dropout=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim=n_embd//n_head
        self.qkv = nn.Linear(n_embd, 3*n_embd)
        self.proj = nn.Linear(n_embd,n_embd)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", 
            torch.triu(torch.ones(
context_length, context_length, dtype=torch.bool),
diagonal=1),
persistent=False,
)
    def forward(self,x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q=q.view(B,T, self.n_head, self.head_dim).transpose(1,2)
        k=k.view(B,T, self.n_head, self.head_dim).transpose(1,2)
        v=v.view(B,T, self.n_head, self.head_dim).transpose(1,2)
        scores= (q @ k.transpose(-2,-1))/math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.mask[:T,:T], float("-inf"))
        att = F.softmax(scores, dim = -1)
        att = self.dropout(att)
        out = att @ v
        out = out.transpose(1,2).contiguous().view(B, T, C)
        return self.proj(out)


class MLP(nn.Module):
    """Двухслойная сеть внутри блока: расширяем в 4 раза и обратно."""

    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd)
        self.fc2 = nn.Linear(4 * n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    """Один слой трансформера: attention + MLP, каждый с residual-связью."""

    def __init__(self, n_embd, n_head, context_length, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, context_length, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual вокруг attention
        x = x + self.mlp(self.ln2(x))    # residual вокруг MLP
        return x

class GPT(nn.Module):
    def __init__(self,vocab_size, n_embd=128,n_head=4,n_layer=4,context_length=128, dropout=0.0):
        super().__init__()
        self.context_length = context_length
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(context_length, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, context_length, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        # GPT-2 инициализация: маленькие веса, чтобы стартовые логиты не были огромными
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B,T=idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx)+self.pos_emb(pos)
        x= self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, top_k=None, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.context_length:]
            logits,_=self(idx_cond)
            logits = logits[:,-1,:]/temperature
            if top_k is not None:
                v, _ = torch.topk(logits,min(top_k,logits.size(-1)))
                logits[logits<v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id=torch.multinomial(probs,num_samples=1)
            idx = torch.cat([idx,next_id], dim=1)
        return idx
if __name__ == "__main__":
    attn = CausalSelfAttention(64, 4, 128)
    print("attention:", attn(torch.randn(2, 10, 64)).shape)
    block = Block(64, 4, 128)
    print("block:", block(torch.randn(2, 10, 64)).shape)

    model = GPT(vocab_size=256, n_embd=64, n_head=4, n_layer=2, context_length=16)
    x = torch.randint(0, 256, (2, 17))
    logits, loss = model(x[:, :-1], x[:, 1:])
    print("logits:", logits.shape, "loss:", round(loss.item(), 3))
    print("generate:", model.generate(x[:, :4], 5).shape)
