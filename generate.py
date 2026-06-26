import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizer import CharTokenizer


device = "cuda" if torch.cuda.is_available() else "cpu"


# =====================
# モデル設定を checkpoint から推測
# =====================

state_dict = torch.load("mini_gpt.pth", map_location=device)

vocab_size, n_embd = state_dict["token_embedding_table.weight"].shape
block_size = state_dict["position_embedding_table.weight"].shape[0]

layer_numbers = set()
for key in state_dict.keys():
    if key.startswith("blocks."):
        layer_numbers.add(int(key.split(".")[1]))

n_layer = len(layer_numbers)

head_numbers = set()
for key in state_dict.keys():
    if key.startswith("blocks.0.sa.heads."):
        head_numbers.add(int(key.split(".")[4]))

n_head = len(head_numbers)

dropout = 0.0

print("モデル設定")
print(f"vocab_size: {vocab_size}")
print(f"block_size: {block_size}")
print(f"n_embd: {n_embd}")
print(f"n_head: {n_head}")
print(f"n_layer: {n_layer}")
print(f"device: {device}")


# =====================
# モデル定義
# =====================

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        out = wei @ v

        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size) for _ in range(num_heads)
        ])

        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()

        head_size = n_embd // n_head

        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head) for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )

        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]

            logits, _ = self(idx_cond)

            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# =====================
# 読み込み
# =====================

tokenizer = CharTokenizer.load("tokenizer.json")

model = MiniGPT()
model.load_state_dict(state_dict)
model.to(device)
model.eval()


# =====================
# 生成
# =====================

while True:
    prompt = input("\n入力文を入れてください。終了する場合は q：\n> ")

    if prompt.lower() == "q":
        break

    if prompt.strip() == "":
        prompt = "私は"

    ids = tokenizer.encode(prompt, add_special_tokens=False)

    x = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.no_grad():
        y = model.generate(
            x,
            max_new_tokens=300,
            temperature=0.8,
            top_k=50
        )

    output = tokenizer.decode(y[0].tolist())

    print("\n--- 生成結果 ---")
    print(output)