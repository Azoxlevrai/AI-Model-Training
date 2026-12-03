import os
import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import AutoTokenizer

# --- CONFIGURATION DU MATÉRIEL ET DES HYPERPARAMÈTRES ---
BATCH_SIZE = 16      # Réduit légèrement pour s'adapter à la RTX 3060 avec un gros vocabulaire
BLOCK_SIZE = 256     # Longueur maximale de contexte (fenêtre de tokens)
N_EMBD = 512         # Richesse sémantique
N_HEAD = 8           # Nombre de têtes d'attention (512 / 8 = 64)
N_LAYER = 8          # Profondeur du réseau
DROPOUT = 0.2        # Régularisation
LEARNING_RATE = 3e-4 # Taux d'apprentissage classique
MAX_ITERS = 5000     # Nombre d'étapes d'entraînement
EVAL_INTERVAL = 500
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Utilisation du périphérique : {DEVICE}")

# --- CHARGEMENT DU TOKENIZER DE CODE (StarCoder) ---
# Assurez-vous que le chemin pointe vers votre fichier tokenizer-code.json ou le dossier
TOKENIZER_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "tokenizer"))

print("Chargement du tokenizer StarCoder...")
try:
    # Si c'est un fichier JSON local ou un dossier
    tokenizer = AutoTokenizer.from_pretrained("bigcode/starcoder", trust_remote_code=True)
except Exception as e:
    print(f"Avertissement lors du chargement en ligne, tentative locale : {e}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)

# Définition du pad_token si manquant
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

VOCAB_SIZE = tokenizer.vocab_size
print(f"Taille du vocabulaire du Tokenizer : {VOCAB_SIZE}")


class Head(nn.Module):
    """ Une seule tête d'auto-attention (Self-Attention) """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        
        v = self.value(x)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    """ Plusieurs têtes d'attention en parallèle """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    """ Réseau de neurones classique après l'attention (GELU optimisé pour le code) """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """ Un bloc complet de Transformer (Attention + FeedForward) """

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


class CodobotLLM(nn.Module):
    """ Modèle global CODOBOT-1.0 spécialisé dans le code source """

    def __init__(self):
        super().__init__()
        self.vocab_size = VOCAB_SIZE
        self.token_embedding_table = nn.Embedding(VOCAB_SIZE, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        
        self.blocks = nn.Sequential(*[Block(N_EMBD, N_HEAD) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, VOCAB_SIZE)

        # Initialisation des poids pour une meilleure convergence
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx) # (B, T, N_EMBD)
        pos_emb = self.position_embedding_table(torch.arange(T, device=DEVICE)) # (T, N_EMBD)
        x = tok_emb + pos_emb
        
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits_view = logits.view(B * T, C)
            targets_view = targets.view(B * T)
            loss = F.cross_entropy(logits_view, targets_view)

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=0.7):
        """ Génération de code token par token avec température """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


if __name__ == "__main__":
    print("Initialisation du réseau CODOBOT-1.0...")
    model = CodobotLLM().to(DEVICE)
    print(f"Modèle créé avec succès ! Paramètres totaux : {sum(p.numel() for p in model.parameters())/1e6:.2f} Millions")