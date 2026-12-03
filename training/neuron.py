import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

# --- HYPERPARAMÈTRES BOBOBOT 3.0 (~460M Paramètres) ---
# Ces valeurs par défaut ne servent que si BobobotLLM est instancié sans
# configuration explicite (ex: script d'inférence autonome). train.py passe
# désormais ses propres valeurs au constructeur, ce qui évite toute
# divergence entre les deux fichiers (c'était la cause du bug de vitesse).
VOCAB_SIZE = 32000   # Taille estimée du vocabulaire Camembert/FR
BATCH_SIZE = 8
BLOCK_SIZE = 512     # contexte suffisant pour instructions + tool-use basique
N_EMBD = 1024
N_HEAD = 16
N_LAYER = 32
DROPOUT = 0.2

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class CausalSelfAttention(nn.Module):
    """ Self-attention multi-têtes calculée en un seul batch via
    F.scaled_dot_product_attention (Flash Attention quand disponible) :
    - une seule projection QKV au lieu de 16*3 nn.Linear
    - aucune matrice (B, T, T) matérialisée explicitement en mémoire
    - un seul kernel CUDA fusionné au lieu de 16 lancés en série
    """
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.n_embd = n_embd
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        head_size = C // self.n_head
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))

class FeedForward(nn.Module):
    """ Couche linéaire simple suivie d'une non-linéarité """
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Bloc Transformer : Communication (Attention) + Calcul (FeedForward) """
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.sa = CausalSelfAttention(n_embd, n_head, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class BobobotLLM(nn.Module):
    """ Le modèle linguistique Bobobot complet.

    Tous les hyperparamètres sont passés explicitement au constructeur
    (plutôt que figés au niveau du module) afin que train.py puisse
    instancier le modèle avec le VOCAB_SIZE réel du tokenizer et garder les
    deux fichiers strictement synchronisés.
    """
    def __init__(self, vocab_size=VOCAB_SIZE, block_size=BLOCK_SIZE, n_embd=N_EMBD,
                 n_head=N_HEAD, n_layer=N_LAYER, dropout=DROPOUT, use_checkpoint=True):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # ModuleList (et non Sequential) : nécessaire pour appliquer le
        # gradient checkpointing bloc par bloc dans forward().
        self.blocks = nn.ModuleList([Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.use_checkpoint = use_checkpoint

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
        device = idx.device  # évite toute dépendance à la variable globale DEVICE

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))

        x = tok_emb + pos_emb

        for block in self.blocks:
            if self.use_checkpoint and self.training:
                # Ne garde pas les activations intermédiaires du bloc en mémoire ;
                # elles sont recalculées au backward. Coûte ~20-30% de calcul en
                # plus mais libère beaucoup de VRAM -> permet de monter BATCH_SIZE
                # au lieu de dépendre autant de l'accumulation de gradient.
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss