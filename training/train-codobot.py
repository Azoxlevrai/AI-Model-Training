import os
import time
import queue
import threading
import signal
import shutil
import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm

# --- CONFIGURATION DES CHEMINS ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
TOKENIZER_PATH = os.path.join(ROOT_DIR, "data", "tokenizer", "tokenizer-code.json")
MODEL_SAVE_DIR = os.path.join(ROOT_DIR, "models", "codobot_v1")
NEURON_FILE_PATH = os.path.join(CURRENT_DIR, "neuron-codobot.py") # Le script de l'architecture

# Fichier de suivi de l'entraînement
TRAINING_DATA_FILE = os.path.join(MODEL_SAVE_DIR, "training-data.txt")

# --- CONFIGURATION DU DATASET HUGGING FACE (STREAMING) ---
HF_DATASET_NAME = "bigcode/the-stack-smol" # Changez ceci par le dataset Hugging Face de votre choix
HF_DATASET_SPLIT = "train"
TEXT_COLUMN = "content" # Le nom de la colonne qui contient le texte/code dans le dataset

# --- HYPERPARAMÈTRES DU MODÈLE ---
BATCH_SIZE = 16
BLOCK_SIZE = 256
N_EMBD = 512
N_HEAD = 8
N_LAYER = 8
DROPOUT = 0.2
LEARNING_RATE = 3e-4
ITERS_PER_CHUNK = 250   
CHUNK_SIZE_BYTES = int(0.25 * 1024 * 1024 * 1024)  # 0.25 Go (250 Mo)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- OPTIMISATIONS MATÉRIELLES RTX 3000 ---
if DEVICE == 'cuda':
    torch.backends.cuda.matmul.allow_tf32 = True 
    torch.backends.cudnn.allow_tf32 = True

stop_requested = False

def signal_handler(sig, frame):
    global stop_requested
    if not stop_requested:
        print("\n⚠️ [INTERRUPTION DEMANDÉE] Le programme s'arrêtera proprement à la fin du bloc en cours. Veuillez patienter...")
        stop_requested = True

# Interception du signal Ctrl+C
signal.signal(signal.SIGINT, signal_handler)

print(f"--- INITIALISATION CODOBOT-1.0 (Mode Streaming, Reprise & Pipeline x3) ---")
print(f"Périphérique GPU : {DEVICE}")

if os.path.exists(TOKENIZER_PATH):
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=TOKENIZER_PATH)
else:
    tokenizer = AutoTokenizer.from_pretrained("bigcode/starcoder", trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
VOCAB_SIZE = tokenizer.vocab_size

class Head(nn.Module):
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
        return self.dropout(wei) @ self.value(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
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
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class CodobotLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(VOCAB_SIZE, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block(N_EMBD, N_HEAD) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, VOCAB_SIZE)
        self.apply(self._init_weights)
    def _init_weights(self, module):
        if isinstance(module, nn.Linear) or isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if hasattr(module, 'bias') and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=DEVICE))
        x = self.ln_f(self.blocks(x))
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T)) if targets is not None else None
        return logits, loss

model = CodobotLLM().to(DEVICE)
print(f"Modèle instancié. Paramètres : {sum(p.numel() for p in model.parameters())/1e6:.2f} M")

# Historique d'entraînement
start_chunk = 0
start_row = 0
total_bytes_processed = 0

model_path = os.path.join(MODEL_SAVE_DIR, "codobot_model.pt")

if os.path.exists(TRAINING_DATA_FILE) and os.path.exists(model_path):
    print("\n[INFO] Reprise d'un entraînement précédent détectée !")
    # Chargement des poids
    model.load_state_dict(torch.load(model_path, weights_only=True))
    
    # Lecture du fichier d'historique
    with open(TRAINING_DATA_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("Lignes_Traitees:"):
                start_row = int(line.split(":")[1].strip())
            elif line.startswith("Blocs_Traites:"):
                start_chunk = int(line.split(":")[1].strip())
            elif line.startswith("Bytes_Traites:"):
                total_bytes_processed = int(line.split(":")[1].strip())
    print(f"-> Reprise au Bloc {start_chunk + 1} (après avoir ignoré {start_row} lignes).")
else:
    print("\n[INFO] Démarrage d'un nouvel entraînement de zéro.")

use_fused = True if DEVICE == 'cuda' else False
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, fused=use_fused)
scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == 'cuda'))

# Queue 1 : Téléchargement HF (Bloc x+2) -> RAM Brute
raw_queue = queue.Queue(maxsize=1) 
# Queue 2 : RAM Brute -> Tokenisation (Bloc x+1) -> Tensors
token_queue = queue.Queue(maxsize=1) 

tqdm.set_lock(threading.RLock())

# --- Barres de progression persistantes ---
pbar_global = tqdm(initial=start_chunk, desc="Blocs Entraînés", position=0, unit="bloc")
pbar_dl = tqdm(total=CHUNK_SIZE_BYTES, desc="Streaming Data (HF)", position=1, unit="B", unit_scale=True)
pbar_tok = tqdm(total=100, desc="Tokenisation CPU", position=2, unit="lignes")
pbar_train = tqdm(total=ITERS_PER_CHUNK, desc="Entraînement GPU", position=3, unit="step")

def download_thread():
    """ Télécharge depuis HF et empile le texte dans raw_queue (Étage 1) """
    try:
        dataset = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT, streaming=True)
        if start_row > 0:
            dataset = dataset.skip(start_row)
    except Exception as e:
        print(f"\n[ERREUR] Impossible de charger le dataset HF : {e}")
        raw_queue.put(None)
        return

    current_bytes = 0
    rows_in_chunk = 0
    text_buffer = []
    chunk_idx = start_chunk + 1

    pbar_dl.reset(total=CHUNK_SIZE_BYTES)
    pbar_dl.set_description(f"Téléchargement Bloc {chunk_idx}")

    for row in dataset:
        if stop_requested: break
        
        text = row.get(TEXT_COLUMN, "")
        if not text: continue
        
        b_len = len(text.encode('utf-8'))
        text_buffer.append(text)
        current_bytes += b_len
        rows_in_chunk += 1
        pbar_dl.update(b_len)

        if current_bytes >= CHUNK_SIZE_BYTES:
            raw_queue.put((chunk_idx, text_buffer, rows_in_chunk, current_bytes))
            if stop_requested: break
            
            chunk_idx += 1
            text_buffer = []
            current_bytes = 0
            rows_in_chunk = 0
            
            pbar_dl.reset(total=CHUNK_SIZE_BYTES)
            pbar_dl.set_description(f"Téléchargement Bloc {chunk_idx}")
            
    raw_queue.put(None)

def tokenizer_thread():
    """ Convertit le texte brut en Tensors sans bloquer Python (Étage 2) """
    backend_tokenizer = tokenizer.backend_tokenizer
    batch_size_lines = 5000

    while True:
        item = raw_queue.get()
        if item is None or stop_requested:
            token_queue.put(None)
            break
            
        chunk_idx, text_buffer, rows, byte_size = item
        
        pbar_tok.reset(total=len(text_buffer))
        pbar_tok.set_description(f"Tokenisation Bloc {chunk_idx}")
        
        tensor_chunks = []
        for i in range(0, len(text_buffer), batch_size_lines):
            if stop_requested: break
            batch_lines = text_buffer[i:i+batch_size_lines]
            encodings = backend_tokenizer.encode_batch(batch_lines)
            
            # Conversion en tenseur itérative pour éviter le GIL Freeze de Python de 3s
            batch_tokens = []
            for enc in encodings:
                batch_tokens.extend(enc.ids)
            tensor_chunks.append(torch.tensor(batch_tokens, dtype=torch.long))
            pbar_tok.update(len(batch_lines))
            
        if stop_requested:
            token_queue.put(None)
            break
            
        # torch.cat est en pur C++, c'est instantané et sans GIL freeze !
        data = torch.cat(tensor_chunks)
        token_queue.put((chunk_idx, data, rows, byte_size))

# Lancement des processus de fond
thread_dl = threading.Thread(target=download_thread, daemon=True)
thread_tok = threading.Thread(target=tokenizer_thread, daemon=True)
thread_dl.start()
thread_tok.start()

model.train()
global_step = 0
start_time = time.time()

current_total_rows = start_row
current_total_chunks = start_chunk

while True:
    item = token_queue.get()
    if item is None:
        break

    chunk_idx, data, rows, byte_size = item
    
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    def get_batch(split):
        d = train_data if split == 'train' else val_data
        if len(d) <= BLOCK_SIZE:
            ix = torch.zeros(BATCH_SIZE, dtype=torch.long)
        else:
            ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
        x = torch.stack([d[i:i+BLOCK_SIZE] for i in ix])
        y = torch.stack([d[i+1:i+BLOCK_SIZE+1] for i in ix])
        return x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)

    pbar_train.reset(total=ITERS_PER_CHUNK)
    pbar_train.set_description(f"GPU Entraînement Bloc {chunk_idx}")

    for local_iter in range(ITERS_PER_CHUNK):
        xb, yb = get_batch('train')
        
        with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=(DEVICE == 'cuda')):
            logits, loss = model(xb, yb)
        
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        pbar_train.set_postfix(loss=f"{loss.item():.4f}", step=global_step)
        pbar_train.update(1)
        global_step += 1

    current_total_rows += rows
    total_bytes_processed += byte_size
    current_total_chunks += 1
    pbar_global.update(1)
    
    del data, train_data, val_data
    torch.cuda.empty_cache()

    # Si l'utilisateur a appuyé sur Ctrl+C, on s'arrête APRÈS l'entraînement de ce bloc
    if stop_requested:
        print("\n[INFO] Fin du bloc atteinte. Démarrage de la sauvegarde sécurisée...")
        break

pbar_global.close()
pbar_dl.close()
pbar_tok.close()
pbar_train.close()

print("\n--- CRÉATION DU DOSSIER DE SAUVEGARDE AUTONOME ---")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# 1. Sauvegarde des poids du modèle (avec Backup)
if os.path.exists(model_path):
    backup_path = os.path.join(MODEL_SAVE_DIR, "codobot_model-backup.pt")
    shutil.copy(model_path, backup_path)
    print(f"[OK] Ancien modèle sauvegardé dans {backup_path}")

torch.save(model.state_dict(), model_path)
print(f"[OK] Nouveaux poids enregistrés : {model_path}")

# 2. Sauvegarde de l'architecture (neurones)
if os.path.exists(NEURON_FILE_PATH):
    shutil.copy(NEURON_FILE_PATH, os.path.join(MODEL_SAVE_DIR, "neuron-codobot.py"))
    print(f"[OK] Architecture copiée.")

# 3. Sauvegarde du tokenizer
if os.path.exists(TOKENIZER_PATH):
    shutil.copy(TOKENIZER_PATH, os.path.join(MODEL_SAVE_DIR, "tokenizer-code.json"))
    print(f"[OK] Tokenizer copié.")

# 4. Fichier d'historique (pour la reprise)
with open(TRAINING_DATA_FILE, "w", encoding="utf-8") as f:
    f.write(f"Dataset: {HF_DATASET_NAME}\n")
    f.write(f"Split: {HF_DATASET_SPLIT}\n")
    f.write(f"Lignes_Traitees: {current_total_rows}\n")
    f.write(f"Bytes_Traites: {total_bytes_processed}\n")
    f.write(f"Blocs_Traites: {current_total_chunks}\n")
print(f"[OK] Historique de progression enregistré dans {TRAINING_DATA_FILE}")

elapsed_time = time.time() - start_time
print(f"\n✅ Session d'entraînement terminée proprement en {elapsed_time / 60:.1f} minutes !")