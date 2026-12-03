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
from datasets import load_dataset, load_dataset_builder
from tqdm import tqdm

from neuron import BobobotLLM

# --- CONFIGURATION DES CHEMINS ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
TOKENIZER_PATH = os.path.join(ROOT_DIR, "data", "tokenizer", "tokenizer.json") # Tokenizer FR
MODEL_SAVE_DIR = os.path.join(ROOT_DIR, "models", "bobobot_v1")
NEURON_FILE_PATH = os.path.join(CURRENT_DIR, "neuron.py")
TRAINING_DATA_FILE = os.path.join(MODEL_SAVE_DIR, "training-data.txt")

# --- DATASET : WIKIPÉDIA FRANÇAIS (ÉTAPE 1) ---
HF_DATASET_NAME = "wikimedia/wikipedia"
HF_DATASET_CONFIG = "20231101.fr" # Version Française
HF_DATASET_SPLIT = "train"
TEXT_COLUMN = "text"

# --- RÉCUPÉRATION DYNAMIQUE DE LA TAILLE DU DATASET ---
print("Recherche des métadonnées du dataset sur Hugging Face...")
try:
    builder = load_dataset_builder(HF_DATASET_NAME, HF_DATASET_CONFIG)
    TOTAL_DATASET_BYTES = builder.info.splits[HF_DATASET_SPLIT].num_bytes
    if TOTAL_DATASET_BYTES is None: TOTAL_DATASET_BYTES = 6.5 * (1024**3)
except Exception:
    TOTAL_DATASET_BYTES = 6.5 * (1024**3) # Estimation de secours : ~6.5 Go

total_gb_str = f"{TOTAL_DATASET_BYTES / (1024**3):.2f} Go"
print(f"Taille totale estimée des données : {total_gb_str}")

# --- HYPERPARAMÈTRES (Bobobot 3.0 : ~460M paramètres) ---
# BLOCK_SIZE passé de 256 à 512 tokens de contexte : nécessaire pour tenir
# une instruction + un peu de raisonnement/résultats d'outils plus tard.
# BATCH_SIZE est réduit en compensation (le coût mémoire des activations
# scale à peu près linéairement avec BLOCK_SIZE, même avec le checkpointing)
# pour rester sous les 12 Go de VRAM. GRADIENT_ACCUMULATION_STEPS est
# augmenté pour garder un batch effectif comparable (nombre de tokens vus
# par pas d'optimisation) : 8*512*4 = 16384, contre 16*256*2 = 8192 avant
# -> on voit même un peu plus de tokens par update, ce qui est bienvenu vu
# le contexte plus long. Si tu as un OOM, redescends BATCH_SIZE à 4 ou 6.
BATCH_SIZE = 8
BLOCK_SIZE = 512
N_EMBD = 1024
N_HEAD = 16
N_LAYER = 32
DROPOUT = 0.2
LEARNING_RATE = 1.5e-4
ITERS_PER_CHUNK = 3000
CHUNK_SIZE_BYTES = int(0.05 * 1024 * 1024 * 1024)  # 50 Mo par bloc
GRADIENT_ACCUMULATION_STEPS = 4
# torch.compile utilise Triton, qui n'est pas installable proprement sur
# Windows natif (il faut WSL ou le package tiers triton-windows). Désactivé
# par défaut ici pour éviter le crash "TritonMissing". Tu peux tenter de
# l'activer avec la variable d'environnement BOBOBOT_COMPILE=1 si tu as
# installé Triton (ex: `pip install triton-windows`) ; le fallback ci-dessous
# désactivera automatiquement le compile s'il échoue quand même à la volée.
USE_COMPILE = os.environ.get("BOBOBOT_COMPILE", "0") == "1"

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

if DEVICE == 'cuda':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True  # optimise les kernels pour des shapes fixes (BATCH_SIZE/BLOCK_SIZE constants)

# bf16 est nativement supporté par l'Ampere (RTX 3060) : pas besoin de
# GradScaler ni des risques de overflow/underflow du fp16.
AMP_DTYPE = torch.bfloat16 if DEVICE == 'cuda' else torch.float32

stop_requested = False

def signal_handler(sig, frame):
    global stop_requested
    if not stop_requested:
        print("\n⚠️ [INTERRUPTION DEMANDÉE] Le programme s'arrêtera proprement à la fin du bloc en cours...")
        stop_requested = True

signal.signal(signal.SIGINT, signal_handler)

print(f"--- INITIALISATION BOBOBOT-3.0 (Étape 1 : Pré-Entraînement Pipeline) ---")
print(f"Périphérique GPU : {DEVICE}")

if os.path.exists(TOKENIZER_PATH):
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=TOKENIZER_PATH)
else:
    tokenizer = AutoTokenizer.from_pretrained("camembert-base")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
VOCAB_SIZE = tokenizer.vocab_size

# --- MODÈLE ---
# Le modèle vient désormais de neuron.py (attention fusionnée SDPA +
# gradient checkpointing). C'était la principale source de lenteur :
# l'ancienne version ici dupliquait un modèle avec 16 têtes d'attention
# calculées une par une en Python, sans Flash Attention.
model = BobobotLLM(
    vocab_size=VOCAB_SIZE,
    block_size=BLOCK_SIZE,
    n_embd=N_EMBD,
    n_head=N_HEAD,
    n_layer=N_LAYER,
    dropout=DROPOUT,
    use_checkpoint=True,
).to(DEVICE)
print(f"Modèle instancié. Paramètres : {sum(p.numel() for p in model.parameters())/1e6:.2f} M")

start_chunk = 0
start_row = 0
total_bytes_processed = 0

model_path = os.path.join(MODEL_SAVE_DIR, "bobobot_model.pt")

if os.path.exists(TRAINING_DATA_FILE) and os.path.exists(model_path):
    print("\n[INFO] Reprise d'un entraînement précédent détectée !")
    # ATTENTION : si ce checkpoint a été entraîné avec l'ANCIENNE architecture
    # (têtes séparées), les noms des poids ne correspondent plus (sa.heads.*
    # vs sa.c_attn) et ce chargement va lever une erreur. Dans ce cas il faut
    # repartir de zéro (l'ancien entraînement était de toute façon très lent
    # à cause du bug corrigé ici) : supprime bobobot_model.pt et training-data.txt.
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    with open(TRAINING_DATA_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("Lignes_Traitees:"): start_row = int(line.split(":")[1].strip())
            elif line.startswith("Blocs_Traites:"): start_chunk = int(line.split(":")[1].strip())
            elif line.startswith("Bytes_Traites:"): total_bytes_processed = int(line.split(":")[1].strip())

    rep_gb = total_bytes_processed / (1024**3)
    rep_pct = (total_bytes_processed / TOTAL_DATASET_BYTES) * 100
    print(f"-> Reprise au Bloc {start_chunk + 1} ({rep_gb:.2f} Go traités / {rep_pct:.2f}% du dataset).")
else:
    print("\n[INFO] Démarrage d'un nouvel entraînement de zéro.")

if USE_COMPILE and DEVICE == 'cuda':
    try:
        model = torch.compile(model)
        print("[OK] torch.compile activé (peut ajouter ~1-2 min de warmup au premier pas).")
    except Exception as e:
        print(f"[INFO] torch.compile indisponible sur cette machine, on continue sans : {e}")

use_fused = True if DEVICE == 'cuda' else False
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, fused=use_fused)

# --- FILES D'ATTENTE ASYNCHRONES ---
token_queue = queue.Queue(maxsize=1)
chunk_semaphore = threading.Semaphore(1)

tqdm.set_lock(threading.RLock())

# --- BARRES DE PROGRESSION ---
pbar_global = tqdm(total=TOTAL_DATASET_BYTES, initial=total_bytes_processed, desc="Progression globale (WIKIPÉDIA)", position=0, unit="B", unit_scale=True)
pbar_dl = tqdm(total=CHUNK_SIZE_BYTES, desc="Téléchargement HF", position=1, unit="B", unit_scale=True)
pbar_tok = tqdm(total=100, desc="Tokenisation CPU", position=2, unit="lignes")
pbar_train = tqdm(total=ITERS_PER_CHUNK, desc="Entraînement GPU", position=3, unit="step")

def cpu_producer_thread():
    """ Thread CPU dédié : Télécharge via HF et tokenise en Rust multi-cœurs """
    try:
        dataset = load_dataset(HF_DATASET_NAME, HF_DATASET_CONFIG, split=HF_DATASET_SPLIT, streaming=True)
        if start_row > 0: dataset = dataset.skip(start_row)
    except Exception as e:
        print(f"\n[ERREUR] Impossible de charger le dataset HF : {e}")
        token_queue.put(None)
        return

    backend_tokenizer = tokenizer.backend_tokenizer
    batch_size_lines = 5000

    current_bytes = 0
    rows_in_chunk = 0
    text_buffer = []
    chunk_idx = start_chunk + 1

    pbar_dl.reset(total=CHUNK_SIZE_BYTES)
    pbar_dl.set_description(f"CPU DL Bloc {chunk_idx}")

    for row in dataset:
        if stop_requested: break

        # On attend l'autorisation du GPU avant de commencer un nouveau bloc
        if current_bytes == 0:
            chunk_semaphore.acquire()

        texte_brut = row.get(TEXT_COLUMN, "")
        if not texte_brut: continue

        b_len = len(texte_brut.encode('utf-8'))
        text_buffer.append(texte_brut)
        current_bytes += b_len
        rows_in_chunk += 1
        pbar_dl.update(b_len)

        # Dès qu'on a atteint la taille du bloc (ex: 50 Mo)
        if current_bytes >= CHUNK_SIZE_BYTES:
            pbar_tok.reset(total=len(text_buffer))
            pbar_tok.set_description(f"CPU Tokenisation Bloc {chunk_idx}")

            tensor_chunks = []
            for i in range(0, len(text_buffer), batch_size_lines):
                if stop_requested: break
                batch_lines = text_buffer[i:i+batch_size_lines]
                encodings = backend_tokenizer.encode_batch(batch_lines)

                batch_tokens = []
                for enc in encodings: batch_tokens.extend(enc.ids)
                tensor_chunks.append(torch.tensor(batch_tokens, dtype=torch.long))
                pbar_tok.update(len(batch_lines))

            if stop_requested: break

            # Assemblage C++ instantané
            data = torch.cat(tensor_chunks)
            token_queue.put((chunk_idx, data, rows_in_chunk, current_bytes))

            chunk_idx += 1
            text_buffer, current_bytes, rows_in_chunk = [], 0, 0

            pbar_dl.reset(total=CHUNK_SIZE_BYTES)
            pbar_dl.set_description(f"CPU DL Bloc {chunk_idx}")

    token_queue.put(None)

producer_thread = threading.Thread(target=cpu_producer_thread, daemon=True)
producer_thread.start()

model.train()
global_step = 0
start_time = time.time()
current_total_rows = start_row
current_total_chunks = start_chunk

while True:
    item = token_queue.get()
    if item is None: break

    chunk_idx, data, rows, byte_size = item

    # Autorise le CPU à télécharger le bloc suivant
    chunk_semaphore.release()

    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    def get_batch(split):
        d = train_data if split == 'train' else val_data
        if len(d) <= BLOCK_SIZE: ix = torch.zeros(BATCH_SIZE, dtype=torch.long)
        else: ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
        x = torch.stack([d[i:i+BLOCK_SIZE] for i in ix])
        y = torch.stack([d[i+1:i+BLOCK_SIZE+1] for i in ix])
        return x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)
    pbar_train.reset(total=ITERS_PER_CHUNK)
    pbar_train.set_description(f"GPU Entraînement Bloc {chunk_idx}")

    for local_iter in range(ITERS_PER_CHUNK):
        xb, yb = get_batch('train')

        try:
            with torch.autocast(device_type=DEVICE, dtype=AMP_DTYPE, enabled=(DEVICE == 'cuda')):
                logits, loss = model(xb, yb)
                loss = loss / GRADIENT_ACCUMULATION_STEPS
        except Exception as e:
            # Filet de sécurité : si torch.compile plante au premier forward
            # (ex: Triton absent/cassé), on repasse en mode eager et on
            # réessaie ce même pas, au lieu de crasher toute la session.
            if hasattr(model, "_orig_mod"):
                print(f"\n[INFO] torch.compile a échoué à l'exécution ({type(e).__name__}: {e}). "
                      f"Retour en mode eager (non compilé).")
                model = model._orig_mod
                torch._dynamo.reset()
                with torch.autocast(device_type=DEVICE, dtype=AMP_DTYPE, enabled=(DEVICE == 'cuda')):
                    logits, loss = model(xb, yb)
                    loss = loss / GRADIENT_ACCUMULATION_STEPS
            else:
                raise

        # bf16 est numériquement stable sans loss scaling -> plus besoin de GradScaler
        loss.backward()

        if (local_iter + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        display_loss = loss.item() * GRADIENT_ACCUMULATION_STEPS
        pbar_train.set_postfix(loss=f"{display_loss:.4f}", step=global_step)
        pbar_train.update(1)
        global_step += 1

    current_total_rows += rows
    total_bytes_processed += byte_size
    current_total_chunks += 1
    pbar_global.update(byte_size)

    del data, train_data, val_data
    torch.cuda.empty_cache()

    if stop_requested:
        print("\n[INFO] Fin du bloc atteinte. Démarrage de la sauvegarde sécurisée...")
        break

pbar_global.close()
pbar_dl.close()
pbar_tok.close()
pbar_train.close()

print("\n--- SAUVEGARDE AUTONOME ---")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

if os.path.exists(model_path):
    backup_path = os.path.join(MODEL_SAVE_DIR, "bobobot_model-backup.pt")
    shutil.copy(model_path, backup_path)
    print(f"[OK] Ancien modèle sauvegardé (Backup).")

# torch.compile enveloppe le modèle dans un OptimizedModule : on sauvegarde
# les poids du modèle d'origine (._orig_mod) pour garder un state_dict propre
# et rechargeable même sans torch.compile.
state_dict = model._orig_mod.state_dict() if hasattr(model, "_orig_mod") else model.state_dict()
torch.save(state_dict, model_path)
print(f"[OK] Nouveaux poids enregistrés.")

if os.path.exists(NEURON_FILE_PATH): shutil.copy(NEURON_FILE_PATH, os.path.join(MODEL_SAVE_DIR, "neuron.py"))
if os.path.exists(TOKENIZER_PATH): shutil.copy(TOKENIZER_PATH, os.path.join(MODEL_SAVE_DIR, "tokenizer.json"))

processed_gb = total_bytes_processed / (1024**3)
total_gb = TOTAL_DATASET_BYTES / (1024**3)
percent_done = (total_bytes_processed / TOTAL_DATASET_BYTES) * 100

with open(TRAINING_DATA_FILE, "w", encoding="utf-8") as f:
    f.write(f"Dataset: {HF_DATASET_NAME} ({HF_DATASET_CONFIG})\n")
    f.write(f"Split: {HF_DATASET_SPLIT}\n")
    f.write(f"Lignes_Traitees: {current_total_rows}\n")
    f.write(f"Bytes_Traites: {total_bytes_processed}\n")
    f.write(f"Progression: {percent_done:.2f}% ({processed_gb:.2f} Go / {total_gb:.2f} Go)\n")
    f.write(f"Blocs_Traites: {current_total_chunks}\n")
print(f"[OK] Historique de progression enregistré ({percent_done:.2f}% atteint).")

elapsed_time = time.time() - start_time
print(f"\n✅ Session d'entraînement terminée proprement en {elapsed_time / 60:.1f} minutes !")