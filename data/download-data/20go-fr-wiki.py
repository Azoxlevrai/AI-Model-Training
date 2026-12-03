import subprocess
import sys
import os

# 1. S'assurer que 'datasets' est installé
try:
    import datasets
except ImportError:
    print("Installation de la bibliothèque 'datasets'...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets"])
    import datasets

from datasets import load_dataset

# Créer le dossier de stockage local
output_dir = "./french_llm_data"
os.makedirs(output_dir, exist_ok=True)

output_file_path = os.path.join(output_dir, "corpus_fr_20go.txt")
target_bytes = 20 * (1024 ** 3) # 20 Go

print("Téléchargement du dataset Wikipédia en français (format officiel moderne)...")

# Utilisation du dataset officiel et moderne de Wikipédia
dataset = load_dataset("wikimedia/wikipedia", "20231101.fr", split="train", streaming=True)

current_bytes = 0
if os.path.exists(output_file_path):
    current_bytes = os.path.getsize(output_file_path)

print(f"Écriture des données dans {output_file_path} (Objectif : 20 Go)...")

with open(output_file_path, "a", encoding="utf-8") as f:
    count = 0
    for sample in dataset:
        if current_bytes >= target_bytes:
            print("Objectif de 20 Go atteint !")
            break
            
        text = sample.get("text", "")
        if text.strip():
            f.write(text + "\n<|endoftext|>\n")
            current_bytes += len(text.encode('utf-8'))
            count += 1
            
            if count % 1000 == 0:
                print(f"Progression : {current_bytes / (1024**3):.2f} Go / 20 Go")

print("Téléchargement terminé avec succès !")