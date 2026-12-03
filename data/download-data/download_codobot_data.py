import os
from dotenv import load_dotenv
from huggingface_hub import login
from datasets import load_dataset
from tqdm import tqdm

# --- CHARGEMENT DU FICHIER .ENV DEPUIS LA RACINE ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".env"))

load_dotenv(dotenv_path=ENV_PATH)

# --- CONFIGURATION ---
OUTPUT_CORPUS = os.path.abspath(os.path.join(CURRENT_DIR, "..", "french_llm_data", "corpus_code_5go.txt"))
TARGET_SIZE_BYTES = 5 * 1024 * 1024 * 1024  # Objectif de 5 Go

def download_and_format_code():
    token = os.environ.get("tokenhf")
    if not token:
        raise ValueError(f"La variable 'tokenhf' est introuvable dans le fichier .env")
    
    login(token=token)
    
    print("Connexion au dataset de code massif (The Stack)...")
    os.makedirs(os.path.dirname(OUTPUT_CORPUS), exist_ok=True)
    
    # Mode streaming
    dataset = load_dataset("bigcode/the-stack", data_dir="data/python", split="train", streaming=True)
    
    total_bytes = 0
    file_count = 0
    skipped_count = 0

    print(f"Début du téléchargement et écriture dans : {OUTPUT_CORPUS}")
    print(f"Objectif : {TARGET_SIZE_BYTES / (1024**3):.1f} Go de code source.\n")

    with open(OUTPUT_CORPUS, "w", encoding="utf-8", errors="ignore") as f_out:
        with tqdm(total=TARGET_SIZE_BYTES, unit='B', unit_scale=True, unit_divisor=1024, desc="Téléchargement Code") as pbar:
            # On parcourt le dataset avec un filet de sécurité pour attraper les fichiers corrompus/signalés
            iterator = iter(dataset)
            
            while total_bytes < TARGET_SIZE_BYTES:
                try:
                    item = next(iterator)
                    code_content = item.get("content", "")
                    file_path_name = item.get("max_stars_repo_path", "unknown_file.py")
                    
                    if code_content.strip():
                        chunk = f"code fichier : {file_path_name}\n{code_content}\n\n<|endofcode|>\n\n"
                        chunk_bytes = len(chunk.encode('utf-8'))
                        
                        f_out.write(chunk)
                        total_bytes += chunk_bytes
                        file_count += 1
                        
                        pbar.update(chunk_bytes)
                        
                except StopIteration:
                    print("\nFin du dataset atteinte.")
                    break
                except Exception:
                    # Si un fichier pose problème (comme celui signalé comme unsafe), on l'ignore et on continue !
                    skipped_count += 1
                    continue

    print(f"\n[SUCCÈS] Corpus de code CODOBOT prêt !")
    print(f"- Fichiers de code intégrés : {file_count}")
    print(f"- Fichiers suspects/ignorés : {skipped_count}")
    print(f"- Poids total : {total_bytes / (1024**3):.2f} Go")
    print(f"- Enregistré dans : {OUTPUT_CORPUS}")

if __name__ == "__main__":
    download_and_format_code()