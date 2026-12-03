import subprocess
import sys

def install_and_import(package, pip_name=None):
    if pip_name is None:
        pip_name = package
    try:
        __import__(package)
        print(f"[OK] La bibliothèque '{package}' est déjà installée.")
    except ImportError:
        print(f"[INSTALL] '{package}' est introuvable. Installation en cours...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
        print(f"[SUCCÈS] '{package}' a été installée avec succès.")

def setup_pytorch_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[OK] PyTorch est déjà installé avec CUDA activé ! Carte détectée : {torch.cuda.get_device_name(0)}")
            return
        else:
            print("[INFO] PyTorch est installé mais tourne en mode CPU. Passage à la version CUDA...")
    except ImportError:
        print("[INFO] PyTorch n'est pas installé.")

    print("[INSTALL] Désinstallation de l'ancienne version de PyTorch (si présente)...")
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "torch", "torchvision", "torchaudio", "-y"])

    print("[INSTALL] Installation de PyTorch compatible GPU (CUDA 12.1)...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", 
        "torch", "torchvision", "torchaudio", 
        "--index-url", "https://download.pytorch.org/whl/cu121"
    ])
    
    import torch
    if torch.cuda.is_available():
        print(f"[SUCCÈS] PyTorch CUDA configuré avec succès ! Carte active : {torch.cuda.get_device_name(0)}")
    else:
        print("[ATTENTION] PyTorch a été installé, mais CUDA ne répond pas. L'entraînement fonctionnera sur le CPU.")

if __name__ == "__main__":
    print("--- Vérification et installation des dépendances du LLM ---")
    
    # 1. Configuration automatique de PyTorch avec la RTX 3060 (CUDA)
    setup_pytorch_cuda()
    
    # 2. Vérification de Hugging Face tokenizers
    install_and_import("tokenizers", "tokenizers")
    
    # 3. Vérification de Hugging Face datasets
    install_and_import("datasets", "datasets")
    
    print("\nToutes les dépendances sont prêtes ! Vous pouvez lancer votre entraînement.")