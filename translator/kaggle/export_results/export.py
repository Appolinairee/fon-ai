import os, shutil

# Localise la sortie du kernel de fine-tune monté comme input
roots = []
for base in ["/kaggle/input", os.path.expanduser("~/input")]:
    if os.path.isdir(base):
        for d in os.listdir(base):
            roots.append(os.path.join(base, d))
print("inputs:", roots)

# On ne garde que le répertoire du modèle final (hors ckpt/)
copied = []
for root in roots:
    for dirpath, dirnames, files in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "ckpt"]
        # ignorer les checkpoints à tous les niveaux
        if "checkpoint-" in dirpath:
            continue
        for f in files:
            src = os.path.join(dirpath, f)
            rel = os.path.relpath(src, root)
            dst = os.path.join("/kaggle/working", rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            copied.append((rel, os.path.getsize(src)))

print("copied:", len(copied))
for c, s in sorted(copied):
    print(f" - {c} ({s/1e6:.1f} MB)")
