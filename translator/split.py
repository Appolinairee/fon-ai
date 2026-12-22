#!/usr/bin/env python3
"""Split train/val stratifié de pairs_v1.parquet.

- stratification par `source` (chaque corpus conserve sa proportion)
- val ~2% par source (min 20, max 2000 par source)
- seed fixe 42 -> reproductible
- sortie : data_curation/train.parquet, val.parquet + rapport

Usage: .venv/bin/python split.py [--val-frac 0.02]
"""
import os, argparse
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_curation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-frac", type=float, default=0.02)
    args = ap.parse_args()

    df = pd.read_parquet(os.path.join(OUT, "pairs_v1.parquet"))
    rng = __import__("numpy").random.default_rng(42)

    train_parts, val_parts = [], []
    rows = []
    for src, g in df.groupby("source"):
        n_val = int(round(len(g) * args.val_frac))
        n_val = max(1, min(n_val, 2000, len(g) // 10, len(g) - 1))
        idx = g.sample(frac=1.0, random_state=42).index.to_numpy()
        val_idx = set(idx[:n_val].tolist())
        is_val = g.index.isin(val_idx)
        val_parts.append(g[is_val])
        train_parts.append(g[~is_val])
        rows.append((src, len(g) - n_val, n_val))

    train = pd.concat(train_parts).sample(frac=1.0, random_state=42).reset_index(drop=True)
    val = pd.concat(val_parts).sample(frac=1.0, random_state=42).reset_index(drop=True)

    train.to_parquet(os.path.join(OUT, "train.parquet"), compression="zstd", index=False)
    val.to_parquet(os.path.join(OUT, "val.parquet"), compression="zstd", index=False)

    print(f"train: {len(train):,} | val: {len(val):,} ({len(val)/len(df)*100:.2f}%)")
    for src, ntr, nva in rows:
        print(f"  {src:<50} train={ntr:>7,} val={nva:>5,}")


if __name__ == "__main__":
    main()
