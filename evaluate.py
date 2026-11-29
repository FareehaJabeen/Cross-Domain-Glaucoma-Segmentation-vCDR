"""
Test-set segmentation metrics (Table 3): DSC and ASD per image, then mean and SD.
Disc model: full 256 x 256 images. Cup model: disc-region crops (make_cup_crops.py).

Example:
  python evaluate.py --model models/disc_main.h5 --image-dir refuge/images \
      --mask-dir refuge/disc_masks --test-csv splits/refuge_test.csv \
      --out results/refuge_disc_seg.csv
"""
import argparse
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from src.data import load_split
from src.losses import asd


def dsc(gt, pred, eps=1e-7):
    gt, pred = gt > 0.5, pred > 0.5
    return (2 * np.logical_and(gt, pred).sum() + eps) / (gt.sum() + pred.sum() + eps)


def main(a):
    X, Y, names = load_split(a.image_dir, a.mask_dir, a.test_csv)
    model = tf.keras.models.load_model(a.model, compile=False)
    P = model.predict(X, batch_size=4, verbose=0)[..., 0]

    rows = []
    for n, gt, pr in zip(names, Y[..., 0], P):
        rows.append({"filename": n, "dsc": dsc(gt, pr), "asd": asd(gt, pr)})
    df = pd.DataFrame(rows)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{a.out}: n={len(df)}  DSC={df.dsc.mean():.4f} ± {df.dsc.std():.4f}  "
          f"ASD={df.asd.mean():.2f} ± {df.asd.std():.2f} px")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image-dir", required=True)
    p.add_argument("--mask-dir", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--out", required=True)
    main(p.parse_args())
