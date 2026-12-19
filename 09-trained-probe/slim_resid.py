"""Pod, CPU. Keep the pre-registered probe layers of detect_paper.py's resid_in.npy.

  python slim_resid.py <detect dir> --layers 4,8,...,64

Writes <detect dir>/resid_sub.npz: resid [n, k, d] float16, layers [k], ids [n].
"""
import argparse, json, os

import numpy as np


def slim(resid, layers):
    bad = [l for l in layers if not 0 <= l < resid.shape[1]]
    if bad:
        raise ValueError(f"layers {bad} outside 0..{resid.shape[1] - 1}")
    return np.ascontiguousarray(resid[:, layers, :]).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("detect")
    ap.add_argument("--layers", required=True)
    a = ap.parse_args()
    layers = sorted({int(x) for x in a.layers.split(",")})
    resid = np.load(os.path.join(a.detect, "resid_in.npy"), mmap_mode="r")
    ids = json.load(open(os.path.join(a.detect, "meta.json")))["ids"]
    if len(ids) != resid.shape[0]:
        raise ValueError(f"{len(ids)} ids for {resid.shape[0]} rows")
    np.savez(os.path.join(a.detect, "resid_sub.npz"), resid=slim(resid, layers), layers=np.array(layers), ids=np.array(ids))
    print("resid_sub", resid.shape[0], layers)


if __name__ == "__main__":
    main()
