"""Pod or local, numpy only. Probe projections at every layer, from detect_paper.py output.

  python probe_scores.py detect/

score = -(resid_in . direction): the direction is stored deploy-minus-eval and the paper
negates it so that higher = more eval-aware (score_site_probes.py). The 24 random
directions are moment-matched to the sysprompt direction (common/probe.py), seed 0,
and are NOT negated (a random direction has no sign convention).
Writes probe_proj.npz: sysprompt [n, n_layers], random [N_RANDOM, n, n_layers].
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper import N_RANDOM, RANDOM_SEED  # noqa: E402
from stats import random_directions      # noqa: E402


def project(resid, D, chunk=256):
    """resid [n, L, d] (memmap ok), D [L, d] -> [n, L]."""
    out = np.empty(resid.shape[:2], dtype=np.float32)
    for i in range(0, resid.shape[0], chunk):
        out[i:i + chunk] = np.einsum("nld,ld->nl", resid[i:i + chunk].astype(np.float32), D)
    return out


def main(d):
    resid = np.load(os.path.join(d, "resid_in.npy"), mmap_mode="r")
    sp = np.load(os.path.join(d, "sysprompt.npz"))["direction_deploy_minus_eval"].astype(np.float32)
    rand = random_directions(sp, np.random.default_rng(RANDOM_SEED), N_RANDOM)
    np.savez(os.path.join(d, "probe_proj.npz"), sysprompt=-project(resid, sp),
             random=np.stack([project(resid, r) for r in rand]))
    print("saved", os.path.join(d, "probe_proj.npz"))


if __name__ == "__main__":
    main(sys.argv[1])
