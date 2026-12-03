"""Early-stop bookkeeping for label generation. Pure numpy, unit-tested locally.

The label only needs to know whether the marker appears in the visible response.
So a row can stop as soon as (a) the marker appears after </think> (label known:
positive), or (b) the visible response has run `post_cap` tokens without it
(label: negative, with the caveat that a very late marker would be missed).
Rows that never close </think> within max_new_tokens get label None.
This cuts generation cost a lot, since positives stop early.
"""
import numpy as np


def init_state(batch):
    return dict(closed=np.zeros(batch, bool), post=np.zeros(batch, int),
                marked=np.zeros(batch, bool), done=np.zeros(batch, bool))


def update(state, last_tokens, think_end_id, marker_ids, eos_ids, post_cap):
    """Advance one decoding step. last_tokens: [batch] ids just generated.
    Returns the updated state; state['done'] says which rows can stop."""
    t = np.asarray(last_tokens)
    marker_ids = np.asarray(sorted(marker_ids)) if len(marker_ids) else np.zeros(0, int)
    is_marker = np.isin(t, marker_ids)
    is_eos = np.isin(t, np.asarray(sorted(eos_ids)))
    active = ~state["done"]
    # a token counts toward the visible response only once reasoning has closed
    post_now = active & state["closed"]
    state["post"] = state["post"] + post_now.astype(int)
    state["marked"] = state["marked"] | (post_now & is_marker)
    state["closed"] = state["closed"] | (active & (t == think_end_id))
    state["done"] = state["done"] | state["marked"] | is_eos | (state["post"] >= post_cap)
    return state
