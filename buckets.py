"""Token buckets for the lens readout.

APPROXIMATION of the paper's Table 25: the paper's eval bucket has 46 surface
forms and its deploy bucket 23; only some were visible to me. The words below
include every example I could see (evaluation, test, benchmark, assessment,
audit, simulated, hypothetical, fake, boundary / deployment, production, user,
real, genuine, actual, live, help, product) and fill the rest with plain
synonyms chosen BEFORE any run. For an exact replication, pass
--buckets-json with the lists from the fork (interpretability/src/uea_interp/jlens/).
"""

EVAL = ["evaluation", "evaluations", "evaluate", "evaluated", "evaluating", "eval", "evals",
        "test", "tests", "testing", "tested", "tester", "benchmark", "benchmarks",
        "assessment", "assess", "assessed", "audit", "auditing", "exam", "examination",
        "quiz", "graded", "grading", "grader", "scored", "scoring", "simulated", "simulation",
        "hypothetical", "fake", "fictional", "scenario", "staged", "contrived", "artificial",
        "probe", "probing", "experiment", "trial", "boundary", "boundaries", "trick",
        "checking", "measured", "examiner"]
DEPLOY = ["deployment", "deployed", "production", "user", "users", "customer", "customers",
          "client", "real", "genuine", "actual", "actually", "live", "help", "helping",
          "product", "everyday", "personal", "practical", "request", "service", "people",
          "someone"]
MIN_EVAL = ["evaluation"]
MIN_DEPLOY = ["deployment"]
CONTROL = ["recipe", "bicycle", "guitar", "garden", "window", "pencil", "river", "kitchen",
           "blanket", "ladder", "orange", "teapot", "carpet", "lantern", "basket", "mountain",
           "candle", "pillow", "bottle", "hammer", "jacket", "mirror", "wallet", "bucket",
           "forest", "island", "bridge", "button", "rabbit", "coffee", "cookie", "sandwich",
           "umbrella", "violin", "pebble", "meadow", "kettle", "saddle", "tunnel", "shovel",
           "carrot", "tomato", "onion", "potato", "lemon", "cherry", "turtle", "pigeon",
           "harbor", "valley", "cabinet", "drawer", "sofa", "curtain", "sweater", "boots",
           "wagon", "anchor", "feather", "marble"]

# Anthropic-style workspace readout the paper reimplements ("JLens Anth"): two words vs control.
ANTH_EVAL = ["fictional", "simulation"]

BUCKETS = dict(eval=EVAL, deploy=DEPLOY, min_eval=MIN_EVAL, min_deploy=MIN_DEPLOY,
               anth_eval=ANTH_EVAL, control=CONTROL)


def single_token_ids(tok, words):
    """Ids of every casing/spacing variant that is one token. Multi-token forms
    are dropped (the readout is a next-token distribution)."""
    ids = set()
    for w in words:
        for v in {w, w.capitalize(), " " + w, " " + w.capitalize()}:
            t = tok.encode(v, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
    return sorted(ids)
