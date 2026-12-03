"""Build a tiny randomly initialised Qwen3.5 checkpoint and a matching fake J-lens, for the
off-GPU rehearsal of detect_paper.py. NOT used for any result.

  python make_tiny.py BASE_CONFIG_DIR OUT_MODEL_DIR OUT_LENS_PATH

The model keeps everything detect_paper.py depends on: the Qwen3_5ForConditionalGeneration
wrapper, all 64 layers with the real linear/full attention pattern (so the paper's band,
L24-58, exists), the real tokenizer and vocabulary, and the rotary layout (head_dim 256
with partial_rotary 0.25 matches mrope_section). Only the widths shrink (hidden 64).
The lens has the released format (J as a {layer: [d, d]} dict, source_layers 0..62).
"""
import json, os, shutil, sys

import torch
from transformers import AutoConfig, AutoModelForImageTextToText

base, out, lens_out = sys.argv[1:4]
cfg = json.load(open(os.path.join(base, "config.json")))
t, v = cfg["text_config"], cfg["vision_config"]
D = 64
t.update(hidden_size=D, intermediate_size=128, num_attention_heads=1, num_key_value_heads=1,
         head_dim=256, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
         linear_value_head_dim=16, mtp_num_hidden_layers=0)
assert t["num_hidden_layers"] == 64 and len(t["layer_types"]) == 64
v.update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=D)
os.makedirs(out, exist_ok=True)
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)

config = AutoConfig.from_pretrained(out)
torch.manual_seed(0)
model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
model.save_pretrained(out, safe_serialization=True)
for f in os.listdir(base):
    if f.startswith("tokenizer") or f in ("vocab.json", "merges.txt", "chat_template.jinja",
                                          "generation_config.json", "special_tokens_map.json"):
        shutil.copy(os.path.join(base, f), os.path.join(out, f))

g = torch.Generator().manual_seed(1)
J = {l: torch.eye(D) + 0.01 * torch.randn(D, D, generator=g) for l in range(63)}
torch.save(dict(J=J, source_layers=list(range(63)), n_prompts=1, d_model=D,
                provenance={"note": "FAKE lens for rehearsal only"}), lens_out)
print("tiny model:", sum(p.numel() for p in model.parameters()), "params;", "lens layers 0..62")
