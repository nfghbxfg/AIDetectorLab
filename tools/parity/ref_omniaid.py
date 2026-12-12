"""Official PyTorch reference for OmniAID-Mirage (checkpoint_omniaid_v1.pth).

Usage:
    export OMNIAID_REPO=/path/to/OmniAID    # github.com/yunncheng/OmniAID
    export CKPT_DIR=/path/to/ckpt
    python3 ref_omniaid.py [image.png]

Notes
-----
* Only the CLIP vision tower is materialised; the model never uses the text tower.
* The 3.2 GB checkpoint is mmap'ed so a normal laptop can run the comparison.
* The official preprocessing for v1 is Resize(512) -> Resize(336), both PIL bilinear.
"""
import importlib.util
import json
import os
import sys
import types

import torch
from PIL import Image
import torchvision.transforms as T
from transformers import CLIPVisionConfig, CLIPVisionModel

torch.set_grad_enabled(False)

IMG = sys.argv[1] if len(sys.argv) > 1 else "test_image.png"
REPO = os.environ.get("OMNIAID_REPO", "../ref/OmniAID")
CKPT = os.path.join(os.environ.get("CKPT_DIR", "."), "checkpoint_omniaid_v1.pth")

spec = importlib.util.spec_from_file_location(
    "omniaid_mod", os.path.join(REPO, "models", "OmniAID.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

vision = CLIPVisionConfig(
    hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16,
    image_size=336, patch_size=14, projection_dim=768, layer_norm_eps=1e-5,
    attention_dropout=0.0, hidden_act="quick_gelu",
)
vm = CLIPVisionModel(vision).eval()


class _FakeCLIP:
    @staticmethod
    def from_pretrained(_path, *a, **k):
        return types.SimpleNamespace(vision_model=vm)


mod.CLIPModel = _FakeCLIP

cfg = types.SimpleNamespace(
    CLIP_path="unused", DINOV3_path="", num_experts=6, rank_per_expert=8,
    moe_lambda_orth=0.001, moe_lambda_balance=0.001, moe_lambda_gating_cls=0.1,
    moe_router_hidden_dim=256, moe_top_k=2, dropout=0.0,
    gradient_checkpointing_enable=False, is_hybrid=True,
)

model = mod.OmniAID(cfg)
ck = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)
missing, unexpected = model.load_state_dict(ck["model"], strict=False)
print("missing:", len(missing), missing[:3])
print("unexpected:", len(unexpected), unexpected[:3])
del ck
model.eval()

tf = T.Compose([
    T.Resize((512, 512)),
    T.Resize((336, 336)),
    T.ToTensor(),
    T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]),
])
x = tf(Image.open(IMG).convert("RGB")).unsqueeze(0)
out = model(x)
res = {
    "logit_real": float(out["cls"][0, 0]),
    "logit_fake": float(out["cls"][0, 1]),
    "prob_fake": float(out["prob"][0]),
    "gating_logits": [round(float(v), 5) for v in out["gating_logits"][0]],
    "final_gates": [round(float(v), 4) for v in out["final_gates"][0]],
}
print(json.dumps(res, indent=2))
with open("calib_omniaid.json", "w") as f:
    json.dump(res, f, indent=2)
