"""Official PyTorch reference for VINA.

Usage:
    export CKPT_DIR=/path/to/ckpt        # contains vina.pth
    python3 ref_vina.py [image.png]

The checkpoint is the official VINA_DINOv3-L_140k+DDA.pth, run through the stock
transformers DINOv3 implementation. No conversion is involved.
"""
import json
import os
import sys

import torch
from PIL import Image
import torchvision.transforms.v2 as T
from transformers import DINOv3ViTConfig, DINOv3ViTModel

torch.set_grad_enabled(False)

IMG = sys.argv[1] if len(sys.argv) > 1 else "test_image.png"
CKPT = os.path.join(os.environ.get("CKPT_DIR", "."), "vina.pth")


def dump(t):
    return [round(float(v), 6) for v in t]


def main():
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["model_state_dict"]

    cfg = DINOv3ViTConfig(
        hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
        intermediate_size=4096, patch_size=16, image_size=256,
        num_register_tokens=4, layer_norm_eps=1e-5, rope_theta=100.0,
        hidden_act="gelu", use_gated_mlp=False,
    )
    bb = DINOv3ViTModel(cfg)
    # checkpoint uses backbone.layer.* ; DINOv3ViTModel nests the encoder as model.layer.*
    bb_sd = {}
    for k, v in sd.items():
        if not k.startswith("backbone."):
            continue
        k2 = k[len("backbone."):]
        if k2.startswith("layer."):
            k2 = "model." + k2
        bb_sd[k2] = v
    missing, unexpected = bb.load_state_dict(bb_sd, strict=False)
    print("missing:", missing)
    print("unexpected:", unexpected)
    bb.eval()

    tf = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(256),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img = Image.open(IMG).convert("RGB")
    x = tf(img).unsqueeze(0)

    feat = bb(pixel_values=x).pooler_output
    logit = (feat @ sd["head.weight"].T + sd["head.bias"]).squeeze()
    prob = torch.sigmoid(logit)

    res = {
        "image_size": list(img.size),
        "pooler_head8": dump(feat[0, :8]),
        "pooler_norm": float(feat.norm()),
        "logit": float(logit),
        "prob_fake": float(prob),
    }
    print(json.dumps(res, indent=2))
    with open("calib_vina.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
