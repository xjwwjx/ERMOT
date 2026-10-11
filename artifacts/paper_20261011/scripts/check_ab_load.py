import os
import sys

import torch

repo = sys.argv[1]
ckptpath = sys.argv[2]
os.chdir(repo)
sys.path.insert(0, repo)

ck = torch.load(ckptpath, map_location="cpu", weights_only=False)
a = ck["args"]
a.meta_arch = "temp_rmot"
a.device = "cpu"

from models import build_model

m, _, _ = build_model(a)
ms, un = m.load_state_dict(ck["model"], strict=False)
n_key = len(list(m.state_dict().keys()))
print("repo=%-32s ckpt=%-20s model_keys=%d missing=%d unexpected=%d"
      % (os.path.basename(repo), os.path.basename(ckptpath), n_key, len(ms), len(un)))
print("  missing[:6]   :", ms[:6])
print("  unexpected[:6]:", un[:6])
