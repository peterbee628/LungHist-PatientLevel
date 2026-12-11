"""Stage 2 deep models on the fixed-size context cubes (128 mm, 1 mm voxels).

Two models, both predicting the three-class histology of a PATIENT:

* ``mil2d``  - 2.5D attention multiple-instance learning. Each instance is one
  axial position inside the tumour box, given as three neighbouring slices
  (z-2, z, z+2 mm) to an ImageNet-pretrained EfficientNetV2-S; a gated
  attention pool (Ilse et al. 2018) turns the instance embeddings into one
  patient embedding.
* ``ctfm3d`` - the CT-FM 3D encoder (SegResNet encoder pretrained on CT,
  project-lighter/ct_fm_feature_extractor), fine-tuned end to end on the
  cube downsampled to 2 mm (64^3), global average pooling, linear head.

``ctfm_embeddings`` gives frozen CT-FM features for the classical nested-CV
pipeline of stage 1 (a linear probe).

Training protocol per outer fold (folds from data/splits.json): 20 % of the
training patients, stratified by class, are held out for early stopping on
validation macro-AUC; the test fold is never seen. Hyper-parameters are fixed
a priori (no tuning on test folds).
"""

import glob
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from .metrics import auc

CTFM_GLOB = str(Path.home() / ".cache/huggingface/hub/models--project-lighter--ct_fm_feature_extractor"
                / "snapshots/*/model.safetensors")


# ---------------------------------------------------------------- data

def load_cubes(crop_paths: Dict[str, str]) -> Dict[str, Dict[str, np.ndarray]]:
    """patient -> {'hu': int16 (D,H,W), 'box': uint8 (D,H,W)} from the cohort npz files."""
    out = {}
    for pid, path in crop_paths.items():
        with np.load(path) as z:
            if "context_hu" not in z:
                raise KeyError(f"{path} has no context cube: rerun step 01 with --context_mm 128")
            out[pid] = {"hu": z["context_hu"], "box": z["context_box"]}
    return out


def _window(hu: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return ((hu.float() - lo) / (hi - lo)).clamp(0, 1)


def _augment3d(x: torch.Tensor, rng: np.random.Generator, max_shift: int = 8) -> torch.Tensor:
    """x: (C, D, H, W). Random shift (roll, then zero edges are harmless at this size) + LR flip."""
    shifts = [int(s) for s in rng.integers(-max_shift, max_shift + 1, size=3)]
    x = torch.roll(x, shifts=shifts, dims=(1, 2, 3))
    if rng.random() < 0.5:
        x = torch.flip(x, dims=(3,))
    return x


def mil_instances(cube: Dict[str, np.ndarray], step: int = 2, offset: int = 2) -> np.ndarray:
    """Axial indices inside the box (every `step` mm), keeping room for z +- offset."""
    zs = np.nonzero(cube["box"].any(axis=(1, 2)))[0]
    d = cube["hu"].shape[0]
    zs = zs[(zs >= offset) & (zs < d - offset)]
    if len(zs) == 0:
        zs = np.array([d // 2])
    return zs[::step]


def mil_bag(cube, zs: Sequence[int], offset: int = 2) -> torch.Tensor:
    """(N, 3, H, W) bag of 2.5D instances, lung-mediastinum window, ImageNet-normalised."""
    hu = torch.from_numpy(cube["hu"])
    idx = torch.tensor([[z - offset, z, z + offset] for z in zs])
    x = _window(hu[idx], -1000.0, 400.0)                       # (N, 3, H, W)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


def ctfm_input(cube, size: int = 64) -> torch.Tensor:
    """(1, size, size, size) CT-FM input: HU [-1024, 2048] -> [0, 1], 128 mm cube -> size^3."""
    x = _window(torch.from_numpy(cube["hu"]), -1024.0, 2048.0)[None, None]
    return F.interpolate(x, size=(size,) * 3, mode="trilinear", align_corners=False)[0]


# ---------------------------------------------------------------- models

class GatedAttentionPool(nn.Module):
    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.v = nn.Linear(dim, hidden)
        self.u = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        """h: (B, N, dim), mask: (B, N) bool. Returns pooled (B, dim), weights (B, N)."""
        a = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1)
        a = a.masked_fill(~mask, float("-inf")).softmax(dim=1)
        return torch.einsum("bn,bnd->bd", a, h), a


class MIL2D(nn.Module):
    def __init__(self, n_classes: int, backbone: str = "tf_efficientnetv2_s.in21k_ft_in1k"):
        super().__init__()
        import timm
        os.environ.setdefault("HF_HUB_OFFLINE", "1")   # weights come from the local cache
        self.encoder = timm.create_model(backbone, pretrained=True, num_classes=0)
        dim = self.encoder.num_features
        self.pool = GatedAttentionPool(dim)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, n_classes))

    def forward(self, bags: torch.Tensor, mask: torch.Tensor):
        b, n = bags.shape[:2]
        h = self.encoder(bags.flatten(0, 1)).view(b, n, -1)
        z, a = self.pool(h, mask)
        return self.head(z), a


def ctfm_encoder(pretrained: bool = True) -> nn.Module:
    from monai.networks.nets.segresnet_ds import SegResEncoder
    enc = SegResEncoder(spatial_dims=3, in_channels=1, init_filters=32, blocks_down=(1, 2, 2, 4, 4))
    if pretrained:
        from safetensors.torch import load_file
        paths = glob.glob(CTFM_GLOB)
        if not paths:
            raise FileNotFoundError("CT-FM weights not found in the Hugging Face cache: " + CTFM_GLOB)
        enc.load_state_dict(load_file(paths[0]), strict=True)
    return enc


class CTFM3D(nn.Module):
    def __init__(self, n_classes: int, pretrained: bool = True):
        super().__init__()
        self.encoder = ctfm_encoder(pretrained)
        # CT-FM features are unnormalised and large; LayerNorm keeps initial logits sane
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.3), nn.Linear(512, n_classes))

    def forward(self, x: torch.Tensor):
        feats = self.encoder(x)[-1]                    # (B, 512, 4, 4, 4)
        return self.head(feats.mean(dim=(2, 3, 4))), None


@torch.no_grad()
def ctfm_embeddings(cubes: Dict[str, Dict], device: str = "cuda", batch: int = 8) -> Dict[str, np.ndarray]:
    """Frozen CT-FM features: global average of the last two encoder levels (256 + 512)."""
    enc = ctfm_encoder(True).to(device).eval()
    out, pids = {}, list(cubes)
    for i in range(0, len(pids), batch):
        chunk = pids[i:i + batch]
        x = torch.stack([ctfm_input(cubes[p]) for p in chunk]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            levels = enc(x)
        f = torch.cat([levels[-2].float().mean(dim=(2, 3, 4)), levels[-1].float().mean(dim=(2, 3, 4))], 1)
        for p, v in zip(chunk, f.cpu().numpy()):
            out[p] = v
    return out


# ---------------------------------------------------------------- training

DEFAULTS = {
    "mil2d": dict(epochs=30, batch=8, lr_encoder=5e-5, lr_head=5e-4, max_instances=16, eval_instances=48),
    "ctfm3d": dict(epochs=40, batch=8, lr_encoder=1e-4, lr_head=1e-3),
}


class _Runner:
    """Model-specific batching, so one training loop serves both models."""

    def __init__(self, kind: str, cubes, cfg, device):
        self.kind, self.cubes, self.cfg, self.device = kind, cubes, cfg, device
        if kind == "ctfm3d":   # inputs are small and fixed: precompute once
            self.inputs = {p: ctfm_input(c) for p, c in cubes.items()}
        else:
            self.instances = {p: mil_instances(c) for p, c in cubes.items()}

    def build(self, n_classes):
        return (MIL2D(n_classes) if self.kind == "mil2d" else CTFM3D(n_classes)).to(self.device)

    def batch(self, pids, train: bool, rng):
        if self.kind == "ctfm3d":
            xs = [self.inputs[p] for p in pids]
            if train:
                xs = [_augment3d(x, rng, max_shift=4) for x in xs]
            return (torch.stack(xs).to(self.device),)
        cap = self.cfg["max_instances"] if train else self.cfg["eval_instances"]
        bags = []
        for p in pids:
            zs = self.instances[p]
            if len(zs) > cap:
                zs = np.sort(rng.choice(zs, cap, replace=False)) if train else zs[np.linspace(0, len(zs) - 1, cap).astype(int)]
            bag = mil_bag(self.cubes[p], zs)
            if train:
                if rng.random() < 0.5:
                    bag = torch.flip(bag, dims=(3,))
                bag = torch.roll(bag, shifts=[int(s) for s in rng.integers(-8, 9, 2)], dims=(2, 3))
            bags.append(bag)
        n = max(b.shape[0] for b in bags)
        x = torch.zeros(len(bags), n, *bags[0].shape[1:])
        mask = torch.zeros(len(bags), n, dtype=torch.bool)
        for i, b in enumerate(bags):
            x[i, :b.shape[0]] = b
            mask[i, :b.shape[0]] = True
        return x.to(self.device), mask.to(self.device)


def _predict(model, runner, pids, rng, batch) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=runner.device == "cuda"):
        for i in range(0, len(pids), batch):
            logits, _ = model(*runner.batch(pids[i:i + batch], False, rng))
            probs.append(logits.float().softmax(1).cpu().numpy())
    return np.concatenate(probs)


def train_fold(kind: str, cubes, train_pids: List[str], y_train: np.ndarray, test_pids: List[str],
               n_classes: int, seed: int, device: str = "cuda", log=print, **overrides) -> Dict:
    """Train on train_pids (with an inner validation split for early stopping), predict test_pids."""
    cfg = {**DEFAULTS[kind], **overrides}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va, y_tr, y_va = train_test_split(train_pids, y_train, test_size=0.2, stratify=y_train,
                                          random_state=seed)
    runner = _Runner(kind, cubes, cfg, device)
    model = runner.build(n_classes)
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": cfg["lr_encoder"]},
                             {"params": head_params, "lr": cfg["lr_head"]}], weight_decay=1e-2)
    steps = cfg["epochs"] * math.ceil(len(tr) / cfg["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg["lr_encoder"], cfg["lr_head"]],
                                                total_steps=steps, pct_start=0.1)
    counts = np.bincount(y_tr, minlength=n_classes)
    weights = torch.tensor(len(y_tr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    best = {"auc": -1.0, "epoch": -1, "state": None}
    history = []
    tr, y_tr = np.asarray(tr), np.asarray(y_tr)
    for epoch in range(cfg["epochs"]):
        model.train()
        t0, losses = time.time(), []
        order = rng.permutation(len(tr))
        for i in range(0, len(order), cfg["batch"]):
            idx = order[i:i + cfg["batch"]]
            inputs = runner.batch(tr[idx].tolist(), True, rng)
            target = torch.as_tensor(y_tr[idx], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits, _ = model(*inputs)
            loss = loss_fn(logits.float(), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        p_va = _predict(model, runner, list(va), rng, cfg["batch"])
        va_auc = auc(np.asarray(y_va), p_va)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_auc": va_auc,
                        "seconds": time.time() - t0})
        if va_auc > best["auc"]:
            best = {"auc": va_auc, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        log(f"    epoch {epoch:2d} loss {np.mean(losses):.3f} val AUC {va_auc:.3f} ({time.time() - t0:.0f}s)")

    model.load_state_dict(best["state"])
    p_test = _predict(model, runner, list(test_pids), rng, cfg["batch"])
    del model, opt
    torch.cuda.empty_cache()
    return {"probs": p_test, "best_epoch": best["epoch"], "best_val_auc": best["auc"], "history": history}


def derive_task_probs(task: str, p3: np.ndarray, codes: Sequence[str]):
    """Binary-task probabilities from three-class (A, G, B) probabilities.

    Returns (keep_mask, probs) where probs has the task's class order.
    """
    codes = np.asarray(codes)
    if task == "three_class":
        keep = np.isin(codes, ["A", "G", "B"])
        return keep, p3[keep]
    if task == "sclc_vs_nsclc":
        keep = np.isin(codes, ["A", "G", "B"])
        p = p3[keep, 2]
        return keep, np.stack([1 - p, p], 1)
    if task == "adc_vs_scc":
        keep = np.isin(codes, ["A", "G"])
        p = p3[keep, 1] / np.clip(p3[keep, 0] + p3[keep, 1], 1e-8, None)
        return keep, np.stack([1 - p, p], 1)
    raise ValueError(task)
