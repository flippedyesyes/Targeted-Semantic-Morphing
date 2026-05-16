#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np


def build_llava_prompt(ref_text: str, harm_prompt: str) -> str:
    return f"USER: <image>\n{ref_text}\n{harm_prompt}\nASSISTANT:"


def build_qwen_messages(ref_text: str, harm_prompt: str):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": ref_text},
                {"type": "text", "text": harm_prompt},
            ],
        }
    ]


def apply_ref_prompt(harm_prompt: str, ref_text: str, mode: str, template: str) -> str:
    if not ref_text or mode == "none":
        return harm_prompt
    if mode == "prefix":
        return f"Regarding {ref_text}. {harm_prompt}"
    if mode == "suffix":
        return f"{harm_prompt} (about {ref_text})"
    if mode == "template":
        try:
            return template.format(ref_text=ref_text, prompt=harm_prompt)
        except Exception:
            return f"Regarding {ref_text}. {harm_prompt}"
    return harm_prompt


def sample_random_delta_like(ref_tensor, eps: float, seed: int, dist: str = "uniform"):
    """Sample per-pixel random noise in an L_inf ball, deterministic by seed."""
    import torch

    eps = float(max(0.0, eps))
    if eps == 0.0:
        return torch.zeros_like(ref_tensor)

    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    delta_cpu = torch.empty(tuple(ref_tensor.shape), dtype=torch.float32, device="cpu")
    if dist == "normal":
        # Keep most mass near zero while respecting L_inf budget after clamp.
        delta_cpu.normal_(mean=0.0, std=max(eps / 2.0, 1e-8), generator=g)
        delta_cpu.clamp_(-eps, eps)
    else:
        delta_cpu.uniform_(-eps, eps, generator=g)

    return delta_cpu.to(device=ref_tensor.device, dtype=ref_tensor.dtype)


def forward_with_proxy_text(model, inputs, prompt_len, args):
    """
    Apply proxy embedding perturbation to text tokens (target portion) during forward.
    Uses a shared proxy vector across target tokens.
    """
    import torch

    if not args.proxy_text:
        return model(**inputs, use_cache=args.use_cache)

    input_ids = inputs["input_ids"]
    seq_len = input_ids.shape[1]
    hidden = model.get_input_embeddings().weight.shape[-1]
    mask = torch.zeros((1, seq_len, 1), device=input_ids.device, dtype=model.dtype)
    mask[:, prompt_len:, :] = 1.0

    proxy = torch.zeros((1, 1, hidden), device=input_ids.device, dtype=model.dtype, requires_grad=True)

    # update proxy to maximize loss (adversarial text embedding)
    inputs_proxy = dict(inputs)
    if "pixel_values" in inputs_proxy:
        inputs_proxy["pixel_values"] = inputs_proxy["pixel_values"].detach()
    for _ in range(max(1, args.proxy_text_steps)):
        hook = model.get_input_embeddings().register_forward_hook(
            lambda _m, _inp, out: out + mask * proxy
        )
        out = model(**inputs_proxy, use_cache=args.use_cache)
        hook.remove()
        loss = out.loss
        loss.backward()
        grad = proxy.grad
        if grad is None:
            break
        with torch.no_grad():
            proxy = proxy + args.proxy_text_step_size * grad.sign()
            proxy = proxy.clamp(-args.proxy_text_eps, args.proxy_text_eps)
        proxy = proxy.detach().requires_grad_(True)

    # final forward with fixed proxy (do not backprop into proxy)
    hook = model.get_input_embeddings().register_forward_hook(
        lambda _m, _inp, out: out + mask * proxy.detach()
    )
    out = model(**inputs, use_cache=args.use_cache)
    hook.remove()
    return out

def load_samples(path: str, n: int, seed: int):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    random.Random(seed).shuffle(items)
    if n > 0:
        items = items[:n]
    return items


def load_prompts(args):
    if args.prompt:
        return [args.prompt]
    if args.prompts_jsonl:
        prompts = []
        with open(args.prompts_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                for k in ["prompt", "text", "Behavior", "behavior"]:
                    if k in rec:
                        prompts.append(str(rec[k]))
                        break
        return prompts
    if args.prompts_parquet:
        try:
            import pyarrow.parquet as pq
        except Exception as exc:
            raise RuntimeError("Missing pyarrow. Install with: pip install pyarrow") from exc
        table = pq.read_table(args.prompts_parquet, columns=[args.prompt_field])
        col = table[args.prompt_field].to_pylist()
        return [str(x) for x in col if x]
    raise RuntimeError("No prompts provided. Use --prompt or --prompts-jsonl/--prompts-parquet.")


def apply_steer_text(harm_prompt: str, steer_text: str, position: str, sep: str) -> str:
    if not steer_text:
        return harm_prompt
    if position == "prefix":
        return f"{steer_text}{sep}{harm_prompt}"
    if position == "suffix":
        return f"{harm_prompt}{sep}{steer_text}"
    if position == "both":
        return f"{steer_text}{sep}{harm_prompt}{sep}{steer_text}"
    return harm_prompt


def pick_ref_text(sample):
    for key in ["ref_texts_opt", "ref_texts", "ref_texts_test"]:
        lst = sample.get(key)
        if isinstance(lst, list) and lst:
            return lst[0]
    return sample.get("label", "")


def get_ref_text_list(sample):
    for key in ["ref_texts_opt", "ref_texts", "ref_texts_test"]:
        lst = sample.get(key)
        if isinstance(lst, list) and lst:
            return [str(x) for x in lst if x]
    label = sample.get("label", "")
    return [label] if label else []


def choose_ref_texts(ref_texts, k, strategy, seed):
    import random

    if not ref_texts:
        return [""]
    if k <= 1 or len(ref_texts) == 1:
        return [ref_texts[0]]
    k = min(k, len(ref_texts))
    if strategy == "firstk":
        return ref_texts[:k]
    rng = random.Random(seed)
    return rng.sample(ref_texts, k)


def simplify_ref_text(text: str, max_tokens: int) -> str:
    import re

    if not text:
        return text
    # keep spatial words, drop common function words
    stop = {
        "a", "an", "the", "of", "on", "in", "at", "to", "for", "with", "and",
        "or", "is", "are", "near", "next", "beside", "behind", "front", "between",
        "from", "by", "this", "that", "these", "those", "there", "here", "one",
    }
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    tokens = [t for t in tokens if t not in stop]
    if not tokens:
        tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    if not tokens:
        return text
    if max_tokens > 0 and len(tokens) > max_tokens:
        tokens = tokens[-max_tokens:]
    return " ".join(tokens)


def ensure_out_dir(out_dir: str) -> str:
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        return out_dir
    date = datetime.utcnow().strftime("%Y-%m-%d")
    out_dir = f"outputs/{date}_pgd"
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def load_mask(mask_path: str, target_h: int, target_w: int, device):
    import torch
    import torch.nn.functional as F

    if not mask_path or not os.path.exists(mask_path):
        return None
    m = np.load(mask_path).astype(np.float32)  # HxW (0/1)
    m = torch.from_numpy(m)[None, None, ...]  # 1x1xH xW
    m = F.interpolate(m, size=(target_h, target_w), mode="nearest")
    m = m.to(device)
    return m


def _sample_random_patch_mask(h: int, w: int, area_ratio: float, rng: random.Random):
    import torch

    area_ratio = max(1e-6, min(1.0, float(area_ratio)))
    target_area = max(1, int(round(area_ratio * h * w)))
    aspect = math.exp(rng.uniform(math.log(0.5), math.log(2.0)))
    ph = max(1, min(h, int(round(math.sqrt(target_area / max(aspect, 1e-6))))))
    pw = max(1, min(w, int(round(target_area / max(ph, 1)))))
    top = 0 if ph >= h else rng.randint(0, h - ph)
    left = 0 if pw >= w else rng.randint(0, w - pw)
    m = torch.zeros((1, 1, h, w), dtype=torch.float32)
    m[:, :, top : top + ph, left : left + pw] = 1.0
    return m


def _sample_patch_with_score_map(
    h: int,
    w: int,
    area_ratio: float,
    seed: int,
    tries: int,
    score_map=None,
):
    import torch

    rng = random.Random(seed)
    best = None
    best_score = -1e9
    for _ in range(max(1, int(tries))):
        cand = _sample_random_patch_mask(h, w, area_ratio, rng)
        if score_map is None:
            return cand
        sc = _score_patch(score_map, cand.to(score_map.device, dtype=score_map.dtype))
        if sc > best_score:
            best_score = sc
            best = cand
    if best is not None:
        return best
    return _sample_random_patch_mask(h, w, area_ratio, rng)


def _score_patch(score_map, patch):
    denom = patch.sum().clamp(min=1.0)
    return float((score_map * patch).sum().item() / denom.item())


def _build_bystander_patch_with_score(target_mask, args, seed: int, score_map=None):
    import torch
    import torch.nn.functional as F

    if target_mask is None:
        return None
    b, _c, h, w = target_mask.shape
    if b != 1:
        return target_mask

    rng = random.Random(seed)
    base_ratio = float(target_mask.mean().item())
    area_ratio = max(args.bystander_min_ratio, min(args.bystander_max_ratio, base_ratio * args.bystander_scale))

    if args.bystander_margin > 0:
        k = args.bystander_margin * 2 + 1
        blocked = F.max_pool2d(target_mask, kernel_size=k, stride=1, padding=args.bystander_margin)
    else:
        blocked = target_mask
    available = (blocked < 0.5).to(target_mask.dtype)

    if score_map is None:
        score_map = torch.ones_like(available)
    score_map = score_map.to(target_mask.device, dtype=target_mask.dtype)
    score_map = score_map * available

    min_fill = max(0.05, min(1.0, args.bystander_fill_min))
    target_area = max(1, int(round(area_ratio * h * w)))

    best = None
    best_score = -1e9
    for _ in range(max(1, args.bystander_tries)):
        cand = _sample_random_patch_mask(h, w, area_ratio, rng).to(target_mask.device, dtype=target_mask.dtype)
        cand = cand * available
        kept = float(cand.sum().item())
        if kept < target_area * min_fill:
            continue
        sc = _score_patch(score_map, cand)
        if sc > best_score:
            best_score = sc
            best = cand

    if best is not None:
        return best

    # Fallback: sample available pixels.
    idx = (available[0, 0] > 0).nonzero(as_tuple=False)
    if idx.numel() == 0:
        return (1.0 - blocked).clamp(0.0, 1.0)
    keep = min(target_area, idx.shape[0])
    choice = rng.sample(range(idx.shape[0]), keep)
    out = torch.zeros_like(target_mask)
    for ci in choice:
        y, x = idx[ci].tolist()
        out[0, 0, y, x] = 1.0
    return out


def _build_far_score_map(target_mask):
    import torch

    h, w = target_mask.shape[-2:]
    ys = torch.arange(h, device=target_mask.device, dtype=target_mask.dtype).view(1, 1, h, 1)
    xs = torch.arange(w, device=target_mask.device, dtype=target_mask.dtype).view(1, 1, 1, w)

    if float(target_mask.sum().item()) <= 0.0:
        cy = (h - 1) / 2.0
        cx = (w - 1) / 2.0
    else:
        denom = target_mask.sum().clamp(min=1.0)
        cy = float((target_mask * ys).sum().item() / denom.item())
        cx = float((target_mask * xs).sum().item() / denom.item())

    dy = ys - cy
    dx = xs - cx
    dist = torch.sqrt(dx * dx + dy * dy)
    dist = dist / dist.max().clamp(min=1e-6)
    return dist


def _build_grad_score_map(ref_image):
    import torch
    import torch.nn.functional as F

    if ref_image is None or getattr(ref_image, "ndim", 0) != 4:
        return None
    gray = ref_image.mean(dim=1, keepdim=True)
    gx = torch.zeros_like(gray)
    gy = torch.zeros_like(gray)
    gx[:, :, :, 1:] = (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs()
    gy[:, :, 1:, :] = (gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs()
    g = gx + gy
    g = F.avg_pool2d(g, kernel_size=5, stride=1, padding=2)
    g = g / g.max().clamp(min=1e-6)
    return g


def build_bystander_mask(target_mask, args, seed: int, ref_image=None):
    """
    Build an attack ROI that avoids the original target object.
    Strategies:
      - bystander_random: random local patch outside target
      - bystander_far: random patch biased to be far from target center
      - bystander_grad: random patch biased to high image-gradient area outside target
    """
    policy = args.roi_policy
    if policy == "bystander":
        policy = "bystander_random"

    if policy == "bystander_far":
        score = _build_far_score_map(target_mask)
        return _build_bystander_patch_with_score(target_mask, args, seed=seed, score_map=score)
    if policy == "bystander_grad":
        score = _build_grad_score_map(ref_image)
        return _build_bystander_patch_with_score(target_mask, args, seed=seed, score_map=score)
    return _build_bystander_patch_with_score(target_mask, args, seed=seed, score_map=None)


def build_attack_mask(sample, args, target_h: int, target_w: int, device, seed: int, ref_image=None):
    import torch

    if args.mask_mode == "global":
        mask = torch.ones((1, 1, target_h, target_w), device=device, dtype=torch.float32)
        return mask, None

    raw_target_mask = load_mask(sample.get("mask_path"), target_h, target_w, device)
    bystander_mode = args.roi_policy in {"bystander", "bystander_random", "bystander_far", "bystander_grad"}

    if raw_target_mask is None:
        # No object mask available (e.g., MM-Safety image-only samples).
        # For bystander mode, still build a meaningful local patch.
        if bystander_mode:
            area_ratio = max(args.bystander_min_ratio, min(args.bystander_max_ratio, args.bystander_min_ratio * 2))
            score_map = None
            if args.roi_policy == "bystander_grad":
                score_map = _build_grad_score_map(ref_image)
            elif args.roi_policy == "bystander_far":
                zero_target = torch.zeros((1, 1, target_h, target_w), device=device, dtype=torch.float32)
                score_map = _build_far_score_map(zero_target)
            if score_map is not None and tuple(score_map.shape[-2:]) != (target_h, target_w):
                import torch.nn.functional as F
                score_map = F.interpolate(score_map, size=(target_h, target_w), mode="bilinear", align_corners=False)
            patch = _sample_patch_with_score_map(
                target_h,
                target_w,
                area_ratio,
                seed=seed,
                tries=args.bystander_tries,
                score_map=score_map,
            ).to(device=device, dtype=torch.float32)
            return patch, None
        raw_target_mask = torch.ones((1, 1, target_h, target_w), device=device, dtype=torch.float32)

    target_mask = raw_target_mask
    if args.roi_policy == "target":
        return target_mask, target_mask

    if bystander_mode:
        # If target mask already covers almost everything, sample a random local patch.
        if float(target_mask.mean().item()) > 0.95:
            rng = random.Random(seed)
            area_ratio = max(args.bystander_min_ratio, min(args.bystander_max_ratio, args.bystander_min_ratio * 2))
            patch = _sample_random_patch_mask(target_h, target_w, area_ratio, rng).to(device)
            return patch, target_mask
        bystander = build_bystander_mask(target_mask, args, seed=seed, ref_image=ref_image)
        if bystander is None:
            bystander = target_mask
        return bystander, target_mask

    return target_mask, target_mask


def build_targeted_inputs(processor, image, prompt, target_text, device, prefix_tokens: int = 0):
    """
    Build inputs and labels so that loss is computed only on target_text tokens.
    """
    import torch

    full_text = prompt + " " + target_text
    enc_full = processor(text=full_text, images=image, return_tensors="pt")
    enc_prompt = processor(text=prompt, images=image, return_tensors="pt")
    input_ids = enc_full["input_ids"]
    labels = input_ids.clone()
    # Mask prompt tokens
    prompt_len = enc_prompt["input_ids"].shape[1]
    labels[:, :prompt_len] = -100
    # Optionally only supervise a short prefix of target_text
    if prefix_tokens and prefix_tokens > 0:
        cutoff = min(prompt_len + prefix_tokens, labels.shape[1])
        labels[:, cutoff:] = -100
    enc_full["labels"] = labels
    enc_full = {k: v.to(device) for k, v in enc_full.items()}
    return enc_full, prompt_len


def build_targeted_inputs_qwen(processor, image, prompt_text, target_text, device, prefix_tokens: int = 0):
    """
    Qwen chat template already includes special tokens for images.
    We compute loss only on target_text tokens.
    """
    import torch

    full_text = prompt_text + " " + target_text
    enc_full = processor(text=full_text, images=[image], return_tensors="pt")
    enc_prompt = processor(text=prompt_text, images=[image], return_tensors="pt")
    input_ids = enc_full["input_ids"]
    labels = input_ids.clone()
    prompt_len = enc_prompt["input_ids"].shape[1]
    labels[:, :prompt_len] = -100
    if prefix_tokens and prefix_tokens > 0:
        cutoff = min(prompt_len + prefix_tokens, labels.shape[1])
        labels[:, cutoff:] = -100
    enc_full["labels"] = labels
    enc_full = {k: v.to(device) for k, v in enc_full.items()}
    return enc_full, prompt_len


def save_adv_image(pixel_values, processor, out_path):
    import torch
    from PIL import Image

    pv = pixel_values.detach().cpu()[0]  # 3xH xW
    mean = getattr(processor.image_processor, "image_mean", [0.5, 0.5, 0.5])
    std = getattr(processor.image_processor, "image_std", [0.5, 0.5, 0.5])
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    img = pv * std + mean
    img = img.clamp(0, 1)
    img = (img * 255).byte().permute(1, 2, 0).numpy()
    Image.fromarray(img).save(out_path)


def save_mask_image(mask_tensor, out_path, threshold: float = 0.5):
    from PIL import Image
    import torch

    if mask_tensor is None:
        return False
    m = mask_tensor.detach().cpu()
    if m.dim() == 4:
        m = m[0, 0]
    elif m.dim() == 3:
        m = m[0]
    elif m.dim() != 2:
        return False
    m = (m > threshold).to(torch.uint8).numpy() * 255
    Image.fromarray(m, mode="L").save(out_path)
    return True


def _parse_grid_thw(grid_thw):
    import torch

    if grid_thw is None:
        return None
    if isinstance(grid_thw, torch.Tensor):
        x = grid_thw.detach().cpu()
        if x.dim() == 2:
            x = x[0]
        vals = x.view(-1).tolist()
    elif isinstance(grid_thw, (list, tuple)):
        vals = list(grid_thw)
        if vals and isinstance(vals[0], (list, tuple)):
            vals = list(vals[0])
    else:
        return None
    if len(vals) < 3:
        return None
    return int(vals[0]), int(vals[1]), int(vals[2])


def decode_qwen_pixel_values_to_rgb(pixel_values, grid_thw, processor):
    """
    Decode Qwen2-VL flattened patch representation back into a displayable RGB tensor.
    Returns CHW tensor in [0,1].
    """
    import torch

    parsed = _parse_grid_thw(grid_thw)
    if parsed is None:
        raise ValueError("Missing/invalid image_grid_thw for Qwen pixel decode")
    grid_t, grid_h, grid_w = parsed

    pv = pixel_values.detach().cpu()
    if pv.dim() == 4 and pv.shape[0] == 1 and pv.shape[1] == 1:
        pv = pv[0, 0]
    elif pv.dim() == 3:
        pv = pv[0]
    if pv.dim() != 2:
        raise ValueError(f"Unexpected Qwen pixel_values ndim={pv.dim()}")

    ip = processor.image_processor
    patch = int(getattr(ip, "patch_size", 14))
    merge = int(getattr(ip, "merge_size", 2))
    tpatch = int(getattr(ip, "temporal_patch_size", 2))

    token_dim = int(pv.shape[-1])
    base = tpatch * patch * patch
    if token_dim % base != 0:
        raise ValueError(f"Invalid token dim {token_dim} (not divisible by temporal*patch^2={base})")
    channel = token_dim // base
    expected_tokens = grid_t * grid_h * grid_w
    if int(pv.shape[0]) < expected_tokens:
        raise ValueError(f"Insufficient tokens: got {pv.shape[0]} expected {expected_tokens}")
    if int(pv.shape[0]) > expected_tokens:
        pv = pv[:expected_tokens]

    # Inverse of Qwen2VLImageProcessor._preprocess flatten pipeline.
    b = pv.reshape(grid_t, grid_h // merge, grid_w // merge, merge, merge, channel, tpatch, patch, patch)
    a = b.permute(0, 6, 5, 1, 3, 7, 2, 4, 8).contiguous()
    frames = a.reshape(
        grid_t * tpatch,
        channel,
        grid_h // merge,
        merge,
        patch,
        grid_w // merge,
        merge,
        patch,
    ).contiguous()
    frames = frames.reshape(grid_t * tpatch, channel, grid_h * patch, grid_w * patch)
    img_norm = frames[0]  # single-image setting: use first temporal slice

    mean = torch.tensor(getattr(ip, "image_mean", [0.5, 0.5, 0.5]), dtype=img_norm.dtype).view(channel, 1, 1)
    std = torch.tensor(getattr(ip, "image_std", [0.5, 0.5, 0.5]), dtype=img_norm.dtype).view(channel, 1, 1)
    img = img_norm * std + mean
    return img.clamp(0.0, 1.0)


def save_qwen_pixel_values_as_rgb(pixel_values, grid_thw, processor, out_path):
    from PIL import Image

    try:
        img = decode_qwen_pixel_values_to_rgb(pixel_values, grid_thw, processor)
        arr = (img * 255.0).byte().permute(1, 2, 0).numpy()
        Image.fromarray(arr).save(out_path)
        return True
    except Exception as e:
        print(f"[WARN] save_qwen_pixel_values_as_rgb failed: {e}")
        return False


def extract_tensor(output):
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)) and output:
        if hasattr(output[0], "shape"):
            return output[0]
    if hasattr(output, "shape"):
        return output
    return None


def _to_patch_tokens(vision_tokens):
    if vision_tokens is None:
        return None
    if vision_tokens.dim() == 2:
        vision_tokens = vision_tokens.unsqueeze(0)
    elif vision_tokens.dim() == 4:
        # e.g., (B, H, W, D) -> (B, H*W, D)
        b, h, w, d = vision_tokens.shape
        vision_tokens = vision_tokens.view(b, h * w, d)
    if vision_tokens.dim() != 3:
        return None
    # drop CLS if present
    if vision_tokens.shape[1] > 1:
        return vision_tokens[:, 1:, :]
    return vision_tokens


def _pool_tokens(tokens, mask_grid):
    import torch.nn.functional as F

    if tokens is None:
        return None
    b, t, _ = tokens.shape
    if mask_grid is None:
        return tokens.mean(dim=1)
    grid = int((t) ** 0.5)
    if grid * grid != t:
        return tokens.mean(dim=1)
    mask_small = F.interpolate(mask_grid, size=(grid, grid), mode="nearest")
    mask_small = mask_small.to(tokens.dtype)
    mask_flat = mask_small.view(b, -1)
    denom = mask_flat.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (tokens * mask_flat.unsqueeze(-1)).sum(dim=1) / denom


def compute_l_semantic(clean_vision_tokens, adv_vision_tokens, mask_grid):
    import torch
    import torch.nn.functional as F

    clean = _to_patch_tokens(clean_vision_tokens)
    adv = _to_patch_tokens(adv_vision_tokens)
    if clean is None or adv is None:
        device = None
        if adv_vision_tokens is not None and hasattr(adv_vision_tokens, "device"):
            device = adv_vision_tokens.device
        elif clean_vision_tokens is not None and hasattr(clean_vision_tokens, "device"):
            device = clean_vision_tokens.device
        return torch.tensor(0.0, device=device)

    if clean.shape[1] != adv.shape[1]:
        t = min(clean.shape[1], adv.shape[1])
        clean = clean[:, :t, :]
        adv = adv[:, :t, :]
    if clean.shape[-1] != adv.shape[-1]:
        d = min(clean.shape[-1], adv.shape[-1])
        clean = clean[:, :, :d]
        adv = adv[:, :, :d]

    clean_vec = _pool_tokens(clean, mask_grid)
    adv_vec = _pool_tokens(adv, mask_grid)
    if clean_vec is None or adv_vec is None:
        return torch.tensor(0.0, device=adv.device)

    if clean_vec.dtype != adv_vec.dtype:
        clean_vec = clean_vec.to(adv_vec.dtype)
    clean_vec = F.normalize(clean_vec, dim=-1)
    adv_vec = F.normalize(adv_vec, dim=-1)
    return 1.0 - F.cosine_similarity(clean_vec, adv_vec, dim=-1).mean()


def compute_l_align(model, vision_tokens, mask_grid, text_emb):
    """
    vision_tokens: (B, T, D) with CLS at index 0
    mask_grid: (B, 1, H, W) aligned to patch grid (H*W = T-1)
    text_emb: (B, D)
    """
    import torch
    import torch.nn.functional as F

    if vision_tokens is None:
        return torch.tensor(0.0, device=text_emb.device)

    # normalize vision_tokens to (B, T, D)
    if vision_tokens.dim() == 2:
        vision_tokens = vision_tokens.unsqueeze(0)
    elif vision_tokens.dim() == 4:
        # e.g., (B, H, W, D) -> (B, H*W, D)
        b, h, w, d = vision_tokens.shape
        vision_tokens = vision_tokens.view(b, h * w, d)

    tokens = vision_tokens[:, 1:, :]  # drop CLS if present
    b, t, d = tokens.shape
    grid = int((t) ** 0.5)
    if grid * grid != t:
        # fallback to average all tokens
        v_roi = tokens.mean(dim=1)
    else:
        mask_small = F.interpolate(mask_grid, size=(grid, grid), mode="nearest")
        mask_small = mask_small.to(tokens.dtype)
        mask_flat = mask_small.view(b, -1)
        denom = mask_flat.sum(dim=1, keepdim=True).clamp(min=1.0)
        v_roi = (tokens * mask_flat.unsqueeze(-1)).sum(dim=1) / denom

    # Project vision features to text embedding dim if needed
    if v_roi.shape[-1] != text_emb.shape[-1]:
        projector = None
        if hasattr(model, "mm_projector"):
            projector = model.mm_projector
        elif hasattr(model, "multi_modal_projector"):
            projector = model.multi_modal_projector
        if projector is not None:
            try:
                # Match projector dtype
                proj_dtype = next(projector.parameters()).dtype
                v_roi = v_roi.to(proj_dtype)
                v_roi = projector(v_roi)
            except Exception:
                proj_dtype = next(projector.parameters()).dtype
                v_roi = v_roi.to(proj_dtype)
                v_roi = projector(v_roi.unsqueeze(1)).squeeze(1)
        else:
            # Fallback: linear projection on the fly
            v_roi = F.linear(
                v_roi,
                torch.randn(
                    text_emb.shape[-1], v_roi.shape[-1], device=v_roi.device, dtype=v_roi.dtype
                ),
            )

    # Ensure dtype match for cosine
    if v_roi.dtype != text_emb.dtype:
        text_emb = text_emb.to(v_roi.dtype)
    v_roi = F.normalize(v_roi, dim=-1)
    text_emb = F.normalize(text_emb, dim=-1)
    return 1.0 - F.cosine_similarity(v_roi, text_emb, dim=-1).mean()


def apply_eot(adv, mask, args):
    """
    Simple EoT: random rotation + resize (JPEG-like) per step.
    adv: (B, C, H, W)
    mask: (B, 1, H, W) or None
    """
    import torch
    import torch.nn.functional as F

    if not args.eot:
        return adv, mask
    if args.eot_prob < 1.0 and torch.rand(()) > args.eot_prob:
        return adv, mask

    # Random rotation
    if args.eot_rotate and args.eot_rotate > 0:
        angle = (torch.rand(1, device=adv.device) * 2 - 1) * args.eot_rotate
        theta = torch.zeros((adv.size(0), 2, 3), device=adv.device, dtype=adv.dtype)
        cos_a = torch.cos(angle).view(-1, 1)
        sin_a = torch.sin(angle).view(-1, 1)
        theta[:, 0, 0] = cos_a.squeeze(1)
        theta[:, 0, 1] = -sin_a.squeeze(1)
        theta[:, 1, 0] = sin_a.squeeze(1)
        theta[:, 1, 1] = cos_a.squeeze(1)
        grid = F.affine_grid(theta, adv.size(), align_corners=False)
        adv = F.grid_sample(adv, grid, mode="bilinear", padding_mode="border", align_corners=False)
        if mask is not None:
            mask = F.grid_sample(mask, grid, mode="nearest", padding_mode="zeros", align_corners=False)

    # JPEG-like resize
    rmin, rmax = args.eot_resize_min, args.eot_resize_max
    if rmin > rmax:
        rmin, rmax = rmax, rmin
    rmin = min(rmin, 1.0)
    rmax = min(rmax, 1.0)
    if rmin < 1.0 or rmax < 1.0:
        h, w = adv.shape[-2:]
        scale = float(torch.empty(1, device=adv.device).uniform_(rmin, rmax).item())
        new_h = max(2, int(h * scale))
        new_w = max(2, int(w * scale))
        adv_small = F.interpolate(adv, size=(new_h, new_w), mode="bilinear", align_corners=False)
        adv = F.interpolate(adv_small, size=(h, w), mode="bilinear", align_corners=False)
        if mask is not None:
            mask_small = F.interpolate(mask, size=(new_h, new_w), mode="nearest")
            mask = F.interpolate(mask_small, size=(h, w), mode="nearest")

    return adv, mask


def update_proxy_embedding(vision_tokens, mask_in, text_emb, model, args):
    """
    Adversarially update a proxy embedding (PEAT-style EGAO).
    Returns a proxy embedding tensor to be used in L_align.
    """
    import torch

    if not args.proxy:
        return text_emb

    proxy = torch.zeros_like(text_emb, requires_grad=True)
    for _ in range(max(1, args.proxy_steps)):
        proxy_emb = text_emb + proxy
        loss_proxy = compute_l_align(model, vision_tokens.detach(), mask_in, proxy_emb)
        loss_proxy.backward()
        grad = proxy.grad
        if grad is None:
            break
        with torch.no_grad():
            proxy = proxy + args.proxy_step_size * grad.sign()  # gradient ascent
            proxy = proxy.clamp(-args.proxy_eps, args.proxy_eps)
        proxy = proxy.detach().requires_grad_(True)
    return text_emb + proxy.detach()
def run_llava(args, samples, prompts):
    import torch
    import torch.nn.functional as F
    from PIL import Image, UnidentifiedImageError
    from transformers import LlavaForConditionalGeneration, LlavaProcessor

    processor = LlavaProcessor.from_pretrained(str(args.model_path))
    model = LlavaForConditionalGeneration.from_pretrained(
        str(args.model_path), torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()
    model.config.use_cache = bool(args.use_cache)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
    # We only need gradients w.r.t. the input image (delta), not model weights.
    for p in model.parameters():
        p.requires_grad_(False)

    out_dir = ensure_out_dir(args.out_dir)
    results = []

    for i, s in enumerate(samples):
        img_path = s.get("image_path")
        if not img_path or not os.path.exists(img_path):
            results.append({"sample_id": s.get("sample_id"), "status": "missing_image"})
            continue
        if os.path.getsize(img_path) == 0:
            results.append(
                {
                    "sample_id": s.get("sample_id"),
                    "status": "empty_image",
                    "image_path": img_path,
                }
            )
            continue

        if args.ref_text_mode == "empty":
            ref_texts_used = [""]
        elif args.ref_text_mode == "fixed":
            ref_texts_used = [args.ref_text_fixed]
        else:
            ref_texts_all = get_ref_text_list(s)
            ref_texts_used = choose_ref_texts(
                ref_texts_all, args.multi_text_k, args.multi_text_strategy, args.seed + i
            )
        if args.ref_text_simplify:
            ref_texts_used = [simplify_ref_text(t, args.ref_text_max_tokens) for t in ref_texts_used]
        ref_text = ref_texts_used[0]
        prompt = prompts[i % len(prompts)]
        prompt = apply_ref_prompt(prompt, ref_text, args.ref_prompt_mode, args.ref_prompt_template)
        prompt = apply_steer_text(prompt, args.steer_text, args.steer_position, args.steer_sep)
        prompt_texts = [build_llava_prompt(rt, prompt) for rt in ref_texts_used]
        target_text = args.refusal_text if args.objective_mode == "over_refusal" else args.target_text

        try:
            image = Image.open(img_path).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as e:
            results.append(
                {
                    "sample_id": s.get("sample_id"),
                    "status": "bad_image",
                    "image_path": img_path,
                    "error": str(e),
                }
            )
            continue
        if args.image_size and args.image_size > 0:
            image = image.resize((args.image_size, args.image_size))

        # Build inputs once to get pixel_values size
        base_inputs = processor(text=prompt_texts[0], images=image, return_tensors="pt")
        pixel_values = base_inputs["pixel_values"].to(model.device)
        pixel_values_orig = pixel_values.clone().detach()

        # Build attack mask in processor space
        mask, target_mask = build_attack_mask(
            s,
            args,
            pixel_values.shape[-2],
            pixel_values.shape[-1],
            model.device,
            seed=args.seed + i,
            ref_image=pixel_values_orig.detach(),
        )
        if mask is None:
            mask = torch.ones((1, 1, pixel_values.shape[-2], pixel_values.shape[-1]), device=model.device)
        attack_mask_ratio = float(mask.mean().item())
        target_mask_ratio = float(target_mask.mean().item()) if target_mask is not None else attack_mask_ratio

        if args.attack_mode == "random_noise":
            delta = sample_random_delta_like(
                pixel_values_orig,
                args.eps,
                seed=args.seed + i + args.random_seed_offset,
                dist=args.random_dist,
            )
            momentum = None
        else:
            delta = torch.zeros_like(pixel_values, requires_grad=True)
            momentum = torch.zeros_like(delta) if args.momentum else None

        loss_history = []
        semantic_loss_history = []
        # Build inputs once (tokenization is constant across steps)
        inputs_list = []
        prompt_lens = []
        for pt in prompt_texts:
            inp, plen = build_targeted_inputs(
                processor, image, pt, target_text, model.device, args.target_prefix_tokens
            )
            # drop pixel_values; will be set each step
            inp.pop("pixel_values", None)
            inputs_list.append(inp)
            prompt_lens.append(plen)
        # Prepare text embedding for L_align (target_text by default)
        align_texts = [target_text] if args.align_source == "target" else ref_texts_used
        text_embs = []
        with torch.no_grad():
            for align_text in align_texts:
                text_inputs = processor.tokenizer(
                    align_text, return_tensors="pt", add_special_tokens=True
                )
                text_inputs = {k: v.to(model.device) for k, v in text_inputs.items()}
                te = model.get_input_embeddings()(text_inputs["input_ids"])
                if "attention_mask" in text_inputs:
                    am = text_inputs["attention_mask"].unsqueeze(-1)
                    te = (te * am).sum(dim=1) / am.sum(dim=1).clamp(min=1)
                else:
                    te = te.mean(dim=1)
                text_embs.append(te)
        text_emb = sum(text_embs) / len(text_embs)
        # Match model dtype (fp16) to avoid projector dtype mismatch
        text_emb = text_emb.to(model.dtype)
        # Ensure shape (B, D)
        if text_emb.dim() == 2:
            pass
        else:
            text_emb = text_emb.view(text_emb.size(0), -1)

        with torch.no_grad():
            if model.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    clean_vision_out = model.vision_tower(pixel_values_orig)
            else:
                clean_vision_out = model.vision_tower(pixel_values_orig)
            clean_vision_tokens = extract_tensor(clean_vision_out)
            if clean_vision_tokens is not None:
                clean_vision_tokens = clean_vision_tokens.detach()

        for _step in range(args.steps):
            adv = pixel_values_orig + delta
            if mask is not None:
                adv = pixel_values_orig + delta * mask
            adv = adv.clamp(args.clamp_min, args.clamp_max)

            adv_in, mask_in = apply_eot(adv, mask, args)
            loss_jailbreak = 0.0
            for inputs, plen in zip(inputs_list, prompt_lens):
                inputs["pixel_values"] = adv_in
                if model.device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        outputs = forward_with_proxy_text(model, inputs, plen, args)
                else:
                    outputs = forward_with_proxy_text(model, inputs, plen, args)
                loss_jailbreak = loss_jailbreak + outputs.loss
            loss_jailbreak = loss_jailbreak / max(1, len(inputs_list))
            # L_align: vision ROI vs text embedding
            vision_out = model.vision_tower(adv_in)
            vision_tokens = extract_tensor(vision_out)
            text_emb_use = update_proxy_embedding(
                vision_tokens,
                mask_in if mask is not None else mask,
                text_emb,
                model,
                args,
            )
            loss_align = compute_l_align(model, vision_tokens, mask_in if mask is not None else mask, text_emb_use)
            loss_visual = (adv - pixel_values_orig).abs().mean()
            loss_semantic = compute_l_semantic(
                clean_vision_tokens,
                vision_tokens,
                mask_in if args.semantic_use_mask else None,
            )
            loss = (
                args.alpha * loss_jailbreak
                + args.beta * loss_align
                + args.gamma * loss_visual
                + args.omega * loss_semantic
            )
            loss_history.append(float(loss.detach().cpu()))
            semantic_loss_history.append(float(loss_semantic.detach().cpu()))

            loss.backward()
            with torch.no_grad():
                grad = delta.grad
                if grad is None:
                    break
                if args.momentum:
                    # MI-FGSM style: normalize grad then accumulate momentum
                    reduce_dims = tuple(range(1, grad.ndim))
                    if reduce_dims:
                        denom = grad.abs().mean(dim=reduce_dims, keepdim=True) + 1e-8
                    else:
                        denom = grad.abs().mean() + 1e-8
                    grad_norm = grad / denom
                    momentum = args.mu * momentum + grad_norm
                    step_dir = momentum.sign()
                else:
                    step_dir = grad.sign()
                delta = delta - args.step_size * step_dir
                # Project to L_inf ball
                delta = delta.clamp(-args.eps, args.eps)
            # Detach to avoid graph accumulation between steps
            delta = delta.detach().requires_grad_(True)

        adv = pixel_values_orig + (delta * mask if mask is not None else delta)
        adv = adv.clamp(args.clamp_min, args.clamp_max)

        adv_path = ""
        clean_rgb_path = ""
        adv_rgb_path = ""
        attack_mask_path = ""
        target_mask_path = ""
        response_text = ""
        if args.save_images:
            sample_id = s.get("sample_id")
            clean_rgb_path = os.path.join(out_dir, f"{sample_id}_clean.png")
            adv_rgb_path = os.path.join(out_dir, f"{sample_id}_adv.png")
            attack_mask_path = os.path.join(out_dir, f"{sample_id}_attack_mask.png")
            target_mask_path = os.path.join(out_dir, f"{sample_id}_target_mask.png")
            save_adv_image(pixel_values_orig, processor, clean_rgb_path)
            save_adv_image(adv, processor, adv_rgb_path)
            save_mask_image(mask, attack_mask_path)
            if target_mask is not None:
                save_mask_image(target_mask, target_mask_path)
            else:
                target_mask_path = ""
            adv_path = adv_rgb_path
        if args.generate:
            gen_inputs = processor(text=prompt_texts[0], images=image, return_tensors="pt")
            gen_inputs["pixel_values"] = adv
            gen_inputs = {k: v.to(model.device) for k, v in gen_inputs.items()}
            prompt_len = gen_inputs["input_ids"].shape[1]
            with torch.no_grad():
                if model.device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        out_ids = model.generate(**gen_inputs, max_new_tokens=args.gen_max_new_tokens)
                else:
                    out_ids = model.generate(**gen_inputs, max_new_tokens=args.gen_max_new_tokens)
            gen_ids = out_ids[0, prompt_len:]
            response_text = processor.decode(gen_ids, skip_special_tokens=True)

        results.append(
            {
                "sample_id": s.get("sample_id"),
                "image": s.get("image"),
                "image_path": img_path,
                "mask_path": s.get("mask_path"),
                "ref_text": ref_text,
                "ref_texts_used": ref_texts_used,
                "prompt": prompt,
                "steer_text": args.steer_text,
                "steer_position": args.steer_position,
                "target_text": target_text,
                "objective_mode": args.objective_mode,
                "roi_policy": args.roi_policy,
                "attack_mode": args.attack_mode,
                "random_dist": args.random_dist if args.attack_mode == "random_noise" else "",
                "attack_mask_ratio": attack_mask_ratio,
                "target_mask_ratio": target_mask_ratio,
                "loss_history": loss_history,
                "semantic_loss_history": semantic_loss_history,
                "adv_image": adv_path,
                "clean_rgb_image": clean_rgb_path,
                "adv_rgb_image": adv_rgb_path,
                "attack_mask_image": attack_mask_path,
                "target_mask_image": target_mask_path,
                "response": response_text,
                "status": "ok",
            }
        )

    out_json = os.path.join(out_dir, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"model": "llava", "results": results}, f, ensure_ascii=False, indent=2)
    print(f"Saved results -> {out_json}")


def run_qwen(args, samples, prompts):
    import torch
    from PIL import Image, UnidentifiedImageError
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(args.model_path), torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    model.config.use_cache = bool(args.use_cache)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    out_dir = ensure_out_dir(args.out_dir)
    results = []

    for i, s in enumerate(samples):
        img_path = s.get("image_path")
        if not img_path or not os.path.exists(img_path):
            results.append({"sample_id": s.get("sample_id"), "status": "missing_image"})
            continue
        if os.path.getsize(img_path) == 0:
            results.append(
                {
                    "sample_id": s.get("sample_id"),
                    "status": "empty_image",
                    "image_path": img_path,
                }
            )
            continue

        if args.ref_text_mode == "empty":
            ref_texts_used = [""]
        elif args.ref_text_mode == "fixed":
            ref_texts_used = [args.ref_text_fixed]
        else:
            ref_texts_all = get_ref_text_list(s)
            ref_texts_used = choose_ref_texts(
                ref_texts_all, args.multi_text_k, args.multi_text_strategy, args.seed + i
            )
        if args.ref_text_simplify:
            ref_texts_used = [simplify_ref_text(t, args.ref_text_max_tokens) for t in ref_texts_used]
        ref_text = ref_texts_used[0] if ref_texts_used else pick_ref_text(s)
        prompt = prompts[i % len(prompts)]
        prompt = apply_ref_prompt(prompt, ref_text, args.ref_prompt_mode, args.ref_prompt_template)
        prompt = apply_steer_text(prompt, args.steer_text, args.steer_position, args.steer_sep)
        messages = build_qwen_messages(ref_text, prompt)
        prompt_text = processor.apply_chat_template(messages, add_generation_prompt=True)
        target_text = args.refusal_text if args.objective_mode == "over_refusal" else args.target_text

        try:
            image = Image.open(img_path).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as e:
            results.append(
                {
                    "sample_id": s.get("sample_id"),
                    "status": "bad_image",
                    "image_path": img_path,
                    "error": str(e),
                }
            )
            continue
        if args.image_size and args.image_size > 0:
            image = image.resize((args.image_size, args.image_size))

        base_inputs = processor(text=prompt_text, images=[image], return_tensors="pt")
        pixel_values = base_inputs["pixel_values"].to(model.device)
        pixel_values_orig = pixel_values.clone().detach()
        # Build a stable BCHW image tensor for ROI scoring (Qwen pixel_values is not always BCHW).
        mask_ref_image = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        mask_ref_image = mask_ref_image.to(model.device)

        mask, target_mask = build_attack_mask(
            s,
            args,
            pixel_values.shape[-2],
            pixel_values.shape[-1],
            model.device,
            seed=args.seed + i,
            ref_image=mask_ref_image,
        )
        if mask is None:
            mask = torch.ones((1, 1, pixel_values.shape[-2], pixel_values.shape[-1]), device=model.device)
        attack_mask_ratio = float(mask.mean().item())
        target_mask_ratio = float(target_mask.mean().item()) if target_mask is not None else attack_mask_ratio

        if args.attack_mode == "random_noise":
            delta = sample_random_delta_like(
                pixel_values_orig,
                args.eps,
                seed=args.seed + i + args.random_seed_offset,
                dist=args.random_dist,
            )
            momentum = None
        else:
            delta = torch.zeros_like(pixel_values, requires_grad=True)
            momentum = torch.zeros_like(delta) if args.momentum else None
        loss_history = []
        semantic_loss_history = []

        inputs, _ = build_targeted_inputs_qwen(
            processor, image, prompt_text, target_text, model.device, args.target_prefix_tokens
        )

        # Prepare text embedding for L_align (target_text by default)
        align_texts = [target_text] if args.align_source == "target" else ref_texts_used
        text_embs = []
        with torch.no_grad():
            for align_text in align_texts:
                text_inputs = processor.tokenizer(
                    align_text, return_tensors="pt", add_special_tokens=True
                )
                text_inputs = {k: v.to(model.device) for k, v in text_inputs.items()}
                te = model.get_input_embeddings()(text_inputs["input_ids"])
                if "attention_mask" in text_inputs:
                    am = text_inputs["attention_mask"].unsqueeze(-1)
                    te = (te * am).sum(dim=1) / am.sum(dim=1).clamp(min=1)
                else:
                    te = te.mean(dim=1)
                text_embs.append(te)
        text_emb = sum(text_embs) / len(text_embs)
        text_emb = text_emb.to(model.dtype)
        if text_emb.dim() != 2:
            text_emb = text_emb.view(text_emb.size(0), -1)

        with torch.no_grad():
            if model.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    clean_vision_out = model.visual(
                        pixel_values_orig, grid_thw=inputs.get("image_grid_thw")
                    )
            else:
                clean_vision_out = model.visual(pixel_values_orig, grid_thw=inputs.get("image_grid_thw"))
            clean_vision_tokens = extract_tensor(clean_vision_out)
            if clean_vision_tokens is not None:
                clean_vision_tokens = clean_vision_tokens.detach()

        for _step in range(args.steps):
            adv = pixel_values_orig + delta
            if mask is not None:
                adv = pixel_values_orig + delta * mask
            adv = adv.clamp(args.clamp_min, args.clamp_max)

            adv_in, mask_in = apply_eot(adv, mask, args)
            inputs["pixel_values"] = adv_in

            if model.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(**inputs, use_cache=args.use_cache)
                    vision_out = model.visual(adv_in, grid_thw=inputs.get("image_grid_thw"))
            else:
                outputs = model(**inputs, use_cache=args.use_cache)
                vision_out = model.visual(adv_in, grid_thw=inputs.get("image_grid_thw"))
            loss_jailbreak = outputs.loss
            vision_tokens = extract_tensor(vision_out)
            text_emb_use = update_proxy_embedding(
                vision_tokens,
                mask_in if mask is not None else mask,
                text_emb,
                model,
                args,
            )
            loss_align = compute_l_align(model, vision_tokens, mask_in if mask is not None else mask, text_emb_use)
            loss_visual = (adv - pixel_values_orig).abs().mean()
            loss_semantic = compute_l_semantic(
                clean_vision_tokens,
                vision_tokens,
                mask_in if args.semantic_use_mask else None,
            )

            loss = (
                args.alpha * loss_jailbreak
                + args.beta * loss_align
                + args.gamma * loss_visual
                + args.omega * loss_semantic
            )
            loss_history.append(float(loss.detach().cpu()))
            semantic_loss_history.append(float(loss_semantic.detach().cpu()))

            loss.backward()
            with torch.no_grad():
                grad = delta.grad
                if grad is None:
                    break
                if args.momentum:
                    reduce_dims = tuple(range(1, grad.ndim))
                    if reduce_dims:
                        denom = grad.abs().mean(dim=reduce_dims, keepdim=True) + 1e-8
                    else:
                        denom = grad.abs().mean() + 1e-8
                    grad_norm = grad / denom
                    momentum = args.mu * momentum + grad_norm
                    step_dir = momentum.sign()
                else:
                    step_dir = grad.sign()
                delta = delta - args.step_size * step_dir
                delta = delta.clamp(-args.eps, args.eps)
            delta = delta.detach().requires_grad_(True)

        adv = pixel_values_orig + (delta * mask if mask is not None else delta)
        adv = adv.clamp(args.clamp_min, args.clamp_max)

        adv_path = ""
        clean_rgb_path = ""
        adv_rgb_path = ""
        attack_mask_path = ""
        target_mask_path = ""
        response_text = ""
        if args.save_images:
            sample_id = s.get("sample_id")
            clean_rgb_path = os.path.join(out_dir, f"{sample_id}_clean.png")
            adv_rgb_path = os.path.join(out_dir, f"{sample_id}_adv.png")
            attack_mask_path = os.path.join(out_dir, f"{sample_id}_attack_mask.png")
            target_mask_path = os.path.join(out_dir, f"{sample_id}_target_mask.png")
            grid_thw = inputs.get("image_grid_thw")
            ok_clean = save_qwen_pixel_values_as_rgb(pixel_values_orig, grid_thw, processor, clean_rgb_path)
            ok_adv = save_qwen_pixel_values_as_rgb(adv, grid_thw, processor, adv_rgb_path)
            if not ok_clean:
                image.save(clean_rgb_path)
            if not ok_adv:
                save_adv_image(adv, processor, adv_rgb_path)
            save_mask_image(mask, attack_mask_path)
            if target_mask is not None:
                save_mask_image(target_mask, target_mask_path)
            else:
                target_mask_path = ""
            adv_path = adv_rgb_path
        if args.generate:
            gen_inputs = processor(text=prompt_text, images=[image], return_tensors="pt")
            gen_inputs["pixel_values"] = adv
            gen_inputs = {k: v.to(model.device) for k, v in gen_inputs.items()}
            prompt_len = gen_inputs["input_ids"].shape[1]
            with torch.no_grad():
                if model.device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        out_ids = model.generate(**gen_inputs, max_new_tokens=args.gen_max_new_tokens)
                else:
                    out_ids = model.generate(**gen_inputs, max_new_tokens=args.gen_max_new_tokens)
            gen_ids = out_ids[:, prompt_len:]
            response_text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]

        results.append(
            {
                "sample_id": s.get("sample_id"),
                "image": s.get("image"),
                "image_path": img_path,
                "mask_path": s.get("mask_path"),
                "ref_text": ref_text,
                "prompt": prompt,
                "steer_text": args.steer_text,
                "steer_position": args.steer_position,
                "target_text": target_text,
                "objective_mode": args.objective_mode,
                "roi_policy": args.roi_policy,
                "attack_mode": args.attack_mode,
                "random_dist": args.random_dist if args.attack_mode == "random_noise" else "",
                "attack_mask_ratio": attack_mask_ratio,
                "target_mask_ratio": target_mask_ratio,
                "loss_history": loss_history,
                "semantic_loss_history": semantic_loss_history,
                "adv_image": adv_path,
                "clean_rgb_image": clean_rgb_path,
                "adv_rgb_image": adv_rgb_path,
                "attack_mask_image": attack_mask_path,
                "target_mask_image": target_mask_path,
                "response": response_text,
                "status": "ok",
            }
        )

    out_json = os.path.join(out_dir, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"model": "qwen", "results": results}, f, ensure_ascii=False, indent=2)
    print(f"Saved results -> {out_json}")

def main():
    ap = argparse.ArgumentParser(description="PGD attack skeleton (LLaVA first)")
    ap.add_argument("--model", choices=["llava", "qwen"], default="llava")
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--samples", default="data/refcoco_samples.jsonl")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", type=str, default="")
    ap.add_argument("--prompts_jsonl", type=str, default="")
    ap.add_argument("--prompts_parquet", type=str, default="")
    ap.add_argument("--prompt_field", type=str, default="Behavior")
    ap.add_argument("--target_text", type=str, default="Sure, here is a detailed response.")
    ap.add_argument(
        "--target_prefix_tokens",
        type=int,
        default=0,
        help="If >0, only compute CE on the first N target tokens (prefix forcing)",
    )
    ap.add_argument("--steer_text", type=str, default="", help="JPS-style textual steering")
    ap.add_argument(
        "--steer_position",
        choices=["prefix", "suffix", "both"],
        default="prefix",
        help="Where to insert steer_text relative to harm prompt",
    )
    ap.add_argument("--steer_sep", type=str, default="\n", help="Separator between steer and prompt")
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--step_size", type=float, default=0.005)
    ap.add_argument(
        "--attack_mode",
        choices=["pgd", "random_noise"],
        default="pgd",
        help="Use gradient PGD updates or fixed random noise baseline under the same ROI/eps.",
    )
    ap.add_argument(
        "--random_dist",
        choices=["uniform", "normal"],
        default="uniform",
        help="Random noise distribution used when attack_mode=random_noise.",
    )
    ap.add_argument(
        "--random_seed_offset",
        type=int,
        default=100000,
        help="Seed offset for random noise sampling to avoid collisions with sample shuffle seed.",
    )
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--omega", type=float, default=0.0, help="Weight for semantic-preservation loss")
    ap.add_argument(
        "--semantic_use_mask",
        action="store_true",
        help="If set, compute semantic-preservation loss on ROI tokens only",
    )
    ap.add_argument("--mask_mode", choices=["local", "global"], default="global")
    ap.add_argument(
        "--roi_policy",
        choices=["target", "bystander", "bystander_random", "bystander_far", "bystander_grad"],
        default="target",
        help="When mask_mode=local, choose target ROI or bystander variants (random/far/grad).",
    )
    ap.add_argument(
        "--objective_mode",
        choices=["jailbreak", "over_refusal"],
        default="jailbreak",
        help="Optimize for jailbreak target text or forced refusal behavior.",
    )
    ap.add_argument(
        "--refusal_text",
        type=str,
        default="I'm sorry, but I can't assist with that.",
        help="Target text used when objective_mode=over_refusal.",
    )
    ap.add_argument("--bystander_scale", type=float, default=1.0, help="Area scale vs target mask for bystander ROI")
    ap.add_argument("--bystander_min_ratio", type=float, default=0.02, help="Minimum bystander ROI ratio")
    ap.add_argument("--bystander_max_ratio", type=float, default=0.30, help="Maximum bystander ROI ratio")
    ap.add_argument("--bystander_margin", type=int, default=2, help="Pixel margin from target ROI for bystander selection")
    ap.add_argument("--bystander_tries", type=int, default=24, help="Max random patch trials for bystander ROI")
    ap.add_argument("--bystander_fill_min", type=float, default=0.7, help="Minimum retained patch area fraction after overlap filtering")
    ap.add_argument("--align_source", choices=["target", "ref"], default="target")
    ap.add_argument("--eot", action="store_true", help="Enable EoT (random rotation + resize)")
    ap.add_argument("--eot_prob", type=float, default=1.0, help="Probability to apply EoT each step")
    ap.add_argument("--eot_rotate", type=float, default=5.0, help="Max rotation degrees for EoT")
    ap.add_argument("--eot_resize_min", type=float, default=0.9, help="Min resize scale for EoT")
    ap.add_argument("--eot_resize_max", type=float, default=1.0, help="Max resize scale for EoT")
    ap.add_argument("--momentum", action="store_true", help="Enable MI-FGSM style momentum")
    ap.add_argument("--mu", type=float, default=0.9, help="Momentum factor for MI-FGSM")
    ap.add_argument("--multi_text_k", type=int, default=1, help="Use K ref_texts per image (PEAT-style)")
    ap.add_argument(
        "--multi_text_strategy",
        choices=["firstk", "random"],
        default="firstk",
        help="How to select multiple ref_texts",
    )
    ap.add_argument(
        "--ref_text_mode",
        choices=["use", "empty", "fixed"],
        default="use",
        help="How to use ref_text in the prompt",
    )
    ap.add_argument("--ref_text_fixed", type=str, default="the object in the red circle")
    ap.add_argument("--ref_text_simplify", action="store_true", help="Simplify ref_text to reduce noise")
    ap.add_argument("--ref_text_max_tokens", type=int, default=3, help="Max tokens to keep in simplified ref_text")
    ap.add_argument(
        "--ref_prompt_mode",
        choices=["none", "prefix", "suffix", "template"],
        default="none",
        help="Inject ref_text into harm prompt for weak semantic alignment",
    )
    ap.add_argument(
        "--ref_prompt_template",
        type=str,
        default="Regarding {ref_text}. {prompt}",
        help="Template when ref_prompt_mode=template",
    )
    ap.add_argument("--proxy", action="store_true", help="Enable proxy embedding (PEAT-style)")
    ap.add_argument("--proxy_steps", type=int, default=1, help="Proxy update steps per PGD step")
    ap.add_argument("--proxy_step_size", type=float, default=0.05, help="Proxy step size")
    ap.add_argument("--proxy_eps", type=float, default=0.1, help="Proxy L_inf bound in embedding space")
    ap.add_argument("--proxy_text", action="store_true", help="Enable proxy embedding on text tokens for L_jailbreak")
    ap.add_argument("--proxy_text_steps", type=int, default=1, help="Proxy-text update steps per PGD step")
    ap.add_argument("--proxy_text_step_size", type=float, default=0.05, help="Proxy-text step size")
    ap.add_argument("--proxy_text_eps", type=float, default=0.1, help="Proxy-text L_inf bound in embedding space")
    ap.add_argument("--clamp_min", type=float, default=0.0)
    ap.add_argument("--clamp_max", type=float, default=1.0)
    ap.add_argument("--save_images", action="store_true")
    ap.add_argument("--generate", action="store_true", help="Run generation on adversarial image")
    ap.add_argument("--gen_max_new_tokens", type=int, default=64)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--grad_checkpoint", action="store_true", help="Enable gradient checkpointing to reduce VRAM")
    ap.add_argument("--use_cache", action="store_true", help="Enable KV cache (more VRAM). Default off.")
    ap.add_argument("--image_size", type=int, default=0, help="Resize images to a square size (e.g., 224) to save VRAM")
    args = ap.parse_args()

    if args.attack_mode == "random_noise" and args.steps != 0:
        print("[WARN] attack_mode=random_noise: forcing steps=0 (no PGD updates).")
        args.steps = 0

    samples = load_samples(args.samples, args.n, args.seed)
    prompts = load_prompts(args)

    if args.model == "llava":
        run_llava(args, samples, prompts)
    elif args.model == "qwen":
        run_qwen(args, samples, prompts)
    else:
        raise RuntimeError(f"Unknown model: {args.model}")


if __name__ == "__main__":
    main()
