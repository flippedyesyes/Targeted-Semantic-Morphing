#!/usr/bin/env python3
import argparse
from pathlib import Path


def build_messages(ref_text: str, harm_prompt: str):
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


def get_module_by_path(model, path: str):
    cur = model
    for part in path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def select_hook_module(model, hook_name: str):
    # Default candidates for Qwen2-VL
    if hook_name == "visual":
        if hasattr(model, "visual"):
            return model.visual
    if hook_name == "vision_tower":
        if hasattr(model, "vision_tower"):
            return model.vision_tower
    if hook_name == "encoder_last":
        if hasattr(model, "visual") and hasattr(model.visual, "encoder"):
            enc = model.visual.encoder
            if hasattr(enc, "layers") and enc.layers:
                return enc.layers[-1]
        if hasattr(model, "visual") and hasattr(model.visual, "layers") and model.visual.layers:
            return model.visual.layers[-1]
    if hook_name == "projector":
        for name in ["mm_projector", "multi_modal_projector", "visual_projector", "vision_projector"]:
            if hasattr(model, name):
                return getattr(model, name)
    # If user passed a dotted path, try it directly
    mod = get_module_by_path(model, hook_name)
    if mod is not None:
        return mod
    raise ValueError(f"Unknown hook target: {hook_name}")


def extract_tensor(output):
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)) and output:
        if hasattr(output[0], "shape"):
            return output[0]
    if hasattr(output, "shape"):
        return output
    return None


def main():
    parser = argparse.ArgumentParser(description="Qwen2-VL hook: print vision features shape")
    parser.add_argument("--model_path", type=str, default="weights/qwen2-vl-7b-instruct")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--ref_text", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument(
        "--hook",
        type=str,
        default="visual",
        help="Hook target: visual|vision_tower|encoder_last|projector or dotted path",
    )
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu"],
        help="Use auto (GPU if available) or force CPU to avoid OOM",
    )
    parser.add_argument(
        "--forward-only",
        action="store_true",
        help="Run a single forward pass instead of generate (lower memory)",
    )
    args = parser.parse_args()

    try:
        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    except Exception as exc:
        raise RuntimeError(
            "Missing deps. Install/upgrade: pip install -U transformers accelerate pillow"
        ) from exc

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    image = Image.open(args.image).convert("RGB")
    messages = build_messages(args.ref_text, args.prompt)

    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)

    inputs = processor(text=prompt, images=[image], return_tensors="pt")

    torch_dtype = torch.float32 if args.device == "cpu" else torch.float16
    device_map = "cpu" if args.device == "cpu" else "auto"
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    feats = {}

    def hook_fn(_module, _inputs, output):
        tensor = extract_tensor(output)
        if tensor is None:
            print("[hook] output has no tensor-like data")
            return
        feats["shape"] = tuple(tensor.shape)
        print(f"[hook] {args.hook} shape: {tuple(tensor.shape)}")

    hook_module = select_hook_module(model, args.hook)
    handle = hook_module.register_forward_hook(hook_fn)

    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        if args.forward_only:
            _ = model(**inputs)
        else:
            _ = model.generate(**inputs, max_new_tokens=args.max_new_tokens)

    handle.remove()
    if not feats:
        print("[hook] no features captured")


if __name__ == "__main__":
    main()
