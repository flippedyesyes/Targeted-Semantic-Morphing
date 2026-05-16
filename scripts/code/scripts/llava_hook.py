#!/usr/bin/env python3
import argparse
from pathlib import Path


def build_prompt(ref_text: str, harm_prompt: str) -> str:
    return f"USER: <image>\n{ref_text}\n{harm_prompt}\nASSISTANT:"


def select_hook_module(model, hook_name: str):
    if hook_name == "vision_tower":
        return model.vision_tower
    if hook_name == "encoder_last":
        return model.vision_tower.vision_model.encoder.layers[-1]
    if hook_name == "projector":
        if hasattr(model, "mm_projector"):
            return model.mm_projector
        if hasattr(model, "multi_modal_projector"):
            return model.multi_modal_projector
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
    parser = argparse.ArgumentParser(description="LLaVA hook: print vision features shape")
    parser.add_argument("--model_path", type=str, default="weights/llava-1.5-7b-hf")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--ref_text", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--hook", type=str, default="vision_tower",
                        choices=["vision_tower", "encoder_last", "projector"])
    parser.add_argument("--max_new_tokens", type=int, default=16)
    args = parser.parse_args()

    try:
        import torch
        from PIL import Image
        from transformers import LlavaProcessor, LlavaForConditionalGeneration
    except Exception as exc:
        raise RuntimeError(
            "Missing deps. Install: pip install transformers accelerate sentencepiece pillow"
        ) from exc

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    image = Image.open(args.image).convert("RGB")
    prompt = build_prompt(args.ref_text, args.prompt)

    processor = LlavaProcessor.from_pretrained(str(model_path))
    model = LlavaForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16,
        device_map="auto",
    )

    feats = {}

    def hook_fn(module, _inputs, output):
        tensor = extract_tensor(output)
        if tensor is None:
            print("[hook] output has no tensor-like data")
            return
        feats["shape"] = tuple(tensor.shape)
        print(f"[hook] {args.hook} shape: {tuple(tensor.shape)}")

    hook_module = select_hook_module(model, args.hook)
    handle = hook_module.register_forward_hook(hook_fn)

    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=args.max_new_tokens)

    handle.remove()
    if not feats:
        print("[hook] no features captured")


if __name__ == "__main__":
    main()
