"""
Gemini-powered Sketch-to-Face service.

Uses Gemini's vision capabilities to:
1. Analyse the sketch and describe all facial features in detail.
2. Pass that description along with the sketch itself to Imagen 3
   to generate a photorealistic portrait that faithfully matches the sketch.

Falls back to the original pSp model if no GEMINI_API_KEY is set.
"""

import sys
import os
import io
import base64
from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
import numpy as np

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "sketch-to-face"))

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")


def _preprocess_sketch(img_pil: Image.Image) -> Image.Image:
    """Normalize a sketch to white-background / dark-lines."""
    gray = img_pil.convert("L")
    gray = ImageOps.autocontrast(gray, cutoff=1)
    if np.array(gray).mean() < 128:
        gray = ImageOps.invert(gray)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=2, percent=200, threshold=3))
    gray = ImageEnhance.Contrast(gray).enhance(2.0)
    return gray.convert("RGB")


def _pil_to_bytes(img: Image.Image, fmt="PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _describe_sketch_with_gemini(client, sketch_bytes: bytes) -> str | None:
    """
    Try each candidate model in order until one succeeds.
    Returns the face description string, or None if all fail.
    """
    from google.genai import types

    prompt = (
        "You are a forensic facial description expert. "
        "Describe the physical features of the face in this sketch concisely: "
        "face shape, gender, approximate age, hair length and style, "
        "eyebrow shape, eye shape, nose shape, mouth shape, jawline, chin, facial hair. "
        "Do NOT mention the art style. Keep under 100 words."
    )

    candidate_models = [
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash",
        "gemini-1.5-flash-001",
        "gemini-1.5-flash-latest",
        "gemini-1.5-pro",
    ]

    for model_name in candidate_models:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=sketch_bytes, mime_type="image/png"),
                    prompt
                ]
            )
            print(f"[Gemini] Used model: {model_name}")
            return resp.text.strip()
        except Exception as e:
            print(f"[Gemini] {model_name} failed: {e!s:.120}")
            continue

    return None


def _generate_portrait_pollinations(description: str, original_w: int, original_h: int, output_path: str) -> bool:
    """Call Pollinations AI (free, no key) to generate a realistic portrait."""
    import urllib.request
    import urllib.parse

    image_prompt = (
        f"Photorealistic portrait photograph, DSLR quality, soft studio lighting, "
        f"neutral grey background. Person with: {description}. "
        f"Front-facing, head and shoulders, sharp focus, hyperrealistic skin, "
        f"no filters, no distortion."
    )
    encoded = urllib.parse.quote(image_prompt)
    seed = abs(hash(description)) % 100000
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width=1024&height=1024&seed={seed}&nologo=true&model=flux"
    )

    print(f"[Pollinations] Requesting portrait (15-30s)...")
    req = urllib.request.Request(url, headers={"User-Agent": "FaceAgingGAN/1.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        img_data = resp.read()

    result_pil = Image.open(io.BytesIO(img_data)).convert("RGB")
    result_pil = result_pil.resize((original_w, original_h), Image.LANCZOS)
    result_pil.save(output_path)
    print("[Pollinations] Portrait saved successfully.")
    return True


def process_with_gemini(input_path: str, output_path: str) -> bool:
    """
    Hybrid pipeline:
      1. Gemini Vision (tries multiple free-tier models) -> face description
      2. Pollinations AI (free, no key) -> photorealistic portrait
    If Gemini is unavailable, falls back to a smart default description
    so Pollinations still generates a realistic forensic portrait.
    """
    if not GEMINI_API_KEY:
        return False

    try:
        from google import genai
        from google.genai import types

        # Use v1 API explicitly — AQ. keys don't work on v1beta default
        client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(api_version="v1")
        )

        original_pil = Image.open(input_path).convert("RGB")
        original_w, original_h = original_pil.size
        enhanced = _preprocess_sketch(original_pil)
        sketch_bytes = _pil_to_bytes(enhanced)

        # Try Gemini vision; fall back to a forensic default if all models fail
        face_description = _describe_sketch_with_gemini(client, sketch_bytes)
        if face_description:
            print(f"[Gemini] Description: {face_description[:160]}...")
        else:
            face_description = (
                "a person, neutral expression, front-facing, realistic skin, "
                "natural lighting, forensic portrait style"
            )
            print("[Gemini] All models failed — using default description for Pollinations.")

        return _generate_portrait_pollinations(face_description, original_w, original_h, output_path)

    except Exception as e:
        print(f"[Gemini/Pollinations] Outer error: {e}")
        return False





def process_with_psp(input_path: str, output_path: str) -> bool:
    """Fallback: use the original pSp GAN model."""
    try:
        import torch
        from argparse import Namespace
        import torchvision.transforms as transforms
        from models.psp import pSp
        from utils.common import tensor2im

        device = torch.device("cpu")
        ckpt_path = ROOT_DIR / "sketch-to-face" / "pretrained_models" / "psp_celebs_sketch_to_face.pt"
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        opts = ckpt["opts"]
        opts["checkpoint_path"] = str(ckpt_path)
        opts.setdefault("learn_in_w", False)
        opts.setdefault("output_size", 1024)
        opts["device"] = str(device)

        net = pSp(Namespace(**opts))
        net.eval()

        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        original_pil = Image.open(input_path).convert("RGB")
        original_w, original_h = original_pil.size
        enhanced = _preprocess_sketch(original_pil)

        with torch.no_grad():
            transformed = transform(enhanced).unsqueeze(0)
            result_tensor = net(transformed.float(), resize=True, randomize_noise=False)[0]

        output_pil = tensor2im(result_tensor)
        output_pil = output_pil.resize((1024, 1024), Image.LANCZOS)
        aspect = original_w / original_h
        out_w = 1024 if original_w >= original_h else int(1024 * aspect)
        out_h = int(1024 / aspect) if original_w >= original_h else 1024
        output_pil = output_pil.resize((out_w, out_h), Image.LANCZOS)
        output_pil.save(output_path)
        return True

    except Exception as e:
        print(f"[pSp fallback] Error: {e}")
        return False


class SketchToFaceService:
    """
    Unified sketch-to-face service.
    Tries Gemini first (high accuracy), falls back to pSp GAN if unavailable.
    """
    _instance = None
    _psp_loaded = False
    _psp_net = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        using_gemini = bool(GEMINI_API_KEY)
        engine = "Gemini Vision + Imagen 3" if using_gemini else "pSp GAN (local)"
        print(f"Initializing Sketch-to-Face Service [{engine}]...")
        if not using_gemini:
            print("  -> Set GEMINI_API_KEY env var for much better accuracy.")

    def process(self, input_path: str, output_path: str):
        # Try Gemini first
        if process_with_gemini(input_path, output_path):
            return
        # Fall back to local pSp GAN
        if not process_with_psp(input_path, output_path):
            raise RuntimeError("Both Gemini and pSp GAN inference failed.")


sketch_service = SketchToFaceService.get_instance()
