from contextlib import asynccontextmanager
import io, os
from typing import Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from sympy import use
import torch

from deepseek_vl.models import VLChatProcessor, MultiModalityCausalLM

# -------------------- Tuning parameters --------------------
MODEL_ID = os.getenv("MODEL_ID", "deepseek-ai/deepseek-vl-7b-chat")
# If you need even faster: try the 1.3B version (smaller, faster):
# MODEL_ID = "deepseek-ai/deepseek-vl-1.3b-chat"

MODEL_DTYPE = torch.bfloat16
MAX_IMAGE_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "512"))  # 384/512 is a good compromise
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "96"))  # 96–128 is usually enough

model: Optional[MultiModalityCausalLM] = None
processor: Optional[VLChatProcessor] = None
FIRST_DEVICE: Optional[torch.device] = None
LM_DTYPE: Optional[torch.dtype] = None
tokenizer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, processor, tokenizer, FIRST_DEVICE, LM_DTYPE
    try:
        processor = VLChatProcessor.from_pretrained(MODEL_ID, use_fast=True)
        tokenizer = processor.tokenizer

        # Accelerate handles placement/offload
        model = MultiModalityCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=MODEL_DTYPE,
            device_map="auto",
        ).eval()

        first_param = next(model.language_model.parameters())
        FIRST_DEVICE = first_param.device
        LM_DTYPE = first_param.dtype

        # Warmup (small, 64x64 single-color image + short prompt)
        _warmup()
        yield

    except Exception as e:
        raise RuntimeError(f"Model load failed: {e}") from e


app = FastAPI(
    title="DeepSeek-VL Vision Service (fast)", version="3.0.0", lifespan=lifespan
)


def _resize_keep_aspect(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    new_w, new_h = int(w * scale), int(h * scale)
    return img.resize((new_w, new_h), Image.BICUBIC)


def _ensure_rgb_and_resize(img: Image.Image) -> Image.Image:
    try:
        img.load()
    except Exception:
        pass
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    if img.mode == "RGBA":
        img = img.convert("RGB")
    img = _resize_keep_aspect(img, MAX_IMAGE_SIDE)
    return img


def _move_prepared_to_device(prepared) -> None:
    # DeepSeek's own batch object supports .to(device)
    if hasattr(prepared, "to") and FIRST_DEVICE is not None:
        prepared.to(FIRST_DEVICE)


def _prepare_kwargs(prepared) -> Dict[str, Any]:
    # Only pass on the existing, required fields
    want = (
        "input_ids",
        "attention_mask",
        "pixel_values",
        "images_seq_mask",
        "images_emb_mask",
        "image_grid_thw",
    )
    out: Dict[str, Any] = {}
    for k in want:
        if hasattr(prepared, k):
            out[k] = getattr(prepared, k)
    return out


def _generate_with_embeds(kwargs: Dict[str, Any], max_new_tokens: int) -> str:
    # 1) multimodal embed
    inputs_embeds = model.prepare_inputs_embeds(**kwargs)
    # 2) cast to LM dtype (to avoid dtype mismatch)
    if LM_DTYPE is not None:
        inputs_embeds = inputs_embeds.to(dtype=LM_DTYPE, device=FIRST_DEVICE)
    # 3) generation (greedy, cache enabled)
    outputs = model.language_model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=kwargs.get("attention_mask"),
        pad_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    return tokenizer.decode(
        outputs[0].to("cpu").tolist(), skip_special_tokens=True
    ).strip()


def run_inference(
    img: Image.Image, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS
) -> str:
    img = _ensure_rgb_and_resize(img)
    prompt = str(prompt).strip()

    conversation = [
        {
            "role": "User",
            "content": f"<image_placeholder>{prompt}",
            "images": ["<in-memory>"],
        },
        {"role": "Assistant", "content": ""},
    ]

    prepared = processor(
        conversations=conversation,
        images=[img],  # always a LIST
        force_batchify=True,
    )
    _move_prepared_to_device(prepared)
    kwargs = _prepare_kwargs(prepared)

    # inference_mode is faster and uses less memory
    with torch.inference_mode():
        return _generate_with_embeds(kwargs, max_new_tokens)


def _warmup():
    # a quick, tiny "first call" so that subsequent real requests are faster
    tiny = Image.new("RGB", (64, 64), color=(128, 128, 128))
    try:
        _ = run_inference(tiny, "ok?", max_new_tokens=8)
    except Exception:
        pass  # if the first is slow due to offload, it still has the desired effect


@app.post("/v1/vision-chat")
async def vision_chat(image: UploadFile = File(...), prompt: str = Form(...)):
    try:
        raw = await image.read()
        img = Image.open(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    try:
        answer = run_inference(img, prompt)
        return {"output": answer}
    except Exception as e:
        return JSONResponse(
            status_code=500, content={"error": "inference_failed", "detail": str(e)}
        )
