from __future__ import annotations

import argparse
import base64
import io
import time
from typing import Any, Dict, List

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


class ChatRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    temperature: float | None = 0.0
    max_tokens: int | None = 800


app = FastAPI(title="Local Qwen3-VL OpenAI-compatible Server")

MODEL_NAME = ""
processor = None
model = None


def load_model_once(model_name: str) -> None:
    global processor, model
    if model is not None and processor is not None:
        return
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()


def decode_data_url(url: str) -> Image.Image:
    if not url.startswith("data:"):
        raise ValueError("Only data:image URLs are supported by this local server.")
    _, encoded = url.split(",", 1)
    raw = base64.b64decode(encoded)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    return image


def convert_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    converted: List[Dict[str, Any]] = []
    for message in messages:
        content = message.get("content", "")
        role = message.get("role", "user")
        if isinstance(content, str):
            converted.append({"role": role, "content": [{"type": "text", "text": content}]})
            continue

        parts: List[Dict[str, Any]] = []
        for item in content:
            item_type = item.get("type")
            if item_type == "text":
                parts.append({"type": "text", "text": str(item.get("text", ""))})
            elif item_type == "image_url":
                image_url = item.get("image_url", {})
                if isinstance(image_url, dict):
                    url = image_url.get("url", "")
                else:
                    url = str(image_url)
                parts.append({"type": "image", "image": decode_data_url(url)})
            elif item_type == "image":
                value = item.get("image")
                if isinstance(value, str) and value.startswith("data:"):
                    value = decode_data_url(value)
                parts.append({"type": "image", "image": value})
        converted.append({"role": role, "content": parts})
    return converted


@app.get("/v1/models")
def list_models() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest) -> Dict[str, Any]:
    if request.model != MODEL_NAME:
        raise HTTPException(status_code=404, detail=f"Model not loaded: {request.model}")
    try:
        load_model_once(MODEL_NAME)
        qwen_messages = convert_messages(request.messages)
        inputs = processor.apply_chat_template(
            qwen_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=int(request.max_tokens or 800),
                do_sample=bool((request.temperature or 0.0) > 0.0),
                temperature=float(request.temperature or 1.0),
            )
        generated_ids_trimmed = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    created = int(time.time())
    return {
        "id": f"chatcmpl-local-{created}",
        "object": "chat.completion",
        "created": created,
        "model": MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def main() -> None:
    global MODEL_NAME
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--preload", action="store_true")
    args = parser.parse_args()

    MODEL_NAME = args.model
    if args.preload:
        load_model_once(MODEL_NAME)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

