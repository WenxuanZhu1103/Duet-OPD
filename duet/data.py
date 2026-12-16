import json
from pathlib import Path

from PIL import Image

FAMILIES = {
    "qwen25": ("Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"),
    "qwen3": ("Qwen/Qwen3-VL-2B-Instruct", "Qwen/Qwen3-VL-4B-Instruct"),
    "internvl": ("OpenGVLab/InternVL3_5-2B-HF", "OpenGVLab/InternVL3_5-4B-HF"),
}
TEXT_TEACHER = "Qwen/Qwen3-4B-Instruct-2507"
MAX_TILES = 6


def load_items(directory):
    directory = Path(directory)
    with (directory / "items.jsonl").open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    for item in items:
        item["images"] = [str(directory / p) for p in item["images"]]
        item.setdefault("meta", {})
        if not item["images"] or not item["prompt"].strip():
            raise ValueError(f"Missing image or prompt for {item.get('id')}")
    return items


def evaluation_items(directory):
    return [
        item
        for item in load_items(directory)
        if item["answer"] not in (None, "", [])
        and not (
            item["meta"].get("type") == "3D" and item["meta"].get("task") in {"Depth", "Distance"}
        )
    ]


def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def factor(family):
    return 28 if family == "qwen25" else 32


def processor_kwargs(family):
    if family == "internvl":
        return {"crop_to_patches": True, "max_patches": MAX_TILES}
    area = factor(family) ** 2
    return {"min_pixels": 256 * area, "max_pixels": 1280 * area}


def load_processor(student, family):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(student)
    processor.tokenizer.padding_side = "left"
    config = processor_kwargs(family)
    image_processor = processor.image_processor
    if family != "internvl":
        image_processor.size = {
            "shortest_edge": config["min_pixels"],
            "longest_edge": config["max_pixels"],
        }
    for key, value in config.items():
        if family == "internvl" or getattr(image_processor, key, None) is not None:
            setattr(image_processor, key, value)
    return processor


def user_message(content):
    return [{"role": "user", "content": content}]


def encode(item, processor, text_tokenizer, family):
    import torch

    question = item["prompt"]
    images = [load_image(path) for path in item["images"]]
    text = [{"type": "text", "text": question}]
    content = [{"type": "image"} for _ in images] + text
    prompt = processor.apply_chat_template(
        user_message(content), tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[prompt], images=images, return_tensors="pt")
    no_image = processor.apply_chat_template(
        user_message(text), tokenize=False, add_generation_prompt=True
    )
    options = {}
    if "enable_thinking" in (text_tokenizer.chat_template or ""):
        options["enable_thinking"] = False
    language = text_tokenizer.apply_chat_template(
        user_message(question), tokenize=False, add_generation_prompt=True, **options
    )
    return {
        "prompt": prompt,
        "images": item["images"],
        "ids": inputs["input_ids"][0],
        "pixel_values": inputs["pixel_values"],
        "grid": None if family == "internvl" else inputs["image_grid_thw"],
        "no_image": torch.tensor(processor.tokenizer(no_image, add_special_tokens=False).input_ids),
        "language": torch.tensor(text_tokenizer(language, add_special_tokens=False).input_ids),
    }
