import argparse
import base64
import io
import json
import math
import re
from pathlib import Path

from duet import data

from .grading import grade

CUES = {
    "boxed": "\n\nTherefore, the final answer is $\\boxed{",
    "math": "\n\nTherefore, the final answer is $\\boxed{",
    "multiletter": "\n\nTherefore, the final answer is $\\boxed{",
    "mcq": "\n\nTherefore, the answer is $\\boxed{",
    "mc_opt": "\n\nTherefore, the answer is <answer>\\boxed{",
    "letter": "\n\nTherefore, the answer is <answer>\\boxed{",
}


def read_config(path):
    cfg = json.loads(path.read_text())
    template = json.loads(Path(__file__).with_name("config.example.json").read_text())
    missing = []
    for section, fields in template.items():
        if section == "system_prompt":
            continue
        if isinstance(fields, dict):
            group = cfg.get(section, {})
            if not isinstance(group, dict):
                raise TypeError(section)
            for key in fields:
                if (
                    section == "answer_forcing"
                    and group.get("enabled") is False
                    and key != "enabled"
                ):
                    continue
                if group.get(key) is None:
                    missing.append(f"{section}.{key}")
        elif cfg.get(section) is None:
            missing.append(section)
    if missing:
        raise ValueError("Missing configuration fields: " + ", ".join(missing))
    if not isinstance(cfg["answer_forcing"]["enabled"], bool):
        raise TypeError("answer_forcing.enabled must be a boolean")
    for value in [cfg["batch_size"], cfg["sampling"]["n"], cfg["sampling"]["max_tokens"]]:
        if type(value) is not int or value < 1:
            raise ValueError("batch_size, n and max_tokens must be positive integers")
    if cfg["answer_forcing"]["enabled"]:
        if cfg["answer_forcing"].get("n", 1) != 1:
            raise ValueError("Answer forcing requires one continuation per missing sample")
        if cfg["answer_forcing"]["max_tokens"] <= 0:
            raise ValueError("answer_forcing.max_tokens must be positive")
    return cfg


def resize(image, family):
    if family == "internvl":
        return image
    factor = data.factor(family)
    bounds = data.processor_kwargs(family)
    lo, hi = bounds["min_pixels"], bounds["max_pixels"]
    w, h = image.size
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    if hb * wb > hi:
        beta = math.sqrt(h * w / hi)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < lo:
        beta = math.sqrt(lo / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return image.resize((wb, hb), resample=3)


def messages(item, family, system_prompt):
    content = []
    for path in item["images"]:
        image = resize(data.load_image(path), family)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": item["prompt"]})
    system = item.get("system") or system_prompt
    prefix = [{"role": "system", "content": system}] if system else []
    return prefix + data.user_message(content)


def clean_caption(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.split("</think>")[-1].replace("<think>", "").strip()


def force_answers(engine, prompts, items, texts, params):
    jobs, positions = [], []
    for i, (prompt, item) in enumerate(zip(prompts, items)):
        if item["kind"] == "chair":
            continue
        for j, text in enumerate(texts[i]):
            if grade(text, item)[1] is None:
                prefix = text.rstrip() + CUES[item["kind"]]
                jobs.append(prompt + [{"role": "assistant", "content": prefix}])
                positions.append((i, j, prefix))
    if jobs:
        outputs = engine.chat(
            jobs, params, add_generation_prompt=False, continue_final_message=True
        )
        if len(outputs) != len(jobs):
            raise RuntimeError("Incomplete answer forcing")
        for (i, j, prefix), result in zip(positions, outputs):
            texts[i][j] = prefix + result.outputs[0].text


def generate(engine, items, family, cfg, sampling, forcing):
    size = cfg["batch_size"]
    for start in range(0, len(items), size):
        batch = items[start : start + size]
        prompts = [messages(item, family, cfg.get("system_prompt")) for item in batch]
        outputs = engine.chat(prompts, sampling)
        texts = [[x.text for x in result.outputs] for result in outputs]
        if len(texts) != len(batch) or any(len(row) != cfg["sampling"]["n"] for row in texts):
            raise RuntimeError("Incomplete generation")
        if forcing is not None:
            force_answers(engine, prompts, batch, texts, forcing)
        for i, (item, row) in enumerate(zip(batch, texts)):
            if item["kind"] == "chair":
                row = [clean_caption(t) for t in row]
            yield {"index": start + i, "id": item["id"], "texts": row}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True, choices=data.FAMILIES)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = read_config(args.config)
    items = data.evaluation_items(args.data)
    if not items:
        parser.error("No items")
    if args.out.exists():
        raise FileExistsError(args.out)

    from vllm import LLM, SamplingParams

    sampling = SamplingParams(**cfg["sampling"])
    force = cfg["answer_forcing"]
    forcing = None
    if force["enabled"]:
        forcing = SamplingParams(**{k: v for k, v in force.items() if k != "enabled"})
    options = dict(cfg["engine"])
    options.setdefault("limit_mm_per_prompt", {"image": max(len(x["images"]) for x in items)})
    if args.family == "internvl":
        options.setdefault("mm_processor_kwargs", data.processor_kwargs(args.family))
    engine = LLM(model=args.model, **options)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(".part.jsonl")
    with partial.open("w", encoding="utf-8") as f:
        for record in generate(engine, items, args.family, cfg, sampling, forcing):
            print(json.dumps(record, ensure_ascii=False), file=f, flush=True)
    partial.replace(args.out)


if __name__ == "__main__":
    main()
