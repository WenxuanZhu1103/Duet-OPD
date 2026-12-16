import json
import os
import subprocess
import sys
from contextlib import contextmanager
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def stop_ids(tokenizer):
    vocab = tokenizer.get_vocab()
    ids = {tokenizer.eos_token_id, vocab.get("<|im_end|>"), vocab.get("<|endoftext|>")}
    return sorted(i for i in ids if i is not None)


def pad_batch(examples, sequences, pad_id, device, left=False, images=True):
    size = max(map(len, sequences))
    ids = torch.full((len(sequences), size), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        start = size - len(seq) if left else 0
        ids[i, start : start + len(seq)] = seq
        mask[i, start : start + len(seq)] = 1
    batch = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
    if images:
        batch["pixel_values"] = torch.cat([e["pixel_values"] for e in examples]).to(device)
        if examples[0]["grid"] is not None:
            batch["image_grid_thw"] = torch.cat([e["grid"] for e in examples]).to(device)
    return batch


@torch.no_grad()
def hf_sample(model, examples, tokenizer, args):
    eos = torch.tensor(stop_ids(tokenizer))
    responses = []
    for start in range(0, len(examples), args.micro_batch):
        group = examples[start : start + args.micro_batch]
        repeated = [e for e in group for _ in range(args.responses)]
        batch = pad_batch(
            repeated, [e["ids"] for e in repeated], tokenizer.pad_token_id, "cuda", left=True
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.generate(
                **batch,
                do_sample=True,
                top_p=1.0,
                top_k=0,
                temperature=args.temperature,
                repetition_penalty=1.0,
                max_new_tokens=args.max_tokens,
                eos_token_id=eos.tolist(),
            )
        for row in tokens[:, batch["input_ids"].size(1) :].cpu():
            hit = torch.isin(row, eos).nonzero()
            responses.append(row[: int(hit[0]) + 1].clone() if len(hit) else row.clone())
    return responses


@torch.no_grad()
def vllm_sample(connection, path, model, examples, tokenizer, args, seed):
    from safetensors.torch import save_file

    tied = getattr(model.config, "tie_word_embeddings", False) or getattr(
        getattr(model.config, "text_config", None), "tie_word_embeddings", False
    )
    weights = {
        k: v.detach().bfloat16().cpu().contiguous()
        for k, v in model.state_dict().items()
        if not (tied and k == "lm_head.weight")
    }
    save_file(weights, str(path))
    del weights
    eos = stop_ids(tokenizer)
    prompts = [(e["prompt"], e["images"]) for e in examples]
    params = {
        "n": args.responses,
        "temperature": args.temperature,
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": args.max_tokens,
        "stop_token_ids": eos,
        "seed": seed,
    }
    connection.send((str(path), prompts, params))
    results = connection.recv()
    if len(results) != len(examples):
        raise RuntimeError("Incomplete rollout batch")
    path.unlink()
    responses = []
    for example, (prompt_ids, outputs) in zip(examples, results):
        if prompt_ids != example["ids"].tolist():
            raise RuntimeError("Rollout and training prompt token IDs differ")
        for tokens in outputs:
            if len(tokens) < args.max_tokens and (not tokens or tokens[-1] not in eos):
                tokens.append(eos[0])
            responses.append(torch.tensor(tokens, dtype=torch.long))
    return responses


@contextmanager
def sampler(args):
    from .data import processor_kwargs

    if not args.vllm_python:
        yield lambda model, batch, tokenizer, seed: hf_sample(model, batch, tokenizer, args)
        return

    python = Path(args.vllm_python).absolute()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "CONDA"))}
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env.pop("PYTORCH_ALLOC_CONF", None)
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = (
        str(python.parent.parent / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    config = {
        "model": args.student,
        "gpu_memory_utilization": args.vllm_memory,
        "max_model_len": args.max_tokens + 4096,
        "mm_processor_kwargs": processor_kwargs(args.family),
    }
    with TemporaryDirectory(prefix="duet-") as temp:
        path = Path(temp) / "student.safetensors"
        parent, child = Pipe()
        command = [str(python), "-u", __file__, str(child.fileno()), json.dumps(config)]
        with (
            parent,
            child,
            subprocess.Popen(command, pass_fds=(child.fileno(),), env=env) as process,
        ):
            child.close()
            try:
                if parent.recv() != "ready":
                    raise RuntimeError("Worker initialization failed")
                yield lambda model, batch, tokenizer, seed: vllm_sample(
                    parent, path, model, batch, tokenizer, args, seed
                )
            finally:
                if process.poll() is None:
                    try:
                        parent.send(None)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()


def worker(connection, config):
    from PIL import Image
    from safetensors.torch import load_file
    from vllm import LLM, SamplingParams

    engine = LLM(
        **config,
        dtype="bfloat16",
        seed=0,
        enable_sleep_mode=True,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 6},
        mm_processor_cache_gb=0,
    )
    engine.sleep(level=1)
    connection.send("ready")
    while True:
        request = connection.recv()
        if request is None:
            return
        path, batch, params = request
        engine.wake_up()
        driver = engine.llm_engine.model_executor.driver_worker
        model = getattr(driver, "worker", driver).model_runner.model
        model.load_weights(weights=load_file(path, device="cpu").items())
        prompts = []
        for prompt, paths in batch:
            images = []
            for filename in paths:
                with Image.open(filename) as image:
                    images.append(image.convert("RGB"))
            prompts.append({"prompt": prompt, "multi_modal_data": {"image": images}})
        outputs = engine.generate(prompts, SamplingParams(**params), use_tqdm=False)
        results = [
            (list(o.prompt_token_ids), [list(x.token_ids) for x in o.outputs]) for o in outputs
        ]
        engine.sleep(level=1)
        connection.send(results)


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        worker(channel, json.loads(sys.argv[2]))
