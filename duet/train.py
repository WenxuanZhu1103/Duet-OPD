import json
import math
import random
import shutil
import time
from pathlib import Path

import torch

from . import data, rollout
from .config import parse_args
from .distill import train_batch
from .models import check_vocab, load_models


def batch_indices(n, args, step):
    epoch, index = divmod(step, n // args.batch_size)
    order = list(range(n))
    random.Random(args.seed * 1000 + epoch).shuffle(order)
    return order[index * args.batch_size : (index + 1) * args.batch_size]


def learning_rate(args, step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    phase = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * phase)))


def move_moments(optimizer, device):
    for state in optimizer.state.values():
        for name, tensor in state.items():
            if torch.is_tensor(tensor) and tensor.ndim:
                state[name] = tensor.to(device)


def save_training_state(path, student, optimizer, step):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"model": student.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, tmp
    )
    tmp.replace(path)


def export(student, base, directory):
    from huggingface_hub import snapshot_download

    source = Path(base)
    if not source.is_dir():
        source = Path(snapshot_download(base, local_files_only=True))
    student.save_pretrained(directory, safe_serialization=True)
    for f in source.iterdir():
        if (
            f.is_file()
            and f.suffix in {".json", ".txt", ".model", ".jinja"}
            and not f.name.endswith(".index.json")
        ):
            shutil.copyfile(f, directory / f.name)


def train(args, items, sample):
    from transformers import AutoTokenizer

    device = "cuda"
    out = Path(args.out)
    processor = data.load_processor(args.student, args.family)
    tokenizer = processor.tokenizer
    text_tokenizer = AutoTokenizer.from_pretrained(args.text_teacher)
    check_vocab(tokenizer, text_tokenizer)
    student, image, language, image_head, text_head = load_models(args, device)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
        foreach=False if args.offload_optimizer else None,
    )
    state_path = out / "last.pt"
    start = 0
    if args.resume:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        student.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
        if args.offload_optimizer:
            move_moments(optimizer, "cpu")

    placeholders = torch.tensor(
        [
            i
            for token, i in tokenizer.get_vocab().items()
            if any(s in token for s in ("IMG_CONTEXT", "image_pad", "video_pad"))
        ],
        dtype=torch.long,
    )
    space = tokenizer.encode(" ", add_special_tokens=False)[0]
    with (out / "log.jsonl").open("a", encoding="utf-8") as log:
        for step in range(start, args.steps):
            started = time.monotonic()
            seed = args.seed * 100003 + step
            torch.manual_seed(seed)
            examples = [
                data.encode(items[i], processor, text_tokenizer, args.family)
                for i in batch_indices(len(items), args, step)
            ]
            responses = sample(student, examples, tokenizer, seed)
            if len(responses) != len(examples) * args.responses or any(
                len(r) == 0 for r in responses
            ):
                raise RuntimeError("Unexpected number or length of responses")
            for r in responses:
                r[torch.isin(r, placeholders)] = space

            lr = learning_rate(args, step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            stats = train_batch(
                args,
                student,
                image,
                language,
                image_head,
                text_head,
                examples,
                responses,
                tokenizer.pad_token_id,
                device,
            )
            norm = torch.nn.utils.clip_grad_norm_(
                student.parameters(), args.grad_clip, error_if_nonfinite=True
            )
            if args.offload_optimizer:
                move_moments(optimizer, device)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if args.offload_optimizer:
                move_moments(optimizer, "cpu")
            torch.cuda.empty_cache()
            record = json.dumps(
                dict(
                    step=step + 1,
                    lr=lr,
                    grad_norm=norm.item(),
                    seconds=time.monotonic() - started,
                    truncated=sum(len(r) >= args.max_tokens for r in responses) / len(responses),
                    **stats,
                )
            )
            print(record, flush=True)
            print(record, file=log, flush=True)
            if args.save_every and (step + 1) % args.save_every == 0:
                save_training_state(state_path, student, optimizer, step + 1)
    export(student, args.student, out / f"ckpt_{args.steps}")


def main():
    args = parse_args()
    items = data.load_items(args.data)
    if len(items) < args.batch_size:
        raise ValueError("The dataset must contain at least one full batch")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = out / "args.json"
    if args.resume:
        previous = json.loads(config.read_text())
        for field in (
            "student",
            "image_teacher",
            "text_teacher",
            "setting",
            "family",
            "data",
            "batch_size",
            "responses",
            "seed",
            "rho",
            "visual_weight",
        ):
            if previous[field] != vars(args)[field]:
                raise ValueError(f"Cannot resume with a different {field}")
        if not (out / "last.pt").exists():
            raise FileNotFoundError(out / "last.pt")
    elif any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")
    else:
        config.write_text(json.dumps(vars(args), indent=2) + "\n")
    with rollout.sampler(args) as sample:
        train(args, items, sample)


if __name__ == "__main__":
    main()
