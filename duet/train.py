import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import data, loss, rollout


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting", choices=("single", "dual"), required=True)
    parser.add_argument("--family", choices=data.FAMILIES, required=True)
    parser.add_argument("--student")
    parser.add_argument("--image-teacher")
    parser.add_argument("--text-teacher", default=data.TEXT_TEACHER)
    parser.add_argument("--data", default="data/mmfr_train")
    parser.add_argument("--out", required=True)
    parser.add_argument("--rho", type=float, default=0.2)
    parser.add_argument("--visual-weight", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--responses", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=768)
    parser.add_argument("--vllm-python")
    parser.add_argument("--vllm-memory", type=float, default=0.35)
    parser.add_argument("--offload-optimizer", action=argparse.BooleanOptionalAction)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.setting == "single" and args.image_teacher:
        parser.error("--image-teacher requires --setting dual")
    if not 0 < args.rho < 1 or not 0 < args.visual_weight < 1:
        parser.error("rho and visual-weight must be in (0, 1)")
    if (
        min(
            args.batch_size,
            args.micro_batch,
            args.responses,
            args.max_tokens,
            args.steps,
            args.chunk_size,
            args.temperature,
            args.lr,
            args.grad_clip,
        )
        <= 0
    ):
        parser.error(
            "Batch sizes, lengths, temperature, learning rate and gradient clip must be positive"
        )
    if args.warmup < 0 or args.save_every < 0 or not 0 < args.vllm_memory <= 1:
        parser.error("Invalid warmup, save interval or vLLM memory fraction")
    student, teacher = data.FAMILIES[args.family]
    args.student = args.student or student
    args.image_teacher = args.student if args.setting == "single" else args.image_teacher or teacher
    if args.offload_optimizer is None:
        args.offload_optimizer = args.family == "qwen25"
    return args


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


def vision_model(path, family, dtype):
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        path, dtype=dtype, attn_implementation="sdpa"
    )
    if family != "internvl":
        patch = model.model.visual.patch_embed

        def project(x):
            w = patch.proj.weight
            return F.linear(x.view(-1, w[0].numel()).to(w.dtype), w.flatten(1), patch.proj.bias)

        patch.forward = project
    return model.eval()


def frozen_head(model, size, device):
    head = model.lm_head
    if head.out_features < size or head.bias is not None:
        raise ValueError("Incompatible teacher output vocabulary")
    weight = head.weight[:size].detach().to(device, copy=True)
    return lambda x: F.linear(x, weight)


def check_vocab(student, language):
    vocab = language.get_vocab()
    upper = max(vocab.values())
    for token, index in student.get_vocab().items():
        if vocab.get(token) != index and (token in vocab or index <= upper):
            raise ValueError(f"Incompatible token ID {index}")


def teacher_forcing(examples, responses, key, pad, device):
    if len(examples) != len(responses):
        raise ValueError("Mismatched response count")
    sequences = [torch.cat([e[key], r]) for e, r in zip(examples, responses)]
    batch = rollout.pad_batch(examples, sequences, pad, device, images=key == "ids")
    selected = torch.zeros_like(batch["input_ids"], dtype=torch.bool)
    for i, (e, r) in enumerate(zip(examples, responses)):
        start = len(e[key]) - 1
        selected[i, start : start + len(r)] = True
    return batch, selected


def forward(model, group, key, pad, device, grad=False):
    batch, selected = teacher_forcing(*group, key, pad, device)
    model.train(grad)
    with (
        torch.set_grad_enabled(grad),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"),
    ):
        output = model.model(**batch, use_cache=False)
        hidden = output.last_hidden_state[selected]
    model.eval()
    return hidden


def train_batch(
    args, student, image, language, image_head, text_head, examples, responses, pad, device
):
    groups = []
    for start in range(0, len(examples), args.micro_batch):
        batch = examples[start : start + args.micro_batch]
        repeated = [e for e in batch for _ in range(args.responses)]
        offset = start * args.responses
        groups.append((repeated, responses[offset : offset + len(repeated)]))

    image.to(device)
    visuals = [forward(image, g, "ids", pad, device) for g in groups]
    if args.setting == "single":
        contrasts = [forward(image, g, "no_image", pad, device) for g in groups]
    image.cpu()
    torch.cuda.empty_cache()

    language.to(device)
    texts = [forward(language, g, "language", pad, device) for g in groups]
    language.cpu()
    torch.cuda.empty_cache()

    total, n_visual = 0.0, 0
    for i, group in enumerate(groups):
        hidden = forward(student, group, "ids", pad, device, grad=True)
        contrast = (
            forward(student, group, "no_image", pad, device)
            if args.setting == "dual"
            else contrasts[i]
        )
        lengths = list(map(len, group[1]))
        value, count = loss.backward(
            student.lm_head,
            hidden,
            image_head,
            visuals[i],
            text_head,
            texts[i],
            contrast,
            lengths,
            args.setting,
            args.rho,
            args.visual_weight,
            args.chunk_size,
            len(lengths) / len(responses),
        )
        visuals[i] = texts[i] = None
        if args.setting == "single":
            contrasts[i] = None
        del hidden, contrast
        total += value
        n_visual += count
    tokens = sum(map(len, responses))
    return {
        "loss": total,
        "visual_fraction": n_visual / tokens,
        "mean_length": tokens / len(responses),
    }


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
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda"
    out = Path(args.out)
    processor = data.load_processor(args.student, args.family)
    tokenizer = processor.tokenizer
    text_tokenizer = AutoTokenizer.from_pretrained(args.text_teacher)
    check_vocab(tokenizer, text_tokenizer)
    student = vision_model(args.student, args.family, torch.float32).to(device)
    student.gradient_checkpointing_enable()
    image = vision_model(args.image_teacher, args.family, torch.bfloat16).requires_grad_(False)
    language = (
        AutoModelForCausalLM.from_pretrained(
            args.text_teacher, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .requires_grad_(False)
    )
    size = student.lm_head.out_features
    image_head = frozen_head(image, size, device)
    text_head = frozen_head(language, size, device)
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
