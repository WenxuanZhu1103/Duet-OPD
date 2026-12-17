import torch

from . import loss, rollout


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


def response_states(model, group, key, pad, device, grad=False):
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
    visuals = [response_states(image, g, "ids", pad, device) for g in groups]
    if args.setting == "single":
        contrasts = [response_states(image, g, "no_image", pad, device) for g in groups]
    image.cpu()
    torch.cuda.empty_cache()

    language.to(device)
    texts = [response_states(language, g, "language", pad, device) for g in groups]
    language.cpu()
    torch.cuda.empty_cache()

    total, n_visual = 0.0, 0
    for i, group in enumerate(groups):
        hidden = response_states(student, group, "ids", pad, device, grad=True)
        contrast = (
            response_states(student, group, "no_image", pad, device)
            if args.setting == "dual"
            else contrasts[i]
        )
        lengths = list(map(len, group[1]))
        value, count = loss.backward(
            student_head=student.lm_head,
            student=hidden,
            image_head=image_head,
            image=visuals[i],
            text_head=text_head,
            text=texts[i],
            without_image=contrast,
            lengths=lengths,
            setting=args.setting,
            rho=args.rho,
            visual_weight=args.visual_weight,
            chunk_size=args.chunk_size,
            scale=len(lengths) / len(responses),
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
