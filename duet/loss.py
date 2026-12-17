import torch
import torch.nn.functional as F


def reverse_kl(student, target):
    log_p = F.log_softmax(student.float(), dim=-1)
    log_q = F.log_softmax(target.float(), dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1)


@torch.no_grad()
def image_dependence(with_image, without_image):
    log_p = F.log_softmax(with_image.float(), dim=-1)
    log_q = F.log_softmax(without_image.float(), dim=-1)
    p, q = log_p.exp(), log_q.exp()
    log_m = ((p + q) * 0.5).clamp_min(1e-30).log()
    return 0.5 * (p * (log_p - log_m) + q * (log_q - log_m)).sum(-1)


@torch.no_grad()
def route(scores, lengths, rho, visual_weight):
    if not 0 < rho < 1 or not 0 < visual_weight < 1:
        raise ValueError("rho and visual_weight must be between 0 and 1")
    if not lengths or min(lengths) < 1 or sum(lengths) != scores.numel():
        raise ValueError("Invalid response lengths")
    visual = torch.zeros_like(scores)
    reasoning = torch.zeros_like(scores)
    start = 0
    for length in lengths:
        end = start + length
        count = max(1, round(length * rho))
        idx = scores[start:end].topk(count).indices + start
        if count == length:
            visual[idx] = 1 / length
        else:
            visual[idx] = visual_weight / count
            reasoning[start:end] = (1 - visual_weight) / (length - count)
            reasoning[idx] = 0
        start = end
    return visual / len(lengths), reasoning / len(lengths)


def duet_loss(student, image_teacher, text_teacher, visual, reasoning):
    image_kl = reverse_kl(student, image_teacher)
    text_kl = reverse_kl(student, text_teacher)
    return (visual * image_kl + reasoning * text_kl).sum()


def logits(head, hidden):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
        return head(hidden).float()


def backward(
    student_head,
    student,
    image_head,
    image,
    text_head,
    text,
    without_image,
    lengths,
    setting,
    rho,
    visual_weight,
    chunk_size,
    scale,
):
    if setting not in {"dual", "single"}:
        raise ValueError(setting)
    scoring_head, scoring_hidden = (
        (student_head, student) if setting == "dual" else (image_head, image)
    )
    chunks = [slice(i, i + chunk_size) for i in range(0, len(student), chunk_size)]
    with torch.no_grad():
        scores = torch.cat(
            [
                image_dependence(
                    logits(scoring_head, scoring_hidden[sl]),
                    logits(scoring_head, without_image[sl]),
                )
                for sl in chunks
            ]
        )
        visual, reasoning = route(scores, lengths, rho, visual_weight)

    hidden = student.detach().requires_grad_(True)
    total = hidden.new_zeros((), dtype=torch.float)
    for sl in chunks:
        with torch.no_grad():
            target_image = logits(image_head, image[sl])
            target_text = logits(text_head, text[sl])
        pred = logits(student_head, hidden[sl])
        loss = duet_loss(pred, target_image, target_text, visual[sl], reasoning[sl])
        (loss * scale).backward()
        total += loss.detach() * scale
        del target_image, target_text, pred, loss
    student.backward(hidden.grad)
    return total.item(), int(visual.count_nonzero())
