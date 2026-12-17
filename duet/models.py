import torch
import torch.nn.functional as F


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


def load_models(args, device):
    from transformers import AutoModelForCausalLM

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
    return student, image, language, image_head, text_head
