import argparse
import json
from pathlib import Path

from .data import FAMILIES, TEXT_TEACHER

TRAIN_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "train.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting", choices=("single", "dual"), required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--student")
    parser.add_argument("--image-teacher")
    parser.add_argument("--text-teacher", default=TEXT_TEACHER)
    parser.add_argument("--data", default="data/mmfr_train")
    parser.add_argument("--out", required=True)
    parser.add_argument("--vllm-python")
    parser.add_argument("--offload-optimizer", action=argparse.BooleanOptionalAction)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--config")

    defaults = json.loads(TRAIN_CONFIG.read_text())
    for name, default in defaults.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default))
    args = parser.parse_args(argv)

    overrides = json.loads(Path(args.config).read_text()) if args.config else {}
    if not isinstance(overrides, dict) or overrides.keys() - defaults.keys():
        parser.error("Invalid training configuration keys")
    for name, default in defaults.items():
        if getattr(args, name) is not None:
            continue
        value = overrides.get(name, default)
        if type(value) is not type(default) and not (type(default) is float and type(value) is int):
            parser.error(f"Invalid value for {name}: {value}")
        setattr(args, name, value)

    if args.setting == "single" and args.image_teacher:
        parser.error("--image-teacher requires --setting dual")
    if not 0 < args.rho < 1 or not 0 < args.visual_weight < 1:
        parser.error("rho and visual-weight must be in (0, 1)")
    sizes = (args.batch_size, args.micro_batch, args.responses, args.steps, args.max_tokens)
    if min(*sizes, args.chunk_size, args.temperature, args.lr, args.grad_clip) <= 0:
        parser.error("Batch sizes, lengths, temperature, LR and gradient clip must be positive")
    if args.warmup < 0 or args.save_every < 0 or not 0 < args.vllm_memory <= 1:
        parser.error("Invalid warmup, save interval or vLLM memory fraction")

    student, teacher = FAMILIES[args.family]
    args.student = args.student or student
    args.image_teacher = args.student if args.setting == "single" else args.image_teacher or teacher
    if args.offload_optimizer is None:
        args.offload_optimizer = args.family == "qwen25"
    return args
