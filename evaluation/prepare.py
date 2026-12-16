import argparse
import ast
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from string import ascii_uppercase

from duet.prepare import COT, rows, write_dataset

CHOICE = r"Please reason step by step, and put the letter of the correct option within \boxed{} at the end."
DIRECT = "Answer with the option's letter from the given choices directly."
R_BENCH = (
    "Answer the following single choice question. The last line of your response should be of the following "
    "format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of Options(e.g. one of ABCDEF). "
    "Think step by step before answering."
)
BLINK = "\nReply with only the letter of the correct choice (A, B, C, ...). Do not explain."


def parquet_rows(source):
    paths = sorted(source.rglob("*.parquet")) if source.is_dir() else [source]
    for path in paths:
        yield from rows(path)


def options(choices):
    return "\nOptions:\n" + "\n".join(f"{k}. {v}" for k, v in zip(ascii_uppercase, choices))


def example(item_id, prompt, answer, kind="boxed", **meta):
    return {"id": item_id, "prompt": prompt, "answer": answer, "kind": kind, "meta": meta}


def visualpuzzles(source):
    for i, r in enumerate(parquet_rows(source)):
        choices = (
            options(r["options"])
            if r["options"] is not None
            else "\nOptions: A, B, C, D (shown in the image)"
        )
        yield (
            example(
                f"visualpuzzles_{i}",
                r["question"] + choices + "\n" + CHOICE,
                str(r["answer"]),
                task=r["category"],
                level=r["difficulty"],
            ),
            [(r["image"], "png")],
        )


def wemath(source):
    for r in parquet_rows(source):
        choices = r["option"].replace("; ", "\n")
        prompt = f"{r['question']}\nOptions:\n{choices}\n{CHOICE}"
        yield (
            example(r["ID"], prompt, r["answer"].strip(), qtype="multi-choice", key=r["key"]),
            [(r["image_path"], "jpg")],
        )


def mathvision(source):
    for r in parquet_rows(source):
        prompt = re.sub(r"<image\d*>", "", r["question"]).strip()
        if r["options"]:
            prompt += "\nOptions:\n" + "\n".join(
                f"({k}) {v}" for k, v in zip(ascii_uppercase, r["options"])
            )
        prompt += "\n" + (CHOICE if r["options"] else COT)
        yield (
            example(
                r["id"],
                prompt,
                r["answer"],
                qtype="mcq" if r["options"] else "free",
                sub=r["subject"],
            ),
            [(r["decoded_image"], "jpg")],
        )


def rbench_mq(source):
    for r in parquet_rows(source):
        pairs = [(k, str(r[k]).strip()) for k in "ABCDEF" if r[k] is not None and str(r[k]).strip()]
        if [k for k, _ in pairs] != list("ABCDEF"[: len(pairs)]):
            raise ValueError(r["index"])
        ans = re.findall("[A-F]", r["answer"])
        prompt = f"{R_BENCH}\nQuestion: {r['question'].strip()}\n" + "\n".join(
            f"{k}. {v}" for k, v in pairs
        )
        yield (
            example(
                f"rbench_m_{r['index']}",
                prompt,
                ans[0],
                "mc_opt",
                options=[v for k, v in pairs],
                alt=ans[1:],
            ),
            [(r["image"], "png")],
        )


def logicvista(source):
    for r in parquet_rows(source):
        ans = r["answer"].strip()
        if not ans:
            continue
        kind = "boxed" if re.fullmatch("[A-J]", ans) else "multiletter"
        yield (
            example(
                r["id"],
                r["question"] + "\n" + CHOICE,
                ans,
                kind,
                cat=(r["broad_capability"] or [""])[0],
            ),
            [(r["image"], "jpg")],
        )


def visulogic(source):
    with zipfile.ZipFile(source / "images.zip") as z, (source / "data.jsonl").open() as f:
        names = {Path(n).name: n for n in z.namelist() if not n.endswith("/")}
        for r in map(json.loads, f):
            image = z.read(names[Path(r["image_path"]).name])
            yield (
                example(r["id"], r["question"] + "\n" + CHOICE, r["label"].strip(), cat=r["tag"]),
                [(image, "jpg")],
            )


def mmstar(source, reason=False):
    for r in parquet_rows(source):
        prompt = r["question"] + "\n" + (CHOICE if reason else DIRECT)
        yield (
            example(
                str(r["index"]),
                prompt,
                r["answer"],
                "boxed" if reason else "mcq",
                cat=r["category"],
            ),
            [(r["image"], "jpg")],
        )


def cvbench(source):
    for r in parquet_rows(source):
        if r["task"] not in ("Count", "Relation"):
            continue
        choices = ast.literal_eval(r["choices"]) if isinstance(r["choices"], str) else r["choices"]
        prompt = r["question"] + options(choices) + "\n" + CHOICE
        yield (
            example(
                f"cvb_{r['idx']}",
                prompt,
                r["answer"].strip().strip("()"),
                task=r["task"],
                type=r["type"],
            ),
            [(r["image"], "png")],
        )


def blink(source):
    files = sorted(source.rglob("val-*.parquet")) if source.is_dir() else [source]
    for path in files:
        for r in rows(path):
            images = [(r[f"image_{k}"], "jpg") for k in range(1, 5) if r.get(f"image_{k}")]
            yield (
                example(
                    r["idx"],
                    r["prompt"] + BLINK,
                    r["answer"].strip().strip("()"),
                    "letter",
                    task=r["sub_task"],
                    nopt=len(r["choices"]),
                ),
                images,
            )


def chair(source, instances):
    ann = json.loads(instances.read_text())
    labels = {x["id"]: x["name"] for x in ann["categories"]}
    objects = defaultdict(set)
    for obj in ann["annotations"]:
        objects[obj["image_id"]].add(labels[obj["category_id"]])
    for r in parquet_rows(source):
        key = Path(r["file_name"]).stem
        refs = r["answer"] if isinstance(r["answer"], list) else ast.literal_eval(r["answer"])
        yield (
            example(
                key,
                "Please describe this image in detail.",
                refs,
                "chair",
                seg_objects=sorted(objects[int(key)]),
            ),
            [(r["image"], "jpg")],
        )


BENCHMARKS = {
    "visualpuzzles": visualpuzzles,
    "wemath": wemath,
    "mathvision": mathvision,
    "rbench_mq": rbench_mq,
    "logicvista": logicvista,
    "visulogic": visulogic,
    "mmstar": mmstar,
    "mmstar_r": lambda source: mmstar(source, True),
    "cvbench": cvbench,
    "blink": blink,
    "cap_chairf": chair,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", choices=BENCHMARKS, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--instances", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.bench == "cap_chairf":
        if not args.instances:
            parser.error("--instances is required for cap_chairf")
        examples = chair(args.source, args.instances)
    else:
        examples = BENCHMARKS[args.bench](args.source)
    write_dataset(args.out or Path("data") / args.bench, examples)


if __name__ == "__main__":
    main()
