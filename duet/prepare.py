import argparse
import io
import json
import random
from pathlib import Path

from PIL import Image

COT = r"Please reason step by step, and put your final answer within \boxed{}."


def rows(path, columns=None):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
        yield from batch.to_pylist()


def save_image(value, path, white_background=True):
    raw = value["bytes"] if isinstance(value, dict) else value
    with Image.open(io.BytesIO(raw)) as image:
        if white_background and image.mode not in ("RGB", "L"):
            rgba = image.convert("RGBA")
            image = Image.new("RGB", image.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        image.convert("RGB").save(path, quality=95)


def write_dataset(directory, examples):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "images").mkdir(exist_ok=True)
    dest = directory / "items.jsonl"
    if dest.exists():
        raise FileExistsError(dest)
    count = 0
    with dest.with_suffix(".tmp").open("w", encoding="utf-8") as f:
        for item, images in examples:
            item["images"] = []
            for j, (image, extension) in enumerate(images):
                relative = f"images/{count:06d}_{j}.{extension}"
                save_image(image, directory / relative, extension != "png")
                item["images"].append(relative)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    if not count:
        raise ValueError("No data found")
    dest.with_suffix(".tmp").replace(dest)
    print(directory, count)


def training_rows(parquet, count, seed):
    import pyarrow.parquet as pq

    n = pq.ParquetFile(parquet).metadata.num_rows
    if not 0 < count <= n:
        raise ValueError(f"Count must be between 1 and {n}")
    order = list(range(n))
    random.Random(seed).shuffle(order)
    selected = set(order[:count])
    for i, row in enumerate(rows(parquet, ["uid", "prompt", "images"])):
        if i in selected:
            question = row["prompt"][0]["content"].replace("<image>", "").strip()
            item = {"id": row["uid"], "prompt": f"{question}\n{COT}"}
            yield item, [(row["images"][0], "jpg")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/mmfr_train"))
    parser.add_argument("--count", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    write_dataset(args.out, training_rows(args.parquet, args.count, args.seed))


if __name__ == "__main__":
    main()
