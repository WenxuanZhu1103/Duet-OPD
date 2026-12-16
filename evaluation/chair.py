import re

IRREG = {
    "men": "man",
    "women": "woman",
    "people": "person",
    "children": "child",
    "mice": "mouse",
    "knives": "knife",
    "geese": "goose",
    "feet": "foot",
    "teeth": "tooth",
    "skis": "ski",
    "buses": "bus",
    "glasses": "glass",
    "benches": "bench",
    "sandwiches": "sandwich",
    "couches": "couch",
    "dishes": "dish",
    "boxes": "box",
    "wolves": "wolf",
    "leaves": "leaf",
    "shelves": "shelf",
    "loaves": "loaf",
    "cacti": "cactus",
}


def load_syn(path):
    m = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        ws = [w.strip() for w in line.strip().split(",") if w.strip()]
        for w in ws:
            m[w] = ws[0]
    return m


def singular(w, synonyms):
    if w in IRREG:
        return IRREG[w]
    if w in synonyms:
        return w
    for cut in ("es", "s"):
        if w.endswith(cut) and w[: -len(cut)] in synonyms:
            return w[: -len(cut)]
    return w


def objects(text, synonyms):
    words = [singular(w, synonyms) for w in re.findall(r"[a-z]+", text.lower())]
    found, i = set(), 0
    while i < len(words):
        if i + 1 < len(words) and f"{words[i]} {words[i + 1]}" in synonyms:
            found.add(synonyms[f"{words[i]} {words[i + 1]}"])
            i += 2
            continue
        if words[i] in synonyms:
            found.add(synonyms[words[i]])
        i += 1
    return found


def chair(items, gens, synonyms):
    ment = hall = hs = rec_hit = rec_all = 0
    for it in items:
        seg = set(it["meta"]["seg_objects"])
        gt = seg | set().union(*[objects(c, synonyms) for c in it["answer"]])
        m = objects(gens[it["id"]], synonyms)
        h = m - gt
        ment += len(m)
        hall += len(h)
        hs += bool(h)
        rec_hit += len(m & seg)
        rec_all += len(seg)
    return {
        "chair_i": 100 * hall / max(1, ment),
        "chair_s": 100 * hs / len(items),
        "recall": 100 * rec_hit / max(1, rec_all),
        "obj_per_desc": ment / len(items),
    }


def mean_std(runs):
    out = {}
    for k in runs[0]:
        xs = [r[k] for r in runs]
        m = sum(xs) / len(xs)
        out[k] = m
        out[k + "_std"] = (
            (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
        )
    out["runs"] = runs
    return out


def score_one(items, gens, synonyms):
    s = chair(items, gens, synonyms)
    s["mean_words"] = sum(len(gens[it["id"]].split()) for it in items) / len(items)
    return s
