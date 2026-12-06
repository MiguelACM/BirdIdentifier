"""A small "is this one of my species?" check on top of the species model.

The model's "other bird species" class wins on few birds it has never seen: they mostly
look like a known species. Like src.bird_check, this trains a logistic regression on the
model's 640-number feature vector, here to tell the known species from other birds, and
adds it to the ONNX model as an output ("known" = probability of a known species).

The test is kept honest: the 140 "other" species held out in data/other_species.csv are
never used for training, and nor are photos the species model was trained on (matched by
photo and observation ID), since the model has effectively memorised those.

Steps (from the ml/ folder), all on a CPU:
    python -m src.known_check features   # 1. features for the photos that don't have them (resumable)
    python -m src.known_check train      # 2. fit and measure the check
    python -m src.known_check add        # 3. add it to the model as an output

Reuses the v3 bird-check features (python -m src.bird_check features --model ... --tag v3).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from . import bird_check
from .bird_check import DATA_DIR, OUT_DIR

ML_DIR = Path(__file__).resolve().parent.parent
MODEL = ML_DIR / "dist" / "v3" / "model.int8.onnx"
BIRD_FEATURES = OUT_DIR / "features-v3"  # from src.bird_check, for the same model
FEATURE_DIR = OUT_DIR / "known-features-v3"
HEAD_PATH = OUT_DIR / "known-head-v3.json"
OTHER = "other species"  # group names: photos labelled "another species" (is_other = 1)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def lists() -> dict:
    known = {r["taxon_id"] for r in read_csv(DATA_DIR / "species.csv")}
    other = {r["taxon_id"]: r["split"] for r in read_csv(DATA_DIR / "other_species.csv")}
    names = {r["scientific_name"]: r["taxon_id"]
             for f in ("species.csv", "other_species.csv") for r in read_csv(DATA_DIR / f)}
    manifest = read_csv(DATA_DIR / "raw" / "manifest.csv")
    return {"known": known, "other": other, "names": names,
            "raw_photos": {r["photo_id"] for r in manifest},
            "raw_obs": {r["observation_id"] for r in manifest}}


def raw_split(split: str) -> list[tuple[str, str]]:
    """(path, taxon id) of a split's photos."""
    return [(r["path"], r["path"].split("/")[1]) for r in read_csv(DATA_DIR / "splits" / f"{split}.csv")]


def feature_sets() -> dict[str, list[tuple[Path, int, str]]]:
    """Photos that need features: (photo, is_other, group). Training sets first."""
    li = lists()
    rng = random.Random(0)
    test = raw_split("test")
    by_taxon: dict[str, list[str]] = {}
    for path, taxon in test:
        if taxon in li["known"]:
            by_taxon.setdefault(taxon, []).append(path)
    raw = DATA_DIR / "raw"
    return {
        # validation photos of the "other" species the model trained on: the model never saw them
        "train_other_val": [(raw / p, 1, OTHER) for p, t in raw_split("val") if t in li["other"]],
        "test_known": [(raw / p, 0, "known species") for t in sorted(by_taxon)
                       for p in rng.sample(by_taxon[t], min(5, len(by_taxon[t])))],
        "test_unseen": [(raw / p, 1, "never-seen species") for p, t in test
                        if li["other"].get(t) == "test"],
        "test_seen_other": [(raw / p, 1, "trained-as-other species") for p, t in test
                            if li["other"].get(t) == "train"],
    }


def load(directory: Path, name: str) -> dict:
    import numpy as np

    d = np.load(directory / f"{name}.npz")
    return {k: d[k] for k in d.files}


def earlier_bird_photos(li: dict) -> dict[str, dict]:
    """Bird photos downloaded for src.bird_check / src.eval_unknown, by path, with what they are."""
    info = {}
    for folder in ("birdcheck", "unknown"):
        for r in read_csv(DATA_DIR / folder / "manifest.csv"):
            if r["group"] != "other birds":
                continue
            taxon = li["names"].get(r["taxon"])
            seen = r["path"].split(".")[0] in li["raw_photos"] or r["observation"] in li["raw_obs"]
            # "held-out" photos that are also in data/raw are already in the test split: skip them
            kind = ("known" if taxon in li["known"] else "seen" if seen
                    else "held-out" if li["other"].get(taxon) == "test" else "usable")
            info[f"{folder}/images/{r['path']}"] = {"kind": kind, "seen": seen}
    return info


def datasets() -> dict[str, dict]:
    """Training and test sets: features, log of the best-match probability, is_other."""
    import numpy as np

    li = lists()
    earlier = earlier_bird_photos(li)

    def pick(d: dict, mask) -> dict:
        return {k: d[k][mask] for k in ("feats", "top", "path")}

    def cat(*parts: dict, is_other: int) -> dict:
        out = {k: np.concatenate([p[k] for p in parts]) for k in ("feats", "top", "path")}
        out["is_other"] = np.full(len(out["top"]), is_other)
        return out

    def from_earlier(kinds: set[str]) -> list[dict]:
        parts = []
        for name in ("train_other", "test_other"):  # the bird check's birdcheck/ and unknown/ photos
            d = load(BIRD_FEATURES, name)
            parts.append(pick(d, np.array([earlier.get(str(p), {}).get("kind") in kinds for p in d["path"]])))
        return parts

    val_known = load(BIRD_FEATURES, "test_known")  # validation photos, 3 per class
    known_mask = np.array([str(p).split("/")[2] in li["known"] for p in val_known["path"]])
    new = {n: load(FEATURE_DIR, n) for n in ("train_other_val", "test_known", "test_unseen", "test_seen_other")}
    return {
        "train": {
            "other": cat(*from_earlier({"usable"}), pick(new["train_other_val"], slice(None)), is_other=1),
            "known": cat(pick(val_known, known_mask), is_other=0),
        },
        "test": {
            "known species": cat(pick(new["test_known"], slice(None)), is_other=0),
            "never-seen species": cat(pick(new["test_unseen"], slice(None)), *from_earlier({"held-out"}),
                                      is_other=1),
            "trained-as-other species": cat(pick(new["test_seen_other"], slice(None)), is_other=1),
        },
        "raw": new,  # with full probabilities, for comparing against the P(other) cutoff
    }


def design(d: dict):
    """The check's inputs: the 640 features plus how sure the species model is."""
    import numpy as np

    return np.hstack([d["feats"].astype(np.float64), np.log(np.clip(d["top"], 1e-6, 1))[:, None]])


def train() -> None:
    import numpy as np

    sets = datasets()
    tr = sets["train"]
    x = np.vstack([design(tr["other"]), design(tr["known"])])
    y = np.concatenate([tr["other"]["is_other"], tr["known"]["is_other"]]).astype(np.float64)
    print(f"Training: {int(y.sum())} photos of other bird species, {int((1 - y).sum())} of known species")
    weight = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    fold = np.random.default_rng(0).integers(0, 5, len(y))
    best = None
    print("Regularisation (5-fold cross-validation, balanced log loss):")
    for l2 in [1, 3, 10, 30, 100, 300, 1000]:
        losses = []
        for k in range(5):
            w, b = bird_check.fit_logistic(x[fold != k], y[fold != k], weight[fold != k], l2)
            p = np.clip(1 / (1 + np.exp(-(x[fold == k] @ w + b))), 1e-7, 1 - 1e-7)
            yk, wk = y[fold == k], weight[fold == k]
            losses.append(-(wk * (yk * np.log(p) + (1 - yk) * np.log(1 - p))).sum() / wk.sum())
        print(f"  l2={l2:<5} loss {np.mean(losses):.4f}")
        if best is None or np.mean(losses) < best[1]:
            best = (l2, float(np.mean(losses)))
    w, b = bird_check.fit_logistic(x, y, weight, best[0])
    # Stored as P(known species) = sigmoid(-(x.w + b)), the way the app reads it
    HEAD_PATH.write_text(json.dumps({"l2": best[0], "w": w.tolist(), "b": float(b)}))
    print(f"Chose l2={best[0]}; saved {HEAD_PATH}")
    report(sets, w, b)


def report(sets: dict, w, b) -> None:
    import numpy as np

    def p_other(d):
        return 1 / (1 + np.exp(-(design(d) @ w + b)))

    test = sets["test"]
    print("\nTest photos (never used for training): " +
          ", ".join(f"{len(d['top'])} {name}" for name, d in test.items()))
    labels = json.loads((MODEL.parent / "labels.json").read_text())
    index = {str(label["taxon_id"]): i for i, label in enumerate(labels)}
    raw_known = sets["raw"]["test_known"]
    correct = raw_known["probs"].argmax(1) == np.array([index[str(p).split("/")[2]] for p in raw_known["path"]])
    pk, pu, ps = (p_other(test[n]) for n in ("known species", "never-seen species", "trained-as-other species"))
    print("  cutoff (P other)  known photos flagged (correct ones)  never-seen flagged  trained-as-other flagged")
    for c in (0.3, 0.5, 0.7, 0.8, 0.9):
        print(f"  {c:16.1f}  {(pk >= c).mean():12.1%} ({(pk[correct] >= c).mean():5.1%})"
              f"  {(pu >= c).mean():18.1%}  {(ps >= c).mean():24.1%}")
    # Today's rule, on the photos that have full probabilities (photo only, no location)
    ru, rk = sets["raw"]["test_unseen"], raw_known
    print("For comparison, today's rule P(other class) >= 0.1, photo only: "
          f"never-seen {(ru['probs'][:, -1] >= 0.1).mean():.1%}, known photos {(rk['probs'][:, -1] >= 0.1).mean():.1%}")
    n = len(ru["top"])
    for c in (0.5, 0.7, 0.8):
        either_u = (pu[:n] >= c) | (ru["probs"][:, -1] >= 0.1)
        either_k = (pk >= c) | (rk["probs"][:, -1] >= 0.1)
        print(f"  check >= {c} or today's rule: never-seen {either_u.mean():.1%}, known photos {either_k.mean():.1%}")


def features() -> None:
    bird_check.MODEL = MODEL
    bird_check.features(feature_sets(), FEATURE_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["features", "train"])
    args = parser.parse_args()
    if args.step == "features":
        features()
    elif args.step == "train":
        train()


if __name__ == "__main__":
    main()
