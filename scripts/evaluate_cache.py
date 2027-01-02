"""Measure semantic cache false hits before anyone serves from it.

Two labelled sets of prompt pairs. PAWS-Wiki (labeled_final) is the
public one: pairs with high word overlap, labelled paraphrase or not.
The validation split picks the threshold, the test split is held out
and only scored once at that threshold. The second set is the
hand-written gateway pairs in eval/adversarial_pairs.jsonl: negation
flips, number and date changes, entity swaps and task swaps, which
are the pairs a cache actually gets wrong.

A pair counts as a hit when cosine similarity is at or above the
threshold. Label 1 means serving the cached answer would be right.
The false-hit rate is the share of label 0 pairs that would have
been served anyway. The threshold has to keep that at or under the
ceiling on validation, and the held-out numbers are published either
way. Semantic serving stays off unless the held-out ceiling is met.

PAWS is not vendored. The script downloads the parquet mirror from
Hugging Face at run time. The dataset may be freely used for any
purpose with acknowledgement of Google LLC as the source, per the
licence in the google-research-datasets/paws repository, checked
January 2027. PAWS-QQP is not used, its licence does not allow
redistribution.

Needs the eval extra: pip install -e ".[eval]"
Writes results/cache_eval.json.
"""
import argparse
import json
import math
import random
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAWS_URL = ("https://huggingface.co/datasets/google-research-datasets/"
            "paws/resolve/main/labeled_final/{split}-00000-of-00001.parquet")
FALSE_HIT_CEILING = 0.01
SEED = 20270102


def wilson(successes: int, total: int) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    z = 1.96
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total
                           + z * z / (4 * total * total)) / denom
    return [round(max(0.0, centre - margin), 4),
            round(min(1.0, centre + margin), 4)]


def load_paws(split: str, sample: int, cache_dir: Path) -> list[dict]:
    import pyarrow.parquet as pq

    path = cache_dir / f"paws-{split}.parquet"
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PAWS_URL.format(split=split), path)
    rows = pq.read_table(path).to_pylist()
    rng = random.Random(SEED)
    rng.shuffle(rows)
    return [{"a": row["sentence1"], "b": row["sentence2"],
             "label": int(row["label"]), "category": "paws"}
            for row in rows[:sample]]


def load_adversarial() -> list[dict]:
    path = ROOT / "eval" / "adversarial_pairs.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def embed(pairs: list[dict], model) -> list[float]:
    texts = []
    for pair in pairs:
        texts += [pair["a"], pair["b"]]
    vectors = list(model.embed(texts))
    sims = []
    for i in range(0, len(vectors), 2):
        a, b = vectors[i], vectors[i + 1]
        dot = float(sum(float(x) * float(y) for x, y in zip(a, b, strict=True)))
        norm = (math.sqrt(sum(float(x) ** 2 for x in a))
                * math.sqrt(sum(float(y) ** 2 for y in b))) or 1.0
        sims.append(dot / norm)
    return sims


def score(pairs: list[dict], sims: list[float], threshold: float) -> dict:
    tp = fp = tn = fn = 0
    for pair, sim in zip(pairs, sims, strict=True):
        hit = sim >= threshold
        if pair["label"] == 1 and hit:
            tp += 1
        elif pair["label"] == 1:
            fn += 1
        elif hit:
            fp += 1
        else:
            tn += 1
    negatives = fp + tn
    positives = tp + fn
    return {
        "pairs": len(pairs),
        "positives": positives,
        "negatives": negatives,
        "true_hits": tp,
        "false_hits": fp,
        "false_hit_rate": round(fp / negatives, 4) if negatives else 0.0,
        "false_hit_rate_ci95": wilson(fp, negatives),
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "hit_rate_on_paraphrases": round(tp / positives, 4)
        if positives else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=2000,
                        help="PAWS pairs per split")
    parser.add_argument("--cache-dir", default="/tmp/paws-cache")
    args = parser.parse_args()

    from fastembed import TextEmbedding

    started = time.time()
    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    validation = load_paws("validation", args.sample, Path(args.cache_dir))
    test = load_paws("test", args.sample, Path(args.cache_dir))
    adversarial = load_adversarial()

    val_sims = embed(validation, model)
    sweep = []
    chosen = None
    # PAWS pairs are long near-duplicates, so their similarities pile
    # up close to 1. The sweep gets finer there instead of stopping
    # at 0.99 and pretending that was the strictest option.
    thresholds = [step / 100 for step in range(50, 100)]
    thresholds += [step / 1000 for step in range(991, 1000)]
    for threshold in thresholds:
        result = score(validation, val_sims, threshold)
        sweep.append({"threshold": threshold, **result})
        if chosen is None and result["false_hit_rate"] <= FALSE_HIT_CEILING:
            chosen = threshold
    if chosen is None:
        chosen = thresholds[-1]

    test_sims = embed(test, model)
    adv_sims = embed(adversarial, model)
    held_out = score(test, test_sims, chosen)
    adv = score(adversarial, adv_sims, chosen)
    by_category = {}
    for category in sorted({p["category"] for p in adversarial}):
        subset = [(p, s) for p, s in zip(adversarial, adv_sims, strict=True)
                  if p["category"] == category]
        by_category[category] = score([p for p, _ in subset],
                                      [s for _, s in subset], chosen)

    ceiling_met = (held_out["false_hit_rate"] <= FALSE_HIT_CEILING
                   and adv["false_hit_rate"] <= FALSE_HIT_CEILING)
    report = {
        "embedder": "fastembed BAAI/bge-small-en-v1.5, 384 dimensions",
        "dataset": "PAWS-Wiki labeled_final via Hugging Face parquet "
                   "mirror of google-research-datasets/paws, plus "
                   "eval/adversarial_pairs.jsonl",
        "seed": SEED,
        "sample_per_split": args.sample,
        "false_hit_ceiling": FALSE_HIT_CEILING,
        "chosen_threshold": chosen,
        "threshold_sweep_validation": sweep,
        "held_out_test": held_out,
        "adversarial": adv,
        "adversarial_by_category": by_category,
        "ceiling_met_on_held_out": ceiling_met,
        "semantic_serving": "on" if ceiling_met else "shadow only",
        "seconds": round(time.time() - started, 1),
    }
    out = ROOT / "results" / "cache_eval.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in (
        "chosen_threshold", "held_out_test", "adversarial",
        "ceiling_met_on_held_out", "semantic_serving", "seconds")},
        indent=2))


if __name__ == "__main__":
    main()
