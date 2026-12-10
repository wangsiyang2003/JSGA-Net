import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean


DATASETS = {"refsegrs": "RefSegRS", "rrsisd": "RRSIS-D", "risbench": "RISBench"}
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+")
DIRECTION = re.compile(
    r"\b(?:left(?:hand)?|right(?:hand)?|upper|lower|top|bottom|"
    r"middle|cent(?:er|re|ral)|north(?:east|west)?|south(?:east|west)?|east|west|"
    r"foreground|background)\b(?!\s+most\b)"
)
ATTRIBUTE = re.compile(
    r"\b(?:gray|grey|white|black|brown|red|orange|yellow|green|blue|purple|pink|"
    r"small|medium(?: sized)?|large|big|huge|tiny|long|short|broad|wide|narrow|"
    r"thin|slender|thick|tall|rectangular|square|round|circular|oval|curved|"
    r"straight|triangular|hexagonal|cylindrical|diagonal|horizontal|vertical)\b"
)
ORDER_OR_COMPARISON = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"last|penultimate|largest|smallest|biggest|longest|shortest|widest|narrowest|"
    r"(?:left|right|upper|lower|top|bottom)\s?most|closest|nearest|farthest|furthest|"
    r"larger|smaller|bigger|longer|shorter|wider|narrower|taller|"
    r"(?:higher|lower|closer|farther|further)\s+than|\d+(?:st|nd|rd|th))\b"
)
RELATIVE = re.compile(
    r"\b(?:(?P<object_relation>to the (?:left|right) of|"
    r"(?:left|right|north|south|east|west)(?:\s+(?:side|part))?\s+of|"
    r"(?:top|bottom|middle|cent(?:er|re))(?:\s+(?:edge|side|part))?\s+of|"
    r"next to|adjacent to|close to|near to|near|"
    r"beside|alongside|between|among|"
    r"above|below|beneath|under|behind|in front of|"
    r"opposite to|across from|on top of|parallel to|perpendicular to)|"
    r"(?P<scene_context>along(?!\s+with\b)|surrounded by|connected to|"
    r"attached to|intersect(?:ing|s|ed)?|bordering|cross(?:ing|es)|"
    r"(?:(?:on|in|at)\s+)(?=(?:the\s+|an?\s+)?"
    r"(?:road|street|highway|driveway|runway|railway|sidewalk|parking\s+(?:lot|area))\b)))\b"
)
DETERMINER = re.compile(r"^(?:(?:the|an?|this|that|these|those|its)\s+)")
FRAME = (
    r"(?:images?|pictures?|photo(?:graph)?s?|frames?|scenes?|views?|screens?|"
    r"photograph scene|background|foreground)"
)
FRAME_CONTEXT = re.compile(
    rf"^(?:{FRAME}\b|"
    rf"(?:[a-z]+\s+){{0,4}}(?:side|edge|corner|part|portion|area|region|margin|"
    rf"cent(?:er|re)|middle|top|bottom|left|right)"
    rf"\s+of\s+(?:(?:the|this|that)\s+)?{FRAME}\b)"
)
TRAILING_DIRECTIONS = re.compile(
    r"^(?:(?:upper|lower|top|bottom|left|right|middle|central|"
    r"center|centre|north|south|east|west|area|part|edge|corner|side)\s*)+$"
)
SPECIAL_BERT_IDS = {0, 101, 102}
FAMILIES = ("direction", "attribute", "comparison", "object_relation", "scene_context")
INVALID_ANCHOR_START = re.compile(r"^(?:and|or|of|at|to|in|on|is|are|which|where|located|positioned|it)\b")


def normalize(expression):

    expression = expression.lower().replace("’", "'")
    expression = re.sub(r"[\u2010-\u2015-]", " ", expression)
    expression = re.sub(r"\[(?:pad|cls|sep|unk)\]", " ", expression)
    return " ".join(expression.split())


def relative_mentions(text):

    evidence = {"object_relation": [], "scene_context": []}
    for match in RELATIVE.finditer(text):
        tail = text[match.end():].lstrip()
        tail = re.split(r"[,.;:!?]", tail, maxsplit=1)[0].strip()
        anchor = DETERMINER.sub("", tail, count=1)
        if not anchor or FRAME_CONTEXT.match(anchor) or TRAILING_DIRECTIONS.fullmatch(anchor):
            continue
        if (
            not re.match(r"[a-z0-9]", anchor)
            or INVALID_ANCHOR_START.match(anchor)
            or anchor in {"this", "that", "the", "a", "an"}
        ):
            continue
        evidence[match.lastgroup].append(" ".join([match.group().strip(), *tail.split()[:7]]))
    return evidence


def annotate(expression):
    text = normalize(expression)
    return {
        "normalized": text,
        "words": len(WORD.findall(text)),
        "direction": DIRECTION.findall(text),
        "attribute": ATTRIBUTE.findall(text),
        "comparison": ORDER_OR_COMPARISON.findall(text),
        **relative_mentions(text),
    }


def read_samples(source, slug):
    path = source / f"{slug}_per_sample.csv"
    summary = json.loads((source / f"{slug}_summary.json").read_text(encoding="utf-8-sig"))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if summary["split"] != "test" or len(rows) != summary["counts"]["samples"]:
        raise ValueError(f"{path}: expected all samples from the archived test split")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate sample IDs")
    if any(not row["sentence"].strip() or not row["model_text"].strip() for row in rows):
        raise ValueError(f"{path}: empty annotation or model input")
    return rows


def summarize(dataset, view, annotations, token_counts):
    n = len(annotations)
    result = {
        "dataset": dataset,
        "split": "test",
        "text_view": view,
        "n_expressions": n,
        "unique_phrasings": len({row["normalized"] for row in annotations}),
        "mean_word_count": round(mean(row["words"] for row in annotations), 2),
        "mean_model_wordpieces": round(mean(token_counts), 2),
    }
    for family in FAMILIES:
        hits = sum(bool(row[family]) for row in annotations)
        result[f"{family}_n"] = hits
        result[f"{family}_percent"] = round(100 * hits / n, 2)
    for name, count in (
        ("two_or_more_cue_families", sum(sum(bool(row[f]) for f in FAMILIES) >= 2 for row in annotations)),
        ("two_or_more_relation_markers", sum(len(row["object_relation"]) >= 2 for row in annotations)),
    ):
        result[f"{name}_n"] = count
        result[f"{name}_percent"] = round(100 * count / n, 2)
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    workspace = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=workspace / "outputs/semantic_complexity")
    args = parser.parse_args()

    summaries = []
    details = []
    for slug, name in DATASETS.items():
        rows = read_samples(args.input_dir, slug)
        token_counts = [
            sum(int(token) not in SPECIAL_BERT_IDS for token in row["model_token_ids"].split())
            for row in rows
        ]
        for view, field in (("full_annotation", "sentence"), ("model_visible", "model_text")):
            annotations = [annotate(row[field]) for row in rows]
            summaries.append(summarize(name, view, annotations, token_counts))
            for row, annotation, count in zip(rows, annotations, token_counts):
                details.append({
                    "dataset": name,
                    "sample_id": row["sample_id"],
                    "text_view": view,
                    "text": row[field],
                    "word_count": annotation["words"],
                    "model_wordpieces": count,
                    "n_cue_families": sum(bool(annotation[family]) for family in FAMILIES),
                    "n_relation_markers": len(annotation["object_relation"]),
                    **{f"{family}_evidence": " | ".join(annotation[family]) for family in FAMILIES},
                })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "semantic_complexity_summary.csv", summaries)
    write_csv(args.output_dir / "semantic_complexity_per_expression.csv", details)

    for row in summaries:
        print(
            f"{row['dataset']:8} {row['text_view']:15} n={row['n_expressions']:5} "
            f"unique={row['unique_phrasings']:5} "
            f"words={row['mean_word_count']:.2f} WP={row['mean_model_wordpieces']:.2f} "
            + " ".join(f"{key}={row[f'{key}_percent']:.2f}%" for key in FAMILIES)
        )


if __name__ == "__main__":
    main()
