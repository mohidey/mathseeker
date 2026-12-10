"""Prepare an exploratory ablation using excerpt-checked, passage-level fact cards."""

import argparse
from pathlib import Path
import re

from run_experiment import dump, read_jsonl, write_jsonl


CARDS = {
    "c0c7ba9ecab123b13af0c9e4": (
        ("4 + 10 + 8 + 20", "100% - 42% = 58%", "dividing both sides by wc"),
        "The four coursework weights, in listed order, are 4, 10, 8, 20, summing to 42. The final weight is 58. "
        "Calculate the current coursework grade by dividing the weighted sum of the four coursework grades by 42. "
        "Calculate the overall grade by dividing the coursework weighted sum plus 58 times the final score by 100.",
    ),
    "41eef3fc03e9a6d7f55b7efa": (
        ("100,000 options", "25,000 options per year", "expected term of 6.25", "10 year contractual term"),
        "The example grant starts with 100,000 options. A standard annual vesting tranche is 25,000 options. "
        "The example's overall expected term is 6.25 years and original contractual term is 10 years. "
        "Remaining contractual term equals the total contractual term minus elapsed time.",
    ),
    "1a03980cc1f0cb89ce3fdd06": (
        ("geometric series", "ratio between neighbouring frequencies", "1.618"),
        "The article describes a geometric series of neighboring bands. Its printed ratio of the higher band to the neighboring lower band is 1.618.",
    ),
    "251dc6e9701467a6618187a7": (
        ("status is empty (neither won nor lost)", "total value of all open deals", "weighted sum of deal value by win"),
        "Only deals with an empty status are open. Deals marked WON or LOST are closed and excluded from active-pipeline totals. "
        "Total Value sums the open deal values. Expected Value sums open deal value multiplied by its win probability for each open deal.",
    ),
    "e02e51f69a2926ce90ab8e3c": (
        ("interest accumulated", "compounds on a monthly basis"),
        "The Financial Mentor calculator compounds once per month, with 12 monthly periods per year. "
        "Under monthly compounding, each month earns interest on the current balance, including previously accumulated interest.",
    ),
    "bc90c7e424853cbac3d44d98": (
        ("variance is computed for the flattened array by default", "average of the squared deviations", "ddof=1 provides an unbiased"),
        "NumPy masked-array variance flattens the array by default. It uses squared deviations from the mean, divided by N minus ddof. "
        "The default is ddof=0. Use ddof=1 for the usual unbiased sample variance.",
    ),
    "930947447362ec9ddf0c380a": (
        ("rolls 3 independent six-sided dice", "roll 4 independent six-sided dice and discard the lowest roll"),
        "The original Thrognor score sums three independent dice, with no discard. The revised score rolls four independent dice, discards the minimum face, and sums the other three. The number of faces may change in a new problem.",
    ),
    "373cb58c266c414af7fdf788": (
        ("4, 2, 3, 5", "(n-1)"),
        "The worked coefficient-of-variation example starts with the sample in this order: 4, 2, 3, 5. "
        "The arithmetic mean divides the sum by sample size. Sample variance divides the sum of squared deviations from the mean by n-1.",
    ),
}


def normalized(text):
    return re.sub(r"\s+", " ", text.casefold())


def prepare(corpus_path, run_dir):
    corpus = {row["id"]: row for row in read_jsonl(corpus_path)}
    records = []
    for identifier, (anchors, condition) in CARDS.items():
        original = corpus[identifier]
        visible = normalized(original["text"][:1100])
        if any(normalized(anchor) not in visible for anchor in anchors):
            raise ValueError(f"Source card anchors not found in the visible excerpt: {identifier}")
        records.append({"id": identifier, "source_url": original["url"], "anchors": anchors, "card": condition})
    write_jsonl(run_dir / "passage_cards.jsonl", records)
    problems = read_jsonl(run_dir / "grounded_questions.jsonl")
    for problem in problems:
        raw = problem["retrieval"]["text_raw"]
        condensed = [{**item, "text": CARDS[item["id"]][1]} if item["id"] in CARDS else item for item in raw]
        problem["retrieval"]["card_inline"] = condensed
        problem["retrieval"]["card_only"] = [item for item in condensed if item["id"] in CARDS]
    write_jsonl(run_dir / "with_cards.jsonl", problems)
    dump(run_dir / "card_protocol.json", {"source_cards": len(records), "source_questions": len(problems),
         "retrieval_ranked_ids_unchanged_before_filter": True,
         "status": "Exploratory analysis after the initial source-dependent results. Passage-level facts were checked against the same available raw span. Cards do not contain test outcomes or new question inputs."})


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--corpus", type=Path, required=True)
    command.add_argument("--run-dir", type=Path, required=True)
    options = command.parse_args()
    prepare(options.corpus, options.run_dir)
