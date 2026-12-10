"""Exploratory source-dependent calculations with answers computed from recorded conventions."""

import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import re
from urllib.parse import unquote, urlparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from run_experiment import dump, read_jsonl, write_jsonl


def expected_cases():
    grade = "c0c7ba9ecab123b13af0c9e4"
    options = "41eef3fc03e9a6d7f55b7efa"
    electro = "1a03980cc1f0cb89ce3fdd06"
    sales = "251dc6e9701467a6618187a7"
    finance = "e02e51f69a2926ce90ab8e3c"
    array = "bc90c7e424853cbac3d44d98"
    dice = "930947447362ec9ddf0c380a"
    sample = "373cb58c266c414af7fdf788"
    weights = [4, 10, 8, 20]
    def total(values):
        return sum(w * value for w, value in zip(weights, values))
    def variance(values, correction):
        mean = F(sum(values), len(values))
        return sum((F(x) - mean)**2 for x in values) / (len(values) - correction)
    return [
        (grade, "Use the GradeCalculator MES tutorial's four coursework weights in their listed order. Replace the four scores with 87, 70, 91 and 84. What is the current grade as a number out of 100?", F(total([87, 70, 91, 84]), 42)),
        (grade, "Use the GradeCalculator MES tutorial's original coursework and final weights. The first four coursework grades are now 81, 73, 95 and 88. What score out of 100 is required on the final to achieve 80 overall?", F(8000 - total([81, 73, 95, 88]), 58)),
        (grade, "Under the GradeCalculator MES tutorial's original weights, suppose all four pieces of coursework earn 80 and the final earns 71. What is the overall grade out of 100?", F(total([80]*4) + 58*71, 100)),
        (options, "In Capshare's calculating-term example, keep the stated original contractual term. If 2.25 years have elapsed and there is no vesting-life constraint, how many contractual years remain?", F(10) - F('2.25')),
        (options, "In Capshare's stock-expensing calculating-term example, start with the stated original option count and vest one standard annual tranche. After additionally removing 5,000 unvested options, how many options remain unvested?", 100000 - 25000 - 5000),
        (options, "Use Capshare's calculating-term example's stated overall expected term. If a separate worksheet adds a hypothetical 0.75 years to that figure, what is the adjusted term in years?", F('6.25') + F('0.75')),
        (electro, "The Golden Music of the Brain article gives a rounded ratio for neighboring frequencies. Treat its printed decimal as exact. If one center frequency is 10 Hz, what does the article's geometric model predict for the next higher one?", 10*F('1.618')),
        (electro, "Use the decimal ratio printed in the Golden Music of the Brain article. Under its geometric model, begin from 20 Hz and take two upward steps between neighboring bands. What frequency in Hz results?", 20*F('1.618')**2),
        (sales, "Follow the Indzara Sales Pipeline Tracker template's definition of expected value for the active pipeline. Consider orders for 150 at 0.4 with an empty status, 250 at 0.2 with an empty status, 300 at 1 marked WON, and 400 at 0 marked LOST. What is the active expected value?", 150*F('0.4') + 250*F('0.2')),
        (sales, "Use Indzara's Sales Pipeline Tracker definition of an Open Deal. A new sheet has an empty-status deal for 125, a WON deal for 230, an empty-status deal for 375, and a LOST deal for 125. What is Total Value as defined for the active pipeline?", 125 + 375),
        (finance, "Use the compounding frequency actually stated for the Financial Mentor interest calculator. Put 2,000 into the mathematical model at a nominal annual rate of 12 percent, with no other changes. What interest in currency units is earned in exactly two months?", 2000*(1+F('0.12')/12)**2-2000),
        (finance, "A toy account starts at 2,500 and earns a nominal 24 percent annually. Apply the period frequency specified by the Financial Mentor interest calculator for three months. What is the ending value?", 2500*(1+F('0.24')/12)**3),
        (array, "According to the archived W3cub NumPy masked-array documentation, use var with its default real-array settings on the two rows [2,5] and [7,10], with no values masked. What scalar does it return?", variance([2,5,7,10], 0)),
        (array, "Use the W3cub NumPy masked-array var documentation's unbiased option on the single series [1,4,5,10]. What variance is returned?", variance([1,4,5,10], 1)),
        (dice, "Use the number of dice in the *original* Mathematical Ability score in Yale CS202's Thrognor character-generation solution, but replace its dice with fair four-sided dice numbered 1 through 4. What is the expected sum?", 3*F(5,2)),
        (dice, "Use the dice count and discard rule in Yale CS202's revised Character generation score for Thrognor. Change each die to a fair two-sided one numbered 1 and 2. What is the expected revised sum?", 4*F(3,2) - (1+F(1,2)**4)),
        (sample, "Use the original four sample observations in Sciencing's coefficient-of-variation worked example. Replace its last observation by 9, keeping the first three. What is the new unbiased sample variance?", variance([4,2,3,9], 1)),
        (sample, "In the worked CV sample in Sciencing's coefficient-of-variation article, retain its four original observations, add 2 to the first and then multiply every resulting value by 2. What is their arithmetic mean?", F(2*(6+2+3+5),4)),
    ]


def url_text(url):
    parsed = urlparse(url)
    whole = (parsed.hostname or "") + " " + unquote(parsed.path)
    return " ".join(re.findall(r"[a-z0-9]+", whole.casefold()))


def prepare(args):
    rows = read_jsonl(args.corpus)
    texts = [row["text"] for row in rows]
    metadata = [url_text(row["url"]) for row in rows]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, dtype=np.float32)
    vectors = vectorizer.fit_transform(metadata)
    lexical = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english", dtype=np.float32)
    content = lexical.fit_transform(texts)
    cases = []
    source_queries = Counter()
    known = {row["id"]: row for row in rows}
    for number, (source, question, target) in enumerate(expected_cases(), 1):
        if source not in known:
            raise ValueError(f"Missing expected source {source}")
        source_queries[source] += 1
        q = vectorizer.transform([question])
        meta_scores = (q @ vectors.T).toarray()[0]
        raw_scores = (lexical.transform([question]) @ content.T).toarray()[0]
        combined = 0.45 * raw_scores + 0.55 * meta_scores
        top_raw = np.argsort(-raw_scores, kind="stable")[:3]
        top = np.argsort(-combined, kind="stable")[:3]
        def visible(row, score):
            return {"id": row["id"], "url": row["url"], "text": row["text"][:1100], "score": float(score)}
        cases.append({"id": f"GS{number:02}", "question": question, "answer": str(target),
                      "source_id": source, "source_url": known[source]["url"], "pair_id": source,
                      "retrieval": {"text_raw": [visible(rows[i], raw_scores[i]) for i in top_raw],
                                    "source_aware": [visible(rows[i], combined[i]) for i in top]}})
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "grounded_questions.jsonl", cases)
    summary = {group: sum(any(match["id"] == case["source_id"] for match in case["retrieval"][group]) for case in cases)
               for group in ("text_raw", "source_aware")}
    result = {"questions": len(cases), "source_clusters": len(source_queries), "source_hit_at_3": summary,
              "intended_scope": "Exploratory source-dependent calculations. Exact page constants or conventions are intentionally absent from the question. Source mappings are used only for scoring."}
    dump(args.out / "grounded_retrieval_metrics.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args())
