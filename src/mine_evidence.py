"""Mine procedure-bearing passages from the pinned local FineWeb snapshots.

The method catalog is independent of evaluation items. Passage text is always
an exact contiguous slice of a source document. The catalog's predicates are
heuristic evidence signals, not manually verified relevance labels.
"""

import argparse
import collections
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Method:
    anchors: tuple[str, ...]
    context: str
    operation: str


def method(anchors, context, operation):
    return Method(tuple(anchors.split("|")), context, operation)


METHODS = {
    "binomial": method(
        "binomial distribution|binomial probabilities|binomial probability|binomial experiment|bernoulli trials|binomial formula|independent trials|independent experiments|draws with replacement|sampling with replacement|replacing the ball|number of successes",
        r"success|trial|independen|repeated|bernoulli|same probability|draw|replacement|outcome",
        r"choose|success.{0,26}(?:trial|probability)|exactly|failure|fixed number|binomial coefficient|\bn\s*choose\s*[kx]\b|probability of|at least|complement"),
    "hypergeometric": method(
        "hypergeometric distribution|hypergeometric probability|without replacement|without replacing|not replaced|without putting back|sampling without replacing",
        r"population|sample|urn|\bdraw|\bball|cards|objects|finite set|success|marbles|select",
        r"combinat|choose|probability|exactly|\bC\s*\(|sample size|hypergeometric|second draw|first draw"),
    "conditional_probability": method(
        "conditional probability|conditional probabilities|probability given that|probability of a given b|joint probability|conditioning on an event|probability of the intersection",
        r"events?|given|intersection|joint|outcomes?|condition",
        r"divid|given that|intersection|joint|restrict|conditional on|\bp\s*\([^)]+\|[^)]+\)"),
    "bayes": method(
        "bayes' theorem|bayes’ theorem|bayes's theorem|bayes theorem|bayes’ rule|bayes' rule|bayes rule|bayes formula|bayes' formula|bayesian updating|posterior probability|prior probability|prior odds|posterior odds|likelihood ratio",
        r"posterior|prior|given|likelihood|probability|evidence|hypothes",
        r"posterior|inver|conditional|prior.{0,45}likelihood|marginal|total probability|\bp\s*\([^)]*\|[^)]+\)"),
    "inclusion_exclusion": method(
        "inclusion-exclusion|inclusion–exclusion|inclusion exclusion|inclusion and exclusion|addition rule of probability|addition rule for probability|probability of a union|probability of the union|number of elements in the union|subtract the overlap",
        r"sets?|events?|count|probability|union|intersection|overlap",
        r"subtract|union|intersection|overlap|at least one|double count|not mutually exclusive|∪"),
    "permutations": method(
        "number of permutations|permutation formula|permutations|ordered arrangements|permutation of|order matters",
        r"factorial|arrangements?|order|select|choose|objects|distinct|number of ways",
        r"factorial|order (?:does|is|matters)|arrangements? of|\bn\s*!|\b[0-9]+\s*!|position|without repetition"),
    "combinations": method(
        "permutations and combinations|number of combinations|combination formula|combinations of r|binomial coefficient|n choose k|n choose r|order does not matter|order doesn't matter|combinations without repetition",
        r"factorial|unordered|order|select|choose|objects|subset|binomial",
        r"factorial|without regard to order|order does not matter|unordered|\bn\s*!|\b[0-9]+\s*!|choose|divid"),
    "weighted_mean": method(
        "weighted arithmetic mean|weighted average|weighted mean",
        r"weights?|frequency|values?|frequencies|weighted|observations?",
        r"multiply|divid|normalize|sum|total weight|products?|weighted sum|weights.{0,40}sum"),
    "expected_value": method(
        "expected value|mathematical expectation|expectation of a random variable",
        r"random variable|outcomes?|proba|payoff|distribution|weighted",
        r"multiply|weighted|sum|products?|average|\be\s*\[|taking values|weighted by"),
    "sample_variance": method(
        "sample variance|sample standard deviation|unbiased estimator of the variance|bessel's correction|bessel’s correction",
        r"sample|observations?|deviations?|degrees of freedom|mean|estimat",
        r"\bn\s*[-−–‒]\s*1\b|one less|degrees of freedom|minus (?:one|1)|bessel|unbiased|subtract.{0,22}(?:one|1)"),
    "population_variance": method(
        "population variance|population standard deviation|variance of a population|entire population",
        r"population|observations?|deviations?|mean|data values|data set",
        r"squared|divid|number of (?:observations|values|data|items)|\bmean of\b|\baverage of\b|\bN\b.{0,24}(?:size|population)"),
    "arithmetic_sequence": method(
        "arithmetic sequence|arithmetic sequences|arithmetic progression|arithmetic progressions|arithmetic series|common difference|constant difference between consecutive terms|same amount to each term",
        r"first term|next term|difference|nth|n-th|successive|consecutive|sum|term",
        r"common difference|constant difference|same difference|add|nth|n-th|first term|\bn\s*[-−–]\s*1|sum"),
    "geometric_sequence": method(
        "geometric sequence|geometric sequences|geometric progression|geometric progressions|geometric series|common ratio|constant ratio between consecutive terms|multiply each term by",
        r"term|ratio|successive|consecutive|sum|common ratio|multipl",
        r"common ratio|constant ratio|multiply|successive|nth|n-th|first term|\bn\s*[-−–]\s*1|sum to"),
    "linear_system": method(
        "system of linear equations|systems of linear equations|systems of equations|system of equations|simultaneous equations|solve by elimination|solve by substitution|elimination method",
        r"linear|unknown|variables?|equations?|substitut|eliminat|coefficients?",
        r"substitut|eliminat|solve|subtract|add.{0,17}equations|row reduc|\bmatrix\b|\bgraph"),
    "quadratic": method(
        "quadratic formula|quadratic equation|quadratic equations|completing the square|discriminant of a quadratic",
        r"roots?|discriminant|coefficient|polynomial|factor|solve|squar",
        r"discriminant|completing|coefficients?|roots?|solutions?|factor|\bb\s*\^\s*2\s*[-−–]\s*4|\bb²\s*[-−–]"),
    "compound_interest": method(
        "compound interest|interest compounded|interest is compounded|annually compounded|compounding interest",
        r"principal|rate|time|period|years?|balance|annual|interest",
        r"compound(?:ed|ing)\s+(?:daily|annually|quarterly|monthly|semi|each)|principal|exponent|formula|raised to|\(1\s*\+"),
    "simple_interest": method(
        "simple interest|simple-interest",
        r"principal|rate|time|period|years?|balance|annual|interest",
        r"principal|multiply|formula|\bprt\b|\bp\s*[×*·]\s*r\b|not compounded"),
}

METHOD_TOPIC = {
    "binomial": "probability_statistics", "hypergeometric": "probability_statistics",
    "conditional_probability": "probability_statistics", "bayes": "probability_statistics",
    "inclusion_exclusion": "combinatorics_discrete", "permutations": "combinatorics_discrete",
    "combinations": "combinatorics_discrete", "weighted_mean": "probability_statistics",
    "expected_value": "probability_statistics", "sample_variance": "probability_statistics",
    "population_variance": "probability_statistics", "arithmetic_sequence": "algebra",
    "geometric_sequence": "algebra", "linear_system": "algebra", "quadratic": "algebra",
    "compound_interest": "applied_mathematics", "simple_interest": "applied_mathematics",
}


def literal_pattern(phrases):
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(phrases, key=len, reverse=True))) + r")(?!\w)", re.I)


ANCHORS = tuple(dict.fromkeys(anchor for spec in METHODS.values() for anchor in spec.anchors))
ANCHOR_PATTERN = literal_pattern(ANCHORS)
ANCHOR_METHODS = {
    anchor: {slug for slug, spec in METHODS.items() if anchor in spec.anchors}
    for anchor in ANCHORS
}
METHOD_CHECKS = {
    slug: (re.compile(spec.context, re.I), re.compile(spec.operation, re.I))
    for slug, spec in METHODS.items()
}
FORMULA = re.compile(
    r"\\(?:frac|sqrt|sum|prod|binom)\b|[∑√∏]|(?:\b[a-z]|\b\d+(?:\.\d+)?)\s*[×÷=^±]\s*[-−+\w(]"
    r"|\b(?:[nxkr]|\d+)\s*!|\bp\s*\([^)]{1,24}\)\s*=", re.I)
ARGUMENT = re.compile(
    r"\b(?:is defined|is given by|can be calculated|calculated by|computed by|the formula|used when|is equal to|"
    r"is the sum|we can find|to calculate|can be written|divide by|multiply by|the denominator|apply the|substitute)\b", re.I)
CONDITION = re.compile(
    r"\b(?:assuming|provided that|only if|independent trials|with(?:out)? replacement|without replacing|order (?:does not matter|matters)|"
    r"when (?:each|the|there)|if (?:each|the|there)|finite population|case of|sampling)\b", re.I)
JUNK = re.compile(r"\b(?:site map|terms of use|cookie policy|sign in|subscribe|advertisement|javascript|download the app)\b", re.I)
BOUNDARY = re.compile(r"\n+|[.!?](?=\s+[A-Z])")
TOKEN = re.compile(r"[a-z0-9]+", re.I)
MAX_HITS_PER_DOCUMENT = 36


def text_window(text, anchor_start, anchor_end):
    """Center a bounded excerpt on the anchor and prefer sentence boundaries."""
    left = max(0, anchor_start - 440)
    right = min(len(text), anchor_end + 910)
    boundaries = list(BOUNDARY.finditer(text, left, right))
    starts = [match.end() for match in boundaries if left <= match.end() <= anchor_start - 105]
    stops = [match.end() for match in boundaries if anchor_end + 350 <= match.end() <= right]
    if starts:
        left = starts[0]
    elif left:
        space = text.find(" ", left, min(left + 60, anchor_start))
        if space >= 0:
            left = space + 1
    if stops:
        right = stops[-1]
    elif right < len(text):
        space = text.rfind(" ", max(anchor_end, right - 60), right)
        if space >= 0:
            right = space
    fragment = text[left:right]
    start = left + len(fragment) - len(fragment.lstrip())
    end = left + len(fragment.rstrip())
    return start, end, text[start:end]


def passage_score(text):
    found = collections.defaultdict(set)
    for entry in ANCHOR_PATTERN.finditer(text):
        literal = entry[0].lower()
        for slug in ANCHOR_METHODS.get(literal, ()):
            found[slug].add(literal)
    if not found:
        return {}, False
    formula = bool(FORMULA.search(text))
    argument_count = min(len(ARGUMENT.findall(text)), 4)
    condition_count = min(len(CONDITION.findall(text)), 4)
    penalty = min(len(JUNK.findall(text)), 3) * 0.27
    scores = {}
    for slug, terms in found.items():
        context, operation = METHOD_CHECKS[slug]
        relevant_context = {word.casefold() for word in context.findall(text)}
        relevant_operation = {word.casefold() for word in operation.findall(text)}
        if not relevant_context or not relevant_operation:
            continue
        if not (formula or argument_count or condition_count or len(relevant_operation) >= 2):
            continue
        if penalty >= 0.81 and not formula:
            continue
        score = (
            1.3 * math.log1p(len(terms)) + 0.7 * math.log1p(len(relevant_context))
            + 0.95 * math.log1p(len(relevant_operation)) + 0.45 * formula
            + 0.3 * argument_count + 0.27 * condition_count - penalty
        )
        scores[slug] = round(score, 6)
    return scores, formula


def json_lines(path):
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def checksum_text(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()


def mine(sources):
    candidates = {}
    counts = collections.Counter()
    for source in sources:
        for index, record in enumerate(json_lines(source), 1):
            counts[source.name] += 1
            if index % 75000 == 0:
                print(f"{source.name}: {index:,} rows; {len(candidates):,} unique candidates", flush=True)
            text, url = record.get("text"), record.get("url")
            if not isinstance(text, str) or not isinstance(url, str) or not url.startswith(("http://", "https://")):
                continue
            language = str(record.get("language") or "en").lower()
            if language not in {"en", "eng", "en-us", "en-gb"} or len(text) < 100:
                continue
            lower = text.lower()
            if not any(anchor in lower for anchor in ANCHORS):
                continue
            previous_anchor = -400
            for hit_number, match in enumerate(ANCHOR_PATTERN.finditer(text)):
                if hit_number >= MAX_HITS_PER_DOCUMENT:
                    break
                if match.start() - previous_anchor < 360:
                    continue
                start, end, fragment = text_window(text, match.start(), match.end())
                if len(fragment) < 120 or len(TOKEN.findall(fragment)) < 25:
                    continue
                methods, formula = passage_score(fragment)
                if not methods:
                    continue
                previous_anchor = match.start()
                key = checksum_text(" ".join(TOKEN.findall(fragment.lower())))
                if key in candidates:
                    continue
                slug = max(methods, key=methods.get)
                source_id = str(record.get("id") or checksum_text(url))
                identifier = checksum_text(f"{source_id}:{start}:{end}:{key}")
                candidates[key] = {
                    "id": identifier, "source_id": source_id, "source_file": source.name,
                    "url": url, "dump": record.get("dump"), "start_char": start, "end_char": end,
                    "text": fragment, "has_formula": formula, "topic": METHOD_TOPIC[slug],
                    "methods": sorted(methods, key=lambda value: (-methods[value], value)),
                    "method_scores": methods, "evidence_score": max(methods.values()),
                    "selection": "procedure_candidate",
                }
    return list(candidates.values()), counts


def select(candidates, top_k, fallback, source_names):
    chosen = []
    seen_ids, seen_texts, seen_center = set(), set(), set()
    domains = collections.Counter()
    by_source = collections.Counter()

    def take(row, stage, domain_cap, source_cap, deduplicate_center=True):
        identifier = row["id"]
        source = row["source_id"]
        domain = urlsplit(row["url"]).netloc.lower().removeprefix("www.")
        tokens = TOKEN.findall(row["text"].lower())
        normalized = checksum_text(" ".join(tokens))
        center = tokens[max(0, len(tokens) // 2 - 12):len(tokens) // 2 + 12]
        center_key = checksum_text(" ".join(center))
        if identifier in seen_ids or normalized in seen_texts or (deduplicate_center and center_key in seen_center):
            return False
        if domains[domain] >= domain_cap or by_source[source] >= source_cap:
            return False
        chosen.append({**row, "selection": stage})
        seen_ids.add(identifier)
        seen_texts.add(normalized)
        seen_center.add(center_key)
        domains[domain] += 1
        by_source[source] += 1
        return True

    groups = {
        slug: iter(sorted((row for row in candidates if slug in row["methods"]),
                          key=lambda row: (-row["method_scores"][slug], row["id"])))
        for slug in METHODS
    }
    quota = math.ceil(top_k / len(METHODS))
    for _ in range(quota):
        for slug, group in groups.items():
            if len(chosen) >= top_k:
                return chosen
            for row in group:
                if take(row, f"balanced:{slug}", 16, 2):
                    break
    for row in sorted(candidates, key=lambda item: (-item["evidence_score"], item["id"])):
        if len(chosen) >= top_k:
            return chosen
        take(row, "procedure_backfill", 24, 3)
    if fallback:
        for row in json_lines(fallback):
            if len(chosen) >= top_k:
                break
            row = {**row, "source_file": source_names[0], "methods": [], "method_scores": {}}
            take(row, "broad_math_backfill", top_k, top_k, deduplicate_center=False)
    return chosen


def verify(chosen, sources):
    expected = collections.defaultdict(dict)
    for row in chosen:
        expected[row["source_file"]].setdefault(row["source_id"], []).append(row)
    verified, missing = set(), {row["id"] for row in chosen}
    for source in sources:
        target = expected[source.name]
        if not target:
            continue
        for document in json_lines(source):
            source_id = str(document.get("id") or checksum_text(document.get("url", "")))
            for row in target.get(source_id, ()):
                if (document["url"] == row["url"] and document.get("dump") == row["dump"]
                        and document["text"][row["start_char"]:row["end_char"]] == row["text"]):
                    verified.add(row["id"])
            if len(verified) == len(chosen):
                break
    missing -= verified
    if missing:
        raise ValueError(f"Could not verify {len(missing)} source spans ({', '.join(sorted(missing)[:5])})")
    return len(verified)


def write_outputs(path, top_k, candidates, chosen, counts, sources):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for rank, row in enumerate(chosen, 1):
            handle.write(json.dumps({**row, "rank": rank}, ensure_ascii=False) + "\n")
    stats = {
        "requested_rows": top_k,
        "selected_rows": len(chosen), "verified_original_spans": len(chosen),
        "fineweb_document_counts": dict(counts),
        "procedure_candidates": len(candidates),
        "candidate_method_counts": {slug: sum(slug in row["methods"] for row in candidates) for slug in METHODS},
        "selected_method_counts": {slug: sum(slug in row["methods"] for row in chosen) for slug in METHODS},
        "selection_stage_counts": dict(collections.Counter(row["selection"] for row in chosen)),
        "source_file_counts": dict(collections.Counter(row["source_file"] for row in chosen)),
        "distinct_domains": len({urlsplit(row["url"]).netloc.lower().removeprefix("www.") for row in chosen}),
        "formula_count": sum(row["has_formula"] for row in chosen),
        "sources": [json.loads(path.with_suffix(".source.json").read_text(encoding="utf-8"))
                    for path in sources if path.with_suffix(".source.json").exists()],
    }
    path.with_name("evidence_mining_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(path, flush=True)
    print(json.dumps({key: stats[key] for key in ("selected_rows", "verified_original_spans", "selected_method_counts", "selection_stage_counts")}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--same-input-out", type=Path)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--fallback-from-first-source", type=Path)
    args = parser.parse_args()
    if args.top_k < 1 or len({source.name for source in args.sources}) != len(args.sources):
        parser.error("Use a positive top-k and distinct source file names")
    candidates, counts = mine(args.sources)
    chosen = select(candidates, args.top_k, args.fallback_from_first_source, list(counts))
    same_candidates = []
    same_chosen = []
    if args.same_input_out:
        same_candidates = [row for row in candidates if row["source_file"] == args.sources[0].name]
        same_chosen = select(same_candidates, args.top_k, args.fallback_from_first_source, [args.sources[0].name])
    verify_rows = list({row["id"]: row for row in [*chosen, *same_chosen]}.values())
    print(f"Verifying {len(verify_rows):,} unique selected source spans; {len(candidates):,} procedure candidates", flush=True)
    verify(verify_rows, args.sources)
    write_outputs(args.out, args.top_k, candidates, chosen, counts, args.sources)
    if args.same_input_out:
        write_outputs(args.same_input_out, args.top_k, same_candidates, same_chosen,
                      {args.sources[0].name: counts[args.sources[0].name]}, args.sources[:1])


if __name__ == "__main__":
    main()
