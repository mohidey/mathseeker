"""Sparse retrieval, mathematical applicability re-ranking, and evidence coverage."""

from __future__ import annotations

from functools import lru_cache
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _pattern(value: str) -> re.Pattern:
    return re.compile(value, re.IGNORECASE)


WITHOUT = _pattern(r"\b(?:without (?:replacement|replacing|putting .{0,24}?back|returning)|nonreplacement|(?:not|never) (?:replaced|returned|put back)|no replacement|is removed after each draw)\b")
WITH = _pattern(r"\b(?:with replacement|replaced after each|returned (?:to .{0,25}? )?(?:before|after) (?:each|every|the next)|put back (?:before|after)|independent(?:ly)? (?:trials|attempts|draws|repeat|rolls|tosses|flips)|independent and identically distributed)\b")
SAMPLE = _pattern(r"\b(?:sample variance|unbiased (?:sample )?(?:variance|estimat\w*)|bessel(?:'s)? correction|variance of (?:a|the|this) sample|(?:divide|dividing) by (?:the )?(?:sample size|n) (?:minus|less) (?:one|1))\b")
POPULATION = _pattern(r"\b(?:population variance|variance of (?:the |a |this )?(?:entire |whole |full )?population|(?:mean|average) of (?:the )?squared (?:differences|deviations)|treat .{0,45}? (?:as|the) (?:the )?(?:entire|whole|full) (?:population|group)|all (?:members|observations) in (?:the )?population)\b")
ORDERED = _pattern(r"\b(?:order (?:matters|is important|is significant)|(?:distinct|different) (?:roles|positions|offices|ranks|orders)|ordered (?:list|tuple|arrangement)|first.{0,42}second.{0,42}third|arrange\w*|permutation\w*|assign\w*.{0,45}(?:president|captain|role|seat|officer|position))\b")
UNORDERED = _pattern(r"\b(?:order (?:does not|doesn't|doesn’t|need not) matter|order is (?:irrelevant|unimportant)|without regard to order|unordered|committee\w*|selection\w*|choose|combinations?)\b")
REPEATED_COUNTS = _pattern(r"\b(?:exactly|at least|at most|none|all|no more than|no fewer than|how many successes?)\b")
RANDOM_TRIAL = _pattern(r"\b(?:random(?:ly)?|probability|chance|success(?:es|ful)?|biased|fair|defective|same outcome)\b")
MULTIPLE_TRIALS = _pattern(r"\b(?:trials?|toss(?:es|ed|ing)?|roll(?:s|ed|ing)?|draw(?:n|s|ing)?|picks?|select\w*|flips?|attempts?|samples?|tested|independent\w*)\b")
BOTH_EVENTS = _pattern(r"\b(?:both|neither|at least one|exactly one|union|overlap|either|or both|only one|in at least one)\b")


METHODS = {
    "binomial": (
        "binomial probability distribution independent Bernoulli trials constant success probability exactly k choose",
        _pattern(r"\b(?:binomial distribution|binomial probabilit\w*|bernoulli trials?|independent and identically distributed trials|binomial random variable|binomial experiment)\b"),
    ),
    "hypergeometric": (
        "hypergeometric probability distribution finite population sampling without replacement choose successes failures",
        _pattern(r"\b(?:hypergeometric\w*|without replacement|not (?:returned|replaced)|sample without replacing)\b"),
    ),
    "conditional_probability": (
        "conditional probability P A given B intersection divided by probability of B conditional sample space",
        _pattern(r"\bconditional probabilit\w*\b|\bP\s*\(\s*\w+\s*\|\s*\w+\s*\)|\bprobability of .{0,30} given\b"),
    ),
    "bayes": (
        "Bayes theorem posterior probability prior likelihood reverse conditional total probability evidence false positive true positive",
        _pattern(r"\b(?:bayes(?:['’]s?|ian)?(?: theorem| rule| formula| learning| conditioning)?|posterior probability|reverse conditional)\b"),
    ),
    "inclusion_exclusion": (
        "inclusion exclusion principle union either or both subtract intersection overlap count complement",
        _pattern(r"\b(?:inclusion[\s–—-]+exclusion|principle of (?:inclusion|inclusion and exclusion)|union and intersection|subtract .{0,35} (?:intersection|overlap)|add .{0,70} subtract .{0,30} (?:both|overlap|intersection))\b"),
    ),
    "permutations": (
        "permutation arrangements choosing ordered roles order matters nPr factorial number of selections",
        _pattern(r"\b(?:permutations?|ordered arrangements?|order (?:matters|is (?:important|significant))|npr)\b"),
    ),
    "combinations": (
        "combination choose unordered committee order does not matter binomial coefficient nCr factorial",
        _pattern(r"\b(?:order (?:does not|doesn['’]t) matter|order is (?:irrelevant|unimportant)|without regard to order|number of combinations|unordered (?:choices?|selections?|subsets?)|ncr|binomial coefficients?)\b"),
    ),
    "weighted_mean": (
        "weighted mean weighted average sum weighted values divide total weight frequency group sizes",
        _pattern(r"\b(?:weighted (?:mean|average)|mean from a frequency table|multiply .{0,38} by (?:their|the) (?:weights?|frequenc\w*))\b"),
    ),
    "expected_value": (
        "expected value discrete random variable probability times corresponding payoff weighted sum mean of distribution",
        _pattern(r"\b(?:expected value|expectation of a (?:discrete )?random variable|probability[\s-]weighted (?:average|sum)|expected (?:net )?(?:gain|profit|return|reward|payoff|payout))\b"),
    ),
    "sample_variance": (
        "sample variance unbiased estimator divide squared deviations n minus one n-1 Bessel correction",
        SAMPLE,
    ),
    "population_variance": (
        "population variance mean of squared deviations divide by n number of values in entire population",
        POPULATION,
    ),
    "arithmetic_sequence": (
        "arithmetic sequence arithmetic progression common constant difference a1 d nth term sum of progression",
        _pattern(r"\b(?:arithmetic (?:sequence|progression|series)|common difference|constant (?:additive )?difference (?:between|of))\b"),
    ),
    "geometric_sequence": (
        "geometric sequence geometric progression constant common ratio successive terms nth term formula",
        _pattern(r"\b(?:geometric (?:sequence|progression|series)|common ratio|constant ratio between .{0,20}terms)\b"),
    ),
    "linear_system": (
        "system of linear equations simultaneous two unknowns substitution elimination solve two equations",
        _pattern(r"\b(?:system of linear equations|linear system of equations|simultaneous (?:linear )?equations|solve .{0,42} by (?:elimination|substitution)|substitution (?:and|or) elimination)\b"),
    ),
    "quadratic": (
        "quadratic equation quadratic formula discriminant solve roots factoring completing the square positive root",
        _pattern(r"\b(?:quadratic (?:equations?|formula|roots?|function)|completing the square|discriminant)\b"),
    ),
    "compound_interest": (
        "compound interest principal annual rate compounded accumulated balance formula exponential",
        _pattern(r"\b(?:compound (?:interest|growth)|compounded (?:annually|yearly|quarterly|monthly)|interest (?:on interest|earned on interest))\b"),
    ),
    "simple_interest": (
        "simple interest principal times annual interest rate times period years interest only original principal",
        _pattern(r"\b(?:simple interest|interest on (?:the )?(?:original|initial) principal|principal times (?:the )?(?:rate|time))\b"),
    ),
}

SUPPORT = {
    "total_probability": ("law of total probability mutually exclusive exhaustive weighted conditional probabilities denominator", _pattern(r"\b(?:law of total probability|total probability (?:rule|formula|theorem)|partition the sample space|sum .{0,55} conditional probabilit\w*)\b")),
    "complement": ("complement probability of at least one one minus probability of none mutually exclusive complement event", _pattern(r"\b(?:complement(?:ary)? (?:rule|probability|events?)|one minus .{0,35} probability|subtract .{0,35} probability from one)\b")),
}

RELATED = {
    "bayes": ("total_probability", "conditional_probability"),
    "hypergeometric": ("combinations",),
    "weighted_mean": ("expected_value",),
    "expected_value": ("weighted_mean",),
}

CONFLICT = {
    "binomial": "hypergeometric", "hypergeometric": "binomial",
    "sample_variance": "population_variance", "population_variance": "sample_variance",
    "permutations": "combinations", "combinations": "permutations",
    "simple_interest": "compound_interest", "compound_interest": "simple_interest",
}

STRUCTURE = _pattern(r"\b(?:formula|is given by|is equal to|is defined as|we (?:calculate|divide|multiply|subtract|choose)|divide by|the denominator|we can compute|for example|is the sum of|if and only if|success probability|factorial|steps?)\b|[=∑×÷≤≥√]|\b\d+\s*[/^]\s*\d+")
AD_NOISE = _pattern(r"\b(?:view more|see more|read more|this lesson will|worksheets? (?:and|for)|become a member|all rights reserved|download free|related (?:posts|articles)|login|subscribe now)\b")
WORD = re.compile(r"[a-z0-9]+")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("−", "-").replace("’", "'")


def _is(text: str, regex: str) -> bool:
    return re.search(regex, text) is not None


def route_question(question: str) -> tuple[str, ...]:
    """Return a main method and optional complementary methods from question text."""
    q = _normalize(question)
    method = _primary_method(q)
    if not method:
        return ()
    others = list(RELATED.get(method, ()))
    if method in {"binomial", "hypergeometric"} and _is(q, r"\b(?:at least one|one or more|none)\b"):
        others.append("complement")
    return method, *others


def _primary_method(q: str) -> str | None:
    if _is(q, r"\bvariance\b|\bstandard deviation\b"):
        if SAMPLE.search(q) or _is(q, r"\b(?:unbiased|as (?:a|the) sample|sample standard deviation|degrees of freedom)\b"):
            return "sample_variance"
        if POPULATION.search(q) or _is(q, r"\b(?:population|complete set|entire class|all values|every observation)\b"):
            return "population_variance"
    if METHODS["compound_interest"][1].search(q):
        return "compound_interest"
    if METHODS["simple_interest"][1].search(q) or _is(q, r"\bsimple (?:annual|yearly|monthly) interest\b"):
        return "simple_interest"
    if _is(q, r"\b(?:bayes(?:ian)?|posterior|sensitivity|specificity|false[ -]positive|false[ -]negative|given (?:a|the|that the) (?:test|positive|negative|alert|alarm|defective|event))\b"):
        return "bayes"
    reverse_question = _is(q, r"\b(?:came from|originated (?:in|from)|was (?:produced|made|shipped|supplied) by|really (?:has|is)|actually (?:has|is)|has the (?:fault|condition|disease|defect)|belongs to (?:group|class))\b")
    probabilities = re.findall(r"(?:\d+(?:\.\d+)?%|\b\d+/\d+\b|\b0\.\d+\b)", q)
    if reverse_question and len(probabilities) >= 3 and RANDOM_TRIAL.search(q):
        return "bayes"
    if _is(q, r"\b(?:expected [a-z-]{3,}|expected-value|expectation|on average .{0,35} (?:pay|win|earn))\b"):
        return "expected_value"
    if _is(q, r"\b(?:weighted (?:mean|average)|combined (?:mean|average)|overall (?:mean|average)|average (?:grade|score|cost|height|rate) .{0,45} (?:weight\w*|group\w*|all)|weights?)\b"):
        return "weighted_mean"
    group_means = _is(q, r"\b(?:average|mean)\b") and _is(q, r"\b(?:across (?:the |all |both )?|put together|combined|all groups|entire (?:class|group|day)|whole (?:class|group|day))\b")
    mixture_price = _is(q, r"\b(?:mix(?:ture|es|ing)?|blend(?:s|ed|ing)?|combines)\b") and _is(q, r"\b(?:ratio|proportions|weights)\b") and _is(q, r"\b(?:per (?:unit|kilogram|pound|lit[er]+)|average)\b")
    if group_means or mixture_price:
        return "weighted_mean"
    distinct_draw = _is(q, r"\b(?:distinct|different)\b.{0,48}\b(?:drawn|draws?|selected|sampled|picked)\b|\b(?:draw|select|sample|pick)\w*\b.{0,27}\b(?:distinct|different)\b")
    if (WITHOUT.search(q) or distinct_draw) and (RANDOM_TRIAL.search(q) or REPEATED_COUNTS.search(q)):
        return "hypergeometric"
    if WITH.search(q) and (RANDOM_TRIAL.search(q) or REPEATED_COUNTS.search(q)):
        return "binomial"
    explicit_conditional = _is(q, r"\b(?:conditional probability|given that|knowing that|provided that|if it is known)\b")
    conditional_subset = _is(q, r"\b(?:among (?:the )?(?:people|students|participants|items|members|devices|orders|cases|those)|(?:picked|chosen|sampled|selected|drawn) uniformly from (?:only |the )|of those|of these)\b")
    if (explicit_conditional or conditional_subset) and RANDOM_TRIAL.search(q):
        return "conditional_probability"
    if _is(q, r"\b(?:nineteen|twenty|\d+)\b") and BOTH_EVENTS.search(q) and _is(q, r"\b(?:both|overlap|neither|clubs?|classes|activities|groups|surveys?|members)\b"):
        return "inclusion_exclusion"
    if RANDOM_TRIAL.search(q) and REPEATED_COUNTS.search(q) and MULTIPLE_TRIALS.search(q):
        if _is(q, r"\b(?:coin|dice|die|probability of success|independent|identical chance|each trial)\b"):
            return "binomial"
    if REPEATED_COUNTS.search(q) and RANDOM_TRIAL.search(q) and _is(q, r"\b(?:independent|independently)\b"):
        return "binomial"
    if METHODS["inclusion_exclusion"][1].search(q):
        return "inclusion_exclusion"
    if _is(q, r"\b(?:system of (?:linear )?equations|simultaneous equations|pairs? \(x,\s*y\)|(?:elimination|substitution) method)\b"):
        return "linear_system"
    prices = len(re.findall(r"\b(?:cost|price|sold at|priced|revenue|totaled|totalling|totaling)\b", q))
    if prices >= 2 and len(re.findall(r"(?:\b\d+\b|\b(?:two|three|four|five|six|seven|eight|nine)\b)", q)) >= 4 and _is(q, r"\b(?:how many|price of one|cost of one|costs? each)\b"):
        return "linear_system"
    if _is(q, r"\bquadratic\b|\bdiscriminant\b|\bx\s*(?:\^\s*2|²)|\b(?:larger|smaller|positive|negative) (?:real )?(?:root|solution|zero)\b"):
        return "quadratic"
    if _is(q, r"\b(?:rectang(?:l|ul)\w*|dimensions?|consecutive positive integers)\b") and _is(q, r"\b(?:area|product)\b") and _is(q, r"\b(?:longer|shorter|wider|consecutive|difference|greater|less than|extend\w*|shorten\w*)\b"):
        return "quadratic"
    if _is(q, r"\b(?:geometric (?:sequence|progression|series)|common ratio|doubles each|triples each|multiplied by .{0,14} each|(?:half|twice|one[ -]third) as (?:long|large|much|many)|\d+(?:\.\d+)?% of (?:its|the) (?:current|previous|preceding))\b"):
        return "geometric_sequence"
    arithmetic_cue = _is(q, r"\b(?:arithmetic (?:sequence|progression|series)|common difference|constant difference|(?:term|row|day|week|year|tier).{0,55} (?:adds|increases|decreases|grows|rises|falls) (?:by|an additional)|(?:adds|increases|decreases|grows|rises|falls) by .{0,20} (?:each|every|per) (?:term|row|day|week|year|tier|step))\b")
    later_units = _is(q, r"\b(?:each|every|successive|subsequent|following|later|next)\b.{0,28}\b(?:term|row|day|week|year|tier|step)\b.{0,40}\b(?:more|fewer|less)\b")
    if arithmetic_cue or later_units:
        return "arithmetic_sequence"
    if _is(q, r"\b(?:term|sequence|series|progression)\b") and _is(q, r"\d+,\s*[-\d.]+,\s*[-\d.]+"):
        values = next(iter(re.findall(r"(-?\d+),\s*(-?\d+),\s*(-?\d+)", q)), ())
        if values:
            a, b, c = map(int, values)
            if b - a == c - b:
                return "arithmetic_sequence"
            if a and b and b * b == a * c:
                return "geometric_sequence"
    if _is(q, r"\b(?:how many|number of|ways|arrangements|orders|possible|ordered|unordered)\b"):
        if _is(q, r"\b(?:order (?:does not|doesn't) matter|without regard to order|unordered|committees?|groups? of|teams? of|subsets?)\b"):
            return "combinations"
        if ORDERED.search(q) or _is(q, r"\b(?:line(?:s|d)? up|codes?|passwords?|rank\w*|podium|digit numbers|first .{0,24} second|president|vice[ -]?president|seatings?|serial number|assignments?|distinct roles?|characters? long|symbols? may appear)\b"):
            return "permutations"
        if UNORDERED.search(q) or _is(q, r"\b(?:select|pick|choose)\b|\b(?:panels?|delegations?)\b"):
            return "combinations"
    for key in ("binomial", "hypergeometric", "conditional_probability", "permutations", "combinations"):
        if METHODS[key][1].search(q):
            return key
    return None


def _word_key(text: str) -> tuple[str, ...]:
    return tuple(WORD.findall(_normalize(text)))


def _shingles(tokens: tuple[str, ...], width: int = 5) -> set[tuple[str, ...]]:
    return {tokens[i : i + width] for i in range(len(tokens) - width + 1)}


def _near_original(question: tuple[str, ...], question_shingles: set, passage: tuple[str, ...]) -> bool:
    if len(question) < 5:
        return False
    if " " + " ".join(question) + " " in " " + " ".join(passage) + " ":
        return True
    return bool(question_shingles) and len(_shingles(passage) & question_shingles) / len(question_shingles) >= 0.75


def _passage_profile(row: dict) -> tuple[set[str], set[str], float]:
    text = _normalize(row["text"])
    found = {name for name, (_, pattern) in (METHODS | SUPPORT).items() if pattern.search(text)}
    if WITH.search(text) and RANDOM_TRIAL.search(text) and REPEATED_COUNTS.search(text) and MULTIPLE_TRIALS.search(text):
        found.add("binomial")
    if WITHOUT.search(text) and not RANDOM_TRIAL.search(text) and not _is(text, r"\b(?:hypergeometric|successes|subset|sample|drawing)\b"):
        found.discard("hypergeometric")
    if _is(text, r"(?:/|divided by)\s*\(?\s*n\s*(?:-|minus)\s*1\b") and _is(text, r"\bvariance\b|\bstandard deviation\b"):
        found.add("sample_variance")
    if "combinations" not in found and _is(text, r"\bcombinations?\b") and _is(text, r"\b(?:choose|factorial|permutation|count|selection)\b"):
        found.add("combinations")
    tags = row.get("methods", ()) or ()
    if isinstance(tags, str):
        tags = (tags,)
    tags = set(tags) & METHODS.keys()
    structural = min(1.0, len(STRUCTURE.findall(text)) / 4.0)
    noise = min(0.5, 0.12 * len(AD_NOISE.findall(text)))
    return found, tags, structural - noise


class ConditionAwareIndex:
    """Use query cues to prefer evidence applicable to a mathematical operation.

    ``fit_rows`` may contain both ablation corpora so that IDF/feature support
    does not change between them. Original text and provenance are preserved.
    """

    def __init__(self, rows: list[dict], fit_rows: list[dict] | None = None):
        if not rows:
            raise ValueError("retrieval corpus must contain at least one passage")
        self.rows = rows
        fit_texts = list(dict.fromkeys(row["text"] for row in (fit_rows or rows)))
        self.word_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True, dtype=np.float32)
        self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=100_000, dtype=np.float32)
        self.word_vectorizer.fit(fit_texts)
        self.char_vectorizer.fit(fit_texts)
        originals = [row["text"] for row in rows]
        self.word = self.word_vectorizer.transform(originals)
        self.char = self.char_vectorizer.transform(originals)
        self.profiles = [_passage_profile(row) for row in rows]
        self.tokens = [_word_key(row["text"]) for row in rows]

    @staticmethod
    def route(question: str) -> tuple[str, ...]:
        return route_question(question)

    @lru_cache(maxsize=512)
    def _similarity(self, query: str) -> np.ndarray:
        words = (self.word_vectorizer.transform([query]) @ self.word.T).toarray()[0]
        chars = (self.char_vectorizer.transform([query]) @ self.char.T).toarray()[0]
        return 0.75 * words + 0.25 * chars

    @lru_cache(maxsize=256)
    def _valid(self, question: str) -> tuple[int, ...]:
        q = _word_key(question)
        shingles = _shingles(q) if len(q) >= 8 else set()
        return tuple(i for i, tokens in enumerate(self.tokens) if not _near_original(q, shingles, tokens))

    def retrieve(self, question: str, k: int = 3, mode: str = "condition") -> list[dict]:
        if k < 1:
            return []
        if mode not in {"raw", "condition", "coverage"}:
            raise ValueError(f"Unrecognized retrieval mode: {mode}")
        routed = self.route(question) if mode != "raw" else ()
        primary = routed[0] if routed else None
        raw = self._similarity(question)
        score = raw.copy()
        statuses = ["lexical_match"] * len(self.rows)
        if primary:
            canonical = self._similarity(METHODS[primary][0])
            score = 0.44 * raw + 0.56 * canonical
            for i, (found, tags, structure) in enumerate(self.profiles):
                same, suggested = primary in found, primary in tags
                incompatible = CONFLICT.get(primary) in found and not same
                if same:
                    statuses[i] = "method_cue"
                    score[i] += 0.18 + 0.07 * structure
                elif suggested:
                    statuses[i] = "mined_tag"
                    score[i] += 0.11 + 0.05 * structure
                if incompatible:
                    statuses[i] = "conflicting_method_cue"
                    score[i] -= 0.19

        order = sorted(self._valid(question), key=lambda index: (-score[index], str(self.rows[index].get("id", index))))
        if mode == "coverage" and primary:
            order = self._pack(order, score, routed, k)
        selected = order[:k]
        result = []
        for position, i in enumerate(selected, 1):
            found, tags, _ = self.profiles[i]
            result.append({
                **self.rows[i], "rank": position, "score": round(float(score[i]), 6),
                "raw_score": round(float(raw[i]), 6), "query_methods": list(routed),
                "passage_methods": sorted(found | tags), "applicability": statuses[i],
            })
        return result

    def _pack(self, order: list[int], score: np.ndarray, routed: tuple[str, ...], k: int) -> list[int]:
        if not order:
            return order
        selected = [order[0]]
        covered = set(self.profiles[order[0]][0])
        used_urls = {self.rows[order[0]].get("url")}
        for method in routed[1:]:
            if len(selected) >= k or method in covered:
                continue
            candidates = [i for i in order if i not in selected and method in self.profiles[i][0] and self.rows[i].get("url") not in used_urls and self.profiles[i][2] > 0.15]
            if not candidates:
                continue
            reformulated = self._similarity((METHODS | SUPPORT)[method][0])
            best = max(candidates, key=lambda i: (float(reformulated[i]) + 0.25 * float(score[i]), -i))
            selected.append(best)
            used_urls.add(self.rows[best].get("url"))
            covered.update(self.profiles[best][0])
        for index in order:
            if len(selected) >= k:
                break
            if index not in selected and self.rows[index].get("url") not in used_urls:
                selected.append(index)
                used_urls.add(self.rows[index].get("url"))
        return selected + [i for i in order if i not in selected]
