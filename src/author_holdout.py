"""Write the independent MathSeeker v2 benchmark and check exact answers."""

from fractions import Fraction as F
from itertools import combinations, permutations, product
import collections
import hashlib
import json
from pathlib import Path


ROWS = []
CHECKS = {}
RUBRICS = {
    "binomial_distribution": (
        "Replacement makes trials independent with a fixed success probability. "
        "Use the binomial mass C(n,k)p^k(1-p)^(n-k), summing over the requested outcomes or using the appropriate complement."
    ),
    "hypergeometric_distribution": (
        "Uniform sampling without replacement from a finite population requires a hypergeometric count or an equivalent sequential calculation with changing probabilities. "
        "For exactly k successes, use C(K,k)C(N-K,n-k)/C(N,n); for bounds use a sum or complement."
    ),
    "conditional_probability": (
        "Restrict outcomes to the specified conditioning event, then divide the number or probability of outcomes meeting both events by that conditioning total. "
        "If the conditioning event is a union, handle double-counted overlap."
    ),
    "bayes_theorem": (
        "Use Bayes' rule to reverse the conditional. Multiply each source prior by its conditional likelihood, "
        "sum those joint probabilities over all sources for the denominator, and divide the target source's joint probability by that total."
    ),
    "inclusion_exclusion": (
        "Correct for overlap using inclusion-exclusion. For three categories, add individual counts, subtract pair intersections, and restore the triple intersection for a union. "
        "To find exclusive membership apply the overlap corrections matched to the number of categories requested."
    ),
    "permutations": (
        "Selection is without repeats and destination positions or roles are distinct. "
        "Count the admissible selections and then order them, or multiply eligible ordered choices directly."
    ),
    "combinations": (
        "Selection is without repeats and order or role assignment does not create different selections. "
        "Use combinations and multiply separate group choices where any of the groups is constrained."
    ),
    "weighted_mean": (
        "Multiply each group average or rate by its size, add the implied group totals, and divide by total size. "
        "For a missing mean, solve this pooled-total equation for the unknown group average."
    ),
    "expected_value": (
        "Take the sum of each value multiplied by its probability. Include any fixed costs or additive quantities once per relevant trial. "
        "Use linearity of expectation when the requested quantity is a sum."
    ),
    "variance": "Compute the sum of squared deviations from the mean. {}",
    "arithmetic_sequence": (
        "An arithmetic sequence has a constant additive difference. The nth term is the first term plus n-1 times the difference. "
        "Use the number of intervals between known terms when solving for the difference or an index."
    ),
    "quadratic_equations": (
        "Set up the quadratic equation for the given target, then factor it, complete the square, or apply the quadratic formula. "
        "Check each root against any sign, integrality, and first/largest constraints in the question."
    ),
}


def add(topic, concept, question, answer, solution, check, pair_id=None, evidence=None):
    item_id = f"MH{len(ROWS) + 1:02}"
    item = {
        "id": item_id, "question": question, "answer": str(F(answer)),
        "evidence": evidence or RUBRICS[concept], "solution": solution,
        "topic": topic, "concept": concept,
    }
    if pair_id:
        item["pair_id"] = pair_id
    ROWS.append(item)
    CHECKS[item_id] = check


def binomial_check(population, marked, draws, test):
    weights = {True: F(marked, population), False: F(population - marked, population)}
    def check():
        accepted = F(0)
        for record in product((False, True), repeat=draws):
            if test(sum(record)):
                probability = F(1)
                for outcome in record:
                    probability *= weights[outcome]
                accepted += probability
        return accepted
    return check


def hypergeometric_check(population, marked, draws, test):
    def check():
        subsets = list(combinations(range(population), draws))
        return F(sum(test(sum(i < marked for i in subset)) for subset in subsets), len(subsets))
    return check


pair_trials = [
    ("glaze", "A workshop tray holds 19 glaze chips: 7 cobalt and 12 other colors. Each of four draws chooses uniformly among the chips currently on the tray. {condition} What is the probability of drawing exactly two cobalt chips?",
     19, 7, 4, lambda k: k == 2, "42336/130321", "231/646",
     "There are six positions for the two successes. The probability is 6*(7/19)^2*(12/19)^2 = 42336/130321.",
     "Choose two of the seven cobalt chips and two of the twelve other chips out of all four-chip subsets: C(7,2)*C(12,2)/C(19,4) = 231/646."),
    ("thimble", "A stockroom tub contains 16 thimbles, including 5 with an engraving. A volunteer picks five in succession, uniformly from the tub at each pick. {condition} What is the probability of seeing at least two engraved thimbles?",
     16, 5, 5, lambda k: k >= 2, "130375/262144", "47/91",
     "Subtract the zero and one terms: 1-(11/16)^5-5*(5/16)*(11/16)^4 = 130375/262144.",
     "The complement consists of only plain thimbles or one engraved thimble. The answer is 1-[C(11,5)+5*C(11,4)]/C(16,5) = 47/91."),
    ("ribbons", "A festival prop box contains 8 striped ribbons and 5 plain ribbons. Four ribbons are drawn one at a time, each uniformly from those available. {condition} What is the probability of drawing at most one striped ribbon?",
     13, 8, 4, lambda k: k <= 1, "4625/28561", "17/143",
     "The zero and one terms add to (5/13)^4+4*(8/13)*(5/13)^3 = 4625/28561.",
     "Count four plain or one striped and three plain: [C(5,4)+8*C(5,3)]/C(13,4) = 17/143."),
    ("scales", "A sample bag has 6 brass weights and 9 steel weights. Three weights are drawn one at a time, uniformly from the weights in the bag. {condition} What is the probability that at least one draw yields brass?",
     15, 6, 3, lambda k: k >= 1, "98/125", "53/65",
     "The complement is three steel draws, with probability (9/15)^3, so the result is 98/125.",
     "There are C(9,3) all-steel subsets out of C(15,3) subsets. Subtracting their proportion from one gives 53/65."),
]
for key, template, N, K, n, criterion, ar, an, sol_r, sol_n in pair_trials:
    add("probability", "binomial_distribution", template.format(condition="Each item is put back before the next draw."), ar, sol_r,
        binomial_check(N, K, n, criterion), key)
    add("probability", "hypergeometric_distribution", template.format(condition="Every drawn item is set aside."), an, sol_n,
        hypergeometric_check(N, K, n, criterion), key)


def conditional(events, condition, target):
    def check():
        relevant = [event for event in events if condition(event)]
        return F(sum(target(event) for event in relevant), len(relevant))
    return check


add("probability", "conditional_probability", "A print room finished 64 orders. Among the 18 rush orders, 7 used recycled stock. Among the 46 standard orders, 20 used recycled stock. An order is uniformly selected and is known to be a rush order. What is the probability that it used recycled stock?",
    "7/18", "Conditioning leaves the 18 rush orders; 7 used recycled stock, so the probability is 7/18.",
    conditional([(i < 18, i < 7 or 18 <= i < 38) for i in range(64)], lambda x: x[0], lambda x: x[1]))
add("probability", "conditional_probability", "Two fair eight-sided dice numbered 1 through 8 are rolled. You are told that their sum is at least 12. What is the probability that both dice show even numbers?",
    "2/5", "There are 5+4+3+2+1=15 ordered pairs with sum at least 12. Six of them have both entries even, so the probability is 6/15=2/5.",
    conditional(product(range(1, 9), repeat=2), lambda x: sum(x) >= 12, lambda x: all(i % 2 == 0 for i in x)))
add("probability", "conditional_probability", "One label is picked uniformly from the integers 1 through 63. Given that its number is divisible by 4 or 6, what is the probability that it is divisible by 9?",
    "3/20", "The conditioning event has 15+10-5=20 labels. Its members divisible by 9 are 18, 36, and 54, giving 3/20.",
    conditional(range(1, 64), lambda x: x % 4 == 0 or x % 6 == 0, lambda x: x % 9 == 0))
add("probability", "conditional_probability", "Of 54 project proposals, 21 contain a diagram, 18 contain an appendix, and 8 contain both. A proposal is selected uniformly and is known to contain at least one of these features. What is the probability that it contains a diagram but no appendix?",
    "13/31", "The conditional sample space has 21+18-8=31 members. The diagram-only event has 21-8=13 members. Divide to get 13/31.",
    conditional([(True, True)] * 8 + [(True, False)] * 13 + [(False, True)] * 10 + [(False, False)] * 23,
                lambda x: any(x), lambda x: x[0] and not x[1]))


def bayes_count(events, selected):
    return conditional([(group, hit) for group, (hits, misses) in enumerate(events) for hit in [True] * hits + [False] * misses],
                       lambda x: x[1], lambda x: x[0] == selected)


add("probability", "bayes_theorem", "A glass shop gets 65% of its panes from line East and the remaining 35% from line West. East panes have a 4% scratch rate and West panes a 10% scratch rate. A randomly selected pane has a scratch. What is the probability it came from West?",
    "35/61", "The scratch-and-West rate is 0.35*0.10=0.035. The total scratch rate is 0.65*0.04+0.035=0.061. Their ratio is 35/61.",
    bayes_count([(26, 624), (35, 315)], 1))
add("probability", "bayes_theorem", "A food hub sources 20% of its pears from orchard L, 50% from M, and 30% from N. The bruised fractions at those orchards are 12%, 3%, and 6%, respectively. A randomly chosen pear is bruised. What is the probability it came from M?",
    "5/19", "The bruised-and-M rate is 0.015. The total bruised rate is 0.024+0.015+0.018=0.057. The posterior is 5/19.",
    bayes_count([(24, 176), (15, 485), (18, 282)], 1))
add("probability", "bayes_theorem", "A music archivist classifies a recording as a rare edition with prior probability 1/8. An automated signature is detected on 7/8 of rare editions and 1/16 of ordinary editions. If the signature is detected, what is the probability that the recording is a rare edition?",
    "2/3", "The joint rates of detection for rare and ordinary recordings are 14/128 and 7/128. The posterior is 14/(14+7)=2/3.",
    bayes_count([(14, 2), (7, 105)], 0))
add("probability", "bayes_theorem", "A repair center routes 40% of units through manual calibration and 60% through automated calibration. The pass rates in the final check are 82% after manual calibration and 95% after automated calibration. A random unit fails the final check. What is the probability it had manual calibration?",
    "12/17", "Manual and automated failures have joint rates 0.40*0.18=0.072 and 0.60*0.05=0.030. The posterior is 0.072/0.102=12/17.",
    bayes_count([(72, 328), (30, 570)], 0))


add("combinatorics", "inclusion_exclusion", "Among 68 museum volunteers, 27 staffed the desk, 31 ran tours, and 22 handled equipment. Desk and tours overlap by 11, desk and equipment by 10, and tours and equipment by 12. The pair counts include the 4 people who did all three. How many people did none of the three?",
    "17", "The union is 27+31+22-11-10-12+4=51. The complement has 68-51=17 volunteers.",
    lambda: 68 - sum((10, 12, 4, 7, 6, 8, 4)))
add("combinatorics", "inclusion_exclusion", "Storage cages are numbered 1 through 150. A technician flags a cage if its number is divisible by 4, 9, or 10. How many distinct cages are flagged?",
    "56", "The single counts are 37, 16, and 15. Subtract the pair counts 4, 7, and 1. The least common multiple of all three is 180, so there are no triple entries. The union is 56.",
    lambda: sum(any(i % divisor == 0 for divisor in (4, 9, 10)) for i in range(1, 151)))
add("combinatorics", "inclusion_exclusion", "Of 90 online workshop participants, 49 uploaded a worksheet, 46 uploaded a video, and 17 uploaded neither. How many uploaded exactly one of the two?",
    "51", "The union has 73 participants, so both activities overlap by 49+46-73=22. Exactly one gives 73-22=51.",
    lambda: sum(a != b for a, b in [(True, False)] * 27 + [(False, True)] * 24 + [(True, True)] * 22 + [(False, False)] * 17))
add("combinatorics", "inclusion_exclusion", "A fleet tracks three maintenance flags. Flag A occurs on 29 bikes, flag B on 26, and flag C on 21. A and B occur together on 13, A and C on 9, and B and C on 10. These intersection counts include the 5 bikes with all three. How many bikes carry exactly one flag?",
    "27", "Add the single flag counts, subtract twice the pair-intersection counts, and add three times the triple intersection: 76-2*32+3*5=27.",
    lambda: sum((12, 8, 7)))


def flower_design(items):
    return sum(i < 3 for i in items) == 1


def grove_design(items):
    return 6 not in items


def music_design(items):
    return sum(i < 4 for i in items) == 2


def guide_design(items):
    return sum(i < 5 for i in items) == 1


selection_pairs = [
    ("mural_slots", "A curator has three bold and five muted mural designs, all distinct. She chooses three designs, exactly one bold and two muted. {} How many outcomes are possible?",
     "The three designs occupy the distinct top, middle, and bottom panels.", "Her final shortlist records only the chosen set of designs.",
     8, 3, flower_design, "180", "30", "Choose 3*C(5,2)=30 sets. Assign each set to the three distinct panels in 3!=6 ways, giving 180.",
     "Choose a bold design in 3 ways and a pair of muted designs in C(5,2)=10 ways. The product is 30."),
    ("field_sites", "A field team has seven distinct survey sites, one of which is closed. Four distinct open sites are chosen. {} How many outcomes are possible?",
     "The four sites are assigned to four distinct numbered time slots.", "Only the unordered group of sites is recorded.",
     7, 4, grove_design, "360", "15", "Six sites remain. The choice counts for the numbered slots are 6, 5, 4, and 3, giving 360.",
     "Direct unordered choice from the six open sites gives C(6,4)=15."),
    ("music_samples", "An editor has four distinct rhythm clips and four distinct melody clips. The editor selects two rhythm clips and two melody clips. {} How many outcomes are possible?",
     "The four clips are placed in four distinguishable positions of a montage, with no restrictions on their order.", "The clips are placed in an unordered working folder.",
     8, 4, music_design, "864", "36", "Choose C(4,2)*C(4,2)=36 groups. Each can be ordered in 4!=24 ways, for 864.",
     "Choose both pairs independently: C(4,2)*C(4,2)=36."),
    ("guide_teams", "An event needs one volunteer from a five-person mapping team and one from a four-person logistics team. The teams do not overlap. {} How many outcomes are possible?",
     "The two selected volunteers take the distinct guide and recorder positions, either person being allowed in either position.", "The two selected volunteers form a group, with no distinct roles.",
     9, 2, guide_design, "40", "20", "There are 5*4=20 pairs. For each, either person may be guide, giving 40 assignments.",
     "There are five independent choices for the mapper and four for the logistics teammate. The unordered groups number 20."),
]
for key, template, t_ordered, t_unordered, N, n, valid, order_a, unorder_a, order_s, unorder_s in selection_pairs:
    add("combinatorics", "permutations", template.format(t_ordered), order_a, order_s,
        lambda N=N, n=n, valid=valid: sum(valid(x) for x in permutations(range(N), n)), key)
    add("combinatorics", "combinations", template.format(t_unordered), unorder_a, unorder_s,
        lambda N=N, n=n, valid=valid: sum(valid(x) for x in combinations(range(N), n)), key)


def mean(values):
    return F(sum(values), len(values))


add("statistics", "weighted_mean", "A certificate uses three module scores. The scores are 74, 81, and 92, and the modules are worth 2, 3, and 5 credits respectively. What is the credit-weighted overall score?",
    "851/10", "The weighted total is 2*74+3*81+5*92=851 across 10 credits, so the mean is 851/10.",
    lambda: mean([74] * 2 + [81] * 3 + [92] * 5))
add("statistics", "weighted_mean", "Three lab teams completed 36, 48, and 30 trials. Their success rates were 25%, 62.5%, and 40%, respectively. What fraction of all trials were successful?",
    "17/38", "The teams report 9, 30, and 12 successes. The pooled fraction is (9+30+12)/(36+48+30)=17/38.",
    lambda: mean([1] * 9 + [0] * 27 + [1] * 30 + [0] * 18 + [1] * 12 + [0] * 18))
add("statistics", "weighted_mean", "A repair depot timed 45 morning jobs with a mean of 1.8 minutes, 20 midday jobs with a mean of 2.3 minutes, and 35 evening jobs with a mean of 2.2 minutes. What is the mean time across all 100 jobs in minutes?",
    "51/25", "The total minutes are 45*1.8+20*2.3+35*2.2=204. Across 100 jobs this is 2.04=51/25 minutes.",
    lambda: mean([F(9, 5)] * 45 + [F(23, 10)] * 20 + [F(11, 5)] * 35))
add("statistics", "weighted_mean", "Three seminar sections have 18, 24, and 8 students. The first two section means are 82 and 91. The mean over all 50 students is 88. What is the third section's mean?",
    "185/2", "The required total is 50*88=4400. Subtract 18*82 and 24*91 to get 740, then divide by 8 to get 185/2.",
    lambda: next(F(z, 2) for z in range(201) if mean([82] * 18 + [91] * 24 + [F(z, 2)] * 8) == 88))


add("statistics", "expected_value", "A set of ten reward cards contains two worth -3 points each, five worth 2 points each, and three worth 9 points each. One card is selected uniformly. What is the expected point change?",
    "31/10", "Use the value weighted by frequency: (-3*2+2*5+9*3)/10=31/10.",
    lambda: mean([-3, -3, 2, 2, 2, 2, 2, 9, 9, 9]))
add("statistics", "expected_value", "Each trial of a token game costs 3 tokens. Its gross reward is 20 tokens with probability 3/20, 4 tokens with probability 7/20, and zero otherwise. What is the expected net reward per trial in tokens?",
    "7/5", "The expected gross reward is 20*(3/20)+4*(7/20)=22/5. Subtract the fixed cost of 3 to get 7/5.",
    lambda: mean([17] * 3 + [1] * 7 + [-3] * 10))
add("statistics", "expected_value", "A relay container needs 0 correction minutes with probability 1/2, 2 minutes with probability 1/3, or 5 minutes with probability 1/6. Two containers are independently checked. What is the expected total correction time in minutes?",
    "3", "One container needs 0*(1/2)+2*(1/3)+5*(1/6)=3/2 minutes on average. Add the two expected times to get 3.",
    lambda: mean([x + y for x, y in product((0, 0, 0, 2, 2, 5), repeat=2)]))
add("statistics", "expected_value", "An art printing run always uses 2 base sheets for alignment. It additionally needs zero test sheets half the time, 7 test sheets three eighths of the time, and 16 test sheets one eighth of the time. What is the expected total number of sheets these tasks use per run?",
    "53/8", "The total expectation is 2+7*(3/8)+16*(1/8)=53/8.",
    lambda: mean([2] * 4 + [9] * 3 + [18]))


def variance_check(values, sample):
    def check():
        n = len(values)
        # The ordered pairwise-distance identity avoids reusing the stated deviation arithmetic.
        return F(sum((x - y) ** 2 for x, y in product(values, repeat=2)), 2 * n * (n - int(sample)))
    return check


variance_pairs = [
    ("torque_scope", "A calibration bench records torque values 4, 6, 9, and 11 on its instrument's scale.", [4, 6, 9, 11], "29/4", "29/3", "The mean is 15/2 and the squared deviations add to 29."),
    ("emulsion_scope", "A test series gives five readings on an emulsion gauge: 3, 7, 8, 12, and 15.", [3, 7, 8, 12, 15], "86/5", "43/2", "The mean is 9 and the squared deviations add to 86."),
]
for key, text, values, p, s, derivation in variance_pairs:
    add("statistics", "variance", text + " Take these readings to be the entire population. What is their population variance?",
        p, derivation + f" For the entire population divide by {len(values)} to get {p}.", variance_check(values, False), key,
        RUBRICS["variance"].format("For a complete population, divide by n, the number of readings."))
    add("statistics", "variance", text + " Treat the readings as an independent sample from a larger population. Use the standard unbiased estimator. What sample variance does it give?",
        s, derivation + f" The unbiased sample estimate divides by {len(values) - 1} to get {s}.", variance_check(values, True), key,
        RUBRICS["variance"].format("For the usual unbiased sample estimate of variance, divide by n-1."))


def additive_process(first, difference, n):
    values = [F(first)]
    for _ in range(n - 1):
        values.append(values[-1] + F(difference))
    return values


add("algebra", "arithmetic_sequence", "Survey posts form a sequence with a constant rise in elevation from one post to the next. Post 1 is at 11 meters and post 6 is at 31 meters. What is the elevation in meters of post 14?",
    "63", "Five intervals raise the elevation by 20 meters, so the difference is 4. Add thirteen differences to the first elevation to get 63.",
    lambda: next(series[13] for d in range(-15, 16) if (series := additive_process(11, d, 14))[5] == 31))
add("algebra", "arithmetic_sequence", "A screen printing setup allocates 72 test marks to row 1 and 48 to row 9. Each row has a constant reduction from its predecessor. Which row number has 21 test marks?",
    "18", "The difference is (48-72)/8=-3. Solving 72-3(n-1)=21 gives n=18.",
    lambda: next(i + 1 for i, quantity in enumerate(additive_process(72, -3, 25)) if quantity == 21))
add("algebra", "arithmetic_sequence", "At a library program the weekly reading target increases by exactly 7 pages each week. The target in week 13 is 148 pages. How many pages were in the week 6 target?",
    "99", "Week 6 is seven steps before week 13, so its target is 148-7*7=99.",
    lambda: next(series[5] for start in range(1, 149) if (series := additive_process(start, 7, 13))[12] == 148))
add("algebra", "arithmetic_sequence", "A post marking a sloped rail is labeled 80.5 centimeters high. It is post 1. The next post is 2.75 centimeters lower, and every later post drops by the same 2.75 centimeters. What is the height in centimeters of post 8?",
    "245/4", "There are seven drops. The height is 80.5-7*2.75=61.25=245/4 centimeters.",
    lambda: additive_process("80.5", "-2.75", 8)[-1])


add("algebra", "quadratic_equations", "A rectangular exhibition mat has area 126 square meters. Its length is 5 meters greater than its width. What is the width in meters?",
    "9", "Write w(w+5)=126, or (w-9)(w+14)=0. A width must be positive, giving 9.",
    lambda: next(w for w in range(1, 127) if w * (w + 5) == 126))
add("algebra", "quadratic_equations", "An indoor ball trajectory is modeled by h(t)=5+14t-3t^2 meters, where t is seconds after release. At what earliest nonnegative time does it reach 13 meters? Give an exact value.",
    "2/3", "The equation is 3t^2-14t+8=0, or (3t-2)(t-4)=0. The roots are 2/3 and 4, so the earlier time is 2/3.",
    lambda: min(F(k, 30) for k in range(181) if 5 + 14 * F(k, 30) - 3 * F(k, 30) ** 2 == 13))
add("algebra", "quadratic_equations", "A designer arranges network endpoints so that the number of links is exactly n(n-1)/2, where n is the number of endpoints. The design needs 91 links. How many endpoints must there be?",
    "14", "Set n(n-1)=182. The equation factors as (n-14)(n+13)=0; only n=14 is an admissible endpoint count.",
    lambda: next(n for n in range(2, 100) if len(list(combinations(range(n), 2))) == 91))
add("algebra", "quadratic_equations", "A small manufacturing model gives profit P(q)=-2q^2+22q-48 for a nonnegative production quantity q. There are two break-even quantities. What is the larger one?",
    "8", "Set profit to zero and divide by -2. Then q^2-11q+24=(q-3)(q-8)=0, so the larger root is 8.",
    lambda: max(q for q in range(30) if -2 * q ** 2 + 22 * q - 48 == 0))


def main():
    assert len(ROWS) == len(CHECKS) == 48
    assert set(collections.Counter(row["concept"] for row in ROWS).values()) == {4}
    assert set(collections.Counter(row["pair_id"] for row in ROWS if row.get("pair_id")).values()) == {2}
    bad = [(row["id"], row["answer"], str(CHECKS[row["id"]]()))
           for row in ROWS if F(row["answer"]) != CHECKS[row["id"]]()]
    if bad:
        raise ValueError(f"Independent answer checks failed: {bad}")
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ROWS).encode("utf-8")
    output = Path(__file__).with_name("benchmark_holdout.jsonl")
    output.write_bytes(data)
    print(f"{len(ROWS)} questions, SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
