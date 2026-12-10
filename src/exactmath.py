"""Evaluate a bounded arithmetic expression with exact rational arithmetic."""

import ast
from fractions import Fraction
import math
import operator
import re


OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
FUNCTIONS = "comb(n,k), perm(n,k), fact(n), sum(x1,...), mean(x1,...), var(d,x1,...), sqrt(x), abs(x)"
SPECIALIZED = (
    "binom(n,k,p) for exactly k independent successes, hypergeom(N,K,n,k) for exactly k successes "
    "out of K among N without replacement, bayes(prior,tpr,fpr) for a positive finding, "
    "wmean(x1,w1,x2,w2,...) for a weighted average, ap(a,d,n) for an arithmetic-sequence nth term, "
    "union(pA,pB,pBoth) for a two-event union, root(a,b,c,sign) for the quadratic formula (sign is +1 or -1)"
)


def integer(number):
    if number.denominator != 1 or not 0 <= number <= 512:
        raise ValueError("expected a nonnegative bounded integer")
    return number.numerator


def root(number):
    numerator, denominator = number.as_integer_ratio()
    left, right = math.isqrt(numerator), math.isqrt(denominator)
    if left**2 != numerator or right**2 != denominator:
        raise ValueError("square root is not rational")
    return Fraction(left, right)


def apply_function(name, args):
    if name in {"comb", "perm"} and len(args) == 2:
        n, k = map(integer, args)
        return Fraction((math.comb if name == "comb" else math.perm)(n, k))
    if name == "fact" and len(args) == 1:
        return Fraction(math.factorial(integer(args[0])))
    if name == "sum" and args:
        return sum(args, Fraction(0))
    if name == "mean" and args:
        return sum(args, Fraction(0)) / len(args)
    if name == "var" and len(args) >= 3:
        correction, *values = args
        if correction not in (0, 1):
            raise ValueError("variance correction must be 0 or 1")
        mean = sum(values, Fraction(0)) / len(values)
        return sum((x - mean) ** 2 for x in values) / (len(values) - correction)
    if name == "abs" and len(args) == 1:
        return abs(args[0])
    if name == "sqrt" and len(args) == 1:
        return root(args[0])
    if name == "binom" and len(args) == 3:
        n, k = map(integer, args[:2])
        p = args[2]
        if not 0 <= k <= n or not 0 <= p <= 1:
            raise ValueError("invalid binomial arguments")
        return math.comb(n, k) * p**k * (1 - p)**(n - k)
    if name == "hypergeom" and len(args) == 4:
        population, successes, draws, drawn_successes = map(integer, args)
        if successes > population or draws > population or drawn_successes > draws:
            raise ValueError("invalid finite-population arguments")
        return Fraction(math.comb(successes, drawn_successes) * math.comb(population - successes, draws - drawn_successes),
                        math.comb(population, draws))
    if name == "bayes" and len(args) == 3:
        prior, tpr, fpr = args
        if not all(0 <= p <= 1 for p in args):
            raise ValueError("invalid probability")
        return prior * tpr / (prior * tpr + (1 - prior) * fpr)
    if name == "wmean" and len(args) >= 4 and len(args) % 2 == 0:
        weights = args[1::2]
        return sum(v * w for v, w in zip(args[::2], weights)) / sum(weights)
    if name == "ap" and len(args) == 3 and args[2] >= 1:
        first, difference, index = args
        return first + (integer(index) - 1) * difference
    if name == "union" and len(args) == 3:
        a, b, both = args
        if not max(0, a + b - 1) <= both <= min(a, b) <= max(a, b) <= 1:
            raise ValueError("invalid union probabilities")
        return a + b - both
    if name == "root" and len(args) == 4 and args[3] in (-1, 1):
        a, b, c, sign = args
        return (-b + sign * root(b * b - 4 * a * c)) / (2 * a)
    raise ValueError("unsupported function or arity")


def execute(expression):
    if not isinstance(expression, str) or not 0 < len(expression) <= 650:
        raise ValueError("expected a bounded arithmetic expression")
    formula = expression.strip().replace("^", "**")
    parsed = ast.parse(formula, mode="eval")
    if sum(1 for _ in ast.walk(parsed)) > 150:
        raise ValueError("expression too complex")

    def visit(node):
        result = calculate(node)
        if max(result.numerator.bit_length(), result.denominator.bit_length()) > 8192:
            raise ValueError("intermediate numeric result too large")
        return result

    def calculate(node):
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            token = ast.get_source_segment(formula, node)
            if not token or not re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", token):
                raise ValueError("expected a decimal literal")
            return Fraction(token)
        if isinstance(node, ast.UnaryOp) and type(node.op) in {ast.UAdd, ast.USub}:
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            kind = type(node.op)
            if kind in OPERATIONS:
                return OPERATIONS[kind](left, right)
            if kind is ast.Pow and right.denominator == 1 and abs(right) <= 100:
                return left ** right.numerator
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
                arguments = node.args[0].elts
            else:
                arguments = node.args
            return apply_function(node.func.id, [visit(arg) for arg in arguments])
        raise ValueError("unsupported arithmetic syntax")

    return visit(parsed.body)


def scalar(answer):
    if not isinstance(answer, str):
        return None
    value = answer.strip().replace("−", "-").strip("$`")
    value = re.sub(r"^\\\((.*)\\\)$|^\\\[(.*)\\\]$", lambda m: m[1] or m[2], value, flags=re.S).strip()
    value = re.sub(r"^\\boxed\{(.*)\}$", r"\1", value)
    value = re.sub(r"\\(?:d|t)?frac\{\s*([+-]?\d+)\s*\}\{\s*(\d+)\s*\}", r"\1/\2", value)
    value = value.replace(" ", "")
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
        value = value.replace(",", "")
    if len(value) > 80 or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+|%)?", value):
        return None
    try:
        return Fraction(value[:-1]) / 100 if value.endswith("%") else Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None
