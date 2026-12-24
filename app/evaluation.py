"""Search and answer metrics. Standard library only."""
import ast
import math
import operator
import re
from difflib import SequenceMatcher

ABSTAIN = "I don't have information about that in the provided documents."

# ---------- search metrics (rel = list of 0/1 in rank order) ----------
def precision(rel):
    return sum(rel) / len(rel) if rel else 0.0

def mrr(rel):
    return next((1 / i for i, r in enumerate(rel, 1) if r), 0.0)

def ndcg(rel):
    dcg = sum(r / math.log2(i + 1) for i, r in enumerate(rel, 1))
    ideal = sum(1 / math.log2(i + 1) for i in range(1, sum(rel) + 1))
    return dcg / ideal if ideal else 0.0

def recall(chunks, key_facts):
    """Share of expected facts present anywhere in the retrieved chunks."""
    text = " ".join(c["text"] for c in chunks).lower()
    return sum(f.lower() in text for f in key_facts) / len(key_facts) if key_facts else 0.0

def is_relevant(chunk, sources, key_facts):
    """Ground-truth label for offline evaluation."""
    return int(chunk["source"] in sources and any(f.lower() in chunk["text"].lower() for f in key_facts))

# ---------- answer metrics ----------
def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def rouge_n(answer, reference, n=1):
    grams = lambda t: [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]
    a, r = grams(_tokens(answer)), grams(_tokens(reference))
    if not a or not r:
        return 0.0
    overlap = sum(min(a.count(g), r.count(g)) for g in set(r))
    p, q = overlap / len(a), overlap / len(r)
    return 2 * p * q / (p + q) if p + q else 0.0

def rouge_l(answer, reference):
    a, r = _tokens(answer), _tokens(reference)
    if not a or not r:
        return 0.0
    row = [0] * (len(r) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(r, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    p, q = row[-1] / len(a), row[-1] / len(r)
    return 2 * p * q / (p + q) if p + q else 0.0

def fuzzy(answer, reference):
    return 100 * SequenceMatcher(None, answer.lower(), reference.lower()).ratio()

# ---------- statutory number check ----------
_NUMBER = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

def numbers(text):
    return {float(n.replace(",", "")) for n in _NUMBER.findall(text)}

def _evaluate(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    raise ValueError("unsupported expression")

def unsupported_numbers(answer, context, question):
    """Numbers in the answer that are neither in context/question nor a verified calculation.

    A calculation is a line 'Calculation: <expression> = <result>'.
    """
    known = numbers(context) | numbers(question)
    bad, prose = set(), []
    for line in answer.splitlines():
        match = re.match(r"\s*Calculation:\s*(.+?)\s*=\s*(?:Rs\.?\s*|\u20b9\s*)?([\d,]+(?:\.\d+)?)", line)
        if not match:
            prose.append(line)
            continue
        expression = match.group(1).replace(",", "").replace("\u00d7", "*").replace(" x ", " * ")
        result = float(match.group(2).replace(",", ""))
        try:
            correct = abs(_evaluate(ast.parse(expression, mode="eval").body) - result) <= 1
        except (SyntaxError, ValueError, ZeroDivisionError):
            correct = False
        bad |= numbers(expression) - known
        if correct:
            known.add(result)
        else:
            bad.add(result)
    text = "\n".join(prose)
    text = re.sub(r"\[[^\]]*\]", " ", text)      # citations
    text = re.sub(r"(?m)^\s*\d+[.)]\s", " ", text)  # list numbering
    return sorted(bad | (numbers(text) - known))
