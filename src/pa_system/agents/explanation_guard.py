"""
explanation_guard.py  —  mechanically verify that a rephrase added nothing
-------------------------------------------------------------------------
The Explanation Agent builds a deterministic, fully-grounded template from the
criterion verdicts, the coding flags, and the decision. When an LLM is enabled it
may REPHRASE that template into smoother prose. The rule is that it may only
reword: it must not add, drop, soften, or alter a single fact.

Until now that rule was enforced by ASKING. The system prompt said "do not add,
infer, soften, or invent anything" and the agent returned whatever came back. For
a project whose central claim is grounded, non-hallucinated explanation, the one
place a fabrication can enter was guarded by a polite request.

This module makes it mechanical. `verify()` compares the rephrased text against
the template it came from and returns the violations it can prove. The agent
discards any rephrase with violations and returns the template verbatim.

-----------------------------------------------------------------------------
FAIL CLOSED — why the checks are deliberately strict

The cost of the two error types is wildly asymmetric:

  FALSE POSITIVE  (a legitimate rewrite is rejected) -> the user reads the
                  template. Slightly clunkier prose. Nothing is wrong.
  FALSE NEGATIVE  (a fabrication slips through) -> the system emits an
                  authoritative-looking clinical justification containing a fact
                  no evidence supports. This is the exact failure the project
                  exists to prevent.

So every check is tuned to reject when unsure. "The guard was too strict" is an
acceptable outcome; "the guard missed one" is not.

-----------------------------------------------------------------------------
THE FIVE CHECKS, and why each is counted rather than matched exactly

Prose rewriting legitimately changes wording, ordering, and repetition, so exact
string matching would reject everything. Each check therefore constrains COUNTS
relative to the template:

  1. OUTCOME NOT FLIPPED. The decided outcome must still appear. Mentions of the
     other two outcomes may not INCREASE.
     Counting matters here: for a PEND, the template's own rationale already says
     "the evidence does not support APPROVE or DENY", so the alternatives appear
     legitimately. An absolute "APPROVE must not appear" rule would reject the
     template against itself.

  2. NO CRITERION DROPPED. Every criterion label in the template must still be
     present. A rewrite that quietly omits the one NOT_MET criterion turns a
     justified denial into an unexplained one.

  3. NO VERDICT ALTERED. For each verdict token, the count may not increase, and
     a verdict present in the template may not vanish. A MET -> NOT_MET flip
     necessarily increases NOT_MET, so it is caught. Merging "Criteria 1 and 3
     were met" into one mention only DECREASES a count, so it passes — which is
     the leniency we want.

  4. NO NEW NUMBERS. Every numeric token in the rephrase must appear in the
     template. This is the check that catches an invented threshold, duration, or
     lab value — the most dangerous fabrication class, because a plausible number
     reads as evidence.
     ONE narrow exception: a template value in [0,1] may appear multiplied by 100,
     because rendering "confidence 0.75" as "75% confidence" is a legitimate and
     very likely rewrite. Nothing else is granted.

  5. NO FABRICATED CITATION. No policy id or criterion number may appear that is
     not in the template. Complements eval/baselines.py's citation audit: that
     one checks the structured citations, this one checks the prose.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

OUTCOMES = ("APPROVE", "DENY", "PEND")

# Outcomes must be matched as WORD FAMILIES, not literals. "DENY" rendered as
# "DENIED" — the natural English for a rewrite — shares no substring with the enum
# value, so a literal check rejected faithful prose and effectively disabled
# rephrasing altogether. (Caught by test_faithful_rewrite_passes.)
#
# \b anchoring is load-bearing: without it "PEND" matches inside "independently",
# which appears in the coding-error rationale, and every such explanation would be
# scored as mentioning the PEND outcome.
_OUTCOME_FORMS = {
    "APPROVE": r"\b(?:APPROVE[DS]?|APPROVAL)\b",
    "DENY": r"\b(?:DENY|DENIE[DS]|DENIAL)\b",
    "PEND": r"\b(?:PEND(?:ED|ING|S)?)\b",
}
_OUTCOME_RE = {k: re.compile(v) for k, v in _OUTCOME_FORMS.items()}


def _count_outcome(text_upper: str, outcome: str) -> int:
    return len(_OUTCOME_RE[outcome].findall(text_upper))

# Ordered longest-first so "NOT MET" is consumed before "MET" can match inside it.
VERDICT_TOKENS = ("N/A (CONDITIONAL)", "INDETERMINATE", "NOT MET", "MET")

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_POLICY_ID = re.compile(r"\b(?:LCD|NCD)[-A-Z0-9]*-\d+\b", re.IGNORECASE)
_CRITERION_REF = re.compile(r"\bcriterion\s+(\d+)\b", re.IGNORECASE)


@dataclass
class GuardResult:
    ok: bool
    violations: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok


def _count_tokens(text: str) -> dict[str, int]:
    """Count verdict tokens, consuming longer tokens first.

    Without the consume step, "NOT MET" would also register as a "MET", so a
    denial's counts would be wrong and check 3 would misfire in both directions.
    """
    upper = text.upper()
    counts: dict[str, int] = {}
    for token in VERDICT_TOKENS:
        counts[token] = upper.count(token)
        upper = upper.replace(token, "\x00" * len(token))
    return counts


def _numbers(text: str) -> list[float]:
    out = []
    for match in _NUMBER.finditer(text):
        try:
            out.append(float(match.group(0)))
        except ValueError:  # pragma: no cover - regex guarantees parseability
            continue
    return out


def _number_is_allowed(value: float, allowed: list[float]) -> bool:
    if any(abs(value - a) < 1e-9 for a in allowed):
        return True
    # Narrow exception: a [0,1] template value rendered as a percentage.
    for a in allowed:
        if 0.0 <= a <= 1.0 and abs(a * 100 - value) < 0.51:
            return True
    return False


def verify(template: str, rephrased: str, outcome: str) -> GuardResult:
    """Prove-or-reject: does `rephrased` assert anything `template` did not?"""
    violations: list[str] = []

    if not rephrased or not rephrased.strip():
        return GuardResult(False, ["rephrased text is empty"])

    t_upper, r_upper = template.upper(), rephrased.upper()
    decided = outcome.upper()

    # -- 1. outcome not flipped -------------------------------------------
    if _count_outcome(r_upper, decided) == 0:
        violations.append(f"decided outcome {decided} is absent from the rephrased text")
    for other in OUTCOMES:
        if other == decided:
            continue
        t_n, r_n = _count_outcome(t_upper, other), _count_outcome(r_upper, other)
        if r_n > t_n:
            violations.append(
                f"mentions of alternative outcome {other} increased ({t_n} -> {r_n})")

    # -- 2. no criterion dropped ------------------------------------------
    template_criteria = set(_CRITERION_REF.findall(template))
    rephrased_criteria = set(_CRITERION_REF.findall(rephrased))
    missing = sorted(template_criteria - rephrased_criteria, key=int)
    if missing:
        violations.append("criteria dropped from the explanation: "
                          + ", ".join(f"Criterion {n}" for n in missing))

    # -- 3. no verdict altered --------------------------------------------
    t_counts, r_counts = _count_tokens(template), _count_tokens(rephrased)
    for token, t_n in t_counts.items():
        r_n = r_counts[token]
        if r_n > t_n:
            violations.append(f"verdict '{token}' asserted more often than in the "
                              f"template ({t_n} -> {r_n})")
        elif t_n > 0 and r_n == 0:
            violations.append(f"verdict '{token}' present in the template but absent "
                              f"from the rephrased text")

    # -- 4. no new numbers -------------------------------------------------
    allowed = _numbers(template)
    invented = sorted({v for v in _numbers(rephrased)
                       if not _number_is_allowed(v, allowed)})
    if invented:
        violations.append("numeric values not present in the grounded template: "
                          + ", ".join(f"{v:g}" for v in invented))

    # -- 5. no fabricated citation ----------------------------------------
    template_policies = {p.upper() for p in _POLICY_ID.findall(template)}
    new_policies = sorted({p.upper() for p in _POLICY_ID.findall(rephrased)}
                          - template_policies)
    if new_policies:
        violations.append("policy identifiers not in the template: "
                          + ", ".join(new_policies))
    new_criteria = sorted(rephrased_criteria - template_criteria, key=int)
    if new_criteria:
        violations.append("criterion numbers not in the template: "
                          + ", ".join(f"Criterion {n}" for n in new_criteria))

    return GuardResult(not violations, violations)
