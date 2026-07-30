"""
criteria_logic.py  —  criterion GROUPS and three-valued coverage logic
---------------------------------------------------------------------
WHY THIS MODULE EXISTS (the finding that motivated it):

The synthetic policies in data/policies/ are CONJUNCTIVE: every numbered
criterion must be MET for the service to be covered. The Decision Agent was built
against that shape — "any required criterion NOT_MET -> DENY".

Authentic CMS coverage documents are frequently DISJUNCTIVE. Real LCD L37848
(Lumbar Spinal Fusion, Palmetto GBA, eff. 2019-05-06) states that documentation
must demonstrate the patient met *AT LEAST ONE* of four listed indications, and
one of those indications carries its own nested sub-criteria. Under flat
conjunctive evaluation a patient who satisfies indication 1 but not indications
2-4 is DENIED — when the policy in fact COVERS them. The logic is inverted, not
merely imprecise.

So coverage structure must be modelled explicitly rather than assumed. A policy
declares a TREE:

    any_of(                          # L37848: "at least one of the indications"
        criterion(1),                # instability
        all_of(criterion(2), criterion(5)),   # deformity + its sub-criteria
        criterion(3),                # pseudarthrosis revision
        criterion(4),                # neural compression
    )

A conjunctive policy is simply `all_of(...)` over all its criteria, so the
existing synthetic corpus keeps its exact current behaviour (see
policy_logic.DEFAULT_LOGIC) and nothing regresses.

-----------------------------------------------------------------------------
THE THREE-VALUED PART (this is the design's substance, not a detail)

Criterion verdicts are not booleans. A criterion can be MET, NOT_MET, or
INDETERMINATE — and INDETERMINATE is first-class by design (the whole point of
the PEND pathway). So group evaluation is Kleene STRONG THREE-VALUED LOGIC with
NOT_MET=false, MET=true, INDETERMINATE=unknown:

    all_of  (AND)                    any_of  (OR)
      any NOT_MET      -> NOT_MET      any MET          -> MET
      else any INDET   -> INDET        else any INDET   -> INDET
      else             -> MET          else             -> NOT_MET

The two short-circuit rules are what make this correct rather than merely
conservative, and each has a clinical reading:

  * all_of with a NOT_MET and an INDETERMINATE -> NOT_MET (DENY), not PEND.
    A definite failure of a required criterion cannot be rescued by resolving an
    unknown one. Asking the provider for more evidence would waste their time.

  * any_of with a MET and an INDETERMINATE -> MET (APPROVE), not PEND.
    Once ONE qualifying indication is established, the policy is satisfied; the
    unresolved alternatives are irrelevant. Pending here would be the classic
    over-cautious failure mode — demanding evidence the policy never required.

Getting these backwards produces a system that is either unsafe (approving on
unknowns) or useless (pending on everything). They are asserted directly in
tests/test_criteria_logic.py.

NOT_APPLICABLE children are DROPPED before a group is evaluated — a conditional
criterion whose precondition did not fire is not evidence for or against
coverage. A group left with no children is itself NOT_APPLICABLE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from pydantic import BaseModel, Field

from pa_system.core.contracts import CriterionValidation, Verdict

# =============================================================================
# The tree: declared in code per policy (see agents/policy_logic.py), never
# parsed from free text. Digitising coverage STRUCTURE is the same kind of
# auditable transcription step as digitising a threshold, and belongs next to it.
# =============================================================================


@dataclass(frozen=True)
class Leaf:
    """A reference to one numbered criterion of the policy."""

    criterion_no: int

    def criteria(self) -> list[int]:
        return [self.criterion_no]


@dataclass(frozen=True)
class Group:
    """`op` is "all_of" or "any_of". `label` is the human name of this grouping as
    the policy words it (e.g. "Coverage indications (at least one)") so the
    explanation can cite the STRUCTURE, not just the leaves."""

    op: str
    children: tuple[Node, ...]
    label: str = ""

    def criteria(self) -> list[int]:
        out: list[int] = []
        for c in self.children:
            out.extend(c.criteria())
        return out


Node = Union[Leaf, Group]


def all_of(*children: Node, label: str = "") -> Group:
    return Group(op="all_of", children=tuple(children), label=label)


def any_of(*children: Node, label: str = "") -> Group:
    return Group(op="any_of", children=tuple(children), label=label)


def criterion(no: int) -> Leaf:
    return Leaf(criterion_no=no)


# =============================================================================
# Evaluation result
# =============================================================================


class LogicEvaluation(BaseModel):
    """Outcome of evaluating a policy's criterion tree against the per-criterion
    verdicts. Deliberately FLAT (no recursive model) but carries `outline`, an
    indented human-readable trace of the whole tree, so explainability survives:
    a reader can see WHICH branch of an any_of carried the decision.

    `driving_criteria` are the criteria that actually determined the verdict —
    for a satisfied any_of that is the ONE branch that passed, not all of them.
    That distinction is what stops an explanation from claiming the patient met
    requirements the policy never asked them to meet."""

    verdict: Verdict
    rule: str                                        # e.g. "any_of:satisfied"
    driving_criteria: list[int] = Field(default_factory=list)
    unresolved_criteria: list[int] = Field(default_factory=list)
    outline: list[str] = Field(default_factory=list)


@dataclass
class _Result:
    """Internal per-node result while walking the tree."""

    verdict: Verdict
    driving: list[int]
    unresolved: list[int]
    lines: list[str]


_GLYPH = {
    Verdict.MET: "MET",
    Verdict.NOT_MET: "NOT_MET",
    Verdict.INDETERMINATE: "INDETERMINATE",
    Verdict.NOT_APPLICABLE: "N/A",
}


def _eval_leaf(leaf: Leaf, verdicts: dict[int, Verdict], depth: int) -> _Result:
    verdict = verdicts.get(leaf.criterion_no)
    if verdict is None:
        # The tree names a criterion the retriever never surfaced (or that has no
        # digitised rule). That is missing information, not a pass: INDETERMINATE.
        return _Result(
            verdict=Verdict.INDETERMINATE,
            driving=[],
            unresolved=[leaf.criterion_no],
            lines=[f"{'  ' * depth}Criterion {leaf.criterion_no}: INDETERMINATE (not evaluated)"],
        )
    line = f"{'  ' * depth}Criterion {leaf.criterion_no}: {_GLYPH[verdict]}"
    driving = [leaf.criterion_no] if verdict in (Verdict.MET, Verdict.NOT_MET) else []
    unresolved = [leaf.criterion_no] if verdict == Verdict.INDETERMINATE else []
    return _Result(verdict=verdict, driving=driving, unresolved=unresolved, lines=[line])


def _eval_node(node: Node, verdicts: dict[int, Verdict], depth: int = 0) -> _Result:
    if isinstance(node, Leaf):
        return _eval_leaf(node, verdicts, depth)

    header = f"{'  ' * depth}{node.op.upper()}" + (f" — {node.label}" if node.label else "")
    child_results = [_eval_node(c, verdicts, depth + 1) for c in node.children]

    # NOT_APPLICABLE children are excluded from the decision entirely, but stay in
    # the outline so the trace shows they were considered and why they dropped out.
    live = [r for r in child_results if r.verdict != Verdict.NOT_APPLICABLE]
    lines: list[str] = [header]
    for r in child_results:
        lines.extend(r.lines)

    if not live:
        return _Result(Verdict.NOT_APPLICABLE, [], [], lines)

    met = [r for r in live if r.verdict == Verdict.MET]
    not_met = [r for r in live if r.verdict == Verdict.NOT_MET]
    indet = [r for r in live if r.verdict == Verdict.INDETERMINATE]

    if node.op == "all_of":
        # Strong AND: a definite failure wins over any unknown.
        if not_met:
            verdict, chosen = Verdict.NOT_MET, not_met
        elif indet:
            verdict, chosen = Verdict.INDETERMINATE, []
        else:
            verdict, chosen = Verdict.MET, met
    elif node.op == "any_of":
        # Strong OR: a definite success wins over any unknown. This is the rule
        # that makes disjunctive real-LCD structure work.
        if met:
            verdict, chosen = Verdict.MET, met
        elif indet:
            verdict, chosen = Verdict.INDETERMINATE, []
        else:
            verdict, chosen = Verdict.NOT_MET, not_met
    else:  # pragma: no cover - guarded by the constructors above
        raise ValueError(f"unknown group operator {node.op!r}")

    driving: list[int] = []
    for r in chosen:
        driving.extend(r.driving)
    unresolved: list[int] = []
    if verdict == Verdict.INDETERMINATE:
        for r in indet:
            unresolved.extend(r.unresolved)

    lines[0] = f"{header} -> {_GLYPH[verdict]}"
    return _Result(verdict=verdict, driving=sorted(set(driving)),
                   unresolved=sorted(set(unresolved)), lines=lines)


def collapse_duplicate_numbers(criteria: list[CriterionValidation]
                               ) -> tuple[dict[int, Verdict], list[str]]:
    """Build the criterion_no -> verdict map, WITHOUT silently losing duplicates.

    THE BUG THIS EXISTS TO PREVENT. This was a plain dict comprehension keyed by
    criterion_no. Real CMS policies cover several device or service categories and
    restart numbering for each — L33822 produces criteria numbered 1,2,1,2,3,4,5 —
    so the comprehension overwrote the first "Criterion 1" with the second and a
    coverage requirement vanished from the decision with no error, no warning, and
    no trace in the outline. It was invisible on the synthetic corpus, where
    numbering happens to be unique.

    Duplicates are now COMBINED CONJUNCTIVELY (strong AND over the colliding
    verdicts) and reported. Conjunctive is the conservative choice: it can make a
    decision stricter, never more permissive, so the failure mode is a spurious
    DENY/PEND a reviewer catches rather than an unearned APPROVE.

    It is NOT the semantically right answer. Two criteria numbered 1 in different
    subsections are requirements of DIFFERENT products, and a request for one
    product should never be judged against the other's criteria. Fixing that
    properly needs sub-policy scoping — splitting a multi-category LCD into
    separately routable policies — which is recorded as a limitation rather than
    guessed at here. The returned notes carry the collision into the decision
    rationale so it is visible instead of assumed away.
    """
    verdicts: dict[int, Verdict] = {}
    seen: dict[int, int] = {}
    notes: list[str] = []

    for c in criteria:
        if c.criterion_no is None:
            continue
        seen[c.criterion_no] = seen.get(c.criterion_no, 0) + 1
        if c.criterion_no not in verdicts:
            verdicts[c.criterion_no] = c.verdict
            continue
        # Collision: combine with strong AND rather than overwrite.
        existing = verdicts[c.criterion_no]
        pair = {existing, c.verdict}
        if Verdict.NOT_MET in pair:
            verdicts[c.criterion_no] = Verdict.NOT_MET
        elif Verdict.INDETERMINATE in pair:
            verdicts[c.criterion_no] = Verdict.INDETERMINATE
        elif pair == {Verdict.NOT_APPLICABLE}:
            verdicts[c.criterion_no] = Verdict.NOT_APPLICABLE
        else:
            verdicts[c.criterion_no] = Verdict.MET

    for number, count in sorted(seen.items()):
        if count > 1:
            notes.append(
                f"criterion number {number} appears {count} times in this policy "
                f"(multiple device/service categories reuse the numbering); the "
                f"verdicts were combined conjunctively. Sub-policy scoping is a "
                f"known limitation.")
    return verdicts, notes


def evaluate(tree: Node, criteria: list[CriterionValidation]) -> LogicEvaluation:
    """Evaluate a policy's criterion tree against per-criterion validations.

    Criteria not named anywhere in the tree are IGNORED. That is deliberate: the
    tree is the policy's own statement of what coverage requires, so a retrieved
    provision the structure does not reference cannot silently block a decision.
    (The flat all_of default includes everything, so this only bites once a real
    policy declares a partial structure — and then it is the correct behaviour.)
    """
    verdicts, collisions = collapse_duplicate_numbers(criteria)
    result = _eval_node(tree, verdicts)
    if collisions:
        result.lines = result.lines + [f"!! {note}" for note in collisions]
    op = tree.op if isinstance(tree, Group) else "criterion"
    suffix = {
        Verdict.MET: "satisfied",
        Verdict.NOT_MET: "failed",
        Verdict.INDETERMINATE: "unresolved",
        Verdict.NOT_APPLICABLE: "not_applicable",
    }[result.verdict]
    return LogicEvaluation(
        verdict=result.verdict,
        rule=f"{op}:{suffix}",
        driving_criteria=result.driving,
        unresolved_criteria=result.unresolved,
        outline=result.lines,
    )
