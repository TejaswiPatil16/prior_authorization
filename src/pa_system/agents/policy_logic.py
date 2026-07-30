"""
policy_logic.py  —  digitised coverage STRUCTURE, one tree per policy
--------------------------------------------------------------------
criteria_rules.py digitises what each criterion MEANS (its threshold, its code
set). This module digitises how a policy COMBINES its criteria — all-of, any-of,
or a nesting of both. The two are separate concerns and fail separately: a
correct threshold inside the wrong structure still produces the wrong decision
(see the L37848 inversion described in core/criteria_logic.py).

Like the rule thresholds, a structure here is TRANSCRIBED from the policy text
and is auditable against it. It never encodes a per-case answer.

WHY A DEFAULT AT ALL:
Most retrieved policies — and every policy in the synthetic corpus — are plain
conjunctive: satisfy every numbered criterion. Rather than force every policy to
declare that, an undeclared policy falls back to `all_of` over whatever criteria
the retriever surfaced. This is why adding the group model regressed nothing: the
synthetic corpus evaluates exactly as it did before.

The default is also the SAFE direction to be wrong in. If a real disjunctive
policy is added and its structure is not declared here, it is evaluated
conjunctively — too strict, so the failure mode is a spurious DENY/PEND that a
human reviewer catches, not a spurious APPROVE. Do not invert this default.
"""

from __future__ import annotations

from pa_system.core.criteria_logic import Node, all_of, criterion

# =============================================================================
# Declared structures, keyed by policy_id.
#
# The three SYNTHETIC policies are intentionally absent: they are conjunctive, so
# DEFAULT_LOGIC below is already correct for them and restating it would just be
# a second place to keep in sync.
#
# Real CMS policies go here as they are ingested. Sketch of L37848, kept as a
# comment until the verbatim text is in data/policies_real/ and its criteria have
# been chunked and numbered (guessing the numbering would make the structure
# unauditable against the source, which defeats the point):
#
#   "LCD-L37848": any_of(
#       criterion(1),                                   # instability
#       all_of(criterion(2), criterion(5)),              # deformity + sub-criteria
#       criterion(3),                                    # pseudarthrosis revision
#       criterion(4),                                    # neural compression
#       label="Coverage indications (at least one required)",
#   ),
# =============================================================================

POLICY_LOGIC: dict[str, Node] = {}


def logic_for(policy_id: str, criterion_numbers: list[int]) -> Node:
    """Return the criterion tree for a policy.

    Falls back to `all_of` over the criteria the retriever actually surfaced,
    which reproduces the original flat conjunctive behaviour exactly. Sorted for
    a stable outline ordering in the explanation.
    """
    declared = POLICY_LOGIC.get(policy_id)
    if declared is not None:
        return declared
    return all_of(
        *[criterion(n) for n in sorted(set(criterion_numbers))],
        label="all coverage criteria required",
    )


def is_declared(policy_id: str) -> bool:
    """Whether this policy has an explicitly transcribed structure. Surfaced in
    the decision rationale so a reader can tell a declared any-of apart from the
    conjunctive default — the difference matters when auditing an APPROVE."""
    return policy_id in POLICY_LOGIC
