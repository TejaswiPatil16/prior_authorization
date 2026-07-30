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

from pa_system.core.criteria_logic import Node, all_of, any_of, criterion

# =============================================================================
# Declared structures, keyed by policy_id.
#
# The three SYNTHETIC policies are intentionally absent: they are conjunctive, so
# the fallback below is already correct for them and restating it would just be a
# second place to keep in sync.
# =============================================================================

POLICY_LOGIC: dict[str, Node] = {
    # -----------------------------------------------------------------------
    # LCD L37848 — Lumbar Spinal Fusion (Palmetto GBA, rev. eff. 2023-01-01)
    #
    # THE POLICY THAT MOTIVATED THE WHOLE GROUP MODEL. Transcribed from the
    # ingested document (data/policies_real/raw/L37848.pdf, retrieved 2026-07-30),
    # not from memory. Verbatim, in order:
    #
    #   "Documentation must demonstrate that the patient met at least 1 of the
    #    indications for the procedure as described below."
    #   "Indications for lumbar fusion include any of the following."
    #   "A patient must have at least 1 of the following:"
    #     1. Radiographic or clinical evidence of instability ...
    #     2. Symptomatic spinal deformity ...
    #     3. Revision surgery for pseudarthrosis ...
    #     4. Symptomatic compression of neural elements ...
    #
    # So the four indications are ALTERNATIVES, not requirements. Under the flat
    # conjunctive evaluation this project used before core/criteria_logic.py, a
    # patient satisfying indication 1 and failing 2-4 — the normal case, since the
    # indications describe different clinical presentations — would be DENIED by a
    # policy that plainly COVERS them. The answer is inverted, not imprecise.
    #
    # WHY THE TREE STOPS AT THE FOUR CRITERIA. Each indication carries its own
    # internal logic, and the chunker keeps it inside the criterion:
    #   C1  "instability due to any 1 of the following:" a-i        (internal any-of)
    #   C2  "Both of the first 2 criteria must be met:" a, b        (internal all-of)
    #       "Any 1 of these 3 criteria must be met:" c, d, e        (internal any-of)
    #   C3  "if the following conditions are all met." a-d          (internal all-of)
    #   C4  single condition
    # That sub-logic belongs to the RULE that evaluates one criterion, not to the
    # tree that combines criteria — the same separation criteria_rules.py and
    # policy_logic.py maintain everywhere else. Promoting sub-items to top-level
    # criteria would need the chunker to split them, which would destroy the
    # one-criterion-per-chunk property retrieval depends on.
    "LCD-L37848": any_of(
        criterion(1),   # instability (congenital/trauma/fracture/degenerative/...)
        criterion(2),   # symptomatic spinal deformity + its sub-criteria
        criterion(3),   # revision surgery for pseudarthrosis
        criterion(4),   # symptomatic compression of neural elements
        label="Coverage indications — patient must meet at least 1 (L37848)",
    ),

    # -----------------------------------------------------------------------
    # LCD L33822 (Glucose Monitors) and NCD 220.2 (MRI) are NOT declared.
    #
    # Deliberate, not an oversight. L33822's criteria (1)-(5) are conjunctive —
    # criterion 5 explicitly requires "criteria (1)-(4) above are met" — so the
    # all_of fallback is already correct. NCD 220.2 is narrative prose whose
    # chunked criteria do not correspond to a clean numbered structure; declaring a
    # tree over criterion numbers that the chunker assigned rather than the policy
    # stated would make the structure unauditable against its source. Leaving it
    # undeclared evaluates it conjunctively, which is the safe direction to be
    # wrong in (see the note below).
    # -----------------------------------------------------------------------
}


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
