"""
_corpus.py  —  one definition of the corpus-selection flags
------------------------------------------------------------
`--policies` and `--collection` let a script run against an alternative policy
corpus (data/policies_real) in its own Chroma collection, instead of the
synthetic default.

WHY THIS MODULE EXISTS
The flags were originally copy-pasted into build_index.py and run_eval.py and
into nowhere else. That was not a tidiness problem, it was a measurement gap:
run_retrieval.py and run_calibration.py could not be pointed at the real corpus
at all, so "retrieval quality on real CMS documents" went unmeasured and had to
be written up as a limitation. Duplicated CLI plumbing is how a capability ends
up existing in two places and missing from the two that needed it.

One definition, applied by every script that reads the corpus.

NOTE ON THE MECHANISM
Both flags mutate the `settings` singleton, which is action at a distance and
means a single process cannot query two corpora at once. That is acceptable for
one-shot CLI scripts and is NOT acceptable inside the package, which is why this
lives in scripts/ and not in pa_system.core.
"""

from pa_system.core.config import settings


def add_corpus_args(parser) -> None:
    """Register --policies/--collection on an argparse parser."""
    parser.add_argument(
        "--policies", default=None,
        help="policy corpus directory (default data/policies). Use "
             "data/policies_real to run against the authentic-CMS arm — the "
             "swap the README promises should need no code change.")
    parser.add_argument(
        "--collection", default=None,
        help="Chroma collection name. Give the real corpus its OWN collection so "
             "the two indexes never mix.")


def apply_corpus_args(args) -> None:
    """Point `settings` at the requested corpus. No-op when neither flag is given.

    Deliberately tolerant of a parser that never registered the flags, so a script
    can call this unconditionally.
    """
    policies = getattr(args, "policies", None)
    collection = getattr(args, "collection", None)
    if policies:
        settings.policies_dir = policies
    if collection:
        settings.collection_name = collection
