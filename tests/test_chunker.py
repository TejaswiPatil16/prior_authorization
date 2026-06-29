"""
Tests for the semantic chunker — including a REALISTIC messy policy snippet
(not the clean synthetic format) to prove the chunker doesn't collapse on the
kind of structure real CMS LCD/NCD documents actually use.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pa_system.core.contracts import RawPolicy
from pa_system.rag.chunker import AutoChunkStrategy, MarkerChunkStrategy
from pa_system.rag.loaders import SyntheticTxtLoader


def test_synthetic_policy_yields_discrete_criteria():
    raw = next(p for p in SyntheticTxtLoader().load() if p.policy_id == "LCD-PA-001")
    chunks = AutoChunkStrategy().chunk(raw)
    criteria = [c for c in chunks if c.section == "criterion"]
    assert len(criteria) == 4, f"expected 4 criteria, got {len(criteria)}"
    # exclusion + documentation provisions are captured too
    sections = {c.section for c in chunks}
    assert "exclusion" in sections and "documentation" in sections
    # criteria are discrete, not concatenated into one blob
    assert all(c.criterion_no in (1, 2, 3, 4) for c in criteria)


# A deliberately messy, real-CMS-style snippet: numbered items, lettered
# sub-criteria, bullets, "and/or" logic, an "unless" conditional, and a
# requirement phrased as prose — none of it in the clean "Criterion N:" format.
MESSY = """COVERAGE INDICATIONS, LIMITATIONS, AND/OR MEDICAL NECESSITY

The service is considered reasonable and necessary when the following are met:

1. The beneficiary has a documented diagnosis confirmed by imaging, and
   a. the imaging was performed within the prior 12 months, and
   b. the findings correlate with the clinical presentation.
2. Conservative management has been attempted for a sufficient duration, unless
   contraindicated, including:
   - physical therapy
   - pharmacologic management
3. The beneficiary must have a functional deficit documented by a validated tool.

EXCLUSIONS
The service is not covered when performed solely for screening purposes.
"""


def test_messy_real_cms_snippet_does_not_collapse():
    raw = RawPolicy(policy_id="LCD-REAL-X", title="Realistic Messy Policy",
                    policy_type="LCD", source_file="messy.txt", text=MESSY)
    chunks = MarkerChunkStrategy().chunk(raw)
    criteria = [c for c in chunks if c.section == "criterion"]

    # The 3 numbered criteria must come out as 3 discrete chunks (NOT 1 blob,
    # NOT exploded per bullet/letter).
    assert len(criteria) == 3, f"expected 3 numbered criteria, got {len(criteria)}: " \
        + "; ".join(c.text[:30] for c in criteria)
    # Lettered sub-items must stay WITH their parent criterion 1.
    crit1 = next(c for c in criteria if c.criterion_no == 1)
    assert "correlate" in crit1.text and "12 months" in crit1.text
    # The "unless" conditional must be flagged for later phases.
    crit2 = next(c for c in criteria if c.criterion_no == 2)
    assert crit2.has_conditional_logic is True
    # Exclusion captured separately.
    assert any(c.section == "exclusion" for c in chunks)
