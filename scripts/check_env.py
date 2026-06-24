"""
check_env.py
------------
Run this FIRST, before building any agents. It verifies your machine is ready:
Python version, required packages, synthetic data present, and API key loaded.

It prints a clear PASS/WARN/FAIL for each check so you know exactly what (if
anything) needs fixing. WARN means "you can keep going for now"; FAIL means
"fix before proceeding".

Run from the project root:
    python scripts/check_env.py
"""

import sys
import os
import importlib
from pathlib import Path

# Make 'pa_system' importable when running from project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _enable_colors():
    """
    Return ANSI color codes if the terminal supports them, else empty strings.

    Cross-platform note: modern Windows 10+ terminals support ANSI but need it
    switched on. Older ones don't. If we can't enable it, we fall back to plain
    text (no raw escape codes printed) so the output stays readable everywhere.
    """
    if os.name == "nt":  # Windows
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        except Exception:
            return "", "", "", ""  # colors unsupported -> plain text
    # Only emit colors when writing to a real terminal, not a redirected file
    if not sys.stdout.isatty():
        return "", "", "", ""
    return "\033[92m", "\033[93m", "\033[91m", "\033[0m"


GREEN, YELLOW, RED, RESET = _enable_colors()
results = {"pass": 0, "warn": 0, "fail": 0}


def line(status, label, detail=""):
    color = {"PASS": GREEN, "WARN": YELLOW, "FAIL": RED}[status]
    results[{"PASS": "pass", "WARN": "warn", "FAIL": "fail"}[status]] += 1
    print(f"  [{color}{status}{RESET}] {label}" + (f" — {detail}" if detail else ""))


def check_python():
    v = sys.version_info
    if v >= (3, 10):
        line("PASS", "Python version", f"{v.major}.{v.minor}.{v.micro}")
    elif v >= (3, 9):
        line("WARN", "Python version", f"{v.major}.{v.minor} (3.10+ recommended)")
    else:
        line("FAIL", "Python version", f"{v.major}.{v.minor} (need 3.9+)")


def check_package(mod, label=None, required=True):
    label = label or mod
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "?")
        line("PASS", f"package: {label}", ver)
    except ImportError:
        line("FAIL" if required else "WARN", f"package: {label}", "not installed")


def check_data():
    pol = ROOT / "data" / "policies"
    fhir = ROOT / "data" / "fhir"
    n_pol = len(list(pol.glob("*.txt"))) if pol.exists() else 0
    n_fhir = len(list(fhir.glob("CASE-*.json"))) if fhir.exists() else 0
    if n_pol >= 1:
        line("PASS", "synthetic policies", f"{n_pol} found")
    else:
        line("FAIL", "synthetic policies", "none — run scripts/generate_policies.py")
    if n_fhir >= 1:
        line("PASS", "synthetic FHIR cases", f"{n_fhir} found")
    else:
        line("FAIL", "synthetic FHIR cases", "none — run scripts/generate_fhir.py")


def check_config_and_key():
    try:
        from pa_system.core.config import settings
    except Exception as e:
        line("FAIL", "config import", str(e))
        return
    line("PASS", "config loads", f"provider={settings.llm_provider}")

    if settings.llm_provider == "gemini":
        key = settings.gemini_api_key
        if key and key != "paste_your_gemini_key_here":
            line("PASS", "Gemini API key", "loaded from .env")
        else:
            line("WARN", "Gemini API key", "not set (fine until Phase 2 LLM calls)")
    elif settings.llm_provider == "openai":
        if settings.openai_api_key:
            line("PASS", "OpenAI API key", "loaded")
        else:
            line("WARN", "OpenAI API key", "not set")
    else:
        line("WARN", "LLM provider", "set to 'none' (rules-only mode)")


def main():
    print("\n=== Prior Authorization System — Environment Check ===\n")
    print(" Core:")
    check_python()
    check_data()
    check_config_and_key()
    print("\n Packages (install via: pip install -r requirements.txt):")
    check_package("sentence_transformers", "sentence-transformers")
    check_package("chromadb")
    check_package("google.generativeai", "google-generativeai", required=False)
    check_package("langgraph", required=False)
    check_package("fastapi", required=False)
    check_package("pydantic")

    print(f"\n Summary: {GREEN}{results['pass']} pass{RESET}, "
          f"{YELLOW}{results['warn']} warn{RESET}, "
          f"{RED}{results['fail']} fail{RESET}\n")

    if results["fail"] == 0:
        print(f" {GREEN}Ready to build.{RESET} "
              "WARN items are okay to fix later.\n")
        return 0
    else:
        print(f" {RED}Fix the FAIL items above before continuing.{RESET}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
