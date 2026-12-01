"""Verify the current filling-area bound; --legacy replays the 30 November bound."""
import argparse
from fractions import Fraction
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROOF = ROOT / "proof"
REFINEMENT = ROOT / "refinement"


def verify_legacy():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    subprocess.run([sys.executable, str(PROOF / "verify_all.py")], cwd=PROOF, check=True)
    sys.path.insert(0, str(PROOF))
    from pi_bounds import pi_bounds
    from verify_branch import verify

    old = json.loads((PROOF / "results.json").read_text())
    new = json.loads((REFINEMENT / "results.json").read_text())
    leaves, sigma, rho = verify(PROOF / "bulk-L2.json", REFINEMENT / "boundary.json")
    assert leaves == new["sectors"] == 344
    assert sigma == Fraction(new["sigma"])
    assert rho == Fraction(new["lower"]) == Fraction(old["base"]) + sigma / 112
    assert rho - Fraction(old["lower"]) == Fraction(new["increment"]) > 0
    pi_low, pi_high = pi_bounds()
    gain = rho - Fraction(old["tang_theorem_1_1"])
    assert Fraction("6.10089340605225602") < rho * pi_low**2
    assert rho * pi_high**2 < Fraction("6.10089340605225603")
    assert Fraction("0.03518061634821880") < gain * pi_low**2
    assert gain * pi_high**2 < Fraction("0.03518061634821881")
    print(f"Verified refined area coefficient: {rho} times pi^2 ({leaves} phase leaves).")


def main():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true", help="Replay the previous 6.100893406052256 bound.")
    parser.add_argument("--python", action="store_true", help="Use Python arbitrary-precision phase arithmetic instead of the C++ backend; NumPy is still required.")
    parser.add_argument("--extended", action="store_true", help="Also run the independent Gram and correlation checks for the current certificate.")
    parser.add_argument("--workers", type=int, default=2, help="C++ phase-checker workers (default: 2).")
    args = parser.parse_args()
    if args.legacy:
        if args.python or args.extended or args.workers != 2:
            parser.error("--legacy runs the historical checker without current-certificate options.")
        verify_legacy()
        return
    if not 1 <= args.workers <= 128:
        parser.error("--workers must be between 1 and 128.")
    command = [sys.executable, str(ROOT / "updates" / "2026-12-01" / "verify_all.py"),
               "--workers", str(args.workers)]
    if args.python:
        command.append("--python")
    if args.extended:
        command.append("--extended")
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
