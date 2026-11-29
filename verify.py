"""Verify the core filling-area certificate and the refined boundary weights."""
from fractions import Fraction
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROOF = ROOT / "proof"
REFINEMENT = ROOT / "refinement"


def main():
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


if __name__ == "__main__":
    main()
