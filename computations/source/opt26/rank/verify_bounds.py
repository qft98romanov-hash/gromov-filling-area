"""Rebuild the two rational area bounds from the archives' integer certificates."""
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'bounds.json').read_text())
for folder in ['oriented','all_surfaces']:
    print(folder, flush=True)
    subprocess.run([sys.executable, 'verify.py', manifest[folder]['certificate']],
                   cwd=root / folder, check=True)
    if 'cap' in manifest[folder]:
        import importlib.util
        from fractions import Fraction
        spec = importlib.util.spec_from_file_location("capcheck", root / 'caps' / 'verify_cap.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        entry = manifest[folder]
        increment, coefficient = module.check(root / folder / entry['certificate'], root / 'caps' / entry['cap'])
        assert coefficient == Fraction(entry['area_over_pi_squared'])
        print("after the local correction", coefficient, "times pi²", flush=True)

    if folder == "all_surfaces":
        # Use a fresh Python process to avoid carrying the oriented modules.
        program = ("from pathlib import Path; from fractions import Fraction; "
                   "from rank_budget import evaluate; import sys; "
                   "assert evaluate(Path(sys.argv[1])) == Fraction(sys.argv[2])")
        subprocess.run([sys.executable, '-c', program, manifest[folder]['certificate'],
                        manifest[folder]['area_over_pi_squared']], cwd=root / folder, check=True)
