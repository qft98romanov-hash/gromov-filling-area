"""Check that every limit certificate refers to the packaged base matrix.

All paths are relative to this file, so verification is independent of the
working directory. The original proof of the base 96-pair table is separate.
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
SOURCE_PATH = ROOT.parent / 'enhancement' / 'midpoint_certificate.json'

def check_source(certificate, require_column=False):
    if not __debug__:
        raise RuntimeError('Run the verifiers without -O: assertions are required.')
    source = json.loads(SOURCE_PATH.read_text(encoding='utf-8'))
    assert source['n'] == certificate['n'] == 96
    assert source['norm_denominator'] == certificate['norm_denominator'] == 80331904
    assert source['weight_numerators'] == certificate['weight_numerators']
    if require_column:
        assert source['Q'] == certificate['Q']
        assert source['c'] == certificate['c']
    return source
