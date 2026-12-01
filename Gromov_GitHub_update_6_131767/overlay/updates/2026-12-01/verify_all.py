#!/usr/bin/env python3
"""Replay the new exact certificates and construction-limit certificates.

This does not repeat the multi-million-profile Elliott norm replay. Its complete
transcripts and instructions are supplied separately in source_replay/.
"""
from pathlib import Path
from fractions import Fraction
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

if not __debug__:
    raise SystemExit('Do not use python -O: mathematical assertions must remain enabled.')

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'enhancement'))


def run(relative):
    print('\nRUN', relative, flush=True)
    subprocess.run([sys.executable, str(ROOT/relative)], cwd=ROOT, check=True)


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT/relative)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', action='store_true', help='Use arbitrary-precision Python for every phase leaf; much slower.')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--extended', action='store_true', help='Also repeat the independent Gram and correlation-multiplier checks.')
    args = parser.parse_args()
    assert 1 <= args.workers <= 128
    start = time.time()
    import numpy as np
    table = np.load(ROOT/'elliott/weights96.npy', allow_pickle=False)
    text_table = np.loadtxt(ROOT/'elliott/weights96.txt', dtype=np.int64).reshape((96,96,96))
    assert np.array_equal(table, text_table)
    canonical_hash = hashlib.sha256(table.astype('<i8').tobytes()).hexdigest()
    assert canonical_hash == 'eee5b1b62d0b935ef7312d7ac1eef61bb2c43cce9a9f9c11a5dabb36391bf1c2'
    print('PASS: all 884736 published table entries, exact canonical hash.', flush=True)

    docs = {}
    for filename in ['midpoint_certificate.json','phase_certificate_7_q.json','refined_certificate.json']:
        doc = json.loads((ROOT/'enhancement'/filename).read_text())
        assert doc['n'] == 96 and doc['norm_denominator'] == 80331904
        assert doc['source_commit'] == '7125c395d135aa86b8dd447774d25e5e0c7c681e'
        row = [95]+list(range(95,0,-1))
        assert doc['source_profile'] == row
        expected = [int(table[j-i,row[i],row[j]]) for i in range(96) for j in range(i+1,96)]
        assert doc['weight_numerators'] == expected
        docs[filename] = doc
    print('PASS: all 4560 local coefficients in each new certificate match the source.', flush=True)
    run('elliott/audit_boundary_exact.py')

    from certify_midpoint import verify as midpoint_verify
    from certify_phase import verify as phase_verify
    from refine_slack import verify as slack_verify
    initial = midpoint_verify(docs['midpoint_certificate.json'])
    print('PASS: initial rational midpoint SDP.', flush=True)

    if not args.python:
        compiler = shutil.which(os.environ.get('CXX','g++'))
        if not compiler:
            raise SystemExit('A C++ compiler is needed for the fast exact replay. Install g++, or explicitly use --python.')
        subprocess.run([compiler,'-O3','-std=c++17','-fPIC','-shared','-fopenmp',
                        str(ROOT/'enhancement/phase_int128.cpp'),'-o',str(ROOT/'enhancement/phase_int128.so')],check=True)
        os.environ['PHASE_NATIVE'] = '1'
        os.environ['PHASE_INT128'] = '1'
        os.environ['PHASE_WORKERS'] = str(args.workers)
    else:
        os.environ.pop('PHASE_NATIVE',None)
        os.environ.pop('PHASE_INT128',None)

    phase = phase_verify(docs['phase_certificate_7_q.json'])
    assert phase['leaves'] == 6784 and phase['splits'] == 969 and phase['max_depth'] == 10
    refined = slack_verify(docs['refined_certificate.json'],docs['phase_certificate_7_q.json'],phase)
    flux_module = module('modified_flux','enhancement/check_modified_flux.py')
    flux = flux_module.check(docs['refined_certificate.json'])
    assert flux['passed_nonnegative']
    print('PASS: final refined column, exact norm <= 1, and absolute boundary action equals signed action.', flush=True)

    for filename in ['verify_full_column_upper.py','verify_midpoint_dual.py','verify_midpoint_ray.py','verify_limit_decimals.py','verify_dyadic_limits.py']:
        run('limit/'+filename)
    if args.extended:
        run('audit/verify_midpoint_gram.py')
        run('audit/certify_correlation_limit.py')
        run('audit/verify_midpoint_flux_halfgrid.py')

    # Produce rigorous decimal enclosures using rational bounds for pi.
    sys.path.insert(0,str(ROOT/'limit'))
    from verify_limit_decimals import atan_bounds, decimal_enclosure
    a,b = atan_bounds(5)
    c,d = atan_bounds(239)
    lo,hi = 16*a-4*d,16*b-4*c
    coeff = Fraction(refined['bound_pi_squared'])
    gain = Fraction(refined['gain_pi_squared'])
    source_record = json.loads((ROOT/'source_replay/replay_manifest.json').read_text())
    assert source_record['status'] == 'PASS'
    assert sum(item['total'] for item in source_record['counts'].values()) == 117538755
    for label, filename in {
        'coverage': 'prepare.log', 'baseline24': 'replay_ancestors24.log',
        'ancestor48': 'replay_ancestor48_cached.log', 'winner96': 'replay96_fresh.log',
        'table_identity': 'table_identity.log'
    }.items():
        assert hashlib.sha256((ROOT/'source_replay'/filename).read_bytes()).hexdigest() == source_record['transcript_sha256'][label]
    output = {
        'status': 'PASS',
        'scope': 'New lower-bound certificates, exact source-table identity and local construction upper bounds; full original norm replay is recorded separately.',
        'source_table_canonical_sha256': canonical_hash,
        'initial_midpoint': initial,
        'phase': phase,
        'refined': refined,
        'boundary_flux': flux,
        'bound_decimal_interval': decimal_enclosure(coeff*lo**2,coeff*hi**2),
        'gain_decimal_interval': decimal_enclosure(gain*lo**2,gain*hi**2),
        'dyadic_upper_limits': json.loads((ROOT/'limit/dyadic_upper_limits.json').read_text()),
        'independent_halfgrid_flux_passed': args.extended,
        'original_source_replay': {
            'status': source_record['status'],
            'total_profile_obligations': source_record['total_profile_checks_in_dependency_chain'],
            'manifest': 'source_replay/replay_manifest.json',
            'note': 'Recorded fresh full replay; verify_all itself checks the new certificates.'
        },
        'extended_checks': args.extended,
        'elapsed_seconds': time.time()-start
    }
    (ROOT/'verification_summary.json').write_text(json.dumps(output,indent=2)+'\n')
    print('\nALL REQUESTED NEW-CERTIFICATE CHECKS PASSED',flush=True)
    print('Area coefficient:',refined['bound_pi_squared'])
    print('Strict area enclosure:',output['bound_decimal_interval'])
    print('Strict improvement enclosure:',output['gain_decimal_interval'])


if __name__=='__main__':
    main()
