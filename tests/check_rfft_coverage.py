"""Check complete RFFT statement and branch coverage after combining MPI runs.

Run from the repository root: python tests/check_rfft_coverage.py coverage.json
"""

import ast
import json
from pathlib import Path
import sys


RFFT_MODULES = (
    'shift/cart/fft.py',
    'shift/cart/mpi_fft.py',
    'shift/cart/kgrid.py',
    'shift/cart/mpi_kgrid.py',
    'shift/cart/utils.py',
)


def rfft_functions():
    """Find real FFT functions and shared helpers in their defining modules."""
    for filename in RFFT_MODULES:
        for node in ast.parse(Path(filename).read_text()).body:
            if isinstance(node, ast.FunctionDef) and 'rfft' in node.name:
                yield filename, node


def check_coverage(report):
    """Return errors when statements or branch exits lack measured coverage."""
    errors = []
    if not report['meta'].get('branch_coverage'):
        return ['Branch coverage was not measured. Run coverage with --branch.']
    for filename, node in rfft_functions():
        data = report['files'].get(filename)
        if data is None:
            errors.append(f'{filename}: no coverage data')
            continue
        function_lines = range(node.lineno, node.end_lineno + 1)
        missing = [line for line in data['missing_lines'] if line in function_lines]
        branches = [arc for arc in data['missing_branches'] if arc[0] in function_lines]
        excluded = [line for line in data['excluded_lines'] if line in function_lines]
        if missing or branches or excluded:
            errors.append(f'{filename}:{node.name}: missing lines {missing}, '
                          f'branch exits {branches}, excluded lines {excluded}')
    return errors


def main():
    report = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else 'coverage.json').read_text())
    errors = check_coverage(report)
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print('All RFFT functions and shared helpers have 100% statement and branch coverage.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
