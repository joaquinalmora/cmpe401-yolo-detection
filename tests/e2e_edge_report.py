"""Process E2E for the edge-deployment reporter, written before the reporter.

Runs on the runner QA's actual results files (public weights, synthetic images).
Ways it could fail: a failed, capped or unattempted row disappears from the table;
resource classes or faithfulness labels are dropped; the figure plots rows without
measurements; any "recommended" wording appears; outputs are overwritten.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
QA = ROOT / 'outputs/edge-benchmark-QA-20261027'


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    checks = []

    def invoke(name, *args, success=True):
        proc = subprocess.run([sys.executable, '-B', str(ROOT / 'report_edge_deployment.py'), *map(str, args)],
                              capture_output=True, text=True, timeout=300)
        (output / (name + '.log')).write_text(proc.stdout + proc.stderr)
        assert (proc.returncode == 0) == success, proc.stdout + proc.stderr
        return proc

    invoke('complete', '--results', QA / 'run/results.json', '--output', output / 'complete')
    summary = (output / 'complete/summary.md').read_text()
    for configuration in ['T32', 'T32-mt', 'O32', 'C16-cpu', 'C16-ne', 'C8-ne']:
        assert '| %s |' % configuration in summary, configuration
    assert '2-thread CPU' in summary and 'accelerator-assisted' in summary and 'faithful' in summary
    assert 'recommend' not in summary.lower()
    from PIL import Image
    width, height = Image.open(output / 'complete/pareto.png').size
    assert width >= 900 and height >= 500
    rows = json.loads((output / 'complete/rows.json').read_text())
    assert len(rows) == 6 and all(r['plotted'] for r in rows)
    checks.append('table lists every configuration with resource class and faithfulness; figure written; no recommendation wording')

    invoke('partial', '--results', QA / 'run-time/results.json', '--output', output / 'partial')
    partial = (output / 'partial/summary.md').read_text()
    assert 'timeout' in partial and 'gross_cap' in partial and 'unattempted' in partial
    rows = json.loads((output / 'partial/rows.json').read_text())
    assert len(rows) == 6 and not any(r['plotted'] for r in rows)
    checks.append('failed, capped and unattempted rows stay in the table and are never plotted')

    invoke('deny-overwrite', '--results', QA / 'run/results.json', '--output', output / 'complete', success=False)
    checks.append('existing report output is never overwritten')
    receipt = dict(status='passed', checks=checks, inputs='runner QA results (public weights, synthetic images)')
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output.resolve()), indent=2))
