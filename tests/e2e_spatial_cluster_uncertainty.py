"""Real-process cached-cluster E2E written before implementation.
Failures: macro averaging unequal supports, unpaired or deduplicated draws,
zero-denominator redrawing, row-order-dependent groups, mutated caches,
accidental model import/inference, or source changes after freeze.
"""
from datetime import datetime,timezone
from pathlib import Path
import json,subprocess
ROOT=Path(__file__).resolve().parents[1];runner=ROOT/'spatial_cluster_uncertainty.py'
assert runner.exists(),'Missing cached paired-prefix analysis'
out=ROOT/'outputs'/('spatial-cluster-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
r=subprocess.run([str(ROOT.parent/'time-series-benchmark/.venv/bin/python'),'-B',str(runner),'--qa','--output',str(out)],capture_output=True,text=True,timeout=90)
assert r.returncode==0,r.stdout+r.stderr
result=json.loads((out/'result.json').read_text());control=json.loads((out/'control.json').read_text())
assert result['status']==control['status']=='complete' and result['qa']
for key in ['unequal_support_pooled_totals','paired_duplicate_draws','undefined_support_no_redraw','row_order_invariant','seed_reproducible','changed_cache_rejected','duplicate_GT_preserved','no_model_imports']:
    assert result[key],key
assert control['limits']['cpu_threads']==2 and control['limits']['memory_bytes']==3000000000
(out/'e2e-receipt.json').write_text(json.dumps({'passed':True,'checks':result,'control_wall_seconds':control['wall_seconds']},indent=2)+'\n');print(out/'e2e-receipt.json')
