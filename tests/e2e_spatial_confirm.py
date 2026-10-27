"""Real paired-confirmation CLI: only the pilot-selected condition plus reference."""
from pathlib import Path
from datetime import datetime,timezone
import json,subprocess
ROOT=Path(__file__).resolve().parents[1];SCRIPT=ROOT/'spatial_confirm.py'
assert SCRIPT.exists(),'Missing selected-condition full-validation runner'
OUT=ROOT/'outputs'/('spatial-confirm-qa-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
cmd=[str(ROOT.parent/'time-series-benchmark/.venv/bin/python'),'-B',str(SCRIPT),'--qa','--output',str(OUT)]
r=subprocess.run(cmd,capture_output=True,text=True,timeout=180);assert r.returncode==0,r.stdout+r.stderr
cfg=json.loads((OUT/'config.json').read_text());result=json.loads((OUT/'result.json').read_text())
assert cfg['selected_from_pilot']=='full960' and cfg['pilot_verification_sha256']
assert result['status']=='complete' and not result['official_test_scored']
assert [c['name'] for c in result['cells']]==['full640','full960']
assert result['warmup_calls']==6 and result['measured_calls']==12
for c in result['cells']:
 cache=json.loads((OUT/(c['name']+'.json')).read_text());assert len(cache)==2
 assert len(list((OUT/'image-caches'/c['name']).glob('*.json')))==2
 assert all(r['calls']==1 and len(r['pipeline_repetitions_seconds'])==3 for r in cache)
 assert [r['image'] for r in cache]==[r['image'] for r in cfg['images']]
 assert all(r['threads']==2 and r['resolved_max_det']==902 for r in cache)
r=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert r.returncode!=0
(OUT/'e2e-receipt.json').write_text(json.dumps({'passed':True,'checks':['verified pilot selects only full960','paired reference and selected condition only','three timing repetitions','effective CPU2/cap902','frozen image identities','official test never scored','overwrite refused']},indent=2)+'\n');print(OUT/'e2e-receipt.json')
