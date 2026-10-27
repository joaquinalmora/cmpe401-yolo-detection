"""One-time selective copy of already recorded development histories, no scoring."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
EXPECTED = {'640': 'feeebc9e583884314e6f261a8e3a5b696a372329e3655aa1548ff3f6d950a738',
            '320': 'd7b4f45f4174f6fb7f6d9fef2adfd447c21026c2aea575b43bd5af8bfed48bfa'}


def extract():
    if (OUTPUT/'history.json').exists() or (OUTPUT/'extraction.json').exists():
        raise ValueError('Preserve existing extraction; use a separately reviewed fresh destination')
    verification_path = ROOT/'reports/convergence-study-20261024/verification.json'
    verification_bytes = verification_path.read_bytes()
    verification = json.loads(verification_bytes)
    if verification['status'] != 'passed' or verification['model_calls'] != 0:
        raise ValueError('Original successful cached verification required')
    record = dict(scope='yolo-retained-horizon-v1', evidence='recorded',
                  study=dict(epochs=40, endpoints=[20,40], seed=401, validation_images=548,
                             final_candidate_changed=False, test_dev_accessed=False),
                  source_result_sha256=EXPECTED, runs={})
    for resolution in ['640', '320']:
        path = ROOT/'outputs/convergence-isolated-main-20261023'/resolution/'result.json'
        data = path.read_bytes()
        if (hashlib.sha256(data).hexdigest() != EXPECTED[resolution] or
            verification['evidence_sha256'][str(path)] != EXPECTED[resolution]):
            raise ValueError('Original result bytes differ from the retained public receipt')
        result = json.loads(data)
        if (result['status'] != 'complete' or result['completed_epochs'] != 40 or
            result['test_dev_accessed'] or result['synthetic_only']):
            raise ValueError('Complete recorded development histories required')
        epochs, validations = result['epoch_history'], result['validation_history']
        if [r['epoch'] for r in epochs] != list(range(1,41)) or [r['epoch'] for r in validations] != list(range(1,41)):
            raise ValueError('Complete ordered forty-epoch histories required')
        record['runs'][resolution] = [dict(epoch=train['epoch'],
            map50_95=val['full_precision_metrics']['metrics/mAP50-95(B)'],
            map50=val['full_precision_metrics']['metrics/mAP50(B)'],
            train={key:train['train_losses'][f'train/{key}_loss'] for key in ['box','cls','dfl']},
            validation={key:val['validation_losses'][f'{key}_loss'] for key in ['box','cls','dfl']})
            for train,val in zip(epochs,validations,strict=True)]
    raw=(json.dumps(record,indent=2,allow_nan=False)+'\n').encode()
    with (OUTPUT/'history.json').open('xb') as out: out.write(raw)
    receipt=dict(status='copied', rows=80, selected_fields=['epoch','map50_95','map50','train','validation'],
        original_verification_sha256=hashlib.sha256(verification_bytes).hexdigest(),
        source_result_sha256=EXPECTED,history_sha256=hashlib.sha256(raw).hexdigest(),
        extraction_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_calls=0,quality_scoring=False,raw_predictions_or_targets_opened=False,
        scope='Selective retained development log copy; original per-class AP arrays and artifact path tables omitted')
    with (OUTPUT/'extraction.json').open('x') as out:out.write(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':extract()
