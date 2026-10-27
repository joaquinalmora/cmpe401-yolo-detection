"""Post-hoc cache-only adaptive-resolution feasibility diagnostic. No detector imports."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def deny_models(event, args):
    if event == 'import' and args[0].split('.')[0] in {'torch', 'tensorflow', 'ultralytics'}:
        raise PermissionError('Model imports forbidden')
    if event == 'socket.connect':
        raise PermissionError('Network forbidden')


sys.addaudithook(deny_models)


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def overlap(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = area(a)+area(b)-intersection
    return intersection/union if union else 0


def match(row):
    used = set()
    fp = 0
    for score, cls, box in sorted(zip(row['scores'], row['classes'], row['boxes'], strict=True), key=lambda item: -item[0]):
        if score < .25:
            continue
        candidates = [(overlap(box, gt), i) for i, (gt, gc) in enumerate(zip(row['gt_boxes'], row['gt_classes'], strict=True)) if gc == cls and i not in used]
        best = max(candidates, default=(0, -1))
        if best[0] >= .5:
            used.add(best[1])
        else:
            fp += 1
    small = {i for i,b in enumerate(row['gt_boxes']) if area(b) < 1024}
    large = {i for i,b in enumerate(row['gt_boxes']) if area(b) >= 9216}
    return [len(small), len(large), len(used & small), len(used & large), fp]


def validate_row(row):
    for key in ['boxes', 'gt_boxes']:
        for box in row[key]:
            assert len(box) == 4 and all(math.isfinite(v) for v in box)
            assert box[2] >= box[0] and box[3] >= box[1]
    assert len(row['boxes']) == len(row['scores']) == len(row['classes'])
    assert len(row['gt_boxes']) == len(row['gt_classes'])
    assert all(math.isfinite(v) and 0 <= v <= 1 for v in row['scores'])
    assert all(isinstance(v, int) and v >= 0 for v in row['classes']+row['gt_classes'])
    assert len(row['pipeline_repetitions_seconds']) == 3
    assert all(math.isfinite(v) and v > 0 for v in row['pipeline_repetitions_seconds'])


def load(cache_root, synthetic):
    cfg = read(cache_root/'config.json')
    bindings = {str(cache_root/name): sha(cache_root/name) for name in ['config.json','full640.json','full960.json']}
    resolved_sources = {}
    for path, expected in cfg['source_sha256'].items():
        original = Path(path)
        if original.is_file() and sha(original) == expected:
            resolved = original
        else:
            receipt = cache_root/'source-snapshot.json'
            assert receipt.is_file() and read(receipt).get(path) == expected, f'No matching historical source receipt: {path}'
            snapshot_root = cache_root/'code-snapshot'
            candidates = [p for p in snapshot_root.rglob(original.name)
                          if p.is_file() and original.parts[-len(p.relative_to(snapshot_root).parts):] == p.relative_to(snapshot_root).parts
                          and sha(p) == expected]
            assert len(candidates) == 1, f'Historical source snapshot absent, ambiguous, or changed: {path}'
            resolved = candidates[0]
            bindings[str(receipt)] = sha(receipt)
        bindings[str(resolved)] = expected
        resolved_sources[path] = str(resolved)
    left, right = read(cache_root/'full640.json'), read(cache_root/'full960.json')
    a, b = {r['image']:r for r in left}, {r['image']:r for r in right}
    ids = {r['image']:r for r in cfg['images']}
    assert len(a) == len(left) == len(ids) == len(cfg['images']) and len(b) == len(right)
    assert a.keys() == b.keys() == ids.keys()
    if not synthetic:
        result, control = read(cache_root/'result.json'), read(cache_root/'control.json')
        assert result['status'] == control['status'] == 'complete' and not result['official_test_scored']
        assert control['config_sha256'] == sha(cache_root/'config.json')
        for cell in result['cells']:
            assert sha(cache_root/(cell['name']+'.json')) == cell['cache_sha256']
        bindings.update({str(cache_root/name):sha(cache_root/name) for name in ['result.json','control.json']})
        assert len(a) == 548 and len({r['group'] for r in a.values()}) == 76
    for name in sorted(a):
        x,y,identity = a[name],b[name],ids[name]
        validate_row(x);validate_row(y)
        assert x['gt_boxes'] == y['gt_boxes'] and x['gt_classes'] == y['gt_classes']
        assert x['width'] == y['width'] and x['height'] == y['height']
        assert x['group'] == y['group'] == identity['group'] == name.split('_',1)[0]
        digest = identity['image_sha256']
        assert len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
        label = Path(identity['label'])
        assert sha(label) == identity['label_sha256']
        bindings[str(label)] = identity['label_sha256']
        boxes, classes = [], []
        for line in label.read_text().splitlines():
            cls,cx,cy,w,h = map(float,line.split())
            classes.append(int(cls))
            box = [(cx-w/2)*x['width'], (cy-h/2)*x['height'], (cx+w/2)*x['width'], (cy+h/2)*x['height']]
            boxes.append([struct.unpack('f',struct.pack('f',v))[0] for v in box])
        assert classes == x['gt_classes'] and boxes == x['gt_boxes'], f'Original GT mismatch: {name}'
    return a,b,ids,bindings,resolved_sources


def summarize(counts):
    total = [sum(row[i] for row in counts) for i in range(5)]
    return dict(zip(['small_gt','large_gt','small_matched','large_matched','false_positives'],total)) | {'small_recall':total[2]/total[0] if total[0] else None, 'large_recall':total[3]/total[1] if total[1] else None,'FP_per_image':total[4]/len(counts)}


def analyze(cache_root, output, synthetic=False, stop_at=None):
    assert not output.exists(), 'Output must be fresh'
    a,b,identities,bindings,resolved_sources = load(cache_root, synthetic)
    names = sorted(a)
    ca,cb = {n:match(a[n]) for n in names},{n:match(b[n]) for n in names}
    base,full = summarize(list(ca.values())),summarize(list(cb.values()))
    if not synthetic:
        assert [base[k] for k in ['small_gt','large_gt','small_matched','large_matched','false_positives']] == [26586,1068,6199,886,7631]
        assert [full[k] for k in ['small_gt','large_gt','small_matched','large_matched','false_positives']] == [26586,1068,8478,867,9197]
    assert stop_at is None or time.time() < stop_at
    k = len(names)//4
    def tie(n):
        return hashlib.sha256(('cmpe401-route-v1|'+n).encode()).hexdigest(),n
    def score(n,low,high):
        return sum(area(box)<1024 and low<=s<high for box,s in zip(a[n]['boxes'],a[n]['scores'],strict=True))
    gain = full['small_matched']-base['small_matched']
    oracle = sorted((n for n in names if cb[n][2]>ca[n][2]),key=lambda n:(-(cb[n][2]-ca[n][2]),tie(n)))[:k]
    oracle_gain = sum(cb[n][2]-ca[n][2] for n in oracle)
    oracle_pass = gain>0 and oracle_gain/gain >= .7
    selections = {'oracle':oracle}
    if oracle_pass:
        selections.update(fixed=sorted(names,key=lambda n:(-score(n,.05,.25),tie(n)))[:k],high_confidence=sorted(names,key=lambda n:(-score(n,.25,math.inf),tie(n)))[:k])
    time640 = sum(sum(a[n]['pipeline_repetitions_seconds'])/3 for n in names)
    routes = {}
    gain = full['small_matched']-base['small_matched']
    for route, selected in selections.items():
        chosen = set(selected)
        stats = summarize([cb[n] if n in chosen else ca[n] for n in names])
        stats.update(selected=selected, retained_small_gain_fraction=(stats['small_matched']-base['small_matched'])/gain if gain>0 else None, estimated_additive_latency_ratio=1+sum(sum(b[n]['pipeline_repetitions_seconds'])/3 for n in selected)/time640)
        routes[route] = stats
    random_gain = k/len(names)*gain
    gates = {}
    if oracle_pass:
        fixed = routes['fixed']
        gates = {'retain_70_percent_gain':fixed['retained_small_gain_fraction']>=.7,
                 'beat_random_expected_small_recall_by_2pp':(fixed['small_matched']-base['small_matched']-random_gain)/base['small_gt']>=.02,
                 'large_recall_loss_at_most_1pp':base['large_recall'] is not None and fixed['large_recall']-base['large_recall']>=-.01,
                 'FP_increase_at_most_1_per_image':fixed['FP_per_image']-base['FP_per_image']<=1}
    branch = 'stopped_oracle' if not oracle_pass else ('promising_converted_only' if all(gates.values()) else 'stopped_fixed_rule')
    latency_ratio = sum(sum(b[n]['pipeline_repetitions_seconds'])/3 for n in names)/time640
    if not synthetic:
        assert abs(latency_ratio-1.9888766678)<1e-9
    result = {'branch_status':branch,'converted_gates':gates,'random_expectation':{'small_gain':random_gain,'small_recall_gain':random_gain/base['small_gt'] if base['small_gt'] else None,'definition':'exact expectation under uniformly random exact-K subset; no random AP or CI'},'full960_cached_latency_ratio':latency_ratio,'status' :'complete','synthetic':synthetic,'images':len(names),'extra960_calls':k,'baseline':base,'full960':full,'routes':routes,'tie_rule':"SHA256('cmpe401-route-v1|'+filename)",'oracle_is_unimplementable_label_informed_bound':True,'official_ignore_semantics_verified':False,'complete_pipeline_timing_verified':False,'advance':False,'model_inference_calls':0,'model_imports':False,'input_sha256':bindings,'historical_source_resolution':resolved_sources,'source_sha256':{str(Path(__file__).resolve()):sha(__file__)},'limitations':'Exposed validation, converted-label diagnostic only; scores are not calibrated uncertainty; additive cached timing excludes routing overhead. Existing filename prefixes are unverified scene proxies. No final evaluation or training.'}
    output.mkdir(parents=True)
    (output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--synthetic',action='store_true')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--stop-at',type=float)
    args = parser.parse_args()
    if args.worker:
        cfg = read(args.output/'config.json')
        for path,expected in (cfg['source_sha256'] | cfg['input_sha256']).items():
            assert sha(path) == expected
        # Supervisor owns its output directory; analysis artifacts are a fresh child.
        result = analyze(Path(cfg['cache_root']),args.output/'analysis',cfg.get('synthetic',False),args.stop_at)
        (args.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    else:
        assert args.cache_root is not None
        analyze(args.cache_root.resolve(),args.output.resolve(),args.synthetic,args.stop_at)

if __name__ == '__main__':
    main()
