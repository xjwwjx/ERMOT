"""GT-grounded endpoint tracking and conditional state identity retrieval.

All denominators for the primary score are GT pairs, including missed objects.
State retrieval uses the same anchors and candidate GT IDs for all four models.
This is a descriptive diagnostic, not a replacement for HOTA/AssA.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

MODELS = ['temprmot', 'ermot', 'qimsa', 'ablA']
DTS = [1, 2, 4, 8, 16]
THRESHOLDS = [0.3, 0.5, 0.7]
BASE = Path('/home/xjw/statedump')


def cell_root(seq, model):
    if model == 'temprmot':
        return BASE / 'temprmot_official_v2' / ('seq' + seq) / model
    if seq == '0005':
        return BASE / 'subset_0005' / ('ablA_nooms' if model == 'ablA' else model)
    return BASE / ('seq' + seq) / model


def expression_dir(root, kind, seq, expr):
    found = list((root / kind).glob('results_epoch*/' + seq + '/' + expr))
    assert len(found) == 1, (root, kind, seq, expr, found)
    return found[0]


def read_mot(path):
    frames = defaultdict(dict)
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            values = [float(x.strip()) for x in line.split(',')]
            fr, identity = int(values[0]), int(values[1])
            assert identity not in frames[fr], (path, fr, identity)
            x,y,w,h = values[2:6]
            assert w >= 0 and h >= 0
            frames[fr][identity] = np.array([x,y,x+w,y+h], dtype=np.float64)
    return dict(frames)


def match(gt, pred, threshold):
    """Maximum valid cardinality, then maximum IoU; one-to-one matching."""
    if not gt or not pred:
        return {}
    gids, pids = sorted(gt), sorted(pred)
    a = np.stack([gt[k] for k in gids])
    b = np.stack([pred[k] for k in pids])
    wh = np.maximum(0, np.minimum(a[:,None,2:], b[None,:,2:]) - np.maximum(a[:,None,:2], b[None,:,:2]))
    inter = wh.prod(-1)
    union = ((a[:,2:] - a[:,:2]).prod(-1)[:,None]
             + (b[:,2:] - b[:,:2]).prod(-1)[None,:] - inter)
    iou = inter / np.maximum(union, 1e-12)
    valid = iou >= threshold
    # Bonus larger than any possible sum of IoUs preserves match cardinality.
    bonus = min(len(gids), len(pids)) + 1
    rows, cols = linear_sum_assignment(-(valid * (bonus + iou)))
    return {gids[i]: (pids[j], float(iou[i,j])) for i,j in zip(rows,cols) if valid[i,j]}


def gt_equal(a, b):
    assert a.keys() == b.keys(), 'GT frame sets differ'
    for fr in a:
        assert a[fr].keys() == b[fr].keys(), 'GT ID sets differ'
        for identity in a[fr]:
            assert np.allclose(a[fr][identity], b[fr][identity], atol=1e-4), 'GT boxes differ'


def state_map(path, matched):
    """Join by persistent track ID, never by row order or feature similarity."""
    if not path.exists():
        return {}, len(matched)
    data = torch.load(path, map_location='cpu', weights_only=False)
    assert int(data['frame']) == int(path.stem)
    ids = data['obj_idxes'].reshape(-1).numpy().astype(int)
    states = data['state_out'].float().numpy()
    assert states.shape == (len(ids), 256)
    assert len(set(ids)) == len(ids) and np.isfinite(states).all()
    lookup = {identity: i for i,identity in enumerate(ids.tolist())}
    out = {}
    for gid, (pid, _) in matched.items():
        # inference format_output writes obj_idxes + 1 into predict.txt.
        state_id = pid - 1
        if state_id in lookup:
            vector = states[lookup[state_id]]
            norm = np.linalg.norm(vector)
            assert norm > 0
            out[gid] = vector / norm
    return out, len(matched) - len(out)


def analyze_expression(item):
    torch.set_num_threads(1)
    seq, expr, use_states = item
    paths, gts, predictions = {}, {}, {}
    for model in MODELS:
        cell = cell_root(seq, model)
        out = expression_dir(cell, 'out', seq, expr)
        gts[model] = read_mot(out / 'gt.txt')
        predictions[model] = read_mot(out / 'predict.txt')
        if use_states:
            paths[model] = expression_dir(cell, 'state', seq, expr)
    gt = gts['ermot']
    for model in MODELS:
        gt_equal(gt, gts[model])
    frames = sorted(gt)
    pairs = {dt: [(fr,fr+dt, sorted(set(gt[fr]) & set(gt[fr+dt])))
                  for fr in frames if fr+dt in gt] for dt in DTS}
    total_gt = sum(len(v) for v in gt.values())
    result = {'seq': seq, 'expression': expr, 'gt_detections': total_gt,
              'models': {}, 'retrieval': {}, 'join': {}}
    primary_matches = {}
    for model in MODELS:
        result['models'][model] = {}
        for threshold in THRESHOLDS:
            matched = {fr: match(gt[fr], predictions[model].get(fr, {}), threshold) for fr in frames}
            if threshold == 0.5:
                primary_matches[model] = matched
            metrics = {'matched_detections': sum(len(v) for v in matched.values()),
                       'pred_detections': sum(len(v) for v in predictions[model].values()),
                       'iou_sum': sum(x[1] for v in matched.values() for x in v.values()),
                       'pairs': {}}
            for dt in DTS:
                denominator = both = correct = 0
                for left, right, identities in pairs[dt]:
                    denominator += len(identities)
                    for gid in identities:
                        if gid in matched[left] and gid in matched[right]:
                            both += 1
                            correct += matched[left][gid][0] == matched[right][gid][0]
                metrics['pairs'][str(dt)] = {'gt_pairs': denominator,
                                           'both_localized': both, 'correct_id_pairs': int(correct)}
            result['models'][model][str(threshold)] = metrics
    if not use_states:
        return result

    # Read state files only on GT-relevant frames. New tracks may have no pre-update ID.
    states = {model: {} for model in MODELS}
    for model in MODELS:
        joined = missing = 0
        for fr in frames:
            if not primary_matches[model][fr]:
                states[model][fr] = {}
                continue
            mapping, absent = state_map(paths[model] / ('%06d.pt' % fr), primary_matches[model][fr])
            states[model][fr] = mapping
            joined += len(mapping)
            missing += absent
        result['join'][model] = {'joined': joined, 'matched_without_state': missing}
    common = {fr: set.intersection(*(set(states[m][fr]) for m in MODELS)) for fr in frames}
    for dt in DTS:
        counts = {m: {'correct': 0, 'same_distance_sum': 0.,
                      'negative_distance_sum': 0., 'margin_sum': 0.} for m in MODELS}
        anchors = 0
        chance_sum = 0.
        candidate_sum = 0
        eligible_gt_pairs = sum(len(ids) for _,_,ids in pairs[dt])
        for left, right, identities in pairs[dt]:
            candidates = sorted(common[right])
            if len(candidates) < 2:
                continue
            eligible = sorted(set(identities) & common[left] & common[right])
            if not eligible:
                continue
            anchors += len(eligible)
            chance_sum += len(eligible) / len(candidates)
            candidate_sum += len(eligible) * len(candidates)
            for model in MODELS:
                query = np.stack([states[model][left][gid] for gid in eligible])
                target = np.stack([states[model][right][gid] for gid in candidates])
                scores = np.clip(query @ target.T, -1., 1.)
                truth = np.array([candidates.index(gid) for gid in eligible])
                correct_score = scores[np.arange(len(eligible)), truth]
                negative = scores.copy()
                negative[np.arange(len(eligible)), truth] = -np.inf
                hardest_negative = negative.max(1)
                # Ties count as failures rather than favoring sorted GT IDs.
                counts[model]['correct'] += int((correct_score > hardest_negative + 1e-7).sum())
                counts[model]['same_distance_sum'] += float((1-correct_score).sum())
                counts[model]['negative_distance_sum'] += float((1-hardest_negative).sum())
                counts[model]['margin_sum'] += float((correct_score-hardest_negative).sum())
        result['retrieval'][str(dt)] = {'anchors': anchors, 'eligible_gt_pairs': eligible_gt_pairs,
                                      'candidate_count_sum': candidate_sum, 'chance_sum': chance_sum,
                                      'models': counts}
    return result


def summarize(records):
    out = {}
    for seq in ['0005','0011','0013','0019','all']:
        selected = records if seq == 'all' else [r for r in records if r['seq'] == seq]
        if not selected:
            continue
        group = {'expressions': len(selected), 'models': {}, 'retrieval': {}, 'join': {}}
        total_gt = sum(r['gt_detections'] for r in selected)
        group['gt_detections'] = total_gt
        for model in MODELS:
            group['models'][model] = {}
            for threshold in THRESHOLDS:
                values = [r['models'][model][str(threshold)] for r in selected]
                matched = sum(v['matched_detections'] for v in values)
                pred = sum(v['pred_detections'] for v in values)
                metrics = {'gt_matched_fraction': matched / total_gt if total_gt else None,
                           'prediction_matched_fraction': matched / pred if pred else None,
                           'matched_mean_iou': sum(v['iou_sum'] for v in values) / matched if matched else None,
                           'pairs': {}}
                for dt in DTS:
                    counts = {key: sum(v['pairs'][str(dt)][key] for v in values)
                              for key in ['gt_pairs','both_localized','correct_id_pairs']}
                    n, b, c = (counts[key] for key in ['gt_pairs','both_localized','correct_id_pairs'])
                    macro = [v['pairs'][str(dt)]['correct_id_pairs'] / v['pairs'][str(dt)]['gt_pairs']
                             for v in values if v['pairs'][str(dt)]['gt_pairs']]
                    counts.update(success_rate=c/n if n else None,
                                  both_localized_rate=b/n if n else None,
                                  conditional_id_retention=c/b if b else None,
                                  expression_macro_success=float(np.mean(macro)) if macro else None)
                    metrics['pairs'][str(dt)] = counts
                group['models'][model][str(threshold)] = metrics
        if selected[0]['retrieval']:
            for dt in DTS:
                values = [r['retrieval'][str(dt)] for r in selected]
                n = sum(v['anchors'] for v in values)
                den = sum(v['eligible_gt_pairs'] for v in values)
                group['retrieval'][str(dt)] = {
                    'anchors': n, 'eligible_gt_pairs': den, 'common_support_fraction': n/den if den else None,
                    'chance_accuracy': sum(v['chance_sum'] for v in values)/n if n else None,
                    'mean_candidates': sum(v['candidate_count_sum'] for v in values)/n if n else None,
                    'models': {}}
                for model in MODELS:
                    sums = {k: sum(v['models'][model][k] for v in values)
                            for k in ['correct','same_distance_sum','negative_distance_sum','margin_sum']}
                    group['retrieval'][str(dt)]['models'][model] = {
                        'correct': sums['correct'], 'accuracy': sums['correct']/n if n else None,
                        'same_gt_drift': sums['same_distance_sum']/n if n else None,
                        'nearest_other_gt_distance': sums['negative_distance_sum']/n if n else None,
                        'identity_margin': sums['margin_sum']/n if n else None}
            for model in MODELS:
                joined = sum(r['join'][model]['joined'] for r in selected)
                missing = sum(r['join'][model]['matched_without_state'] for r in selected)
                group['join'][model] = {'joined': joined, 'matched_without_state': missing,
                                       'coverage': joined/(joined+missing) if joined+missing else None}
        out[seq] = group
    return out


def self_test():
    a = {1: np.array([0.,0.,10.,10.]), 2: np.array([20.,0.,30.,10.])}
    b = {10: a[1].copy(), 20: a[2].copy()}
    assert match(a,b,0.5) == {1:(10,1.),2:(20,1.)}
    assert match(a,{},0.5) == {}
    # A switched predicted identity is localized but fails endpoint ID retention.
    left, right = match(a,b,0.5), match(a,{20:a[1],10:a[2]},0.5)
    assert all(left[k][0] != right[k][0] for k in a)
    assert len(match(a,{10:a[1]},0.5)) == 1
    assert len(match(a,{10:np.array([100.,100.,110.,110.])},0.5)) == 0
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / '000001.pt'
        torch.save({'frame':1,'obj_idxes':torch.tensor([0]),'state_out':torch.ones(1,256)},path)
        joined, missing = state_map(path,{123:(1,1.0),456:(2,1.0)})
        assert set(joined) == {123} and missing == 1
        assert np.isclose(np.linalg.norm(joined[123]),1.)
    print('SELF_TEST_OK', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit-per-seq', type=int, default=0)
    parser.add_argument('--no-states', action='store_true')
    args = parser.parse_args()
    self_test()
    canonical = Path('/home/xjw/TempRMOT/datasets/data_path/seqmap-v2.txt').read_text().splitlines()
    items = []
    seen = set()
    counts = defaultdict(int)
    for line in canonical:
        if '+' not in line:
            continue
        seq,expr = line.strip().split('+',1)
        assert (seq,expr) not in seen, 'Duplicate canonical expression'
        seen.add((seq,expr))
        if args.limit_per_seq and counts[seq] >= args.limit_per_seq:
            continue
        items.append((seq,expr,not args.no_states))
        counts[seq] += 1
    print('CANONICAL', dict(counts), 'total=',len(items), flush=True)
    started = time.time()
    records = []
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(pool.map(analyze_expression, items),1):
            records.append(result)
            if i % 20 == 0 or i == len(items):
                print('PROGRESS %d/%d elapsed=%.1fs' % (i,len(items),time.time()-started), flush=True)
                payload = {'protocol': {'class_threshold':0.7,'reference_threshold':0.5,
                           'area_threshold_px2':100,'primary_iou':0.5,'iou_thresholds':THRESHOLDS,
                           'frame_gaps':DTS,'matching':'max_valid_cardinality_then_iou',
                           'source':'existing predict.txt, gt.txt and state_out',
                           'prediction_to_state_id':'predict.txt ID minus 1 equals obj_idxes',
                           'retrieval':'common GT anchors/candidates across all four methods; >=2 candidates; ties fail',
                           'canonical_seqmap':str(Path('/home/xjw/TempRMOT/datasets/data_path/seqmap-v2.txt')),
                           'notes':['Endpoint metric does not require uninterrupted correctness between endpoints.',
                                    'Retrieval is conditional on successful localization and state availability.',
                                    'Repeated expressions share video frames; counts are not independent observations.',
                                    'Official baseline and local variants have different training configurations.']},
                           'complete':i==len(items),'summary':summarize(records),'expressions':records}
                temp = output.with_suffix('.tmp')
                temp.write_text(json.dumps(payload, indent=1))
                os.replace(temp,output)
    print('GT_IDENTITY_ALL_DONE elapsed=%.1fs' % (time.time()-started), flush=True)


if __name__ == '__main__':
    main()
