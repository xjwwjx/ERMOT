from pathlib import Path
import torch

root = Path('/home/xjw/statedump/temprmot_official_v2_smoke')
a = sorted((root / 'plain/raw').rglob('*.pt'))
b = sorted((root / 'hook/raw').rglob('*.pt'))
assert a and len(a) == len(b), (len(a), len(b))
for left, right in zip(a, b):
    assert left.relative_to(root / 'plain/raw') == right.relative_to(root / 'hook/raw')
    x = torch.load(left, weights_only=False)
    y = torch.load(right, weights_only=False)
    for k in x:
        assert torch.equal(x[k], y[k]) if torch.is_tensor(x[k]) else x[k] == y[k], (left, k)
states = sorted((root / 'hook/state').rglob('*.pt'))
assert states
for path in states:
    x = torch.load(path, weights_only=False)
    n = x['n']
    assert x['obj_idxes'].shape == (n,)
    assert n == len(torch.unique(x['obj_idxes']))
    for k in ['state_in','state_out','l1','l2','l3']:
        assert x[k].shape == (n,256) and torch.isfinite(x[k]).all(), (path,k,x[k].shape)
    assert torch.equal(x['l3'], x['state_out']), path
print('SMOKE_OK: raw predictions identical on %d frames; %d state frames valid; l3 equals state_out' % (len(a),len(states)))
