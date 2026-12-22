"""Small tensor checks for the loss mask. No GPU or training."""
import torch
from skip_opening import SkipOpening
m=SkipOpening(lambda batch:batch,99)
def batch(rows):
    labels=torch.tensor(rows)
    return dict(input_ids=labels.clamp_min(0),labels=labels)
a=[-100]*2+list(range(1,10))+[99,-100]
b=[-100]+list(range(1,9))+[99]+[-100]*3
v=batch([a,b])
ids=v['input_ids'].clone()
assert m(v)['labels'].tolist()==[[-100]*10+[9,99,-100],[-100]*9+[99]+[-100]*3]
assert torch.equal(v['input_ids'],ids)
for bad in ([1]*10+[99],[-100]+[1]*7+[99],[-100]+[1]*12,[-100]+[1]*10+[99,99]):
    try:
        m(batch([bad]))
    except ValueError:
        continue
    raise AssertionError('invalid labels accepted')
print('mask smoke tests passed')
