def verify(trainer):
    import json, hashlib, torch, trl, transformers
    from pathlib import Path
    from src.data import load_split
    ds = trainer.train_dataset
    ids = load_split()['train']
    assert len(ds) == len(ids) == 6973
    base = trainer.data_collator.collate
    tok = trainer.processing_class
    digest = hashlib.sha256()
    n = total = 0
    shortest = 1024
    for idx, row in zip(ids, ds, strict=True):
        a = base([row]); b = trainer.data_collator([row])
        assert a.keys() == b.keys() and 'shift_labels' not in a
        assert all(torch.equal(a[k],b[k]) for k in a if k!='labels')
        before = a['labels'][0]; after = b['labels'][0]
        positions = torch.where(before!=-100)[0]
        assert torch.equal(torch.where(before!=after)[0],positions[:8])
        assert torch.all(after[positions[:8]]==-100)
        tail = after[after!=-100].tolist()
        assert 'The final answer is '+chr(92)+'boxed{' in tok.decode(tail)
        shortest=min(shortest,len(tail)); total+=len(tail); n+=1
        digest.update((json.dumps([idx,b['input_ids'][0].tolist(),after.tolist()],separators=(',',':'))+'\n').encode())
    report=dict(n=n,masked=n*8,retained=total,shortest=shortest,sha256=digest.hexdigest(),trl=trl.__version__,transformers=transformers.__version__)
    Path('logs').mkdir(exist_ok=True)
    Path('logs/labels23.json').write_text(json.dumps(report,indent=2))
    print('REAL COLLATOR 23',report,flush=True)
