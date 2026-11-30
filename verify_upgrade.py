"""Verify packaging and recount saved predictions without refitting."""
import json
from collections import defaultdict
from build_upgrade import ROOT,OUT,sha,evidence,render

def main():
    seals=json.loads((ROOT/'experiments/error-budget-v2/original-file-seals.json').read_text())
    for r in seals['files']: assert sha((ROOT/r['path']).read_bytes())==r['sha256'],r['path']
    manifest=json.loads((OUT/'manifest.json').read_text())['files']
    files={str(p.relative_to(OUT)):sha(p.read_bytes()) for p in OUT.rglob('*') if p.is_file() and p!=OUT/'manifest.json'}
    assert files==manifest
    raw=(OUT/'evidence.json').read_bytes();data=json.loads(raw)
    assert data==evidence() and (OUT/'index.html').read_text()==render(raw)
    rows=data['rows'];assert len(rows)==1000 and len({r['id'] for r in rows})==1000
    groups=defaultdict(list)
    for r in rows: groups[r['group']].append(r)
    assert len(groups)==100 and all(len(rs)==10 and len({r['fold'] for r in rs})==1 for rs in groups.values())
    predictions=[json.loads(line) for line in (ROOT/'results/predictions.jsonl').read_text().splitlines()]
    by_id={r['id']:r for r in rows};assert len(predictions)==8000
    for p in predictions: assert by_id[p['id']]['predictions'][p['method']]==p['prediction'] and by_id[p['id']]['fold']==p['fold']
    primary=json.loads((ROOT/'results/primary.json').read_text())
    within={}
    for method in primary['metrics']:
        mae=sum(sum(abs(r['predictions'][method]-r['target']) for r in rs)/len(rs) for rs in groups.values())/100
        assert abs(mae-primary['metrics'][method]['prompt_weighted_mae'])<1e-12,(method,mae)
        within[method]=sum(abs(r['predictions'][method]-r['target'])<=.1 for r in rows)
    assert within['dispersion_ridge']==699 and within['uniform_ridge']==708 and within['count_ridge']==702
    assert sum(r['assumed_identical_edges']>0 for r in rows)==329
    original=json.loads((ROOT/'ui-src/original-site-manifest.json').read_text())['files']
    for path,digest in original.items(): assert sha((OUT/'original'/path).read_bytes())==digest
    print(f'PASS: {len(seals["files"])} seals, {len(files)+1} release files, 100 whole groups, 8000 saved predictions; tolerance counts {within}')
if __name__=='__main__': main()
