"""Verify the release, score a 48-byte prompt or train on short digit-labelled records."""
import argparse, hashlib, json, math, os, struct, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'Backprop/Engine'
FILES = json.loads((ROOT / 'weights.json').read_bytes())

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def verify():
    for name, desc in FILES.items():
        path = ROOT / name
        if not path.is_file() or path.stat().st_size != desc['bytes'] or sha(path) != desc['sha256']:
            raise SystemExit('Missing or changed weight file: ' + name)
    print('Verified',len(FILES),'files,',sum(row['bytes'] for row in FILES.values()),'bytes')

def record(prompt, answer=0):
    text = prompt.encode('utf8')
    if not 1 <= len(text) <= 48 or type(answer) is not int or not 0 <= answer < 10:
        raise ValueError('Expected 1 to 48 UTF-8 bytes and one integer from 0 through 9')
    return text.rjust(48,b' ') + bytes([48+answer])

def open_model():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    sys.path.insert(0,str(BASE))
    import engine
    engine.initialize(BASE)
    engine.dims(1, BASE/'miwi_404m_stage2.pt')
    engine.reset()
    return engine

def train(e,records,destination):
    # One pass, batch size 1. Same updates as the research engine.
    for i,r in enumerate(records,1):
        scores=e.execute(r,True)
        e.run('step',e.N,e.base,e.gr,2000000)
        e.sync()
        peak=max(scores)
        loss=peak-scores[r[-1]-48]+math.log(sum(math.exp(x-peak) for x in scores))
        print('step',i,'loss',round(loss,6),flush=True)
    if destination:
        header=struct.pack('<8sII32s',b'MIWIGBP1',0,e.N,bytes.fromhex(sha(BASE/'genesis.slots')))
        with destination.open('xb') as f:
            f.write(header)
            for i in range(0,e.N,4194304):
                f.write(e.download(e.base+4*i,min(4194304,e.N-i)*4))
        print(destination,sha(destination))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    a=p.add_subparsers(dest='action',required=True)
    a.add_parser('verify')
    a.add_parser('smoke')
    a.add_parser('score').add_argument('prompt')
    t=a.add_parser('train')
    t.add_argument('data',type=Path)
    t.add_argument('destination',type=Path)
    opt=p.parse_args()
    if opt.action=='verify':
        return verify()
    if opt.action=='train':
        if opt.destination.exists():p.error('Choose a new checkpoint name')
        rows=[record(**json.loads(s)) for s in opt.data.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        if not rows:p.error('Empty dataset')
        return train(open_model(),rows,opt.destination)
    r=record('2 + 3 =',5) if opt.action=='smoke' else record(opt.prompt)
    e=open_model()
    scores=e.execute(r,False)
    print('digit',max(range(10),key=scores.__getitem__),'logits',scores)
    if opt.action=='smoke':
        train(e,[r],None)
        after=e.execute(r,False)
        if scores==after:raise RuntimeError('No change in logits')
        print('Verified one in-memory update. No checkpoint saved.')

if __name__=='__main__':main()
