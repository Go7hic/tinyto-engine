#!/usr/bin/env python3
"""Fixed Gifsicle byte grid, judged by frozen tinygif; not a latency benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['gifsicle','judge','manifest','corpus-root','tinygif-cells','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    entries=json.loads(args.manifest.read_text())['files']
    tinygif_cells=json.loads(args.tinygif_cells.read_text())
    ours={(c['file'],c['target']):int(c['tinygif']['bytes']) for c in tinygif_cells}
    fallbacks=[dict(file=c['file'],target=c['target'],original_bytes=c['tinygif_original_bytes']) for c in tinygif_cells if c.get('tinygif_complete_quality') is False]
    targets=sorted({t for _,t in ours})
    assert all(isinstance(c.get('tinygif_complete_quality'),bool) for c in tinygif_cells), 'provide complete-frame qualification for tinygif first'
    expected={(e['file'],t) for e in entries for t in targets}
    assert len(tinygif_cells)==len(expected) and set(ours)==expected, 'missing or duplicate cells'
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    frozen={p.resolve():sha(p) for p in [args.gifsicle,args.judge,args.manifest,args.tinygif_cells,Path(__file__)]}
    env={k:v for k,v in os.environ.items() if not k.startswith(('TINYGIF_','TINYTO_GIF_'))}
    env['RAYON_NUM_THREADS']='8'
    version=subprocess.check_output([str(args.gifsicle.resolve()),'--version'],text=True).splitlines()[0]
    protocol=dict(gifsicle_version=version,binary_sha256=sha(args.gifsicle),judge_sha256=sha(args.judge),driver_sha256=sha(Path(__file__)),inputs={e['file']:e['sha256'] for e in entries},targets=targets,grid=dict(optimize='-O3',colors=['keep',64,96,128,256],lossiness=[0,80,200]),tinygif_cells_sha256=sha(args.tinygif_cells),tinygif_quality_fallbacks=fallbacks,scope='whole GIF bytes including source fallback; fixed grid, no timing claim; judge-all checks selected improvements',quality='same frozen judge-all command for every Gifsicle candidate; sampled target plus full-frame target-minus-ten and floors')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    cells=[];variants=[]
    for entry in entries:
        source=(args.corpus_root/entry['file']).resolve();assert sha(source)==entry['sha256']
        folder=out/entry['file'];folder.mkdir()
        best={t:(source.stat().st_size,'source','source',sha(source)) for t in targets}
        cache={}
        for color in ['keep',64,96,128,256]:
            for loss in [0,80,200]:
                candidate=folder/'candidate.gif'
                command=[str(args.gifsicle.resolve()),'-O3']
                if color!='keep':command.append(f'--colors={color}')
                command += [f'--lossy={loss}',str(source),'-o',str(candidate)]
                run=subprocess.run(command,capture_output=True,text=True)
                assert run.returncode==0,(source,run.stderr)
                payload=candidate.read_bytes();digest=hashlib.sha256(payload).hexdigest();size=len(payload)
                row=dict(file=entry['file'],colors=color,lossiness=loss,bytes=size,sha256=digest,assessments={})
                for target in targets:
                    if size>=best[target][0]:continue
                    key=(payload,target)
                    if key not in cache:
                        check=subprocess.run([str(args.judge.resolve()),'judge-all',str(target),str(source),str(candidate)],env=env,capture_output=True,text=True)
                        (folder/f'{digest}-t{target}.txt').write_text(check.stdout+check.stderr)
                        assert check.returncode in [0,2],check.stderr
                        cache[key]=check.returncode==0
                    passed=cache[key];row['assessments'][str(target)]=passed
                    if passed:
                        best[target]=(size,color,loss,digest)
                        shutil.copyfile(candidate,folder/f't{target}.gif')
                variants.append(row)
        (folder/'candidate.gif').unlink()
        for target in targets:
            size,color,loss,digest=best[target]
            if color=='source':shutil.copyfile(source,folder/f't{target}.gif')
            cells.append(dict(file=entry['file'],target=target,tinygif_bytes=ours[(entry['file'],target)],gifsicle_bytes=size,colors=color,lossiness=loss,gifsicle_sha256=digest))
        (out/'cells.json').write_text(json.dumps(cells,indent=2)+'\n')
        (out/'variants.json').write_text(json.dumps(variants,indent=2)+'\n')
        print(f'{len(cells)//len(targets)}/{len(entries)} {source.name}',flush=True)
    assert all(sha(p)==digest for p,digest in frozen.items())
    assert all(sha(args.corpus_root/e['file'])==e['sha256'] for e in entries)
    summary=dict(cells=len(cells),variants=len(variants),wins=sum(c['tinygif_bytes']<c['gifsicle_bytes'] for c in cells),ties=sum(c['tinygif_bytes']==c['gifsicle_bytes'] for c in cells),losses=[c for c in cells if c['tinygif_bytes']>c['gifsicle_bytes']],quality_subprocesses=sum(len(list((out/e['file']).glob('*.txt'))) for e in entries),scope=protocol['scope'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
