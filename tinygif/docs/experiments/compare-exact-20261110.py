import argparse,csv,hashlib,json,os,resource,statistics,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True);p.add_argument('--validator',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cpu():
 r=resource.getrusage(resource.RUSAGE_CHILDREN);return r.ru_utime+r.ru_stime
bins={s:getattr(a,s).resolve() for s in ['before','after']};validator=a.validator.resolve();files=json.loads(a.manifest.read_text())['files'];inputs=[(e['file'],(a.corpus/e['file']).resolve(),e['sha256']) for e in files];hashes={s:sha(b) for s,b in bins.items()};vh=sha(validator);harness=sha(Path(__file__))
def freeze():
 assert all(sha(bins[s])==v for s,v in hashes.items());assert sha(validator)==vh;assert sha(Path(__file__))==harness;assert all(sha(p)==h for _,p,h in inputs)
freeze();a.output.mkdir(parents=True,exist_ok=False);out=a.output.resolve();protocol=dict(rounds=3,inputs={n:h for n,_,h in inputs},binaries=hashes,validator=vh,harness=harness,scope='Exact: engine milliseconds, whole process wall and CPU, no engine CPU available',gates='no growth, >=1% byte gain in one cell, process wall ratio <=1.30, exact pixels and playback required')
(out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');rows=[]
env={k:v for k,v in os.environ.items() if not k.startswith(('TINYGIF_','TINYTO_GIF_'))};env['RAYON_NUM_THREADS']='8';seen={}
for round in range(3):
 for i,(name,path,_) in enumerate(inputs):
  for side in (['before','after'] if (round+i)%2==0 else ['after','before']):
   dest=out/f'r{round+1}-input{i}-{side}';dest.mkdir();row=dict(file=name,round=round+1,side=side,error='');startcpu=cpu();start=time.perf_counter()
   try:
    q=subprocess.run([str(bins[side]),str(path)],env=dict(env,TINYGIF_OUT_DIR=str(dest)),text=True,capture_output=True,timeout=120);row.update(process_wall_ms=(time.perf_counter()-start)*1000,process_cpu_ms=(cpu()-startcpu)*1000);(dest/'stdout.txt').write_text(q.stdout);(dest/'stderr.txt').write_text(q.stderr);assert q.returncode==0,q.stderr
    result=dest/name;payload=result.read_bytes();row.update(bytes=len(payload),sha256=sha(result),engine_wall_ms=int(q.stdout.splitlines()[-1].split()[-2]));key=(name,row['sha256']);prior=seen.get(key)
    if prior and prior[0].read_bytes()==payload:detail='Reused exact bytes from '+str(prior[0])+'\n'+prior[1]
    else:
     v=subprocess.run([str(validator),'judge-all','100',str(path),str(result)],env=env,text=True,capture_output=True,timeout=120);detail=v.stdout+v.stderr;(dest/'quality.txt').write_text(detail);assert v.returncode==0,'complete-frame validation failed';seen[key]=(result,detail)
    (dest/'quality.txt').write_text(detail)
   except Exception as e:row['error']=str(e)
   rows.append(row);(out/'rows.json').write_text(json.dumps(rows,indent=2)+'\n')
 freeze();print('round',round+1,flush=True)
cells=[]
for name,_,_ in inputs:
 c={'file':name}
 for side in bins:
  group=[r for r in rows if r['file']==name and r['side']==side and not r['error']]
  if len(group)!=3:break
  assert len({r['sha256'] for r in group})==1
  c[side]={k:statistics.median(r[k] for r in group) for k in ['bytes','engine_wall_ms','process_wall_ms','process_cpu_ms']};c[side]['sha256']=group[0]['sha256']
 if len(c)==3:cells.append(c)
def ratio(k):
 d=sum(c['before'][k] for c in cells);return sum(c['after'][k] for c in cells)/d if d else None
summary=dict(cells=len(cells),pairs=len(rows)//2,wins=sum(c['after']['bytes']<c['before']['bytes'] for c in cells),ties=sum(c['after']['bytes']==c['before']['bytes'] for c in cells),losses=sum(c['after']['bytes']>c['before']['bytes'] for c in cells),errors=[r for r in rows if r['error']],engine_wall_ratio=ratio('engine_wall_ms'),process_wall_ratio=ratio('process_wall_ms'),process_cpu_ratio=ratio('process_cpu_ms'),engine_cpu_ratio=None)
summary['admitted']=not summary['errors'] and not summary['losses'] and any(c['after']['bytes']<=.99*c['before']['bytes'] for c in cells) and summary['process_wall_ratio']<=1.3
(out/'cells.json').write_text(json.dumps(cells,indent=2)+'\n');(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
raise SystemExit(0 if summary['admitted'] else 1)
