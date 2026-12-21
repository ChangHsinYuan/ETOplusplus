from e4_stats import *
p=Path('free')
def main():
  out={}
  for name in ['official','ncc','subpixel']:
    data=read(sorted(p.glob(name+'*.csv')))
    if name=='official':
        out[name]={k:{'auc':[float(auc(x[:,0],t)) for t in [5,10,20]],'vs_direct':compare(x,data['direct'])} for k,x in data.items()}
    else:
        base=np.stack([data[f'base{i}'] for i in [31,32,33]])
        ncc=np.stack([data[f'{name}{i}'] for i in [31,32,33]])
        out[name]={'base':summarise(base),'ncc':summarise(ncc),'paired':compare(ncc,base)}
  log=p/'bench.log'
  if log.exists():
    rows=[json.loads(l) for l in log.read_text().splitlines() if l.startswith('{')]
    if len(rows)==39:
      out['latency']={k:{'ms':float(np.median([250*r['sec'] for r in rows if r['method']==k and r['batch']])),
                         'windows':float(sum(r['windows'] for r in rows if r['method']==k)/sum(r['roots'] for r in rows if r['method']==k))}
                      for k in ['direct','211','route']}
  memory=p/'memory.log'
  if memory.exists():
    rows=[json.loads(l) for l in memory.read_text().splitlines() if l.startswith('{')]
    if len(rows)==6:
      out['peak_mib']={k:max(r['peak_mib'] for r in rows if r['method']==k and r['batch']==14)
                       for k in ['direct','211','route']}
  (p/'summary.json').write_text(json.dumps(out,indent=2))
  print(json.dumps(out))
if __name__=='__main__':main()
