from eval_axis import *
@torch.no_grad()
def profile():
    timings={}
    for mode in ['once','geom','state','skip','stack','warp','tree']:
        model=trained(mode if mode not in ('warp','tree') else 'once',31)
        times=[]
        for j in range(3):
            ids,a,m,g,b=raw('val',j)
            ids,a,m=ids[:64],a[:64],m[:64]
            start=time.perf_counter()
            f=encode(b['img'],ids,a,m)
            if mode in ('warp','tree'):
                for r in range(3):
                    m=m@next(loop(model,f,'once',1))
                    if r<2:
                        if mode=='tree':
                            a=(a[:,None]@children).flatten(0,1)
                            m=(m[:,None]@children).flatten(0,1)
                            ids=ids.repeat_interleave(4)
                        f=encode(b['img'],ids,a,m)
            else:list(loop(model,f,mode,1 if mode=='once' else 3))
            times.append(1000*(time.perf_counter()-start))
        timings[mode]=times
        print(mode,times)
    Path('profile.json').write_text(json.dumps(timings,indent=2))
profile()
