"""P0. Coordinates in 640 x 480 pixel-edge units. No learned child updates."""
import json
from pathlib import Path
import numpy as np
import cv2

C = np.array([[-1,-1],[1,-1],[1,1],[-1,1]], float)
Q = np.array([(x,y) for y in range(5,32,8) for x in range(5,32,8)], float)


def frame(center, size):
    m = np.eye(3)
    m[:2,:2] *= size/2
    m[:2,2] = center
    return m


def project(m, xy):
    v = xy @ m[:2,:2].T + m[:2,2]
    z = xy @ m[2,:2] + m[2,2]
    if not (np.all(z > 1e-8) or np.all(z < -1e-8)) or not np.isfinite(v).all():
        raise ValueError("horizon or invalid projection")
    return v / z[...,None]


def window(polygon, margin):
    lo, hi = polygon.min(0), polygon.max(0)
    side = max(hi-lo)*margin
    if not np.isfinite(side) or side < 1e-6:
        raise ValueError("empty window")
    return frame((lo+hi)/2, side)


def update(h, child, target, d):
    prior = np.linalg.solve(target, h @ child)
    return target @ (prior @ d) @ np.linalg.inv(child)


def sample(image, m, n=64):
    y,x = np.indices((n,n))
    xy = project(m, (np.stack([x,y],-1)+.5)*2/n-1)
    uv = (xy*np.array(image.shape[::-1])/[640,480]-.5).astype('float32')
    mask = ((uv >= 0) & (uv <= np.array(image.shape[::-1])-1)).all(-1)
    return cv2.remap(image,uv,None,cv2.INTER_LINEAR), mask


def test():
    err = 0
    plane = np.indices((480,640))[1].astype('float32')
    im,mask = sample(plane,frame([10,20],64))
    assert not mask[0,0] and mask[32,32] and im[32,32] == 10
    try:
        project(np.array([[1,0,0],[0,1,0],[1,0,0]]), C)
    except ValueError:
        pass
    else:
        raise AssertionError("horizon not rejected")
    for h in (frame([-20,10],2),np.array([[1,-.3,3],[.3,1,20],[0,0,1]]),
              np.array([[1,.2,5],[-.1,.9,7],[.001,-.0004,1]])):
        current = h
        for size,center in [(32,[16,16]),(16,[24,8]),(8,[20,12])]:
            a = frame(center,size)
            b = window(project(current@a,C),1.5)
            u = np.vstack([C,Q/16-1])
            current = update(current,a,b,np.eye(3))
            d = np.array([[.99,.02,.07],[0,1,-.05],[.01,0,1]])
            for lhs,rhs in [(current@a,h@a),(update(current,a,b,d)@a,h@a@d)]:
                err = max(err,abs(project(lhs,u)-project(rhs,u)).max())
    assert err < 1e-9
    return float(err)


def audit(root):
    import torch
    torch.set_num_threads(1)
    manifest = json.loads((root/'split_ids.json').read_text())
    seen = set()
    for split in ('train128','dev240','test1500'):
        rows = manifest[split]
        tokens = {x for r in rows for x in (r[0],r[2],r[3])}
        assert rows and not seen.intersection(tokens)
        seen.update(tokens)
    keys = [r[1] for r in manifest['train128']]
    assert len(set(keys)) == len(keys) == 128
    margins = np.array([1.,1.25,1.5,2.,2.5])
    counts = np.zeros((3,len(margins)),int)
    joint = counts.copy()
    padded = np.zeros((3,3),int)
    nchecked = 0
    total = invalid = roots = 0
    maxerror = 0.
    examples = {}
    for j in range(32):
        ids,ms,_,_,_,labels,k = torch.load(root/f'learned/train{j}.pt',map_location='cpu',weights_only=True)
        assert list(k) == keys[j*4:j*4+4]
        for idx,m,gt in zip(ids.tolist(),ms.double().numpy(),labels.numpy()):
            valid = (gt[:,0]>=0) & (gt[:,1]>=0) & (gt[:,0]<640) & (gt[:,1]<480)
            if not valid.any():
                continue
            roots += 1
            total += int(valid.sum())
            origin = np.array([idx%20,idx//20%15])*32
            h = m @ np.linalg.inv(frame(origin+16,32))
            hits = []
            extra = []
            try:
                for size in (32,16,8):
                    centers = origin+(Q//size+.5)*size
                    poly = project(h,centers[:,None]+C*size/2)
                    lo,hi = poly.min(1),poly.max(1)
                    span = (hi-lo).max(1)
                    if min(span)<1e-6:
                        raise ValueError
                    ratio = abs(gt-(lo+hi)/2).max(1)*2/span
                    pad = np.array([0.,4.,8.])
                    extra.append((ratio[:,None] <= 1.5+2*pad/span[:,None]) & valid[:,None])
                    hits.append((ratio[:,None]<=margins)&valid[:,None])
                # Restore one H per query through both parent windows.
                hh = np.broadcast_to(h,(16,3,3))
                def frames(c,side):
                    mat = np.tile(np.eye(3),(16,1,1))
                    mat[:,:2,2] = c
                    mat[:,0,0] = mat[:,1,1] = side/2
                    return mat
                q = np.column_stack((origin+Q,np.ones(16)))[:,:,None]
                for size in (32,16):
                    pc = origin+(Q//size+.5)*size
                    poly = project(h,pc[:,None]+C*size/2)
                    lo,hi = poly.min(1),poly.max(1)
                    b = frames((lo+hi)/2,1.5*(hi-lo).max(1))
                    a = frames(origin+(Q//(size/2)+.5)*(size/2),size/2)
                    hh = update(hh,a,b,np.eye(3))
                    pred = (hh @ q)[:,:,0]
                    maxerror = max(maxerror,abs(pred[:,:2]/pred[:,2:]-project(h,origin+Q)).max())
                    nchecked += len(q)
            except ValueError:
                invalid += 1
                continue
            padded += np.logical_and.accumulate(extra,axis=0).sum(1)
            counts += np.sum(hits,axis=1)
            joint += np.logical_and.accumulate(hits,axis=0).sum(1)
            if valid.all() and j<3:
                for tag,which in [('inside',hits[0][:,2]&hits[1][:,2]&hits[2][:,2]),
                                  ('miss',hits[0][:,2]&~hits[1][:,2])]:
                    if tag not in examples and which.any():
                        examples[tag] = (j,idx,h,origin,gt,int(which.argmax()))
    assert maxerror < .001
    for tag,(j,idx,h,o,gt,i) in examples.items():
        data = torch.load(root/f'train{j:03}.pt',map_location='cpu',weights_only=True)
        assert list(data['keys']) == keys[j*4:j*4+4]
        draw(tag,[v.numpy() for v in data['img'][idx//300]],h,o,gt,i)
    result = dict(pairs=128,roots=roots,invalid_roots=invalid,valid_points=total,
                  margins=margins.tolist(),sizes=[32,16,8],inside=counts.tolist(),
                  checked=nchecked,pad_per_side=[0,4,8],padded=padded.tolist(),cumulative=joint.tolist(),max_error=maxerror,synthetic_error=test())
    print(json.dumps(result))
    Path('p0.json').write_text(json.dumps(result,indent=2))


def draw(tag,images,h,o,gt,i):
    canvas = np.full((810,650,3),(36,29,22),np.uint8)
    def text(x,y,s):
        cv2.putText(canvas,s,(x,y),0,.55,(245,244,230),1,cv2.LINE_AA)
    text(22,29,'SOURCE                         TARGET    /    margin 1.5')
    for row,size in enumerate((32,16,8)):
        center = o+(Q[i]//size+.5)*size
        a = frame(center,size)
        b = window(project(h@a,C),1.5)
        child = frame(o+(Q[i]//(size/2)+.5)*size/2,size/2)
        y = 45+row*243
        for side,m in enumerate((a,b)):
            patch,_ = sample(images[side],m,210)
            tile = cv2.cvtColor(patch,cv2.COLOR_GRAY2BGR)
            inv = np.linalg.inv(m)
            mapping = inv@(h if side else np.eye(3))
            def pixels(mat,pts):
                return np.rint((project(mat,pts)+1)*105-.5).astype('int32')
            cv2.polylines(tile,[pixels(mapping@a,C)],True,(235,205,30),2)
            if size>8:
                cv2.polylines(tile,[pixels(mapping@child,C)],True,(20,180,255),2)
            cv2.circle(tile,tuple(pixels(mapping,o+Q[i])),4,(20,180,255),-1)
            if side:
                p = pixels(inv,gt[i])
                ok = min(p)>=0 and max(p)<210
                cv2.drawMarker(tile,tuple(p.clip(6,203)),(80,240,80) if ok else (65,65,255),cv2.MARKER_CROSS,14,2)
                text(350,y+231,'GT inside' if ok else 'GT outside (clipped)')
            x = 350 if side else 22
            canvas[y:y+210,x:x+210] = tile
        text(22,y+231,f'{size} x {size}')
        text(246,y+106,'H  --->')
    text(22,798,'Cyan: parent    Orange: next ROI / prediction    + : GT')
    assert cv2.imwrite(tag+'.png',canvas)


if __name__ == '__main__':
    import sys
    print('synthetic',test(),flush=True)
    if len(sys.argv)>1:
        audit(Path(sys.argv[1]))
