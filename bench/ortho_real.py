import sys, json, pickle, numpy as np, cv2, math
sys.path.insert(0,'.')
from fibrelocate.pipeline import run
from fibrelocate.refmap import RefMap
from fibrelocate import ortho
from fibrelocate.geom import apply
path, ref, src, rr0, pages = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), [int(p) for p in sys.argv[5:]]
URL = ortho.SOURCES.get(src, ortho.NAIP)
R=RefMap(ref); epsg=int(R.crs.split(':')[1])
A=np.diag([1.0,-1.0,1.0])
out={}
for pg in pages:
    res, ir = run(path, R, page=pg-1)
    if res.get('H_w_to_world') is None or ir.image_vec is None: print(pg, 'skip', res.get('status')); continue
    H=np.array(res['H_w_to_world'])
    for rr in (rr0,):
        try: H2, info = ortho.refine(ir.image, ir.image_vec, A, H, epsg, res=rr, url=URL)
        except Exception as e: print(pg, 'error', e); continue
        dbg=info.pop('debug', None)
        print(pg, res['status'], {k:(round(v,3) if isinstance(v,float) else v) for k,v in info.items()})
        if dbg is not None:
            w=dbg['warped']; o=dbg['ortho']; A3=dbg['A']
            w2=cv2.warpPerspective(w, A3, (o.shape[1], o.shape[0]))
            # checkerboard of refined sheet photo vs ortho
            cb=o.copy(); t=64
            for y in range(0,o.shape[0],t):
                for x in range(0,o.shape[1],t):
                    if ((x//t)+(y//t))%2==0: cb[y:y+t,x:x+t]=w2[y:y+t,x:x+t]
            cv2.imwrite(f'/tmp/realrun/img/cb_{pg}.jpg', cv2.cvtColor(cb,cv2.COLOR_RGB2BGR))
        out[pg]=dict(H=H, H2=H2, info=info, frame_w=ir.frame_w, base_pts=ir.base_pts, crs=R.crs, elements=res.get('elements'), checks=res.get('callout_checks'))
pickle.dump(out, open(f'/tmp/realrun/img/ortho_out_{src}.pkl','wb'))
