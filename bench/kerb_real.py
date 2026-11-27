import sys, json, pickle, numpy as np, math, urllib.request, urllib.parse
sys.path.insert(0,'.')
from scipy.spatial import cKDTree
from fibrelocate.geom import apply
out=pickle.load(open('/tmp/realrun/img/ortho_out_WI.pkl','rb'))
URL="https://maps.cityofmadison.com/arcgis/rest/services/Public/OPEN_DATA_ENGR/MapServer/9/query"
def curbs(b):
    q=urllib.parse.urlencode(dict(geometry=f"{b[0]},{b[1]},{b[2]},{b[3]}", geometryType="esriGeometryEnvelope", inSR=26916, outSR=26916,
        spatialRel="esriSpatialRelIntersects", outFields="OBJECTID", returnGeometry="true", f="json"))
    d=json.load(urllib.request.urlopen(URL+"?"+q, timeout=90))
    pts=[]
    for f in d.get('features',[]):
        for path in f['geometry'].get('paths',[]):
            p=np.array(path)[:,:2]
            for a,bb in zip(p[:-1],p[1:]):
                n=max(1,int(np.hypot(*(bb-a))/0.15)); pts.append(a+np.linspace(0,1,n,endpoint=False)[:,None]*(bb-a))
    return np.vstack(pts) if pts else np.zeros((0,2)), len(d.get('features',[])), d.get('exceededTransferLimit')
for pg,o in sorted(out.items()):
    H=o['H']; c=np.mean(o['frame_w'],0)
    X=apply(H,o['base_pts'])
    b=(X[:,0].min()-10,X[:,1].min()-10,X[:,0].max()+10,X[:,1].max()+10)
    Q,nf,lim=curbs(b)
    if len(Q)<100: print(pg,'no curb data',nf); continue
    tree=cKDTree(Q)
    best=None
    for dx in np.arange(-6,6.01,0.2):
        for dy in np.arange(-6,6.01,0.2):
            d,_=tree.query(X+[dx,dy],distance_upper_bound=0.35); s=np.isfinite(d).mean()
            if best is None or s>best[0]: best=(s,dx,dy)
    # refine 0.05
    s0,bx,by=best
    for dx in np.arange(bx-0.2,bx+0.21,0.05):
        for dy in np.arange(by-0.2,by+0.21,0.05):
            d,_=tree.query(X+[dx,dy],distance_upper_bound=0.35); s=np.isfinite(d).mean()
            if s>best[0]: best=(s,dx,dy)
    d0,_=tree.query(X,distance_upper_bound=0.35)
    line=f"{pg}: curb features {nf}; kerb fit shift ({best[1]:+.2f}, {best[2]:+.2f}) m  on-kerb share {np.isfinite(d0).mean():.2f} -> {best[0]:.2f}"
    if o['H2'] is not None:
        v=apply(o['H2'],[c])[0]-apply(H,[c])[0]
        line+=f" | photo shift ({v[0]:+.2f}, {v[1]:+.2f}) m | difference {math.hypot(v[0]-best[1], v[1]-best[2]):.2f} m"
    print(line)
    o['curb_shift']=(best[1],best[2])
pickle.dump(out, open('/tmp/realrun/img/ortho_out_WI.pkl','wb'))
