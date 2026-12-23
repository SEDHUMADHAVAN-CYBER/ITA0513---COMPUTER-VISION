import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os, time
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ensure_dir, save_csv, mm_to_px, px_to_mm

# Task 4: 4-connectivity vs 8-connectivity vs m-connectivity

def make_synthetic_patterns():
    patterns = []
    # 1 diagonal touching tablets (should be separate)
    img = np.zeros((120,200),dtype=np.uint8)
    cv2.circle(img,(60,60),25,255,-1)
    cv2.circle(img,(95,35),25,255,-1) # diagonal touch
    patterns.append(('diagonal_touch', img))
    # 2 two close tablets separated by 1px gap
    img = np.zeros((120,220),dtype=np.uint8)
    cv2.circle(img,(60,60),25,255,-1)
    cv2.circle(img,(112,60),25,255,-1)
    patterns.append(('close_gap', img))
    # 3 broken crescent (thin connection) - 4-connectivity may split
    img = np.zeros((120,120),dtype=np.uint8)
    cv2.circle(img,(60,60),30,255,-1)
    cv2.circle(img,(75,50),22,0,-1)
    patterns.append(('crescent_broken', img))
    # 4 one pixel bridge
    img = np.zeros((80,160),dtype=np.uint8)
    cv2.rectangle(img,(10,20),(60,60),255,-1)
    cv2.rectangle(img,(100,20),(150,60),255,-1)
    img[40,80]=255 # diagonal-like bridge point
    patterns.append(('single_pixel_bridge', img))
    # 5 noise speckles
    img = np.zeros((120,200),dtype=np.uint8)
    cv2.circle(img,(60,60),25,255,-1)
    cv2.circle(img,(140,60),25,255,-1)
    img[10,10]=255; img[15,100]=255; img[100,180]=255
    patterns.append(('noise_speckles', img))
    return patterns


def label_m_connectivity(binary):
    # binary: 0/255. Implement simple m-connectivity labeling.
    # m-connectivity: p adjacent to q if q in N4(p) or (q in ND(p) and N4(p)∩N4(q) has no 1s)
    b = (binary>0).astype(np.uint8)
    h,w = b.shape
    labels = np.zeros((h,w), dtype=np.int32)
    label=0
    parent = {}

    def find(x):
        while parent.get(x,x)!=x:
            parent[x]=parent.get(parent[x],parent[x])
            x=parent[x]
        return x
    def union(a,b_):
        ra,rb=find(a),find(b_)
        if ra!=rb: parent[rb]=ra

    # first pass
    for y in range(h):
        for x in range(w):
            if b[y,x]==0: continue
            neighbors = []
            # N4: left, top
            n4 = []
            if x>0 and b[y,x-1]: n4.append((y,x-1))
            if y>0 and b[y-1,x]: n4.append((y-1,x))
            # diagonals: top-left, top-right (only if no shared 4-neighbor)
            diags = []
            if x>0 and y>0 and b[y-1,x-1]:
                # shared 4-neighbors of (y,x) and (y-1,x-1) are (y-1,x) and (y,x-1)
                if not (b[y-1,x] or b[y,x-1]):
                    diags.append((y-1,x-1))
            if x<w-1 and y>0 and b[y-1,x+1]:
                # shared 4-neighbors of (y,x) and (y-1,x+1) are (y-1,x) and (y,x+1)
                if not (b[y-1,x] or b[y,x+1]):
                    diags.append((y-1,x+1))
            for ny,nx in n4+diags:
                if labels[ny,nx]>0: neighbors.append(labels[ny,nx])
            if not neighbors:
                label+=1; labels[y,x]=label; parent[label]=label
            else:
                m = min(neighbors)
                labels[y,x]=m
                for nb in neighbors: union(m,nb)
    # second pass
    new_map={}; next_label=0
    for y in range(h):
        for x in range(w):
            if labels[y,x]==0: continue
            r=find(labels[y,x])
            if r not in new_map:
                next_label+=1; new_map[r]=next_label
            labels[y,x]=new_map[r]
    return next_label, labels


def analyze_components(binary, connectivity):
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
    # exclude background
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1,n)]
    return n-1, areas, labels


import math

def main():
    ensure_dir('results/tables'); ensure_dir('results/figures')
    patterns = make_synthetic_patterns()
    rows=[]
    # expected manual counts (approx/intent)
    expected = {'diagonal_touch':2,'close_gap':2,'crescent_broken':1,'single_pixel_bridge':2,'noise_speckles':2}
    fig, axes = plt.subplots(len(patterns), 4, figsize=(12, 3*len(patterns)))
    if len(patterns)==1: axes=np.array([axes])
    for i,(name,img) in enumerate(patterns):
        # 4-conn
        n4, areas4, lab4 = analyze_components(img,4)
        # 8-conn
        n8, areas8, lab8 = analyze_components(img,8)
        # m-conn
        nm, labm = label_m_connectivity(img)
        areasm = [int(np.sum(labm==k)) for k in range(1,nm+1)]
        rows.append({'pattern':name,'expected_count':expected[name],'4_connectivity_count':n4,'8_connectivity_count':n8,'m_connectivity_count':nm,
                     '4_areas':str(areas4),'8_areas':str(areas8),'m_areas':str(areasm)})
        # visualize
        def colorize(lab):
            if lab.max()==0: return np.zeros((*lab.shape,3),dtype=np.uint8)
            vis = np.zeros((*lab.shape,3),dtype=np.uint8)
            for k in range(1,lab.max()+1):
                color = np.array([(k*37)%255,(k*97)%255,(k*157)%255],dtype=np.uint8)
                vis[lab==k]=color
            return vis
        axes[i,0].imshow(img,cmap='gray'); axes[i,0].set_title(f'{name}\n(binary)')
        axes[i,1].imshow(colorize(lab4)); axes[i,1].set_title(f'4-conn n={n4}')
        axes[i,2].imshow(colorize(lab8)); axes[i,2].set_title(f'8-conn n={n8}')
        axes[i,3].imshow(colorize(labm)); axes[i,3].set_title(f'm-conn n={nm}')
        for j in range(4): axes[i,j].axis('off')
    plt.tight_layout(); plt.savefig('results/figures/task4_connectivity_patterns.png', dpi=150)
    save_csv(rows,'results/tables/task4_synthetic_counts.csv')

    # Distance measures
    dists=[]
    # example: two tablet centers 12mm apart, pixel size at 1600px over 120mm
    img_w=1600
    p1=(100,100); p2=(260,100) # 160 px apart
    dx=abs(p1[0]-p2[0]); dy=abs(p1[1]-p2[1])
    De=math_dist = (dx*dx+dy*dy)**0.5
    D4=dx+dy
    D8=max(dx,dy)
    for name,val in [('Euclidean De',De),('City-block D4',D4),('Chessboard D8',D8)]:
        dists.append({'measure':name,'pixels':round(val,2),'mm':round(px_to_mm(val,img_w),4),'use':'Actual distance/size' if name.startswith('Euclidean') else ('4-neighborhood movement' if 'D4' in name else '8-neighborhood movement')})
    save_csv(dists,'results/tables/task4_distance_measures.csv')

    # on real-ish thresholded strip images
    from common import render_strip, sample_defects
    real_rows=[]
    for k in range(10):
        defs = sample_defects(10, defect_prob=0.2, target_color='white')
        img, meta = render_strip(defs,1600,1200,lighting=1.0,glare=False,seed_offset=200+k)
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        _,th=cv2.threshold(gray,105,255,cv2.THRESH_BINARY)
        # focus on strip region
        h,w=th.shape
        roi=th[int(h*0.2):int(h*0.8),int(w*0.15):int(w*0.85)]
        n4=len([a for a in cv2.connectedComponentsWithStats(roi,4)[2][1:,cv2.CC_STAT_AREA] if a>500])
        n8=len([a for a in cv2.connectedComponentsWithStats(roi,8)[2][1:,cv2.CC_STAT_AREA] if a>500])
        nm_lab = label_m_connectivity(roi)
        nm=len([np.sum(nm_lab[1]==i) for i in range(1,nm_lab[0]+1) if np.sum(nm_lab[1]==i)>500])
        actual = sum(1 for d in defs if d.kind!='missing')
        real_rows.append({'image':k,'actual_present_tablets':actual,'4_conn_detected':n4,'8_conn_detected':n8,'m_conn_detected':nm})
    save_csv(real_rows,'results/tables/task4_real_strip_counts.csv')

    # summary
    summary=[
        {'method':'4-connectivity','touching_tablets':'Separates diagonal touches (good for counting)','broken_crescent_risk':'Can split thin diagonal links (over-count fragments)','noise_sensitivity':'Medium','speed':'Fast (OpenCV)'},
        {'method':'8-connectivity','touching_tablets':'May merge diagonally touching/close tablets (under-count)','broken_crescent_risk':'Keeps diagonal links (better for one object)','noise_sensitivity':'Higher (diagonal noise links)','speed':'Fast (OpenCV)'},
        {'method':'m-connectivity','touching_tablets':'Avoids some diagonal double-links; compromise','broken_crescent_risk':'Moderate','noise_sensitivity':'Medium','speed':'Slower (custom Python implementation)'},
    ]
    save_csv(summary,'results/tables/task4_connectivity_summary.csv')
    print('Task 4 done')

if __name__=='__main__':
    main()
