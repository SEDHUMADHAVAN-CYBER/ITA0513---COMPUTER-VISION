import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os, time
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import generate_dataset, tablet_centers, mm_to_px, ensure_dir, save_csv

# Task 3: RGB vs HSV vs CIE Lab for tablet color check

COLORS = ['white','yellow','pink']

def get_tablet_rois(img):
    h,w = img.shape[:2]
    centers = tablet_centers(w,h)
    r = int(mm_to_px(3.0, w))
    rois=[]; masks=[]
    for (cx,cy) in centers:
        x1,x2=max(0,cx-r),min(w,cx+r); y1,y2=max(0,cy-r),min(h,cy+r)
        roi = img[y1:y2,x1:x2]
        mask=np.zeros((y2-y1,x2-x1),dtype=np.uint8); cv2.circle(mask,(r,r),r-1,255,-1)
        rois.append((roi,mask, (cx,cy)))
    return rois


def classify_rgb(mean_bgr):
    b,g,r = mean_bgr
    # naive RGB thresholds
    if r>180 and g>180 and b>180: return 'white'
    if r>180 and g>180 and b<160: return 'yellow'
    if r>170 and b>140 and g<190: return 'pink'
    # fallback
    if r>200 and g>200: return 'white'
    if g>r-10: return 'yellow'
    return 'pink'


def classify_hsv(mean_hsv):
    h,s,v = mean_hsv
    if s < 35 and v > 170: return 'white'
    if 15 <= h <= 40 and s > 40: return 'yellow'
    if (h <= 12 or h >= 160) and s > 30: return 'pink'
    if 15 <= h <= 45: return 'yellow'
    if h>=140 or h<=15: return 'pink'
    return 'white'


def classify_lab(mean_lab):
    L,a,b = mean_lab
    # reference means (approx for our render): white high L low a/b, yellow high b, pink high a
    refs = {
        'white': (220, 128, 128),
        'yellow': (210, 120, 170),
        'pink': (190, 150, 135),
    }
    best=None; best_d=1e9
    for name, ref in refs.items():
        d = np.sqrt((L-ref[0])**2 + (a-ref[1])**2 + (b-ref[2])**2)
        if d < best_d: best_d=d; best=name
    return best, best_d


def main():
    ensure_dir('results/tables'); ensure_dir('results/figures')
    # generate 30 tablets worth by using 3 strips * 10 tablets across 2 lightings
    manifest = []
    # create controlled set: 10 white,10 yellow,10 pink at two lightings
    from common import render_strip
    idx=0
    data=[] # per tablet records
    for lighting in [0.8, 1.2]:
        for color in COLORS:
            defects = []
            for i in range(10):
                from common import TabletDefect
                defects.append(TabletDefect('ok', color))
            img, meta = render_strip(defects, img_w=1600, img_h=1200, lighting=lighting, glare=False, seed_offset=500+idx)
            path=f'data/task3/strip_{color}_L{str(lighting).replace(".","")}.png'
            os.makedirs('data/task3', exist_ok=True)
            cv2.imwrite(path,img)
            for (roi,mask,_), d in zip(get_tablet_rois(img), defects):
                mean_bgr = cv2.mean(roi, mask=mask)[:3]
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
                mean_hsv = cv2.mean(hsv, mask=mask)[:3]
                mean_lab = cv2.mean(lab, mask=mask)[:3]
                pred_rgb = classify_rgb(mean_bgr)
                pred_hsv = classify_hsv(mean_hsv)
                pred_lab, de = classify_lab(mean_lab)
                data.append({'true':color,'lighting':lighting,'mean_B':mean_bgr[0],'mean_G':mean_bgr[1],'mean_R':mean_bgr[2],
                             'H':mean_hsv[0],'S':mean_hsv[1],'V':mean_hsv[2],'L':mean_lab[0],'a':mean_lab[1],'b':mean_lab[2],
                             'pred_rgb':pred_rgb,'pred_hsv':pred_hsv,'pred_lab':pred_lab,'deltaE_lab':de})
            idx+=1

    save_csv(data, 'results/tables/task3_color_predictions.csv')
    # accuracy summary
    rows=[]
    for space, key in [('A. RGB/BGR','pred_rgb'),('B. HSV','pred_hsv'),('C. CIE Lab (DeltaE)','pred_lab')]:
        for lighting in [0.8,1.2,'all']:
            subset=[d for d in data if lighting=='all' or d['lighting']==lighting]
            acc=sum(1 for d in subset if d[key]==d['true'])/len(subset)*100
            rows.append({'representation':space,'lighting':lighting,'accuracy_pct':round(acc,2),'n':len(subset)})
    # timing
    sample = cv2.imread('data/task3/strip_white_L08.png')
    rois = get_tablet_rois(sample)
    def time_fn(fn):
        t0=time.perf_counter()
        for _ in range(200):
            for roi,mask,_ in rois: fn(roi,mask)
        return (time.perf_counter()-t0)/200*1000
    def rgb_fn(roi,mask): classify_rgb(cv2.mean(roi,mask=mask)[:3])
    def hsv_fn(roi,mask):
        hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV); classify_hsv(cv2.mean(hsv,mask=mask)[:3])
    def lab_fn(roi,mask):
        lab=cv2.cvtColor(roi,cv2.COLOR_BGR2LAB); classify_lab(cv2.mean(lab,mask=mask)[:3])
    t_rgb=time_fn(rgb_fn); t_hsv=time_fn(hsv_fn); t_lab=time_fn(lab_fn)
    rows2=[
        {'representation':'A. RGB/BGR','avg_ms_per_strip':round(t_rgb,3),'brightness_robustness':'Poor (channels scale with light)','glare_behavior':'Poor (all channels saturate)','hue_wrap_issue':'No','notes':'Simple but lighting-sensitive'},
        {'representation':'B. HSV','avg_ms_per_strip':round(t_hsv,3),'brightness_robustness':'Better (H separated from V)','glare_behavior':'Moderate (use S/V masks)','hue_wrap_issue':'Yes (red/pink near 0/180)','notes':'Good practical choice; handle wrap-around'},
        {'representation':'C. CIE Lab (DeltaE)','avg_ms_per_strip':round(t_lab,3),'brightness_robustness':'Good (L* separate)','glare_behavior':'Moderate (L* saturates at glare)','hue_wrap_issue':'No','notes':'Perceptually meaningful DeltaE for QA'},
    ]
    save_csv(rows,'results/tables/task3_accuracy.csv')
    save_csv(rows2,'results/tables/task3_comparison.csv')

    # plots
    fig, axes = plt.subplots(1,3, figsize=(12,4))
    for ax, space, xk, yk, xl, yl in [
        (axes[0],'RGB','mean_R','mean_G','R','G'),
        (axes[1],'HSV','H','S','Hue (H)','Saturation (S)'),
        (axes[2],'Lab','a','b','a*','b*'),
    ]:
        for c,mk in [('white','o'),('yellow','s'),('pink','^')]:
            pts=[d for d in data if d['true']==c]
            ax.scatter([p[xk] for p in pts],[p[yk] for p in pts],label=c,marker=mk,alpha=0.7)
        ax.set_title(space); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend()
    plt.tight_layout(); plt.savefig('results/figures/task3_color_spaces.png', dpi=150)

    # array view / storage
    img = sample
    bgr = img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    info=[
        {'representation':'RGB/BGR array','shape':str(bgr.shape),'dtype':str(bgr.dtype),'channels':3,'memory_bytes':bgr.nbytes,'note':'OpenCV loads as BGR (row=y, col=x, channel=B,G,R)'},
        {'representation':'HSV array','shape':str(hsv.shape),'dtype':str(hsv.dtype),'channels':3,'memory_bytes':hsv.nbytes,'note':'H in [0,179], S,V in [0,255] for uint8'},
        {'representation':'Lab array','shape':str(lab.shape),'dtype':str(lab.dtype),'channels':3,'memory_bytes':lab.nbytes,'note':'OpenCV 8-bit Lab: L in [0,255], a,b in [0,255] (shifted)'},
    ]
    save_csv(info,'results/tables/task3_array_info.csv')

    # uint8 overflow demo
    a=np.array([250],dtype=np.uint8); b=np.array([10],dtype=np.uint8)
    overflow=[{'operation':'cv2.add(uint8 250,10)','result':int(cv2.add(a.reshape(1,1),b.reshape(1,1)).flatten()[0])},
              {'operation':'numpy uint8 250 + 10','result':int((a+b).flatten()[0])},
              {'operation':'expected saturated','result':255}]
    save_csv(overflow,'results/tables/task3_uint8_overflow.csv')
    print('Task 3 done')

if __name__=='__main__':
    main()
