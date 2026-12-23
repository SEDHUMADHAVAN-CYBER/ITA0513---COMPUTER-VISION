import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os, time
import cv2
import numpy as np
from common import ensure_dir, save_csv, render_strip, sample_defects, FOV_W_MM, FOV_H_MM, BELT_SPEED_MPS

# Task 6: spatial sampling / resolution comparison

def down_up(img, size, interp_down):
    h,w = img.shape[:2]
    small = cv2.resize(img, size, interpolation=interp_down)
    back = cv2.resize(small, (w,h), interpolation=cv2.INTER_NEAREST)
    return small, back


def detect_defect_presence(img, expected_color='white'):
    # lightweight proxy: count non-ok by dark-ratio/threshold in tablet ROIs
    from common import tablet_centers, mm_to_px, classify_color_hsv
    h,w = img.shape[:2]
    centers = tablet_centers(w,h)
    r = int(mm_to_px(3.0, w))
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    statuses=[]
    for (cx,cy) in centers:
        x1,x2=max(0,cx-r),min(w,cx+r); y1,y2=max(0,cy-r),min(h,cy+r)
        roi_g=gray[y1:y2,x1:x2]; roi_h=hsv[y1:y2,x1:x2]
        mask=np.zeros((y2-y1,x2-x1),dtype=np.uint8); cv2.circle(mask,(r,r),max(1,r-1),255,-1)
        mean=cv2.mean(roi_h,mask=mask)
        _,dark=cv2.threshold(roi_g,100,255,cv2.THRESH_BINARY_INV); dark=cv2.bitwise_and(dark,mask)
        dark_ratio=float(np.count_nonzero(dark))/max(1,np.count_nonzero(mask))
        edges=cv2.Canny(cv2.GaussianBlur(roi_g,(3,3),0),40,120); edges=cv2.bitwise_and(edges,mask)
        edge_ratio=float(np.count_nonzero(edges))/max(1,np.count_nonzero(mask))
        if mean[2] < 95 and mean[1] < 40: status='missing'
        elif dark_ratio>0.28 or (dark_ratio>0.08 and edge_ratio>0.03) or (dark_ratio>0.04 and edge_ratio>0.02): status='broken'
        else:
            col=classify_color_hsv(mean[0],mean[1],mean[2])
            status='wrong_color' if col!=expected_color else 'ok'
        statuses.append(status)
    return any(s!='ok' for s in statuses)


def main():
    ensure_dir('results/tables'); ensure_dir('results/figures')
    # base images
    manifest=[]
    for i in range(20):
        defs = sample_defects(10, defect_prob=0.35, target_color='white')
        img, meta = render_strip(defs, 3000, 2250, lighting=1.0, glare=(i%4==0), seed_offset=300+i) # render high then downsample
        manifest.append((img, meta, defs))

    resolutions = [
        ('A. 640x480 (0.3 MP)', (640,480)),
        ('B. 1600x1200 (2 MP)', (1600,1200)),
        ('C. 3000x2000 (6 MP)', (3000,2000)),
    ]
    rows=[]
    # frame rate needed
    # each 90mm strip must appear completely in at least one frame. FOV along belt 90mm, strip 90mm.
    # For a strip to be fully inside 90mm FOV at some instant, it is tight; practically need frame when centered.
    # Minimum frame rate so that motion between frames <= 0? but if FOV equals strip length, need capture triggered when aligned.
    # Using sampling condition: max distance traveled between frames <= (FOV_h - strip_len) margin; but 0 margin => needs trigger.
    # We'll compute for both: trigger-aligned case and with 10mm margin.
    belt_mm_s = BELT_SPEED_MPS*1000
    for name,(w,h) in resolutions:
        mm_per_px = FOV_W_MM / w
        px_per_defect = 0.4 / mm_per_px
        bytes_per_frame = w*h*3
        fps_needed = 4.0 # strips per second
        data_rate_mbps = bytes_per_frame * fps_needed * 8 / 1e6
        storage_30day_gb = bytes_per_frame * fps_needed * 60 * 60 * 24 * 30 / 1e9
        # processing time estimate (scale roughly by pixels relative to 1600x1200 baseline 24ms)
        baseline_ms = 24.0
        ms = baseline_ms * (w*h) / (1600*1200)
        # detection test
        tp=fp=tn=fn=0
        for img, meta, defs in manifest:
            small = cv2.resize(img, (w,h), interpolation=cv2.INTER_AREA)
            pred = detect_defect_presence(small, 'white')
            true = any(d.kind!='ok' for d in defs)
            if pred and true: tp+=1
            elif pred and not true: fp+=1
            elif (not pred) and (not true): tn+=1
            else: fn+=1
        acc=(tp+tn)/len(manifest)*100
        miss=fn/(tp+fn)*100 if (tp+fn) else 0
        rows.append({'resolution':name,'width':w,'height':h,'mm_per_px':round(mm_per_px,5),'px_across_0_4mm_defect':round(px_per_defect,3),'nyquist_2px_met':px_per_defect>=2,'preferred_3_4px_met':px_per_defect>=3,
                     'data_rate_MBps_at_4fps':round(data_rate_mbps/8,2),'storage_30day_GB_uncompressed':round(storage_30day_gb,1),'est_processing_ms':round(ms,2),'meets_0_6s':ms<600,'detection_accuracy_pct':round(acc,1),'miss_rate_pct':round(miss,1),'TP':tp,'FP':fp,'TN':tn,'FN':fn})
    save_csv(rows,'results/tables/task6_resolution_comparison.csv')

    # save visual comparison on one image
    img = manifest[0][0]
    panels=[]
    for name,(w,h) in resolutions:
        small, back = down_up(img,(w,h),cv2.INTER_AREA)
        cv2.putText(back, name, (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255),2)
        panels.append(back)
    cv2.imwrite('results/figures/task6_resolution_compare.png', np.hstack(panels))

    # frame rate calculation
    fr_rows=[
        {'case':'FOV along belt equals strip length (90mm = 90mm)','min_frame_rate_fps':'Trigger-based (infinite/undefined by fixed fps); use encoder trigger when strip centered','explanation':'No margin; fixed FPS may miss alignment.'},
        {'case':'Practical with 5mm leading/trailing margin','min_frame_rate_fps':round(belt_mm_s/5.0,2),'explanation':'Strip must be within 5mm window: time in window=5/400=0.0125s => 80 fps; or use trigger.'},
        {'case':'Recommended','min_frame_rate_fps':'4 fps triggered by encoder/photoeye','explanation':'One trigger per strip ensures full strip in frame with lower data rate.'},
    ]
    save_csv(fr_rows,'results/tables/task6_frame_rate.csv')
    print('Task 6 done')
    for r in rows: print(r['resolution'], r['px_across_0_4mm_defect'], r['miss_rate_pct'])

if __name__=='__main__':
    main()
