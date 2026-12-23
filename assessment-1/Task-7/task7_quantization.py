import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os, math
import cv2
import numpy as np
from common import ensure_dir, save_csv, render_strip, sample_defects, tablet_centers, mm_to_px

# Task 7: quantization / bit depth

def quantize(img, bits):
    levels = 2**bits
    step = 256 // levels
    # integer quantization
    q = (img // step) * step
    return q.astype(np.uint8), step


def measure_crack_contrast(original, quantized, bit_depth):
    # Use a crack tablet ROI and measure std/contrast near center
    h,w = quantized.shape[:2]
    centers = tablet_centers(w,h)
    # pick 3rd tablet (index 2) which we'll place a crack in
    cx,cy = centers[2]
    r = int(mm_to_px(3.0, w))
    roi = cv2.cvtColor(quantized[cy-r:cy+r,cx-r:cx+r], cv2.COLOR_BGR2GRAY)
    # contrast as max-min in ROI (simple proxy)
    contrast = int(roi.max()) - int(roi.min())
    # local crack visibility: difference between adjacent pixels in middle row
    mid = roi[r,:].astype(np.int16)
    diffs = np.abs(np.diff(mid))
    max_local = int(diffs.max()) if len(diffs) else 0
    return contrast, max_local


def main():
    ensure_dir('results/tables'); ensure_dir('results/figures')
    # make image with a known crack
    defs = sample_defects(10, defect_prob=0.0, target_color='white')
    defs[2].kind = 'crack'
    defs[5].kind = 'missing'
    defs[7].kind = 'broken'
    img, meta = render_strip(defs, 1600, 1200, lighting=1.0, glare=False, seed_offset=77)

    rows=[]
    panels=[]
    for bits in [8,6,5,4]:
        q, step = quantize(img, bits)
        contrast, local = measure_crack_contrast(img, q, bits)
        # file size as PNG
        path = f'results/figures/task7_{bits}bit.png'
        cv2.imwrite(path, q)
        size_kb = os.path.getsize(path)/1024
        # storage for 30 days: 4 strips/s, 2 shifts (16h/day) assumed; also show per-day
        images_per_day = 4 * 3600 * 16
        images_30d = images_per_day * 30
        storage_gb = size_kb/1024/1024 * images_30d
        # lossless compressed estimate (PNG already compressed; JPEG lossless ~similar; practical with ROI crop ~40%)
        roi_storage_gb = storage_gb * 0.4
        # detection proxy: can we see crack? local diff >= 4 levels
        crack_visible = local >= 4
        rows.append({'bit_depth':bits,'levels':2**bits,'step_size':step,'global_contrast_in_roi':contrast,'max_local_diff':local,'crack_visible_proxy':crack_visible,'png_size_kB':round(size_kb,1),'storage_30days_GB_16h_day':round(storage_gb,2),'roi_cropped_storage_30days_GB':round(roi_storage_gb,2)})
        label = q.copy()
        cv2.putText(label, f'{bits}-bit ({2**bits} levels)', (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255),2)
        panels.append(label)
    save_csv(rows,'results/tables/task7_quantization.csv')
    cv2.imwrite('results/figures/task7_bitdepth_compare.png', np.hstack(panels[:2]))
    cv2.imwrite('results/figures/task7_bitdepth_compare2.png', np.hstack(panels[2:]))

    # false contour demo on smooth gradient/tablet region
    crop = img[400:800, 500:1000].copy()
    crops=[]
    for bits in [8,6,4]:
        q,_=quantize(crop,bits)
        cv2.putText(q,f'{bits}-bit',(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
        crops.append(q)
    cv2.imwrite('results/figures/task7_false_contours.png', np.hstack(crops))

    # trade-off note table
    trade=[
        {'option':'High spatial (6MP) + 8-bit','pros':'Resolves 0.4mm defect; standard','cons':'Large files','recommended_for':'General defects'},
        {'option':'Medium spatial (2MP) + 12-bit','pros':'Keeps subtle crack contrast; enough pixels for 0.4mm','cons':'Needs 16-bit storage/raw pipeline','recommended_for':'Crack-focused inspection'},
        {'option':'Medium spatial (2MP) + 8-bit','pros':'Balanced storage and speed; adequate with good lighting','cons':'8-12 level cracks are marginal','recommended_for':'This line with controlled lighting (chosen)'},
    ]
    save_csv(trade,'results/tables/task7_tradeoff.csv')
    print('Task 7 done')
    for r in rows: print(r)

if __name__=='__main__':
    main()
