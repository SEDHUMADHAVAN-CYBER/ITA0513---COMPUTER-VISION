import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os, time, math
import cv2
import numpy as np
from common import ensure_dir, save_csv, render_strip, sample_defects, mm_to_px, FOV_W_MM

# Task 5: sensor arrangements / motion blur / rolling shutter / line-scan simulation

def simulate_motion_blur(img, blur_px):
    k = max(1, int(round(blur_px)))
    if k % 2 == 0: k += 1
    # horizontal motion blur kernel
    kernel = np.zeros((k,k), dtype=np.float32)
    kernel[k//2,:] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def simulate_rolling_shutter(img, max_skew_px=18):
    # simulate row-wise shift (top rows captured earlier)
    h,w = img.shape[:2]
    out = np.zeros_like(img)
    for y in range(h):
        shift = int(round((y/(h-1) - 0.5) * max_skew_px))
        if shift == 0:
            out[y] = img[y]
        elif shift > 0:
            out[y, shift:] = img[y, :w-shift]
            out[y, :shift] = img[y, :shift]
        else:
            s = -shift
            out[y, :w-s] = img[y, s:]
            out[y, w-s:] = img[y, w-s:]
    return out


def simulate_line_scan(img, speed_variation=0.0):
    # Build 2D image by stacking center row while "moving" the object vertically.
    # speed_variation: 0 or 0.1 means +10% speed variation -> compression.
    h,w = img.shape[:2]
    out = np.zeros_like(img)
    # simulate conveyor moving object upward across a line sensor at middle row
    src = img.copy()
    for out_y in range(h):
        # nominal mapping: one output row corresponds to one source row
        if speed_variation == 0.0:
            src_y = out_y
        else:
            # belt speed 10% faster => fewer samples per mm => object appears compressed
            src_y = int(round(out_y * (1.0 + speed_variation)))
        src_y = min(h-1, max(0, src_y))
        out[out_y,:] = src[src_y,:]
    return out


def main():
    ensure_dir('results/tables'); ensure_dir('results/figures')
    defs = sample_defects(10, defect_prob=0.3, target_color='white')
    img, meta = render_strip(defs, 1600, 1200, lighting=1.0, glare=True, seed_offset=77)

    # blur calculations
    speed_mm_s = 400.0 # 0.4 m/s
    img_w = 1600
    rows=[]
    for exp_ms in [0.1, 1.0, 4.0]:
        blur_mm = speed_mm_s * (exp_ms/1000.0)
        blur_px = mm_to_px(blur_mm, img_w)
        defect_px = mm_to_px(0.4, img_w)
        # detectable if blur < defect size (rough)
        detectable = blur_px < defect_px
        rows.append({'exposure_ms':exp_ms,'belt_speed_mm_s':speed_mm_s,'blur_mm':round(blur_mm,4),'blur_px':round(blur_px,3),'smallest_defect_px_0_4mm':round(defect_px,3),'defect_detectable_blur_less_than_defect':detectable})
    save_csv(rows,'results/tables/task5_blur_calculations.csv')

    # line rate for line-scan
    # need to sample along motion so that pixel size along belt <= 0.2mm (2 px per 0.4mm) or match across-belt resolution
    across_mm_per_px = FOV_W_MM / img_w
    line_rate = speed_mm_s / across_mm_per_px  # lines per second to get square pixels
    rows2=[{'parameter':'Across-belt mm/px at 1600px','value':round(across_mm_per_px,5)},
           {'parameter':'Belt speed (mm/s)','value':speed_mm_s},
           {'parameter':'Required line rate for square pixels (lines/s)','value':round(line_rate,2)},
           {'parameter':'Line period (us)','value':round(1e6/line_rate,2)},
           {'parameter':'For 0.4mm defect (>=2 samples) max line pitch mm','value':0.2},
           {'parameter':'Min line rate for 0.4mm defect (lines/s)','value':round(speed_mm_s/0.2,2)}]
    save_csv(rows2,'results/tables/task5_line_rate.csv')

    # Simulated images
    blur_01 = simulate_motion_blur(img, mm_to_px(speed_mm_s*0.0001, img_w))
    blur_1  = simulate_motion_blur(img, mm_to_px(speed_mm_s*0.001, img_w))
    blur_4  = simulate_motion_blur(img, mm_to_px(speed_mm_s*0.004, img_w))
    rolling = simulate_rolling_shutter(blur_4, max_skew_px=20) # rolling shutter worse with longer readout
    linescan = simulate_line_scan(img, 0.0)
    linescan_bad = simulate_line_scan(img, 0.10) # 10% speed mismatch

    cv2.imwrite('results/figures/task5_original.png', img)
    cv2.imwrite('results/figures/task5_global_shutter_0p1ms.png', blur_01)
    cv2.imwrite('results/figures/task5_rolling_1ms.png', blur_1)
    cv2.imwrite('results/figures/task5_rolling_4ms.png', rolling)
    cv2.imwrite('results/figures/task5_linescan_synced.png', linescan)
    cv2.imwrite('results/figures/task5_linescan_10pct_speed_error.png', linescan_bad)

    # comparison table
    comp=[
        {'arrangement':'A. Area-scan rolling shutter CMOS (USB)','motion_blur':'Depends on exposure; 4ms gives 1.6mm blur (bad)','rolling_skew':'Yes (row-wise)','flicker_50Hz':'High risk (banding/variation)','color':'Bayer CFA (good enough)','frame_line_rate':'Needs >=4 fps; exposure must be short','cost':'Low','suitability':'Poor for 0.4 m/s without strobe'},
        {'arrangement':'B. Area-scan global shutter CMOS + strobe','motion_blur':'Very low if strobe 0.1-0.5ms','rolling_skew':'No','flicker_50Hz':'Low if strobe-synced','color':'Bayer or mono; global shutter common','frame_line_rate':'4-10 fps easy','cost':'Medium (fits budget)','suitability':'Best fit'},
        {'arrangement':'C. Line-scan camera','motion_blur':'Low with proper line rate/exposure','rolling_skew':'N/A (line-wise build)','flicker_50Hz':'Can cause horizontal bands if illumination flickers','color':'3-line or prism needed for color','frame_line_rate':f'{line_rate:.0f} lines/s for square pixels','cost':'Medium-High (encoder+lighting+camera)','suitability':'Good but complex; overkill here'},
    ]
    save_csv(comp,'results/tables/task5_sensor_comparison.csv')
    print('Task 5 done')

if __name__=='__main__':
    main()
