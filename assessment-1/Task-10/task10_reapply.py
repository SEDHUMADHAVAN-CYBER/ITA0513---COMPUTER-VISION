import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os, math
from common import ensure_dir, save_csv

# Task 10: re-apply/adapt for new constraints

def main():
    ensure_dir('results/tables')

    # changed assumptions
    changes=[
        {'assumption':'Smallest defect size','original':'0.4 mm','new':'0.1 mm (foil pin-hole) + coating cracks','impact':'Resolution must increase 4x in linear sampling; optics/lighting must reveal pinholes/cracks','status':'INVALID'},
        {'assumption':'Belt speed','original':'0.4 m/s','new':'0.8 m/s','impact':'Motion blur doubles for same exposure; line rate doubles','status':'INVALID'},
        {'assumption':'Illumination','original':'Indoor hall fluorescents, controllable dome','new':'Large windows + daylight variation','impact':'Enclosure/hood required; stronger ambient rejection; auto-exposure/strobe','status':'INVALID'},
        {'assumption':'Imaging mode','original':'Reflected-light only','new':'Reflected + back-lighting (transmission) for coating cracks','impact':'Need second illumination/camera or dual-mode capture','status':'INVALID'},
        {'assumption':'Decision time','original':'0.6 s (gate 0.3m at 0.4m/s=0.75s travel)','new':'0.375 s travel (0.3m at 0.8m/s); keep decision <0.3s margin','impact':'Tighter latency budget','status':'TIGHTER'},
        {'assumption':'Data volume','original':'2MP 8-bit, 4 strips/s','new':'Higher res and/or dual images, 4 strips/s still but faster belt','impact':'Storage/throughput pressure; need ROI/compression','status':'WORSE'},
        {'assumption':'Budget / PC','original':'₹2,00,000, 4-core 16GB no GPU','new':'Same budget and same PC','impact':'Cannot buy premium telecentric+6MP+line-scan easily; must prioritize','status':'FIXED CONSTRAINT'},
    ]
    save_csv(changes,'results/tables/task10_changed_assumptions.csv')

    # recalculations
    # for 0.1mm defect: need >=2 px across defect (Nyquist), prefer 3-4
    defect=0.1
    for res_name,w in [('1600px (old 2MP)',1600),('2448px (5MP)',2448),('3200px (6MP)',3200),('4096px line-scan width',4096)]:
        mm_per_px=120.0/w
        px_def=defect/mm_per_px
    calc=[]
    for res_name,w,h in [('Old 1600x1200',1600,1200),('3200x2400 8MP-ish',3200,2400),('2448x2048 5MP',2448,2048),('4096x1 line-scan',4096,1)]:
        mm_per_px=120.0/w
        px_def=0.1/mm_per_px
        blur_01ms = 800.0 * 0.0001 # mm
        blur_px = blur_01ms/mm_per_px
        line_rate = 800.0/mm_per_px if h==1 else None
        fps_needed = 4
        mp = w*(h if h!=1 else 1200)/1e6
        calc.append({'configuration':res_name,'mm_per_px':round(mm_per_px,5),'px_across_0_1mm':round(px_def,3),'nyquist_met_2px':px_def>=2,'blur_mm_at_0_1ms_0_8mps':round(blur_01ms,4),'blur_px_at_0_1ms':round(blur_px,3),'blur_less_than_defect':blur_01ms < 0.1,'line_rate_lines_per_s':round(line_rate,1) if line_rate else 'N/A (area-scan)','notes':'Area-scan' if h!=1 else 'Line-scan builds 2D'})
    save_csv(calc,'results/tables/task10_recalculations.csv')

    # motion blur table at 0.8 m/s
    blur_rows=[]
    for exp_ms in [0.05,0.1,0.2,0.5,1.0]:
        blur_mm = 800.0*exp_ms/1000
        blur_rows.append({'exposure_ms':exp_ms,'belt_speed_m/s':0.8,'blur_mm':round(blur_mm,4),'detect_0_1mm':blur_mm<0.1,'detect_0_4mm':blur_mm<0.4})
    save_csv(blur_rows,'results/tables/task10_blur_0p8mps.csv')

    # strategies
    strategies=[
        {'strategy':'A. Retain + ROI processing','description':'Keep 2MP global-shutter + dome; shorten strobe to 0.05-0.1ms; crop ROI; block windows with hood','0_1mm_detection':'NO - 2MP gives 1.33 px across 0.1mm (fails Nyquist)','transmission_cracks':'NO - no back-light/camera','decision_time':'YES (~30ms)','storage':'OK','cost':'Within budget','robustness':'Better with hood, but resolution insufficient'},
        {'strategy':'B. Modify sampling/acquisition','description':'Upgrade to 5MP global-shutter (2448px width) + shorter strobe + enclosed hood + 10/12-bit for cracks; keep one camera','0_1mm_detection':'Marginal - 2.04 px across 0.1mm (just meets Nyquist, borderline)','transmission_cracks':'Partial - can add back-light strobe alternating frames but needs sync','decision_time':'YES (~50-80ms)','storage':'Higher but manageable with ROI','cost':'Tight but possible (~₹1.8L)','robustness':'Good if enclosed'},
        {'strategy':'C. Redesign sensing (dual-mode)','description':'Reflected-light 5MP area-scan for surface/pinholes + back-lit line/area module for transmission cracks inside enclosed hood; encoder sync; 2MP ROI for old checks','0_1mm_detection':'YES if 5MP used (2.04px) or 4K line-scan (3.4px); use 4K line for pinholes','transmission_cracks':'YES - back-light makes cracks/pinholes visible','decision_time':'Tight but possible with ROI/2-core pipeline (~100-200ms)','storage':'High; need ROI + lossless compression','cost':'Challenging within ₹2L; requires careful selection','robustness':'Best for new defects; more complex'},
    ]
    save_csv(strategies,'results/tables/task10_strategies.csv')

    # final recommendation
    final=[
        {'item':'Final recommendation','value':'Strategy B+ (modified acquisition) as minimum; Strategy C if budget can be stretched by reuse'},
        {'item':'Camera','value':'5MP global-shutter CMOS (e.g., Basler acA2440, ~₹45-60k used/refurb or lower-cost Hikvision) giving 2448px across 120mm = 0.049 mm/px (2.04 px per 0.1mm)'},
        {'item':'Lighting','value':'Enclosed hood blocking daylight + diffuse dome LED strobe for reflected mode + pulsed back-light panel for transmission mode (alternate frames)'},
        {'item':'Exposure','value':'<=0.1 ms strobe (blur 0.08mm < 0.1mm at 0.8 m/s)'},
        {'item':'Optics','value':'16mm fixed lens, calibrated; telecentric not feasible in budget'},
        {'item':'Processing','value':'ROI crop, 8-bit for surface checks, 12-bit capture for crack channel; multithreaded OpenCV; reject obvious pass early'},
        {'item':'Storage','value':'Lossless PNG of ROI only; ~1-2MB/frame * 4*3600*16*30 = ~11-22 TB/30days full-frame too big; so store ROI+metadata (~200-400KB) => ~2.6-5.3 TB; use 4TB HDD or keep 30 days ROI only'},
        {'item':'Why not A','value':'Cannot detect 0.1mm (1.33px) and cannot see transmission cracks'},
        {'item':'Why not full C','value':'Dual-camera line-scan + telecentric exceeds ₹2L and CPU limits; but C\'s back-light idea is adopted'},
        {'item':'Unsuitable condition','value':'If defect falls below 0.08mm, belt exceeds 1.2 m/s, or tablets overlap in 3D causing occlusion, this front-end is no longer reliable'},
    ]
    save_csv(final,'results/tables/task10_final_recommendation.csv')

    # ML / few-shot note
    ml=[
        {'aspect':'Few-shot foundation model (e.g., DINOv2 features + linear probe)','assessment':'Useful for new defect types with 10-50 samples; faster than training from scratch'},
        {'aspect':'Domain shift','assessment':'High risk: lighting/camera/speed change invalidates old features; must recalibrate'},
        {'aspect':'False accept/reject','assessment':'Must measure on held-out real production images; cannot rely on synthetic only'},
        {'aspect':'Traceability/audit','assessment':'Store raw image, model version, threshold, confidence, and decision; keep rule-based fallback'},
        {'aspect':'Recommendation','assessment':'Use as assist layer, not sole reject authority, until validated to <0.5% escape rate'},
    ]
    save_csv(ml,'results/tables/task10_fewshot_assessment.csv')

    print('Task 10 done')

if __name__=='__main__':
    main()
