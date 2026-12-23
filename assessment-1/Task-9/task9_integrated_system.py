import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os
from common import ensure_dir, save_csv

# Task 9: integrated front-end comparison / decision table (synthesizes Tasks 1-8)

def main():
    ensure_dir('results/tables'); ensure_dir('results/figures')

    configs=[
        {'configuration':'A. Budget','components':'USB rolling-shutter 2MP (e.g., ELP/IDS USB, ~₹8k) + ambient hall light + 8mm lens (~₹3k) + no strobe','camera':'2MP rolling shutter USB','lighting':'Ambient fluorescent (100Hz flicker)','optics':'Standard lens, no calibration','storage':'8-bit JPEG','pipeline':'Low+Mid rule-based','est_cost_inr':'₹15,000','accuracy_risk':'High miss on glare/crack/motion blur','latency':'~15-30ms processing but motion blur risk','30day_storage_GB':'~3000 (JPEG ~1.5MB/frame, 16h/day)','robustness':'Poor (flicker, glare, blur at 4ms)','meets_0_5pct_escape':'NO (unreliable on subtle defects)','meets_0_6s':'Yes for compute, but bad captures'},
        {'configuration':'B. Balanced (Recommended)','components':'Basler/IDS global-shutter 2MP GigE (~₹35-55k) + diffuse dome LED + strobe controller (~₹45k) + 8-12mm lens (~₹8k) + encoder trigger (~₹5k) + mount/enclosure (~₹10k)','camera':'2MP global shutter GigE (1600x1200)','lighting':'Diffuse dome white LED + strobe','optics':'Standard lens + checkerboard calibration; mm/px known','storage':'8-bit lossless PNG/ROI crop','pipeline':'Low+Mid+High (rules + small ML classifier)','est_cost_inr':'₹1,20,000 - ₹1,60,000','accuracy_risk':'Low with calibration and controlled light','latency':'~20-40ms processing; strobe freeze','30day_storage_GB':'~2200 ROI-cropped PNG (manageable with 2TB)','robustness':'Good against glare/flicker/motion','meets_0_5pct_escape':'Likely YES with tuned rules+ML','meets_0_6s':'YES'},
        {'configuration':'C. Premium','components':'6MP/line-scan camera (~₹90k+) + telecentric lens (~₹1.2L) + 12-bit storage + dome/line light (~₹50k)','camera':'6MP or line-scan','lighting':'Diffuse dome/line + encoder-synced','optics':'Telecentric + calibration','storage':'12-bit/raw or 16-bit PNG','pipeline':'Low+Mid+High','est_cost_inr':'₹2,60,000+ (over budget)','accuracy_risk':'Very low measurement error','latency':'Higher for 6MP (~90ms) but within 0.6s','30day_storage_GB':'~8000+','robustness':'Excellent measurement; line-scan complex for color','meets_0_5pct_escape':'YES','meets_0_6s':'Marginal/Yes depends'},
    ]
    save_csv(configs,'results/tables/task9_configurations.csv')

    decision=[
        {'decision':'Inspection approach','chosen':'C. Automated CV (with human review for rejects)','justification':'Meets 4 strips/s, deterministic, full traceability; manual cannot sustain 8h at 4 strips/s','what_if_not':'Manual misses defects due to fatigue (regulator risk)'},
        {'decision':'Pipeline depth','chosen':'B/C hybrid: Low+Mid rules + lightweight ML for ambiguous cases','justification':'Rules are explainable for audit; ML handles glare/variant defects; low-only fails on glare/print','what_if_not':'Low-only gives false rejects on foil glare; pure black-box hard to audit'},
        {'decision':'Colour representation','chosen':'HSV primary + Lab DeltaE for QA reporting','justification':'HSV separates brightness; easy thresholds; Lab gives perceptual DeltaE for audit; RGB fails under lighting change','what_if_not':'RGB misclassifies under 2x lighting change'},
        {'decision':'Connectivity','chosen':'8-connectivity with area/morphology filtering','justification':'Tablets are round separated objects; 8-conn avoids fragmenting diagonal pixel contacts; area filter removes noise','what_if_not':'4-conn can split thin features; no morphology causes noise objects'},
        {'decision':'Sensor','chosen':'B. Global-shutter area-scan CMOS + LED strobe','justification':'Freezes motion (0.1ms blur 0.04mm < 0.4mm), no rolling skew, immune to 100Hz flicker when strobed','what_if_not':'Rolling shutter 4ms gives 1.6mm blur -> misses 0.4mm defects'},
        {'decision':'Resolution','chosen':'B. 1600x1200 (2MP)','justification':'5.33 px across 0.4mm defect (passes Nyquist); ~3.7MB/frame raw, manageable; 9ms processing','what_if_not':'0.3MP gives 2.13 px (borderline) and higher miss risk; 6MP exceeds storage/CPU margins'},
        {'decision':'Bit depth','chosen':'8-bit with controlled lighting (optionally 12-bit raw for crack audit)','justification':'8-bit adequate when dome lighting gives stable contrast; 12-bit safer for 8-12 level cracks but doubles storage','what_if_not':'5-bit causes contouring and can erase subtle cracks; unsafe for audit'},
        {'decision':'Optics/lighting','chosen':'B. Diffuse dome LED + standard lens + calibration','justification':'Removes glare/flicker; calibration controls mm/px; within budget; telecentric too expensive','what_if_not':'Ambient light causes glare and 100Hz flicker; no calibration makes mm measurements wrong'},
        {'decision':'Final config','chosen':'Configuration B (Balanced)','justification':'Meets 0.6s, fits <₹2L, 2MP gives 5.3px/defect, strobe freezes motion, dome removes glare, 2TB sufficient with ROI/lossless','what_if_not':'A fails quality; C exceeds budget'},
    ]
    save_csv(decision,'results/tables/task9_decision_table.csv')

    # block diagram as text artifact
    diagram = r"""
END-TO-END BLOCK DIAGRAM (Task 9 - Balanced Configuration B)

[Blister strip on conveyor] --(motion 0.4 m/s, encoder pulse)--> [Photoeye/Encoder trigger]
         |                                                             |
         v                                                             v
[Diffuse dome LED + strobe controller] <---- strobe pulse (0.1-0.3 ms) ----
         |
         v  (uniform diffuse light, low glare)
[Optics: fixed lens f~13.8mm, calibrated mm/px, working distance 300mm]
         |
         v  (optical image, perspective corrected by calibration/height control)
[Sensor: 2MP global-shutter CMOS, 1600x1200, Bayer RGGB]
         |
         v  (photon -> charge -> analog gain -> ADC 8/12-bit)
[Sampling/Quantization: 1600x1200 px, 0.075 mm/px, 8-bit/12-bit]
         |
         v  (digital image, BGR uint8)
[Edge PC: Python + OpenCV + NumPy]
   |-- Low-level:  cvtColor, GaussianBlur, flat-field correction, threshold
   |-- Mid-level:  morphology, connectedComponents, contours, HoughCircles, mean HSV/Lab
   |-- High-level: rule checks + small ML (kNN/SVM) -> class + confidence
         |
         v
[Decision: OK / MISSING / BROKEN / WRONG-COLOR / FOIL/PRINT DEFECT]
         |                                     |
         +--> [Pass conveyor]                  +--> [Reject gate signal + image/log saved]
                                                       (within 0.6 s)
[Storage: image + metadata + decision saved 30 days (2TB)]

TIME BUDGET (per strip, 0.6s limit)
- Trigger + strobe exposure: 0.3 ms
- Sensor readout + transfer (GigE): 10-30 ms
- Decode/copy: 2 ms
- Low-level preprocessing: 3 ms
- Mid-level segmentation/features: 8 ms
- High-level rules/ML: 2 ms
- Decision + I/O/log: 2 ms
- Total: ~27-47 ms (well within 600 ms)
"""
    with open('results/figures/task9_block_diagram.txt','w') as f: f.write(diagram)

    # transfer table
    transfer=[
        {'application':'Medical X-ray (chest/hand)','sensing_band':'X-ray (ionizing), attenuation-based detector','sampling':'High-res (e.g., 2k-4k), pixel pitch 0.1-0.2mm','quantization':'12-16 bit grayscale (high dynamic range)','formation_model':'Transmission: I = I0*exp(-integral mu dl); projection geometry','key_difference':'Transmission through body vs reflected light from blister'},
        {'application':'Satellite remote sensing','sensing_band':'Multispectral (VIS/NIR/SWIR/thermal)','sampling':'Ground sampling distance meters to sub-meter; pushbroom line-scan','quantization':'10-14 bit radiometric','formation_model':'Orthographic-like at large distance; radiance/reflectance with atmosphere','key_difference':'Very large distance, atmospheric effects, many bands'},
        {'application':'Vehicle number-plate recognition (ANPR)','sensing_band':'Visible or NIR (850nm) with IR illuminator','sampling':'1080p/2MP; enough pixels per character (Nyquist on stroke width)','quantization':'8-bit; sometimes HDR/WDR for headlights','formation_model':'Perspective pinhole; plate plane approx planar; motion blur critical','key_difference':'Outdoor uncontrolled lighting, fast-moving vehicles, OCR output'},
    ]
    save_csv(transfer,'results/tables/task9_application_transfer.csv')
    print('Task 9 done')

if __name__=='__main__':
    main()
