import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os, math
import cv2
import numpy as np
from common import ensure_dir, save_csv, mm_to_px

# Task 8: image formation models - perspective vs calibrated vs telecentric

def make_checkerboard(squares=(8,6), square_px=40):
    h=squares[1]*square_px; w=squares[0]*square_px
    board = np.zeros((h,w),dtype=np.uint8)
    for y in range(squares[1]):
        for x in range(squares[0]):
            if (x+y)%2==0:
                board[y*square_px:(y+1)*square_px, x*square_px:(x+1)*square_px]=255
    return board


def simulate_perspective_size(width_px_at_z, z_mm, delta_z_mm):
    # pinhole: x = f*X/Z, so pixel size scales with Z
    # apparent size ratio
    return width_px_at_z * (z_mm/(z_mm+delta_z_mm))


def flat_field_correction(img, illumination):
    # img = i*r; estimate i by heavy blur / provided illumination
    ill = illumination.astype(np.float32)
    ill = cv2.GaussianBlur(ill, (0,0), 31)
    ill = np.clip(ill, 1, 255)
    corrected = img.astype(np.float32) / ill * 128.0
    return np.clip(corrected,0,255).astype(np.uint8)


def main():
    ensure_dir('results/tables'); ensure_dir('results/figures')

    # focal length calculation
    # x = f * X / Z ; sensor width in pixels 1600, pixel pitch assume 3.45um (common 1/1.8")
    pixel_pitch_um = 3.45
    sensor_w_mm = 1600 * pixel_pitch_um / 1000.0
    Z = 300.0
    X = 120.0 # FOV width
    f_mm = Z * sensor_w_mm / X
    rows=[
        {'parameter':'FOV width (mm)','value':X},
        {'parameter':'Working distance Z (mm)','value':Z},
        {'parameter':'Sensor width (px)','value':1600},
        {'parameter':'Assumed pixel pitch (um)','value':pixel_pitch_um},
        {'parameter':'Sensor width (mm)','value':round(sensor_w_mm,3)},
        {'parameter':'Required focal length f (mm)','value':round(f_mm,3)},
        {'parameter':'Formula','value':'f = Z * sensor_width / FOV_width'},
    ]
    save_csv(rows,'results/tables/task8_focal_length.csv')

    # perspective size error: blister top is 6mm above foil plane
    # If calibrated at foil plane (Z=300), object at Z=294 appears larger
    base_px = mm_to_px(8.0, 1600) # 8mm tablet diameter at reference
    z_ref=300.0
    z_top=294.0 # 6mm closer
    size_at_top = base_px * (z_ref/z_top)
    error_px = size_at_top - base_px
    error_mm = error_px * (120.0/1600)
    err_rows=[
        {'case':'Tablet on foil plane (reference)','Z_mm':z_ref,'apparent_diameter_px':round(base_px,3),'apparent_diameter_mm':8.0,'error_mm':0.0},
        {'case':'Tablet top 6mm closer (PVC blister top)','Z_mm':z_top,'apparent_diameter_px':round(size_at_top,3),'apparent_diameter_mm':round(size_at_top*120/1600,4),'error_mm':round(error_mm,4)},
        {'case':'Telecentric lens (ideal)','Z_mm':'N/A','apparent_diameter_px':round(base_px,3),'apparent_diameter_mm':8.0,'error_mm':0.0},
    ]
    save_csv(err_rows,'results/tables/task8_perspective_error.csv')

    # simulate illumination non-uniformity and correction
    h,w=1200,1600
    y,x = np.mgrid[0:h,0:w]
    cx,cy=w/2,h/2
    illumination = 180 - 60*((x-cx)**2 + (y-cy)**2)/(cx**2+cy**2)
    illumination = np.clip(illumination, 60, 255).astype(np.uint8)
    # synthetic "reflectance" image (tablets)
    reflect = np.full((h,w), 120, dtype=np.uint8)
    cv2.circle(reflect,(500,400),60,220,-1)
    cv2.circle(reflect,(800,400),60,220,-1)
    cv2.circle(reflect,(1100,400),60,220,-1)
    # add a small defect (dark spot)
    cv2.circle(reflect,(800,400),6,110,-1)
    formed = (illumination.astype(np.float32)/255.0 * reflect.astype(np.float32))
    formed = np.clip(formed,0,255).astype(np.uint8)
    corrected = flat_field_correction(formed, illumination)
    cv2.imwrite('results/figures/task8_illumination_map.png', illumination)
    cv2.imwrite('results/figures/task8_formed_uneven.png', formed)
    cv2.imwrite('results/figures/task8_flat_field_corrected.png', corrected)

    # uniformity metric
    center = float(np.mean(illumination[550:650,750:850]))
    corner = float(np.mean(illumination[0:100,0:100]))
    uniformity = corner/center*100
    unif_rows=[
        {'metric':'Center mean intensity','value':round(center,2)},
        {'metric':'Corner mean intensity','value':round(corner,2)},
        {'metric':'Corner/Center uniformity (%)','value':round(uniformity,2)},
        {'metric':'After flat-field correction center mean','value':round(float(np.mean(corrected[550:650,750:850])),2)},
        {'metric':'After flat-field correction corner mean','value':round(float(np.mean(corrected[0:100,0:100])),2)},
    ]
    save_csv(unif_rows,'results/tables/task8_illumination_uniformity.csv')

    # configuration comparison
    comp=[
        {'configuration':'A. Ambient hall light + standard lens','size_error_mm_at_6mm_height':round(error_mm,4),'illumination_uniformity':'Poor (100Hz flicker, shadows, glare)','specular_glare':'High on foil/PVC','cost_inr':'Low (uses existing light)','notes':'Not suitable for foil; perspective error affects measurement'},
        {'configuration':'B. Diffuse dome LED + standard lens + calibration','size_error_mm_at_6mm_height':round(error_mm,4),'illumination_uniformity':'Good (diffuse dome) ~>90%','specular_glare':'Low (diffuse) ','cost_inr':'~40k-70k dome+controller','notes':'Best value; calibrate mm/px at known plane; correct residual with flat-field'},
        {'configuration':'C. Diffuse dome + telecentric lens','size_error_mm_at_6mm_height':0.0,'illumination_uniformity':'Good (dome)','specular_glare':'Low','cost_inr':'~1.2L-2L lens alone (may exceed budget)','notes':'Best measurement accuracy; expensive, larger/heavier'},
    ]
    save_csv(comp,'results/tables/task8_optics_lighting_comparison.csv')
    print('Task 8 done')

if __name__=='__main__':
    main()
