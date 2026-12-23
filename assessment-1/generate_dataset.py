import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from common import generate_dataset, save_csv, ensure_dir
import os

def main():
    out = os.path.join('data', 'generated')
    manifest = generate_dataset(out, n=40, img_w=1600, img_h=1200)
    save_csv(manifest, os.path.join('results', 'tables', 'dataset_manifest.csv'))
    print(f'Generated {len(manifest)} images in {out}')

if __name__ == '__main__':
    main()
