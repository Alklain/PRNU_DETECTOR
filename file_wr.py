
from PIL import Image
from pathlib import Path
Path("real").mkdir(exist_ok=True)
for p in sorted(Path("real").glob("*.JPG"))[:5]:
    Image.open(p).save(f"real/{p.stem}.png")


Path("synthetic").mkdir(exist_ok=True)
for p in sorted(Path("synthetic").glob("*.png"))[:5]:
    Image.open(p).convert("RGB").save(f"synthetic/{p.stem}.jpg", quality=92)

# 3) прогнать анализ на обеих
#python analyze_dataset.py --real-dir real_png --synthetic-dir synthetic_jpg --out features_swap.csv