# islands-of-the-salish-sea
100 Largest Islands of the Salish Sea (poster + scripts to regenerate it)

## Reproducing the poster (v1.1.0)

### Step 1 — Layout + labels

```bash
python3 draw_islands.py \
  --page-width 330.2 --page-height 482.6 \
  --margin 12.7 \
  --exclude "Harbor Island,Penn Islands,Copeland Islands,Secretary Islands" \
  --merge-islands "Vashon Island+Maury Island:Vashon / Maury" \
  --title-size 42 --title-wrap 25 \
  --subtitle-wrap 54 \
  --break-after "west redonda,nelson,maurelle,anderson,decatur,mink,protection" \
  --row-buffers "12,8,4,4,4,4,4,4,4" \
  --row-paddings "12,8,4,5,8,10,10,10" \
  --label-size 7 \
  --justify-from-row 3 \
  --justify-margin 19.05 \
  --justify-row2-margin 28 \
  --expand-to-margins \
  --snap-top \
  --island-offsets "Lasqueti Island:6,0;Gambier Island:4,0;Bainbridge Island:2,0;Vashon / Maury:-2,0;East Redonda Island:-6,0" \
  --label-offsets "Whidbey Island:0,-12.7;Texada Island:12.7,-5;Quadra Island:12.7,0;West Redonda Island:6.35,0;Orcas Island:0,6.35;Camano Island:0,-6.35;Galiano Island:0,-1.35;Valdes Island:0,-1.35;Lummi Island:0,-3.175;North Thormanby Island:0,1.175" \
  --label-no-split "West Redonda Island" \
  --hillshade-relievo hillshade_relievo_v1.1.png \
  --hillshade-blend multiply --hillshade-alpha 0.5 \
  --hillshade-shadow 0.2 --hillshade-highlight 0.55 \
  --cc-badge cc_by_sa.png \
  --output poster_v1.1.png --dpi 300
```

### Step 2 — Build the Blender hillshade (required before Step 1)

**2a. Export composite DEM** (uses same layout parameters as draw_islands.py):

```bash
.venv/bin/python3 export_composite_dem.py \
  --page-width 330.2 --page-height 482.6 \
  --margin 12.7 \
  --exclude "Harbor Island,Penn Islands,Copeland Islands,Secretary Islands" \
  --merge-islands "Vashon Island+Maury Island:Vashon / Maury" \
  --break-after "west redonda,nelson,maurelle,anderson,decatur,mink,protection" \
  --row-buffers "12,8,4,4,4,4,4,4,4" \
  --row-paddings "12,8,4,5,8,10,10,10" \
  --label-size 7 \
  --justify-from-row 3 \
  --justify-margin 19.05 \
  --justify-row2-margin 28 \
  --expand-to-margins \
  --snap-top \
  --island-offsets "Lasqueti Island:6,0;Gambier Island:4,0;Bainbridge Island:2,0;Vashon / Maury:-2,0;East Redonda Island:-6,0" \
  --output composite_dem_v1.1.tif
```

**2b. Add +30 m elevation bias** (gives flat islands a cliff edge for cast shadows):

```python
import numpy as np
from osgeo import gdal

src = gdal.Open("composite_dem_v1.1.tif")
arr = src.GetRasterBand(1).ReadAsArray().astype(np.float32)
arr[arr > 0.0] += 30.0
ds = gdal.GetDriverByName("GTiff").Create(
    "composite_dem_v1.1_plus30.tif", src.RasterXSize, src.RasterYSize, 1,
    gdal.GDT_Float32, options=["COMPRESS=LZW", "TILED=YES", "BIGTIFF=IF_NEEDED"])
ds.SetGeoTransform(src.GetGeoTransform()); ds.SetProjection(src.GetProjection())
ds.GetRasterBand(1).WriteArray(arr); ds.FlushCache()
```

**2c. Run Relievo/Blender**:

```bash
.venv/bin/relievo \
  --dem composite_dem_v1.1_plus30.tif \
  --template relief.blend \
  --output hillshade_relievo_v1.1.png \
  --blender /Applications/Blender.app/Contents/MacOS/Blender \
  --light-azimuth 200 --light-altitude 10 \
  --exaggeration 0.2 --max-size 4096 --samples 64 \
  --filter-values "0:"
```

### Layout row breakdown (8 rows)

| Row | Islands |
|-----|---------|
| 1 | Whidbey → West Redonda |
| 2 | Sonora → Nelson |
| 3 | Camano → Maurelle (Vashon/Maury merged) |
| 4 | Gabriola → Anderson |
| 5 | Shaw → Decatur |
| 6 | Ahgykson → Mink |
| 7 | Twin → Protection |
| 8 | Tumbo → Ketron |

---

## Reproducing the poster (v1.0.0)

### Step 1 — Layout + labels

```bash
python3 draw_islands.py \
  --page-width 330.2 --page-height 482.6 \
  --margin 12.7 \
  --exclude "Harbor Island,Penn Islands,Copeland Islands,Secretary Islands" \
  --title-size 42 --title-wrap 25 \
  --subtitle-wrap 54 \
  --break-after "west redonda,nelson,maurelle,sidney,newcastle,coal" \
  --row-buffers "12,8,4,4,4,4,4,4,4" \
  --row-paddings "12,8,4,5,8,10,10,10" \
  --label-size 7 \
  --justify-from-row 3 \
  --justify-margin 19.05 \
  --justify-row2-margin 28 \
  --expand-to-margins \
  --snap-top \
  --label-offsets "Whidbey Island:0,-12.7;Texada Island:12.7,-5;Quadra Island:12.7,0;West Redonda Island:6.35,0;Orcas Island:0,6.35;Camano Island:0,-6.35;Galiano Island:0,-1.35;Valdes Island:0,-1.35;Lummi Island:0,-3.175;North Thormanby Island:0,1.175" \
  --label-no-split "West Redonda Island" \
  --hillshade-relievo hillshade_relievo_az200_exag02.png \
  --hillshade-blend multiply --hillshade-alpha 0.5 \
  --hillshade-shadow 0.2 --hillshade-highlight 0.55 \
  --cc-badge cc_by_sa.png \
  --output poster_v1.png --dpi 300
```

### Step 2 — Build the Blender hillshade (required before Step 1)

**2a. Export composite DEM** (uses same layout parameters as draw_islands.py):

```bash
.venv/bin/python3 export_composite_dem.py \
  --page-width 330.2 --page-height 482.6 \
  --margin 12.7 \
  --exclude "Harbor Island,Penn Islands,Copeland Islands,Secretary Islands" \
  --break-after "west redonda,nelson,maurelle,sidney,newcastle,coal" \
  --row-buffers "12,8,4,4,4,4,4,4,4" \
  --row-paddings "12,8,4,5,8,10,10,10" \
  --label-size 7 \
  --justify-from-row 3 \
  --justify-margin 19.05 \
  --justify-row2-margin 28 \
  --expand-to-margins \
  --snap-top \
  --output composite_dem.tif
```

**2b. Add +30 m elevation bias** (gives flat islands a cliff edge for cast shadows):

```python
# python3 add_elevation_bias.py  — or run inline:
import numpy as np
from osgeo import gdal
# ... see project notes
```

**2c. Run Relievo/Blender**:

```bash
.venv/bin/relievo \
  --dem composite_dem_plus30.tif \
  --template relief.blend \
  --output hillshade_relievo_az200_exag02.png \
  --blender /Applications/Blender.app/Contents/MacOS/Blender \
  --light-azimuth 200 --light-altitude 10 \
  --exaggeration 0.2 --max-size 4096 --samples 64 \
  --filter-values "0:"
```

### Layout row breakdown (8 rows)

| Row | Islands |
|-----|---------|
| 1 | Whidbey → West Redonda |
| 2 | Sonora → Nelson |
| 3 | Camano → Maurelle |
| 4 | Gabriola → Anderson |
| 5 | Shaw → Sidney |
| 6 | Decatur → Newcastle |
| 7 | Mink → Coal |
| 8 | Protection → Johns |

---

## Index Map (experimental / in-progress)

`index_map.py` generates a small geographic reference map showing all 100 islands at their true positions, with numbered circles and leader lines.

**Status:** in-progress / experimental — not currently planned for poster inclusion. The minimalist design of the poster would be disrupted by the density of numbered markers; this script is kept here as a starting point for future exploration.

```bash
python3 index_map.py [--output index_map.png] [--dpi 250]
```

![Index map](index_map.png)
