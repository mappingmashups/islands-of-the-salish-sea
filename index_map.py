#!/usr/bin/env python3
"""
index_map.py — geographic index showing all 100 islands at their true positions

Generates a small reference map with numbered dots for each island.
Labels are repelled off island polygons and each other, with leader lines
where a dot has moved significantly from its island centroid.

Status: in-progress / experimental — not currently planned for poster inclusion.

Usage:
    python3 index_map.py [--output index_map.png] [--dpi 250]
"""

import argparse
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.ops import unary_union, nearest_points
from shapely.geometry import Point, box
import draw_islands as di
import pandas as pd

NE_LAND = "/Users/alan/Documents/geodata/ne_10m_land/ne_10m_land.shp"
SS_LAND = "Salish_Sea_Bioregion_Land_7582340715414707696/SS_Land.shp"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="index_map.png")
    ap.add_argument("--dpi", type=int, default=250)
    args = ap.parse_args()

    # ── load islands (same pipeline as draw_islands.py v1.1) ─────────────────
    gdf = gpd.read_file("Salish_Sea_Islands_Only/Salish_Sea_Islands_Only.shp")
    gdf = gdf[gdf["Name"].notna()]
    exclude = {"Harbor Island", "Penn Islands", "Copeland Islands", "Secretary Islands"}
    gdf = gdf[~gdf["Name"].str.lower().isin({e.lower() for e in exclude})]
    gdf = di.split_rendezvous(gdf)

    va = gdf[gdf["Name"] == "Vashon Island"].iloc[0].copy()
    ma = gdf[gdf["Name"] == "Maury Island"].iloc[0]
    va["Name"] = "Vashon / Maury"
    va["geometry"] = unary_union([va.geometry, ma.geometry])
    va["Area_SqKm"] = va["Area_SqKm"] + ma["Area_SqKm"]
    gdf = gdf[~gdf["Name"].isin(["Vashon Island", "Maury Island"])].copy()
    gdf = gpd.GeoDataFrame(
        pd.concat([gdf, gpd.GeoDataFrame([va], crs=gdf.crs)], ignore_index=True),
        crs=gdf.crs)

    top = gdf.nlargest(100, "Area_SqKm").reset_index(drop=True)
    top["rank"] = top.index + 1
    wa = gpd.read_file("WA_County_Boundaries/WA_County_Boundaries.shp").to_crs(top.crs)
    top["country"] = top.geometry.apply(
        lambda g: "US" if g.intersects(wa.union_all()) else "CA")

    # ── project to Web Mercator ───────────────────────────────────────────────
    CRS = 3857
    top_wm  = top.to_crs(epsg=CRS)
    ss_land = gpd.read_file(SS_LAND).to_crs(epsg=CRS)
    ne_land = gpd.read_file(NE_LAND).to_crs(epsg=CRS)

    minx, miny, maxx, maxy = top_wm.total_bounds
    padx = (maxx - minx) * 0.05; pady = (maxy - miny) * 0.05
    minx -= padx; maxx += padx; miny -= pady; maxy += pady
    map_w = maxx - minx

    dot_r  = map_w * 0.018
    mini_r = map_w * 0.004
    min_sep = dot_r * 2.1

    aspect = (maxx - minx) / (maxy - miny)
    fig, ax = plt.subplots(figsize=(12 * aspect, 12))
    fig.patch.set_facecolor("#F4F1EA")
    ax.set_facecolor("#D6E4EF")
    ax.set_xlim(minx, maxx); ax.set_ylim(miny, maxy)
    ax.set_aspect("equal"); ax.axis("off")

    # ── land layers ───────────────────────────────────────────────────────────
    clip = box(minx, miny, maxx, maxy)
    ne_land[ne_land.intersects(clip)].plot(
        ax=ax, color="#E0DDD5", edgecolor="#3A4430", linewidth=0.3, zorder=1)
    ss_land.plot(ax=ax, color="#E8E4DB", edgecolor="#3A4430", linewidth=0.4, zorder=2)

    for _, row in top_wm.iterrows():
        color = "#B8C9A3" if row["country"] == "US" else "#C4CEC2"
        geom = row.geometry
        for poly in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
            ax.fill(*poly.exterior.xy, color=color, linewidth=0, zorder=3)

    # ── exclusion zone: union of all island polygons buffered by dot_r ────────
    print("Building exclusion zone…")
    exclusion = unary_union([g.buffer(dot_r * 1.05) for g in top_wm.geometry])
    exc_polys = (list(exclusion.geoms)
                 if exclusion.geom_type == "MultiPolygon" else [exclusion])

    def snap_outside(px, py):
        pt = Point(px, py)
        for poly in exc_polys:
            if poly.contains(pt):
                near = nearest_points(pt, poly.exterior)[1]
                dx = near.x - px; dy = near.y - py
                d = (dx**2 + dy**2)**0.5 or 1
                return near.x + dx/d * dot_r * 0.3, near.y + dy/d * dot_r * 0.3
        return px, py

    pts = [(row.geometry.centroid.x, row.geometry.centroid.y,
            int(row["rank"]), row["country"])
           for _, row in top_wm.iterrows()]
    pts.sort(key=lambda p: p[2])

    label_pos = [list(snap_outside(x, y)) for x, y, r, c in pts]

    # ── iterative repulsion ───────────────────────────────────────────────────
    print("Running repulsion…")
    for iteration in range(600):
        for i in range(len(label_pos)):
            for j in range(i + 1, len(label_pos)):
                dx = label_pos[i][0] - label_pos[j][0]
                dy = label_pos[i][1] - label_pos[j][1]
                dist = (dx**2 + dy**2)**0.5
                if dist < min_sep and dist > 0:
                    push = (min_sep - dist) / 2
                    label_pos[i][0] += dx/dist * push
                    label_pos[i][1] += dy/dist * push
                    label_pos[j][0] -= dx/dist * push
                    label_pos[j][1] -= dy/dist * push
        if iteration % 50 == 0:
            for i in range(len(label_pos)):
                label_pos[i][0], label_pos[i][1] = snap_outside(*label_pos[i])

    # ── draw ──────────────────────────────────────────────────────────────────
    print("Drawing…")
    for i, (cx, cy, rank, country) in enumerate(pts):
        lx, ly = label_pos[i]
        moved = ((lx - cx)**2 + (ly - cy)**2)**0.5 > dot_r * 0.5
        if moved:
            ax.add_patch(plt.Circle((cx, cy), mini_r, color="#3A4430", zorder=6))
            ax.plot([cx, lx], [cy, ly], color="#3A4430", linewidth=0.5, zorder=5)
        ax.add_patch(plt.Circle((lx, ly), dot_r, color="#3A4430", zorder=7))
        fs = 8.0 if rank < 10 else 6.5
        ax.text(lx, ly, str(rank), ha="center", va="center",
                fontsize=fs, color="#F4F1EA", fontweight="bold", zorder=8)

    plt.tight_layout(pad=0.2)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
