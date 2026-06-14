from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from scipy.ndimage import binary_dilation, binary_erosion
from shapely.affinity import translate
from shapely.geometry import mapping
from shapely.validation import make_valid

from bhume import load, score, write_predictions
from bhume.geo import geom_to_imagery_crs, open_imagery



LOCAL_SEARCH_M = 6.0       
PATCH_PAD_M = 10.0         
SHARPNESS_FLAG = 1.4      
COVERAGE_FLAG = 0.015     
AREA_RATIO_LO = 0.55       
AREA_RATIO_HI = 1.8


SHARPNESS_LO, SHARPNESS_HI = 1.5, 4.0   
CONF_LO, CONF_HI = 0.35, 0.9
LOCAL_SHIFT_OK_FRAC = 0.4
LOCAL_SHIFT_BAD_FRAC = 0.9


def _utm_for(geom):
    lon = geom.centroid.x
    return f'EPSG:{32600 + int((lon + 180) // 6) + 1}'


def estimate_global_shift(village):
    """Median (dx, dy) in metres, from official -> truth, over example truths."""
    truths = village.example_truths
    utm = _utm_for(truths.geometry.iloc[0])
    official_u = village.plots.to_crs(utm)
    truth_u = truths.to_crs(utm)

    dxs, dys = [], []
    for pn in truths.index:
        if pn in official_u.index:
            o = official_u.loc[pn, 'geometry'].centroid
            t = truth_u.loc[pn, 'geometry'].centroid
            dxs.append(t.x - o.x)
            dys.append(t.y - o.y)
    return float(np.median(dxs)), float(np.median(dys))


def local_refine(bsrc, geom_imagery, dx_global, dy_global, res):
    """Search a small window around (geom + global shift) for the translation that
    best aligns the plot's outline with boundaries.tif edge pixels.

    Returns (dx_local_m, dy_local_m, sharpness, coverage). dx/dy are *additional*
    offsets on top of the global shift.
    """
    g = translate(geom_imagery, dx_global, dy_global)

    search_px = max(1, int(round(LOCAL_SEARCH_M / res)))
    pad = PATCH_PAD_M + LOCAL_SEARCH_M

    minx, miny, maxx, maxy = g.bounds
    window = from_bounds(minx - pad, miny - pad, maxx + pad, maxy + pad, transform=bsrc.transform)
    win_transform = bsrc.window_transform(window)
    try:
        patch = bsrc.read(1, window=window).astype(np.float64) / 255.0
    except Exception:
        return 0.0, 0.0, 0.0, 0.0

    H, W = patch.shape
    if H < 3 or W < 3:
        return 0.0, 0.0, 0.0, 0.0

    mask = rasterize([(mapping(g), 1)], out_shape=(H, W), transform=win_transform, fill=0, dtype='uint8')
    edge = (mask.astype(int) - binary_erosion(mask).astype(int)).clip(0, 1)
    edge_d = binary_dilation(edge, iterations=1).astype(np.float64)

    if edge_d.sum() == 0:
        return 0.0, 0.0, 0.0, float(patch.mean())

    scores = {}
    for sy in range(-search_px, search_px + 1):
        for sx in range(-search_px, search_px + 1):
            shifted = np.roll(np.roll(edge_d, sy, axis=0), sx, axis=1)
            scores[(sx, sy)] = float((shifted * patch).sum())

    vals = np.array(list(scores.values()))
    best = max(scores, key=scores.get)
    best_score = scores[best]
    mean_score, std_score = vals.mean(), vals.std()
    sharpness = (best_score - mean_score) / (std_score + 1e-6)

    dx_local = best[0] * res
    dy_local = -best[1] * res  # raster row increases downward
    coverage = float(patch.mean())
    return dx_local, dy_local, sharpness, coverage


def area_ratio(row):
    rec = row.get('recorded_area_sqm')
    pk_ha = row.get('pot_kharaba_ha')
    map_area = row.get('map_area_sqm')
    if rec is None or (isinstance(rec, float) and np.isnan(rec)):
        return None
    pk = (pk_ha * 10000.0) if (pk_ha is not None and not (isinstance(pk_ha, float) and np.isnan(pk_ha))) else 0.0
    total_recorded = rec + pk
    if total_recorded <= 0 or map_area is None:
        return None
    return float(map_area) / float(total_recorded)


def confidence_from(sharpness, coverage, ratio, local_shift_m):
   
    s = max(0.0, min(1.0, (sharpness - SHARPNESS_LO) / (SHARPNESS_HI - SHARPNESS_LO)))
    conf = CONF_LO + s * (CONF_HI - CONF_LO)
    if coverage < COVERAGE_FLAG * 3:
        conf *= 0.7
    if ratio is not None:
        dev = abs(ratio - 1.0)
        if dev > 0.25:
            conf *= max(0.5, 1.0 - (dev - 0.25))
    ok_m = LOCAL_SHIFT_OK_FRAC * LOCAL_SEARCH_M
    bad_m = LOCAL_SHIFT_BAD_FRAC * LOCAL_SEARCH_M
    if local_shift_m > ok_m:
        frac = min(1.0, (local_shift_m - ok_m) / (bad_m - ok_m))
        conf *= (1.0 - 0.5 * frac)
    return float(max(0.0, min(1.0, conf)))


def solve(village_dir: str):
    village = load(village_dir)
    plots = village.plots

    gdx, gdy = estimate_global_shift(village)
    print(f'global shift: dx={gdx:.2f}m dy={gdy:.2f}m')

    utm = _utm_for(plots.geometry.iloc[0])
    plots_u = plots.to_crs(utm)

    records = []
    with open_imagery(village.imagery_path) as isrc, open_imagery(village.boundaries_path) as bsrc:
        b_res = bsrc.res[0]
        for pn in plots.index:
            row = plots.loc[pn]
            geom4326 = row.geometry
            geom_u = plots_u.loc[pn, 'geometry']

            ratio = area_ratio(row)

            if ratio is not None and not (AREA_RATIO_LO <= ratio <= AREA_RATIO_HI):
                records.append({
                    'plot_number': pn,
                    'status': 'flagged',
                    'confidence': None,
                    'method_note': f'area ratio {ratio:.2f} far from 1.0 — looks like an area '
                                    f'problem, not placement; left as official',
                    'geometry': geom4326,
                })
                continue

            g_img = geom_to_imagery_crs(bsrc, geom4326)
            dxl, dyl, sharpness, coverage = local_refine(bsrc, g_img, gdx, gdy, b_res)

            no_signal = (coverage < COVERAGE_FLAG and sharpness < SHARPNESS_FLAG)
            if no_signal:
                records.append({
                    'plot_number': pn,
                    'status': 'flagged',
                    'confidence': None,
                    'method_note': 'no boundary-hint signal near this plot — kept as official',
                    'geometry': geom4326,
                })
                continue

            total_dx = gdx + dxl
            total_dy = gdy + dyl
            new_geom_u = translate(geom_u, total_dx, total_dy)
            if not new_geom_u.is_valid:
                new_geom_u = make_valid(new_geom_u)

            conf = confidence_from(sharpness, coverage, ratio, (dxl**2 + dyl**2) ** 0.5)
            records.append({
                'plot_number': pn,
                'status': 'corrected',
                'confidence': round(conf, 3),
                'method_note': (
                    f'global shift dx={gdx:.1f} dy={gdy:.1f} + local refine '
                    f'dx={dxl:.1f} dy={dyl:.1f} (sharpness={sharpness:.2f}, '
                    f'coverage={coverage:.3f}, area_ratio='
                    f'{"n/a" if ratio is None else f"{ratio:.2f}"})'
                ),
                'geometry': new_geom_u,
            })

    gdf = gpd.GeoDataFrame(records)
    corrected_mask = gdf['status'] == 'corrected'
    corr = gpd.GeoDataFrame(gdf[corrected_mask], geometry='geometry', crs=utm).to_crs('EPSG:4326')
    flagged = gpd.GeoDataFrame(gdf[~corrected_mask], geometry='geometry', crs='EPSG:4326')
    out = gpd.GeoDataFrame(
        gpd.pd.concat([corr, flagged], ignore_index=True),
        geometry='geometry', crs='EPSG:4326',
    )

    n_corr = (out['status'] == 'corrected').sum()
    n_flag = (out['status'] == 'flagged').sum()
    print(f'{n_corr} corrected, {n_flag} flagged (of {len(out)})')

    out_path = write_predictions(Path(village_dir) / 'predictions.geojson', out)
    print(f'wrote {out_path}')

    print()
    print(score(out, village))


if __name__ == '__main__':
    solve(sys.argv[1] if len(sys.argv) > 1 else 'data/Malatavadi')