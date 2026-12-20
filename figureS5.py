"""Calculate terrain slopes, select candidate work stations and draw Figure S5."""

from gravitydata import read_numeric, write_table, write_grid, terrain_grid

from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import generic_filter
from figure2 import target_windows


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"


RADIUS_M = 1_737_400.0


WINDOW_HALF_WIDTH_DEG = 1.5


STATION_SEARCH_KM = 1.0


STATION_SUPPORT_KM = 0.15


def sites_for(data):
    return [(r['domain'],r['lon']%360,r['lat']) for r in target_windows(data)]


def ldem16_patches(data, full_windows=False):
    """Extract native slope windows from the retained Rima Bode LDEM16 crop."""
    sx,sy,image=terrain_grid()
    ppd,scale_m=16,0.5
    for name, lon, lat in sites_for(data):
        row = int(np.floor((90. - lat) * ppd))
        column = int(np.floor(lon * ppd))
        pad = int(np.ceil(WINDOW_HALF_WIDTH_DEG * ppd)) + 2 if full_windows else 5
        r = np.arange(row - pad, row + pad + 1)
        c = np.arange(column - pad, column + pad + 1)
        x = (c + 0.5) / ppd
        y = 90. - (r + 0.5) / ppd
        ix = np.searchsorted(sx, (x+180.)%360.-180.)
        iy = np.searchsorted(sy, y)
        z = scale_m * image[np.ix_(iy,ix)].astype(float)
        yield name, x, y, z


def sldem2015_patches(data):
    """Read the native PDS SLDEM2015 windows (heights stored in metres)."""
    for name, _, _ in sites_for(data):
        table = read_numeric(data / 'native_512_patches.xls', name)
        # The original tile latitude order can be descending.
        _, ix = np.unique(table[:,0], return_index=True)
        _, iy = np.unique(table[:,1], return_index=True)
        lon, lat = table[np.sort(ix),0], table[np.sort(iy),1]
        yield name, lon, lat, table[:,2].reshape(len(lat),len(lon))


def slope_grid(longitude_deg, latitude_deg, elevation_m):
    """Use centred differences along east and north on a lunar sphere."""
    lon = np.deg2rad(longitude_deg)
    lat = np.deg2rad(latitude_deg)
    z = np.asarray(elevation_m, dtype=float)
    north = (z[2:, 1:-1] - z[:-2, 1:-1]) / (RADIUS_M * (lat[2:] - lat[:-2]))[:, None]
    east = (z[1:-1, 2:] - z[1:-1, :-2]) / (
        RADIUS_M * np.cos(lat[1:-1])[:, None] * (lon[2:] - lon[:-2])
    )
    return np.rad2deg(np.arctan(np.hypot(east, north)))


def distance_km(lon, lat, center_lon, center_lat):
    dlon = np.deg2rad(lon - center_lon)
    dlat = np.deg2rad(lat - center_lat)
    haversine = np.sin(dlat / 2) ** 2 + (
        np.cos(np.deg2rad(center_lat)) * np.cos(np.deg2rad(lat)) * np.sin(dlon / 2) ** 2
    )
    return 2 * (RADIUS_M / 1000) * np.arcsin(np.sqrt(haversine))


def choose_stations(patches, centers):
    """Rank supported low-slope patches close to the original science centres."""
    sites = {name: (lon, lat) for name, lon, lat in centers}
    rows = []
    for name, lon, lat, height in patches:
        cx, cy = sites[name]
        slope = slope_grid(lon, lat, height)
        lon, lat = lon[1:-1], lat[1:-1]
        dx = np.median(np.abs(np.diff(lon))) * np.pi / 180 * RADIUS_M / 1000 * np.cos(np.deg2rad(cy))
        dy = np.median(np.abs(np.diff(lat))) * np.pi / 180 * RADIUS_M / 1000
        edge_px = int(np.ceil(STATION_SUPPORT_KM / min(dx, dy)))
        offsets = np.arange(-edge_px, edge_px + 1)
        footprint = np.hypot(dy * offsets[:, None], dx * offsets) <= STATION_SUPPORT_KM
        p90 = generic_filter(slope, lambda window: np.quantile(window, .9),
                             footprint=footprint, mode="constant", cval=np.nan)
        distances = distance_km(lon[None, :], lat[:, None], cx, cy)
        candidate = np.isfinite(p90) & (distances <= STATION_SEARCH_KM)
        rr, cc = np.where(candidate)
        rank = np.lexsort((distances[candidate], p90[candidate]))
        y, x = rr[rank[0]], cc[rank[0]]
        nearest = np.unravel_index(np.argmin(distances), distances.shape)
        rows.append(dict(
            target=name, longitude_deg_E=float(lon[x] % 360), latitude_deg_N=float(lat[y]),
            original_centre_longitude_deg_E=cx, original_centre_latitude_deg_N=cy,
            displacement_from_centre_km=float(distances[y, x]),
            native_station_cell_slope_deg=float(slope[y, x]), station_patch_p90_deg=float(p90[y, x]),
            original_centre_cell_slope_deg=float(slope[nearest]),
            original_centre_patch_p90_deg=float(p90[nearest]),
            complete_native_slopes_used=int(footprint.sum()), station_patch_radius_km=STATION_SUPPORT_KM,
            origin_search_radius_km=STATION_SEARCH_KM,
        ))
    return rows


def full_windows(patches, product, centers):
    sites = {name: (lon, lat) for name, lon, lat in centers}
    mapped = []
    rows = []
    for name, lon, lat, height in patches:
        cx, cy = sites[name]
        slope = slope_grid(lon, lat, height)
        lon, lat = lon[1:-1], lat[1:-1]
        columns = np.abs(lon - cx) <= WINDOW_HALF_WIDTH_DEG
        rows_in_window = np.abs(lat - cy) <= WINDOW_HALF_WIDTH_DEG
        values = slope[np.ix_(rows_in_window, columns)]
        weights = np.broadcast_to(np.cos(np.deg2rad(lat[rows_in_window]))[:, None], values.shape)
        rows.append(dict(
            target=name, product=product, centre_longitude_deg_E=cx, centre_latitude_deg_N=cy,
            window_half_width_deg=WINDOW_HALF_WIDTH_DEG,
            pixel_spacing_north_m=RADIUS_M * abs(float(np.deg2rad(lat[1] - lat[0]))),
            pixel_spacing_east_m=RADIUS_M * abs(float(np.deg2rad(lon[1] - lon[0]))) * np.cos(np.deg2rad(cy)),
            area_weighted_mean_slope_deg=float(np.average(values, weights=weights)),
            maximum_cell_slope_deg=float(values.max()), median_cell_slope_deg=float(np.median(values)),
            p90_cell_slope_deg=float(np.quantile(values, .90)), sample_count=values.size,
        ))
        mapped.append((name, lon, lat, slope, cx, cy))
    return rows, mapped


def plot_full_slopes(maps, stations, output, *, name="LandingTerrain_Slope"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    cmap = LinearSegmentedColormap.from_list(
        "terrain_slope", ["#f4f5e9", "#c5dcbd", "#69aa9b", "#337783", "#28395f", "#201737"]
    )
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(2, 2, figsize=(7.45, 6.20), layout="constrained")
        fig.get_layout_engine().set(h_pad=0.025, hspace=0.008)
        by_name = {row["target"]: row for row in stations}
        for i, (ax, (target, lon, lat, slope, cx, cy)) in enumerate(zip(axes.flat, maps, strict=True)):
            im = ax.pcolormesh(lon, lat, slope, shading="nearest", cmap=cmap, vmin=0, vmax=24, rasterized=True)
            row = by_name[target]
            sx, sy = row["longitude_deg_E"], row["latitude_deg_N"]
            ax.scatter(sx, sy, marker="D", s=37, c="#e84d45", edgecolors="white", lw=1, zorder=3)
            ax.text(.035,.965,chr(97+i),transform=ax.transAxes,va="top",fontweight="bold",
                    bbox=dict(fc="white",ec="none",alpha=.86,pad=1.3))
            ax.text(.96,.965,target,transform=ax.transAxes,va="top",ha="right",fontweight="bold",
                    bbox=dict(fc="white",ec="none",alpha=.86,pad=1.3))
            d=WINDOW_HALF_WIDTH_DEG
            ax.set(xlim=(cx-d,cx+d),ylim=(cy-d,cy+d),aspect=1/np.cos(np.deg2rad(cy)))
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value,pos: f"{value%360:g}°"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos: f"{value:g}°"))
            if i>=2: ax.set_xlabel("Longitude (°E)")
            if i%2==0: ax.set_ylabel("Latitude (°N)")
        cb = fig.colorbar(im,ax=axes,shrink=.87,aspect=25,pad=.035,extend="max",ticks=[0,4,8,12,16,20,24])
        cb.set_label("Terrain slope (°)")
        for suffix in ("png","svg"):
            fig.savefig(output / f"{name}.{suffix}",dpi=450,facecolor="white")
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = args.data_dir
    out = args.output_dir
    centers=sites_for(data)
    stations = choose_stations(list(sldem2015_patches(data)), centers)
    rows, maps = full_windows(ldem16_patches(data, full_windows=True), "LOLA LDEM16 (16 pixels per degree)", centers)
    write_table(out / "landing_stations.xlsx", stations,
                ('target', 'longitude_deg_E', 'latitude_deg_N', 'original_centre_longitude_deg_E',
                 'original_centre_latitude_deg_N', 'displacement_from_centre_km',
                 'native_station_cell_slope_deg', 'station_patch_p90_deg',
                 'original_centre_cell_slope_deg', 'original_centre_patch_p90_deg'))
    write_table(out / "landing_window_slopes.xlsx", rows)
    for name, lon, lat, slope, _, _ in maps:
        write_grid(out / f"slope_{name}.xlsx", lon, lat, slope_deg=slope)
    plot_full_slopes(maps, stations, out, name="figureS5")


if __name__ == "__main__":
    main()
