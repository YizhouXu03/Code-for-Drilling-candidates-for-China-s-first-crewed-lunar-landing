"""Calculate and map regional Bouguer gravity derivatives."""

from gravitydata import read_coefficients, read_numeric

from pathlib import Path
from figure2 import target_windows, read_region as read_gravity_region
from argparse import ArgumentParser
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib import patheffects


def read_region(path):
    a = read_numeric(path)
    lon = np.unique(a[:, 0])
    lat = np.unique(a[:, 1])
    return lon, lat, *(column.reshape(len(lat), len(lon)) for column in a[:, 2:].T)


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"


INK="#263343"


def save(fig,out,name):
    for suffix in ("svg","png"):
        fig.savefig(out/f"{name}.{suffix}",dpi=450,facecolor="white",bbox_inches="tight",pad_inches=.09)
    plt.close(fig)


def inside_label(ax,index):
    ax.text(.038,.958,chr(97+index),transform=ax.transAxes,ha="left",va="top",
            fontsize=11,fontweight="bold",zorder=12,
            bbox=dict(fc="white",ec="none",boxstyle="square,pad=.16",alpha=.88))


GRAVITY = LinearSegmentedColormap.from_list("gravity",["#15385e","#5d9bc3","#f7f7ed","#d18160","#8a241d"])


RADIAL = LinearSegmentedColormap.from_list("radial",["#2c2360","#657fb5","#f7f5ef","#c783a7","#772143"])


plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                     "font.size":8,"axes.labelsize":8,"axes.titlesize":8,
                     "axes.edgecolor":"#526375","axes.linewidth":.6,
                     "text.color":INK,"xtick.color":INK,"ytick.color":INK,
                     "svg.fonttype":"none","pdf.fonttype":42})


WINDOW_DEG = 1.5


PROPERTIES = (
    ("vertical_second_E", "Second vertical derivative", "E", GRAVITY, (-50, 50),
     (-50, -25, 0, 25, 50), "both"),
    ("tilt_deg", "Tilt angle", "°", RADIAL, (-90, 90), (-90, -45, 0, 45, 90), "neither"),
    ("normalized_horizontal_deg", "Normalized horizontal derivative", "°",
     LinearSegmentedColormap.from_list("boundary", ["#10394d", "#208786", "#a4cfb2", "#fbefd8"]),
     (0, 90), (0, 30, 60, 90), "neither"),
)


def map_ticks(ax, x, y, *, compact=False):
    if compact:
        xstep = ystep = 5
    else:
        xstep = ystep = 1
    for values, step, setter, negative, positive in (
        (x, xstep, ax.set_xticks, "W", "E"), (y, ystep, ax.set_yticks, "S", "N")
    ):
        ticks = np.arange(np.ceil(values[0]/step)*step, np.floor(values[1]/step)*step+.01, step)
        setter(ticks, [f"{abs(tick):g}°{positive if tick>0 else negative if tick<0 else ''}" for tick in ticks])
    ax.set(xlim=x, ylim=y, aspect=1/np.cos(np.deg2rad(np.mean(y))))
    ax.tick_params(length=2.2, pad=2, labelsize=7)


def draw_maps(lon, lat, model, rows, figures, *, regional=False, name=None):
    if regional:
        nrows, size = 1, (7.1, 3.18)
        name = name or "Supplementary_Gravity_Gradients"
        boxes = [((lon.min(), lon.max()), (lat.min(), lat.max()))]
    else:
        nrows, size = len(rows), (6.75, 8.7)
        name = name or "Figure_Gravity_Gradients"
        boxes = [((r["lon"]-WINDOW_DEG, r["lon"]+WINDOW_DEG),
                  (r["lat"]-WINDOW_DEG, r["lat"]+WINDOW_DEG)) for r in rows]
    fig, axes = plt.subplots(nrows, 3, figsize=size, squeeze=False)
    fig.subplots_adjust(left=.105, right=.974, top=1-.66/size[1], bottom=.43/size[1],
                        wspace=.22, hspace=.25 if not regional else 0)
    colorbar_gap_inches = .22 if regional else .35
    for i, (xlim, ylim) in enumerate(boxes):
        ix = (lon >= xlim[0]-.08) & (lon <= xlim[1]+.08)
        iy = (lat >= ylim[0]-.08) & (lat <= ylim[1]+.08)
        ll, pp = lon[ix], lat[iy]
        for j, (key, title, unit, palette, limits, ticks, extend) in enumerate(PROPERTIES):
            ax = axes[i, j]
            values = model[key][np.ix_(iy, ix)]
            panel = ax.pcolormesh(ll, pp, values, shading="auto", cmap=palette,
                                  vmin=limits[0], vmax=limits[1], rasterized=True)
            if key == "tilt_deg" and values.min() < 0 < values.max():
                ax.contour(ll, pp, values, levels=[0], colors="#252735", linewidths=.45, alpha=.85)
            if regional:
                for r in rows:
                    rx, ry = r["lon"], r["lat"]
                    rect = Rectangle((rx-WINDOW_DEG, ry-WINDOW_DEG), 2*WINDOW_DEG, 2*WINDOW_DEG,
                                     fill=False, ec="#1b2730", lw=.65, linestyle=(0,(3,2)),
                                     path_effects=[patheffects.withStroke(linewidth=1.65, foreground="white")])
                    ax.add_patch(rect)
                    ax.text(rx-WINDOW_DEG+.14, ry+WINDOW_DEG-.17, r["domain"], va="top",
                            fontsize=6.7, fontweight="bold",
                            path_effects=[patheffects.withStroke(linewidth=1.85, foreground="white")])
            if j == 0:
                ax.set_ylabel("Latitude" if regional else f'{rows[i]["domain"]}\nLatitude')
            if i == nrows-1:
                ax.set_xlabel("Longitude", labelpad=2)
            map_ticks(ax, xlim, ylim, compact=regional)
            inside_label(ax, 3*i+j)
            if i == 0:
                position = ax.get_position()
                bar = fig.add_axes([position.x0+.013, position.y1+colorbar_gap_inches/size[1],
                                    position.width-.026, .075/size[1]])
                cb = fig.colorbar(panel, cax=bar, orientation="horizontal", ticks=ticks, extend=extend)
                cb.set_label(f"{title} ({unit})", fontsize=7.4, labelpad=3)
                cb.ax.xaxis.set_label_position("top")
                cb.ax.tick_params(labelsize=6.8, length=2, pad=1.6)
    save(fig, figures, name)


def bandpass_weights(degree_max=660):
    degree = np.arange(degree_max + 1)
    rolloff = np.clip((degree - 550) / 110, 0, 1)
    return np.where(degree < 60, 0., .5 * (1 + np.cos(np.pi * rolloff)))


def bouguer_derivatives(lon, lat, cilm, gm, coefficient_radius_m, radius_m, spectral_weight):
    """Differentiate the fully normalized potential analytically on a sphere.

    East and north derivatives are local arc-length derivatives. Depth is positive
    inward; hence the first depth derivative is the inward radial acceleration.
    """
    degree = np.arange(len(spectral_weight))
    rad_lat = np.deg2rad(lat)
    cos_lat, sin_lat = np.cos(rad_lat)[:, None], np.sin(rad_lat)[:, None]
    phase = np.deg2rad(lon)[:, None] * degree
    cos_lon, sin_lon = np.cos(phase).T, np.sin(phase).T
    size = (len(lat), len(degree))
    older = np.zeros(size)
    previous = older.copy()
    previous[:, 0] = 1
    older_dp, previous_dp = np.zeros(size), np.zeros(size)
    radius_scale = spectral_weight * (coefficient_radius_m / radius_m)**degree
    # For each output, accumulate cosine and sine series by harmonic order.
    azimuth = np.zeros((2, *size))
    meridian = azimuth.copy()
    inward = azimuth.copy()
    vertical = azimuth.copy()
    for l in degree[1:]:
        row, row_dp = np.zeros(size), np.zeros(size)
        factor = np.sqrt(3. if l == 1 else (2*l+1)/(2*l))
        row[:, l] = factor * previous[:, l-1] * cos_lat[:, 0]
        row_dp[:, l] = factor * (previous_dp[:, l-1]*cos_lat[:, 0] - previous[:, l-1]*sin_lat[:, 0])
        factor = np.sqrt(2*l+1)
        row[:, l-1] = factor * previous[:, l-1] * sin_lat[:, 0]
        row_dp[:, l-1] = factor * (previous_dp[:, l-1]*sin_lat[:, 0] + previous[:, l-1]*cos_lat[:, 0])
        m = degree[:l-1]
        scale = (2*l+1) / ((l-m)*(l+m))
        a = np.sqrt(scale*(2*l-1))
        b = np.sqrt(scale*((l-m-1)*(l+m-1))/(2*l-3))
        row[:, :l-1] = a*sin_lat*previous[:, :l-1] - b*older[:, :l-1]
        row_dp[:, :l-1] = (a*(cos_lat*previous[:, :l-1] + sin_lat*previous_dp[:, :l-1])
                           - b*older_dp[:, :l-1])
        coefficients = cilm[:, l, :len(degree)][:, None, :] * radius_scale[l]
        terms = coefficients * row
        azimuth += terms
        meridian += coefficients * row_dp
        inward += (l+1) * terms
        vertical += ((l+1)*(l+2)) * terms
        older, previous = previous, row
        older_dp, previous_dp = previous_dp, row_dp
    scaled_accel = 1e5 * gm / radius_m**2
    east = scaled_accel * ((azimuth[1]*degree) @ cos_lon - (azimuth[0]*degree) @ sin_lon) / cos_lat
    north = scaled_accel * (meridian[0] @ cos_lon + meridian[1] @ sin_lon)
    down = scaled_accel * (inward[0] @ cos_lon + inward[1] @ sin_lon)
    dzz = (1e9 * gm / radius_m**3) * (vertical[0] @ cos_lon + vertical[1] @ sin_lon)
    horizontal = np.hypot(east, north)
    total = np.hypot(horizontal, down)
    valid = total > np.finfo(float).eps
    normalized = np.divide(horizontal, total, out=np.full_like(horizontal, np.nan), where=valid)
    tilt = np.where(valid, np.rad2deg(np.arctan2(down, horizontal)), np.nan)
    return {
        "gravity_inward_mGal": down,
        "potential_east_derivative_mGal": east,
        "potential_north_derivative_mGal": north,
        "potential_horizontal_mGal": horizontal,
        "vertical_second_E": dzz,
        "tilt_deg": tilt,
        "normalized_horizontal_deg": np.rad2deg(np.arccos(np.clip(normalized, 0, 1))),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = args.data_dir
    out = args.output_dir
    lon, lat, *_ = read_gravity_region(data / "bouguer_60_660_recomputed.xls")
    cilm, gm, radius = read_coefficients()
    fields = bouguer_derivatives(lon, lat, cilm, gm, radius, radius, bandpass_weights())
    windows = [dict(domain=r["domain"], lon=float(r["lon"]), lat=float(r["lat"])) for r in target_windows(data)]
    draw_maps(lon, lat, fields, windows, out, regional=True, name="figureS2")


if __name__ == "__main__":
    main()

