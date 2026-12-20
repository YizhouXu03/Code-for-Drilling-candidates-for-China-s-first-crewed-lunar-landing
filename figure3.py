"""Draw Rima Bode Figure 3 from the archived degree-60–660 Bouguer derivatives.

Keep the data folder beside the code folder and run python code/figure3.py.
The script requires NumPy and Matplotlib and writes a PNG and an SVG.
"""

from gravitydata import read_coefficients, read_numeric, write_table, write_grid

from argparse import ArgumentParser
from figure2 import target_windows, read_region as read_gravity_region
from contourpy import contour_generator
from scipy.interpolate import RegularGridInterpolator
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def read_region(path):
    a = read_numeric(path)
    lon = np.unique(a[:, 0])
    lat = np.unique(a[:, 1])
    return lon, lat, *(column.reshape(len(lat), len(lon)) for column in a[:, 2:].T)


ROOT = Path(__file__).resolve().parent.parent
WINDOW_DEG = 1.5
DOMAINS = ("C1", "C2", "C3", "R01")
INK = "#263343"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.edgecolor": "#526375",
    "axes.linewidth": 0.6,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}

GRAVITY = LinearSegmentedColormap.from_list(
    "gravity", ["#15385e", "#5d9bc3", "#f7f7ed", "#d18160", "#8a241d"]
)
RADIAL = LinearSegmentedColormap.from_list(
    "radial", ["#2c2360", "#657fb5", "#f7f5ef", "#c783a7", "#772143"]
)
BOUNDARY = LinearSegmentedColormap.from_list(
    "boundary", ["#10394d", "#208786", "#a4cfb2", "#fbefd8"]
)
PROPERTIES = (
    ("vertical_second_E", "Second vertical derivative (E)", GRAVITY,
     (-50, 50), (-50, -25, 0, 25, 50), "both"),
    ("tilt_deg", "Tilt angle (°)", RADIAL,
     (-90, 90), (-90, -45, 0, 45, 90), "neither"),
    ("normalized_horizontal_deg", "Normalized horizontal derivative (°)", BOUNDARY,
     (0, 90), (0, 30, 60, 90), "neither"),
)


def map_ticks(ax, x_limits, y_limits):
    for limits, setter, negative, positive in (
        (x_limits, ax.set_xticks, "W", "E"),
        (y_limits, ax.set_yticks, "S", "N"),
    ):
        ticks = np.arange(np.ceil(limits[0]), np.floor(limits[1]) + 0.01)
        labels = [
            f"{abs(tick):g}°{positive if tick > 0 else negative if tick < 0 else ''}"
            for tick in ticks
        ]
        setter(ticks, labels)
    ax.set(xlim=x_limits, ylim=y_limits, aspect=1 / np.cos(np.deg2rad(np.mean(y_limits))))
    ax.tick_params(length=2.2, pad=2, labelsize=7)


def draw_figure(lon, lat, fields, windows):
    size = (6.55, 8.36)
    fig, axes = plt.subplots(len(DOMAINS), len(PROPERTIES), figsize=size)
    fig.subplots_adjust(
        left=0.105, right=0.974, top=1 - 0.66 / size[1], bottom=0.43 / size[1],
        wspace=0.17, hspace=0.18,
    )
    label_box = dict(fc="white", ec="none", boxstyle="square,pad=.16", alpha=0.88)
    for i, domain in enumerate(DOMAINS):
        centre_lon, centre_lat = windows[domain]
        x_limits = (centre_lon - WINDOW_DEG, centre_lon + WINDOW_DEG)
        y_limits = (centre_lat - WINDOW_DEG, centre_lat + WINDOW_DEG)
        ix = (lon >= x_limits[0] - 0.08) & (lon <= x_limits[1] + 0.08)
        iy = (lat >= y_limits[0] - 0.08) & (lat <= y_limits[1] + 0.08)
        local_lon, local_lat = lon[ix], lat[iy]

        for j, (key, title, palette, limits, ticks, extend) in enumerate(PROPERTIES):
            ax = axes[i, j]
            values = fields[key][np.ix_(iy, ix)]
            panel = ax.pcolormesh(
                local_lon, local_lat, values, shading="auto", cmap=palette,
                vmin=limits[0], vmax=limits[1], rasterized=True,
            )
            if key == "tilt_deg" and values.min() < 0 < values.max():
                ax.contour(local_lon, local_lat, values, levels=[0],
                           colors="#252735", linewidths=0.45, alpha=0.85)
            if j == 0:
                ax.set_ylabel("Latitude")
            if i == len(DOMAINS) - 1:
                ax.set_xlabel("Longitude", labelpad=2)
            map_ticks(ax, x_limits, y_limits)
            ax.text(0.038, 0.958, chr(97 + 3 * i + j), transform=ax.transAxes,
                    ha="left", va="top", fontsize=11, fontweight="bold",
                    zorder=12, bbox=label_box)
            ax.text(0.962, 0.958, domain, transform=ax.transAxes,
                    ha="right", va="top", fontsize=8, zorder=12, bbox=label_box)

            if i == 0:
                position = ax.get_position()
                inset = 0.08775 / size[0]  # Preserve the original colour-bar end margins.
                bar = fig.add_axes([
                    position.x0 + inset, position.y1 + 0.26 / size[1],
                    position.width - 2 * inset, 0.075 / size[1],
                ])
                colourbar = fig.colorbar(
                    panel, cax=bar, orientation="horizontal", ticks=ticks, extend=extend,
                )
                colourbar.set_label(title, fontsize=7.4, labelpad=3)
                colourbar.ax.xaxis.set_label_position("top")
                colourbar.ax.tick_params(labelsize=6.8, length=2, pad=1.6)
    return fig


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


def edge_segments(lon, lat, model, horizontal_threshold):
    """Segment the zero-tilt lines and retain those with a non-weak horizontal gradient."""
    down = model["gravity_inward_mGal"]
    contours = contour_generator(x=lon, y=lat, z=down).lines(0)
    if not contours:
        return np.empty((0, 2)), np.empty((0, 2))
    fluctuation = RegularGridInterpolator((lat, lon), model["potential_horizontal_mGal"])
    midpoint = np.concatenate([(line[1:]+line[:-1])/2 for line in contours])
    delta = np.concatenate([np.diff(line, axis=0) for line in contours])
    adequate = fluctuation(midpoint[:, ::-1]) >= horizontal_threshold
    return midpoint[adequate], delta[adequate]


def geometric_metrics(lon, lat, model, windows, radius_km, band):
    threshold = float(np.median(model["potential_horizontal_mGal"]))
    centres, deltas = edge_segments(lon, lat, model, threshold)
    kmd = radius_km*np.pi/180
    rows = []
    for r in windows:
        lon0, lat0 = r["lon"], r["lat"]
        ilon = np.abs(lon-lon0) <= WINDOW_DEG
        ilat = np.abs(lat-lat0) <= WINDOW_DEG
        selected = np.ix_(ilat, ilon)
        fields = model["gravity_inward_mGal"][selected]
        dzz = model["vertical_second_E"][selected]
        px, py = lon[ilon], lat[ilat]
        upside = np.unravel_index(np.argmax(dzz), dzz.shape)
        downside = np.unravel_index(np.argmin(dzz), dzz.shape)
        centre_field = RegularGridInterpolator((lat, lon), model["gravity_inward_mGal"])((lat0, lon0))
        here = (abs(centres[:, 0]-lon0) <= WINDOW_DEG) & (abs(centres[:, 1]-lat0) <= WINDOW_DEG)
        km_conversion = kmd*np.array([np.cos(np.deg2rad(lat0)), 1])
        edge_distance = np.linalg.norm((centres[here]-(lon0, lat0))*km_conversion, axis=1)
        edge_lon, edge_lat = (centres[here][np.argmin(edge_distance)] if len(edge_distance)
                              else (np.nan, np.nan))
        row = dict(domain=r["domain"], band=band, center_inward_gravity_mGal=float(centre_field),
                   min_inward_gravity_mGal=float(fields.min()), max_inward_gravity_mGal=float(fields.max()),
                   min_vertical_second_E=float(dzz.min()), max_vertical_second_E=float(dzz.max()),
                   max_vertical_lon_E=float(px[upside[1]]), max_vertical_lat_N=float(py[upside[0]]),
                   min_vertical_lon_E=float(px[downside[1]]), min_vertical_lat_N=float(py[downside[0]]),
                   regional_horizontal_median_mGal=threshold,
                   zero_tilt_nonweak_length_km=float(np.linalg.norm(deltas[here]*km_conversion, axis=1).sum()),
                   closest_zero_tilt_km=float(edge_distance.min()) if len(edge_distance) else np.nan,
                   closest_zero_tilt_lon_E=edge_lon, closest_zero_tilt_lat_N=edge_lat)
        rows.append(row)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    lon, lat, *_ = read_gravity_region(args.data_dir / "bouguer_60_660_recomputed.xls")
    cilm, gm, radius = read_coefficients()
    fields = bouguer_derivatives(lon, lat, cilm, gm, radius, radius, bandpass_weights())
    windows = {row["domain"]: (float(row["lon"]), float(row["lat"])) for row in target_windows(args.data_dir)}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    derivatives = ('vertical_second_E', 'tilt_deg', 'normalized_horizontal_deg')
    write_grid(args.output_dir / "gravity_derivatives_60_660.xlsx", lon, lat,
               **{key: fields[key] for key in derivatives})
    control_degree = np.arange(451)
    control_taper = .5*(1+np.cos(np.pi*np.clip((control_degree-375)/75, 0, 1)))
    reduced = bouguer_derivatives(lon, lat, cilm, gm, radius, radius,
                                  np.where(control_degree>=60, control_taper, 0))
    records = [dict(domain=name, lon=pos[0], lat=pos[1]) for name, pos in windows.items()]
    write_table(args.output_dir / "gravity_gradient_diagnostics.xlsx",
                geometric_metrics(lon, lat, fields, records, radius / 1000, "60-660")
                + geometric_metrics(lon, lat, reduced, records, radius / 1000, "60-450"))
    with plt.rc_context(STYLE):
        figure = draw_figure(lon, lat, fields, windows)
        for suffix in ("png", "svg"):
            path = args.output_dir / f"figure3.{suffix}"
            figure.savefig(path, dpi=450, facecolor="white", bbox_inches="tight", pad_inches=0.09)
            print(path)
        plt.close(figure)


if __name__ == "__main__":
    main()
