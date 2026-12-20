"""Compute Parker magnetization bounds from orbital vectors and plot Figure 4."""

from gravitydata import write_table

from pathlib import Path
from argparse import ArgumentParser
from figure2 import target_windows, read_region as read_gravity_region
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
import h5py


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"


DOMAINS = ("C1", "C2", "C3", "R01")


INK = "#263343"


COLORS = ("#087570", "#8d4f13", "#65529b", "#b73f42")


THICKNESSES_KM = np.array([.1, .5, 1., 5., 10., 15.])


REFERENCE_TOP_KM = 10.


LOCAL_TOPS_KM = (0., REFERENCE_TOP_KM, 20.)


EXPORT_BBOX = Bbox.from_extents(0.3297958680555554, 0.27602777777777776, 7.2411, 5.6434)


STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
         "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
         "axes.edgecolor": "#526375", "axes.linewidth": .6,
         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
         "svg.fonttype": "none", "pdf.fonttype": 42}


def inside_label(ax, index):
    ax.text(.038, .958, chr(97+index), transform=ax.transAxes, ha="left", va="top",
            fontsize=11, fontweight="bold", zorder=12,
            bbox=dict(fc="white", ec="none", boxstyle="square,pad=.16", alpha=.88))


def draw_figure(curves):
    width, height = 7.26, 5.71
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    fig.subplots_adjust(
        left=0.127, right=0.985, bottom=0.957 / height, top=1 - 0.1566 / height,
        wspace=0.22, hspace=0.235,
    )
    for i, (ax, (name, (thickness, bands)), color) in enumerate(zip(axes.flat, curves.items(), COLORS)):
        central = bands[REFERENCE_TOP_KM]
        ax.fill_between(
            thickness, bands[0.], bands[20.], color=color, alpha=.17, linewidth=0)
        ax.plot(thickness, central, color=color, lw=1.60)
        marker_points = np.searchsorted(thickness, THICKNESSES_KM)
        ax.plot(THICKNESSES_KM, central[marker_points], linestyle="none", marker="o",
                markersize=4.2, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.05)
        value_at_10 = central[np.searchsorted(thickness, 10.)]
        ax.annotate(f"{value_at_10:.3f}", (10., value_at_10), xytext=(5, 11), textcoords="offset points",
                    fontsize=8, color=color)
        ax.set(xscale="log", yscale="log", xlim=(.072, 37), ylim=(.007, 17.0),
               xlabel="Magnetic-layer thickness (km)",
               ylabel="Peak magnetization lower bound (A/m)")
        ax.xaxis.set_major_locator(FixedLocator([.1, .5, 1., 5., 10., 15.]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.grid(axis="y", color="#e1e6ea", lw=.6)
        ax.tick_params(axis="both", labelsize=8)
        inside_label(ax, i)
        ax.text(.95, .905, name, transform=ax.transAxes, ha="right", va="center",
                fontsize=9.5, weight="bold", color=color)
    handles = [
        Line2D([], [], color="#4c667b", lw=1.6, label="Top depth of 10 km"),
        Line2D([], [], color="#4c667b", lw=0, marker="o", mfc="white", mew=1.05,
               markersize=4.2, label="Selected thicknesses"),
        Patch(fc="#4c667b", ec="none", alpha=.17,
              label="Top depths of 0–20 km"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .307 / height), ncol=3,
               frameon=False, handletextpad=.65, columnspacing=1.7, fontsize=8.5)
    return fig


OBSERVATION_RADIUS_KM = 45.


def local_curves(domains, measurements, field_strength):
    thicknesses = np.union1d(np.geomspace(.05, 40., 170), THICKNESSES_KM)
    curves, markers, samples = {}, [], []
    for domain in domains:
        name = domain["domain"]
        lon, lat = float(domain["lon"]), float(domain["lat"])
        local_distance = angular_distance_km(measurements[:, 0], measurements[:, 1], lon, lat)
        included = np.flatnonzero(local_distance <= OBSERVATION_RADIUS_KM)
        altitude = measurements[included, 2]
        amplitude = field_strength[included]
        bounds_by_top = {}
        for top in LOCAL_TOPS_KM:
            datum = np.array([parker_lower_bound(amplitude, altitude, top, t) for t in thicknesses])
            controlling_row = included[datum.argmax(axis=1)]
            peaks = datum.max(axis=1)
            bounds_by_top[top] = peaks
            for j, thickness in enumerate(thicknesses):
                r = controlling_row[j]
                samples.append(dict(domain=name, top_km=top, thickness_km=thickness,
                                    observation_radius_km=OBSERVATION_RADIUS_KM,
                                    validation_count=len(included), lower_bound_A_m=peaks[j],
                                    controlling_validation_row=r + 1, controlling_altitude_km=measurements[r, 2],
                                    controlling_field_nT=field_strength[r]))
                if thickness in THICKNESSES_KM:
                    markers.append(samples[-1])
        curves[name] = (thicknesses, bounds_by_top)
    return curves, markers, samples


MOON_RADIUS_KM = 1737.4


MU0 = 4.0 * np.pi * 1e-7


PARKER_FACTOR = 1.0 + np.arcsinh(np.sqrt(3.0)) / (2.0 * np.sqrt(3.0))


def load_mat(path: Path, variable: str) -> np.ndarray:
    try:
        with h5py.File(path, "r") as f:
            out = np.asarray(f[variable], dtype=float)
        return out.T if out.ndim == 2 else out
    except OSError:
        from scipy.io import loadmat
        return np.asarray(loadmat(path)[variable], dtype=float)


def lon360(lon):
    return np.mod(lon, 360.0)


def lon_cont(lon):
    x = lon360(lon)
    return np.where(x < 350.0, x + 360.0, x)


def angular_distance_km(lon1, lat1, lon2, lat2):
    dx = (lon_cont(lon1) - lon_cont(lon2)) * np.cos(np.deg2rad((lat1 + lat2) / 2))
    dy = np.asarray(lat1) - np.asarray(lat2)
    return np.hypot(dx, dy) * np.pi / 180.0 * MOON_RADIUS_KM


def parker_lower_bound(B_nT, height_km, top_depth_km, thickness_km):
    """Parker (2003) eq. 13, flat infinite layer, arbitrary M directions.

    For each datum |B| <= Mmax * (mu0/2) * C * ln((h+d+t)/(h+d)).
    A maximum across data remains a valid single-datum lower bound if all
    sources are confined to the assumed layer and data contain no external B.
    """
    h1 = np.asarray(height_km) + top_depth_km
    integral = (MU0 / 2.0) * PARKER_FACTOR * np.log1p(thickness_km / h1)
    return np.asarray(B_nT) * 1e-9 / integral


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = args.data_dir
    out = args.output_dir
    windows = [dict(r, lon=float(r["lon"]), lat=float(r["lat"])) for r in target_windows(data)]
    measured = load_mat(data / "test_lpka50rbde.mat", "test_lpka50rbde")
    curves, markers, records = local_curves(windows, measured, np.linalg.norm(measured[:, 3:6], axis=1))
    write_table(out / "local_magnetization_markers.xlsx", markers,
                ('domain', 'top_km', 'thickness_km', 'lower_bound_A_m'))
    with plt.rc_context(STYLE):
        figure = draw_figure(curves)
        for suffix in ("png", "svg"):
            figure.savefig(out / f"figure4.{suffix}", dpi=450, facecolor="white", bbox_inches=EXPORT_BBOX)
        plt.close(figure)


if __name__ == "__main__":
    main()
