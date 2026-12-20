"""Plot the northern-hemisphere axial comparison of the published lunar poles."""

from gravitydata import read_rows, terrain_grid

from pathlib import Path
from argparse import ArgumentParser
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from matplotlib.lines import Line2D
from matplotlib import patheffects
from matplotlib.patches import Circle
from scipy.interpolate import RegularGridInterpolator


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"


INK = "#233143"


R01 = "#ffd055"


STYLES = {
    "Arkani-Hamed & Boutin (2014)": ("v", "#24684a"),
    "Arkani-Hamed & Boutin (2017)": ("X", "#375ab3"),
    "Baek et al. (2017)": ("<", "#b05b08"),
    "Baek et al. (2019)": (">", "#c13845"),
    "Hemingway & Garrick-Bethell (2012)": ("8", "#8b4a98"),
    "Hood (2011)": ("p", "#1c809b"),
    "Hood et al. (2021)": ("H", "#b34a18"),
    "Kurata et al. (2005)": ("D", "#6b53a5"),
    "Lee et al. (2019)": ("h", "#a31375"),
    "Maxwell & Garrick-Bethell (2020)": ("s", "#a24568"),
    "Nayak et al. (2017)": ("o", "#666a2c"),
    "Oliveira & Wieczorek (2017)": ("^", "#13688a"),
    "Takahashi et al. (2014)": ("P", "#bd6d04"),
    "Tsunakawa et al. (2015)": ("d", "#008180"),
}


STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.edgecolor": "#596677",
    "axes.linewidth": 0.65, "text.color": INK, "xtick.color": INK,
    "ytick.color": INK, "svg.fonttype": "none", "pdf.fonttype": 42,
}


def signed_lon(lon):
    return (np.asarray(lon) + 180) % 360 - 180


def north_axis(lon, lat):
    """Return north-equivalent longitude and latitude, preserving the axis."""
    lon, lat = np.broadcast_arrays(lon, lat)
    return (lon + 180 * (lat < 0)) % 360, np.abs(lat)


def polar_xy(lon, lat):
    angle, north_lat = north_axis(lon, lat)
    radius = 90 - north_lat
    radians = np.deg2rad(angle)
    return radius * np.sin(radians), radius * np.cos(radians)


def read_catalogue(path=DATA / "literature_poles.xls"):
    """Plot the published solutions by category; archived sensitivity cases are separate."""
    groups = defaultdict(list)
    for role in ('nominal', 'alternate', 'cluster', 'crater'):
        for row in read_rows(path, role):
            groups[(row['study'], role)].append((float(row['longitude_east']), float(row['latitude_north'])))
    return {key: np.asarray(values) for key, values in groups.items()}


def draw_literature(ax, groups, project):
    for zorder, role in enumerate(("crater", "alternate", "nominal", "cluster"), start=3):
        for study, (marker, color) in STYLES.items():
            points = groups.get((study, role))
            if points is None:
                continue
            x, y = project(*points.T)
            if role == "crater":
                ax.scatter(x, y, marker="x", s=20, linewidths=0.85,
                           color="#5c6772", zorder=zorder)
            elif role == "alternate":
                ax.scatter(x, y, marker=marker, s=25, linewidths=0.9,
                           facecolors="#ffffff", edgecolors=color, zorder=zorder)
            elif role == "cluster":
                ax.scatter(x, y, marker=marker, s=65, linewidths=0.9,
                           facecolors="#fff1d2", edgecolors=color, zorder=zorder)
            else:
                ax.scatter(x, y, marker=marker, s=29, linewidths=0.5,
                           facecolors=color, edgecolors="#f9fafc", zorder=zorder)


def legend_symbol(label, marker, fill, edge, size=5):
    return Line2D([], [], marker=marker, markersize=size, ls="", mfc=fill, mec=edge,
                  markeredgewidth=0.8, label=label)


def add_legends(fig, groups, *, polar=False):
    handles = [
        legend_symbol("R01 anomaly", "D", "white", INK),
        legend_symbol("R01 pole", "*", R01, INK, 10),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .145 if polar else .175),
               frameon=False, ncols=2, columnspacing=1.65,
               handletextpad=.35, borderaxespad=0, fontsize=8.1)

    studies = [legend_symbol(study, marker, color, color)
               for study, (marker, color) in STYLES.items()
               if any(key[0] == study for key in groups)]
    fig.legend(handles=studies, loc="lower center", bbox_to_anchor=(.5, .017),
               frameon=False, ncols=3, columnspacing=1.25,
               handletextpad=.4, borderaxespad=0, fontsize=8)


def save_figure(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for suffix in ("svg", "png"):
            path = directory / f"{name}.{suffix}"
            fig.savefig(path, dpi=450, facecolor="white", bbox_inches="tight", pad_inches=.085)
            print(path)
    plt.close(fig)


def moment_to_pole(moment, source_lon, source_lat):
    """Dipolar VGP under M parallel to a single local palaeofield.

    The pole is conditional on source direction, unidirectional remanence,
    axial dipolar field, and known magnetic polarity. Antipode is also given.
    """
    lon, lat = np.deg2rad([source_lon, source_lat])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    up = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    e, n, down = np.dot(moment, east), np.dot(moment, north), -np.dot(moment, up)
    decl = np.arctan2(e, n)
    incl = np.arctan2(down, np.hypot(e, n))
    p = np.arctan2(2*np.cos(incl), np.sin(incl))  # 0..pi, tan(I)=2*cot(p)
    pole_lat = np.arcsin(np.clip(np.sin(lat)*np.cos(p) + np.cos(lat)*np.sin(p)*np.cos(decl), -1, 1))
    pole_lon = lon + np.arctan2(np.sin(p)*np.sin(decl),
                                 np.cos(lat)*np.cos(p)-np.sin(lat)*np.sin(p)*np.cos(decl))
    return {"D_deg": float(np.rad2deg(decl)), "I_deg": float(np.rad2deg(incl)),
            "pole_lon_E": float(np.rad2deg(pole_lon)%360),
            "pole_lat_N": float(np.rad2deg(pole_lat)),
            "antipode_lon_E": float((np.rad2deg(pole_lon)+180)%360),
            "antipode_lat_N": float(-np.rad2deg(pole_lat))}


def local_basis(lon, lat):
    """Columns are unit vectors for local east, north and outward radial."""
    lon, lat = np.broadcast_arrays(np.deg2rad(lon), np.deg2rad(lat))
    zero = np.zeros_like(lon)
    east = np.stack((-np.sin(lon), np.cos(lon), zero), axis=-1)
    north = np.stack((-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon),
                      np.cos(lat)), axis=-1)
    radial = np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon),
                       np.sin(lat)), axis=-1)
    return np.stack((east, north, radial), axis=-1)


def plot_polar_poles(out, row, groups, *, name="FigureS4", data_dir=DATA):
    x,y,z=terrain_grid()
    lon,lat=x.reshape(-1,4).mean(1),y.reshape(-1,4).mean(1)
    h=z.reshape(720,4,1440,4).mean((1,3))*.0005
    sampler = RegularGridInterpolator(
        (np.r_[-90, lat, 90], np.r_[lon[-1] - 360, lon, lon[0] + 360]),
        np.pad(np.column_stack((h[:, -1], h, h[:, 0])), ((1, 1), (0, 0)), mode="edge"),
    )
    edge = 90.
    vals = np.linspace(-edge, edge, 750)
    xx, yy = np.meshgrid(vals, vals)
    dem = sampler((np.clip(90 - np.hypot(xx, yy), -90, 90),
                   np.rad2deg(np.arctan2(xx, yy))))

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.0, 6.55))
        fig.subplots_adjust(left=.08, right=.92, top=.984, bottom=.185)
        face = ax.imshow(dem, cmap="Greys_r", vmin=-8, vmax=7, origin="lower",
                         extent=(-edge, edge, -edge, edge), interpolation="bilinear", alpha=.48)
        rim = Circle((0, 0), edge, fill=False, ec="#475667", lw=.8)
        ax.add_patch(rim)
        face.set_clip_path(rim)
        for angle in (0, 60, 120, 180, 240, 300):
            a = np.deg2rad(angle)
            s, c = np.sin(a), np.cos(a)
            ax.plot([0, edge*s], [0, edge*c], color="white", alpha=.88, lw=.6)
            direction = "E" if 0 < angle < 180 else "W" if angle > 180 else ""
            label = f"{abs(float(signed_lon(angle))):g}°{direction}"
            ax.text(97*s, 97*c, label, ha="center", va="center", fontsize=8.5)
        for rr in (30, 60):
            ax.add_patch(Circle((0, 0), rr, fill=False, ec="white", alpha=.9, lw=.65))
            ax.text(-.80*rr, -.60*rr, f"{90-rr:g}°N", fontsize=8.5, color=INK,
                    path_effects=[patheffects.withStroke(linewidth=1.9, foreground="white")])
        draw_literature(ax, groups, polar_xy)
        # R01 is a northern-hemisphere source; its location remains geographic.
        source_angle = np.deg2rad(row["lon_E"])
        source_radius = 90 - row["lat_N"]
        ax.scatter(source_radius * np.sin(source_angle), source_radius * np.cos(source_angle),
                   marker="D", s=43, c="white", ec=INK, lw=.9, zorder=8)
        x, y = polar_xy(row["pole_lon_E"], row["pole_lat_N"])
        ax.scatter(x, y, marker="*", s=155, c=R01, ec=INK, lw=.9, zorder=8)
        ax.set(xlim=(-102, 102), ylim=(-102, 102), aspect="equal")
        ax.axis("off")
        add_legends(fig, groups, polar=True)
        save_figure(fig, out, name)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = args.data_dir
    out = args.output_dir
    r = next(r for r in read_rows(data / "pole_candidates.xls") if r["candidate"]=="R01")
    lon, lat = float(r["lon_E"]), float(r["lat_N"])
    declination, inclination = np.deg2rad([float(r["D_deg"]), float(r["I_deg"])])
    moment = local_basis(lon, lat) @ np.array([np.sin(declination)*np.cos(inclination),
              np.cos(declination)*np.cos(inclination), -np.sin(inclination)])
    row = dict(lon_E=lon, lat_N=lat, **moment_to_pole(moment, lon, lat))
    plot_polar_poles(out, row, read_catalogue(data / "literature_poles.xls"),
                    name="figureS4", data_dir=data)


if __name__ == "__main__":
    main()
