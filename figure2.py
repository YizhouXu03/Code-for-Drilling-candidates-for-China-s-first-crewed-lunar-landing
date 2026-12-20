"""Calculate target-gradient overlap and draw Figure 2.

Keep the data folder beside the code folder and run: python code/figure2.py
The script uses NumPy, Matplotlib and Pillow, and writes a PNG and an SVG.
"""

from gravitydata import read_xls, read_rows, write_grid, terrain_grid

from magneticmodel import load_mat, to_xyz, field_from_dipoles, six_components
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, binary_closing, binary_opening, label
from PIL import Image
import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import patheffects
import matplotlib.pyplot as plt
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")


def read_grid_columns(path, column_names):
    """Read named grid columns, including BIFF8 continuation sheets."""
    blocks=[]
    for name,rows in read_xls(path).items():
        if name=="data" or name.startswith("data_"):
            cols=[rows[0].index(k) for k in ["longitude_deg_E","latitude_deg_N",*column_names]]
            blocks.append(np.asarray(rows[1:],float)[:,cols])
    arr=np.vstack(blocks)
    lon=np.unique(arr[:,0]);lat=np.unique(arr[:,1]);idx=np.lexsort((arr[:,0],arr[:,1]))
    return lon,lat,*(c[idx].reshape(len(lat),len(lon)) for c in arr[:,2:].T)


def read_region(path):
    return read_grid_columns(path,['gravity_60_660_mgal'])


def radial_model(data,lon,lat):
    """Evaluate the regional dipole model at the gravity grid coordinates."""
    sources=load_mat(data/'dipole_location.mat','D')
    moment=load_mat(data/'Xk_L1rb.mat','Xk_L1rb').reshape(3,-1).T
    x,y=np.meshgrid(lon,lat)
    vec=field_from_dipoles(to_xyz(x.ravel(),y.ravel(),0),sources,moment)
    return six_components(vec,x.ravel(),y.ravel())[:,3].reshape(x.shape)


def regional_elevation(data, lon, lat):
    """Interpolate the retained original LDEM16 pixels, without global data."""
    sx,sy,z=terrain_grid()
    heights=z.astype(float)*.0005
    x, y = np.meshgrid(lon, lat)
    elevation = RegularGridInterpolator((sy,sx),heights,bounds_error=False)((y,x))
    elevation[np.isnan(elevation)] = np.nanmedian(elevation)
    return elevation


ROOT = Path(__file__).resolve().parent.parent


EXTENT = (-10, 5, 5, 20)


INK = "#263343"


COLORS = ("#087570", "#8d4f13", "#65529b", "#b73f42")


STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
         "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
         "axes.edgecolor": "#526375", "axes.linewidth": .6,
         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
         "svg.fonttype": "none", "pdf.fonttype": 42}


def save(fig, out, name):
    for suffix in ("svg", "png"):
        fig.savefig(out/f"{name}.{suffix}", dpi=450,
                    facecolor="white", bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


def region(ax, left=True, bottom=True):
    ax.set(xlim=EXTENT[:2], ylim=EXTENT[2:], aspect=1/np.cos(np.deg2rad(12.5)))
    ax.set_xticks([-10, -5, 0, 5], ["10°W", "5°W", "0°", "5°E"])
    ax.set_yticks([5, 10, 15, 20], ["5°N", "10°N", "15°N", "20°N"])
    ax.tick_params(labelbottom=bottom, labelleft=left, length=2.5, pad=2)
    if left:
        ax.set_ylabel("Latitude")
    if bottom:
        ax.set_xlabel("Longitude")


def window(ax, r, color):
    x, y = r["lon"], r["lat"]
    ax.add_patch(Rectangle((x-1.5, y-1.5), 3, 3, fill=False, ec=color, lw=1.15, zorder=5,
                           path_effects=[patheffects.withStroke(linewidth=2.15, foreground="white")]))
    ax.text(x-1.38, y+1.33, r["domain"], ha="left", va="top", fontsize=7.5, weight="bold",
            color=color, zorder=6, bbox=dict(fc="white", ec="none", alpha=.9, pad=1.3))


def colour(fig, panel, im, label, side=False, extend="neither"):
    cb = fig.colorbar(im, cax=panel, orientation="vertical" if side else "horizontal",
                      extend=extend)
    cb.set_label(label, fontsize=7.7, labelpad=3)
    cb.locator = MaxNLocator(5)
    cb.update_ticks()
    cb.ax.tick_params(labelsize=7, length=2, pad=2)
    return cb


def inside_label(ax, index):
    ax.text(.038, .958, chr(97+index), transform=ax.transAxes, ha="left", va="top",
            fontsize=11, fontweight="bold", zorder=12,
            bbox=dict(fc="white", ec="none", boxstyle="square,pad=.16", alpha=.88))


GRAVITY = LinearSegmentedColormap.from_list(
    "gravity", ["#15385e", "#5d9bc3", "#f7f7ed", "#d18160", "#8a241d"])


RADIAL = LinearSegmentedColormap.from_list(
    "radial", ["#2c2360", "#657fb5", "#f7f5ef", "#c783a7", "#772143"])


def plot_figure2(out, data_dir, lon, lat, g, b, h, domains):
    with Image.open(data_dir / "optical.png") as optical:
        img = np.asarray(optical.convert("L"), dtype=float)
    vmin, vmax = np.percentile(img, [2, 98])
    fig, axes = plt.subplots(2, 2, figsize=(6.65, 7.20))
    fig.subplots_adjust(left=.09, right=.977, bottom=.077,
                        top=.90, wspace=.08, hspace=.38)
    topography = LinearSegmentedColormap.from_list("lunar_topography", [
        "#173b9f", "#2376c5", "#26b8d1", "#28cdb4", "#3bcf78",
        "#d8df8a", "#c4ae76", "#9b7c68", "#c9bab1", "#f4f2f1"])
    styles = [(h, topography, None, None),
              (g, GRAVITY, -50, 50), (b, RADIAL, -30, 30)]
    labels = ["Elevation (km)", "Bouguer gravity (mGal)",
              "Radial magnetic field (nT)"]
    for i, ax in enumerate(axes.ravel()):
        region(ax)
        ax.set(xlabel="Longitude (°)", ylabel="Latitude (°)")
        if i == 0:
            ax.imshow(img, extent=EXTENT, cmap="gray", vmin=vmin, vmax=vmax)
        else:
            f, cmap, lo, hi = styles[i-1]
            im = ax.pcolormesh(lon, lat, f, shading="nearest",
                               cmap=cmap, vmin=lo, vmax=hi, rasterized=True)
            fig.canvas.draw()
            pos = ax.get_position()
            bar = fig.add_axes(
                [pos.x0+.05*pos.width, pos.y1+.018, .90*pos.width, .010])
            cb = colour(fig, bar, im, labels[i-1],
                        extend="both" if i > 1 else "neither")
            bar.xaxis.set_ticks_position("top")
            bar.xaxis.set_label_position("top")
            cb.ax.tick_params(pad=1, length=1.5)
        for r, c in zip(domains, COLORS):
            window(ax, r, c)
        inside_label(ax, i)
    save(fig, out, "figure2")


SCALES=(5,10,20,40)


KMD=1737.4*np.pi/180


def gradient(z, spacing, fwhm):
    dx,dy=spacing
    sm=gaussian_filter(z,(fwhm/(2.35482*dy),fwhm/(2.35482*dx)),mode="nearest")
    sy,sx=np.gradient(sm,dy,dx)
    return sx,sy,np.hypot(sx,sy)


def rank_clusters(lon,lat,persistence):
    dy=KMD*np.diff(lat).mean()
    dx=KMD*np.diff(lon).mean()*np.cos(np.deg2rad(lat.mean()))
    mask=binary_opening(binary_closing(persistence>=2,np.ones((3,3))),np.ones((2,2)))
    clusters,n=label(mask)
    records=[]
    for j in range(1,n+1):
        rr,cc=np.where(clusters==j)
        if len(rr)<8: continue
        w=persistence[rr,cc]**2
        records.append(dict(lon=float(np.average(lon[cc],weights=w)),
                            lat=float(np.average(lat[rr],weights=w)),
                            persistence=int(persistence[rr,cc].max()),score=int(w.sum()),
                            area_km2=float(len(rr)*dx*dy)))
    records.sort(key=lambda r:(r["persistence"],r["score"],r["area_km2"]),reverse=True)
    for i,r in enumerate(records):
        r.update(domain=f"C{i+1}",selection="gradient overlap")
    return records

def name_targets(clusters):
    # Retain the manuscript's geographic labels: C1 northern, C2 eastern, C3 western.
    northern=max(clusters[:3],key=lambda r:r['lat'])
    other=[r for r in clusters[:3] if r is not northern]
    eastern=max(other,key=lambda r:r['lon']); western=min(other,key=lambda r:r['lon'])
    return [dict(r,domain=name) for r,name in zip((northern,eastern,western),('C1','C2','C3'))]

def R01(data):
    return next(r for r in read_rows(data/'pole_candidates.xls') if r['candidate']=='R01')

def target_windows(data):
    lon,lat,persistence=read_grid_columns(data/'gradient_grids.xls',['persistence'])
    records=name_targets(rank_clusters(lon,lat,persistence.astype(int)))
    p=R01(data)
    return records+[dict(domain='R01',lon=(float(p['lon_E'])+180)%360-180,lat=float(p['lat_N']))]

def select_domains(lon,lat,g,b,out):
    dy=KMD*np.diff(lat).mean()
    dx=KMD*np.diff(lon).mean()*np.cos(np.deg2rad(lat.mean()))
    maps=[]; magnetic_maps=[]; pairs=[]
    for width in SCALES:
        gg=gradient(g,(dx,dy),width)[2]
        bg=gradient(b,(dx,dy),width)[2]
        pairs.append((gg>=np.quantile(gg,.90),bg>=np.quantile(bg,.90)))
        maps.append(gg)
        magnetic_maps.append(bg)
    persistence=sum((a&b).astype(int) for a,b in pairs)
    records=rank_clusters(lon,lat,persistence)
    fields = {f'gravity_horizontal_{width}km_mGal_per_km': grid for width,grid in zip(SCALES,maps)}
    fields.update({f'magnetic_horizontal_{width}km_nT_per_km': grid for width,grid in zip(SCALES,magnetic_maps)})
    write_grid(out/'gradient_grids.xlsx', lon, lat, **fields, persistence=persistence)
    return records,maps,magnetic_maps,persistence


def main():
    parser = ArgumentParser(
        description="Draw the original Rima Bode Figure 2.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    lon, lat, gravity = read_region(args.data_dir / "bouguer_60_660_recomputed.xls")
    radial_field=radial_model(args.data_dir,lon,lat)
    elevation = regional_elevation(args.data_dir, lon, lat)


    args.output_dir.mkdir(parents=True, exist_ok=True)
    clusters, _, _, _ = select_domains(lon, lat, gravity, radial_field, args.output_dir)
    row=R01(args.data_dir)
    domains=name_targets(clusters)+[dict(domain="R01",lon=(float(row["lon_E"])+180)%360-180,lat=float(row["lat_N"]))]
    with plt.rc_context(STYLE):
        plot_figure2(args.output_dir, args.data_dir, lon, lat,
                     gravity, radial_field, elevation, domains)
    print(args.output_dir / "figure2.png")
    print(args.output_dir / "figure2.svg")


if __name__ == "__main__":
    main()
