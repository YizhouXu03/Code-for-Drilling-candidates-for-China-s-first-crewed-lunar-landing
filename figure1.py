"""Plot the two lunar-nearside panels in Figure 1.

Usage: python code/figure1.py
Uses LOLA LDEM16 and the Ravat et al. (2020) model from pyshtools.
The faint graticule is retained, without its longitude and latitude labels.
"""

from gravitydata import terrain_grid
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
N = 1200


STYLE = {
    "font.family": "Arial",
    "font.size": 10.5,
    "axes.linewidth": 0.8,
    "savefig.bbox": "tight",
}


RIMA_LON_MIN = -10.0


RIMA_LON_MAX = 5.0


RIMA_LAT_MIN = 5.0


RIMA_LAT_MAX = 20.0


APOLLO_SITES = {
    "Apollo 11": (23.47297, 0.67408),
    "Apollo 12": (-23.42157, -3.01239),
    "Apollo 14": (-17.47136, -3.64530),
    "Apollo 15": (3.63386, 26.13222),
    "Apollo 16": (15.50019, -8.97301),
    "Apollo 17": (30.77168, 20.19080),
}


def read_lola():
    x,y,z=terrain_grid()
    return x[1436:4321:4],y[3::4],z[3::4,1436:4321:4].astype(float)*.0005


def bilinear_sample(lon, lat, z, qlon, qlat):
    """Bilinear interpolation on the regular lon-lat grid."""
    u = (qlon - lon[0]) / (lon[-1] - lon[0]) * (len(lon) - 1)
    v = (qlat - lat[0]) / (lat[-1] - lat[0]) * (len(lat) - 1)

    i0 = np.floor(v).astype(int)
    j0 = np.floor(u).astype(int)
    i1 = np.clip(i0 + 1, 0, len(lat) - 1)
    j1 = np.clip(j0 + 1, 0, len(lon) - 1)
    i0 = np.clip(i0, 0, len(lat) - 1)
    j0 = np.clip(j0, 0, len(lon) - 1)

    fv = v - i0
    fu = u - j0

    z00 = z[i0, j0]
    z01 = z[i0, j1]
    z10 = z[i1, j0]
    z11 = z[i1, j1]
    return (
        z00 * (1 - fu) * (1 - fv)
        + z01 * fu * (1 - fv)
        + z10 * (1 - fu) * fv
        + z11 * fu * fv
    )


def project(lon_deg, lat_deg):
    """Forward orthographic projection for the nearside."""
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    visible = np.cos(lat) * np.cos(lon) >= 0.0
    x = np.cos(lat) * np.sin(lon)
    y = np.sin(lat)
    return x, y, visible


def topography_cmap():
    return colors.LinearSegmentedColormap.from_list(
        "lunar_topography",
        [
            "#173b9f", "#2376c5", "#26b8d1", "#28cdb4",
            "#3bcf78", "#d8df8a", "#c4ae76", "#9b7c68",
            "#c9bab1", "#f4f2f1",
        ],
        N=256,
    )


def draw_rima_box(ax):
    n = 300
    segments = [
        (np.linspace(RIMA_LON_MIN, RIMA_LON_MAX, n), np.full(n, RIMA_LAT_MIN)),
        (np.linspace(RIMA_LON_MIN, RIMA_LON_MAX, n), np.full(n, RIMA_LAT_MAX)),
        (np.full(n, RIMA_LON_MIN), np.linspace(RIMA_LAT_MIN, RIMA_LAT_MAX, n)),
        (np.full(n, RIMA_LON_MAX), np.linspace(RIMA_LAT_MIN, RIMA_LAT_MAX, n)),
    ]
    for lo, la in segments:
        x, y, vis = project(lo, la)
        ax.plot(x[vis], y[vis], color="#d62728", lw=2.4, zorder=20)

    xc, yc, _ = project(-8.4, 20.7)
    ax.text(
        float(xc), float(yc), "Rima Bode",
        color="#c51b1d", fontsize=9.8, fontweight="bold",
        ha="left", va="bottom",
        bbox=dict(facecolor="white", edgecolor="#d62728",
                  boxstyle="round,pad=0.2", alpha=0.92),
        zorder=22,
    )


def project_nearside(lon, lat, field):
    """Sample a longitude–latitude field on the original orthographic grid."""
    xy = np.linspace(-1, 1, N)
    xx, yy = np.meshgrid(xy, xy)
    rho2 = xx**2 + yy**2
    inside = rho2 <= 1
    qlat = np.degrees(np.arcsin(np.clip(yy[inside], -1, 1)))
    qlon = np.degrees(np.arctan2(xx[inside], np.sqrt(np.clip(1 - rho2[inside], 0, 1))))
    values = np.full(xx.shape, np.nan)
    values[inside] = bilinear_sample(lon, lat, field, qlon, qlat)
    return values


def draw_annotations(ax, letter):
    ax.add_patch(Circle((0, 0), 1, fill=False, ec="0.12", lw=.8, zorder=9))
    for angle in (-60, -30, 0, 30, 60):
        span = np.linspace(-88, 88, 300)
        fixed = np.full_like(span, angle)
        for lon, lat in ((fixed, span), (span, fixed)):
            x, y, visible = project(lon, lat)
            ax.plot(x[visible], y[visible], color="white", alpha=.28, lw=.45, zorder=4)
    draw_rima_box(ax)
    offsets = {
        "Apollo 11": (7, 5), "Apollo 12": (-24, 10), "Apollo 14": (-24, -17),
        "Apollo 15": (7, 7), "Apollo 16": (7, -11), "Apollo 17": (7, 6),
    }
    for name, (lon, lat) in APOLLO_SITES.items():
        x, y, visible = project(lon, lat)
        if visible:
            ax.scatter(x, y, s=115, marker="*", fc="#ffdc49", ec="0.1", lw=.75, zorder=18)
            ax.annotate(
                name.replace("Apollo ", "A"), (float(x), float(y)), xytext=offsets[name],
                textcoords="offset points", fontsize=9.7, color="0.05", fontweight="bold",
                zorder=19, bbox=dict(fc="white", ec="none", alpha=.82, pad=.8),
            )
    ax.text(-.97, .96, letter, size=14, weight="bold", ha="left", va="top",
            bbox=dict(fc="white", ec="none", alpha=.87, pad=1.5), zorder=25)
    ax.set(xlim=(-1.015, 1.015), ylim=(-1.015, 1.015), aspect="equal")
    ax.axis("off")


def synthesize_ravat(lon, lat):
    """Degree-450 Schmidt semi-normalized magnetic potential at r=1737.4 km.
    Evaluate radial and tangential components on a geographic grid.
    """
    degree_max=450
    cache=Path.home()/"AppData/Local/pyshtools/pyshtools/Cache/6dfa0033d5a7a80525dd1a875736f7cc-viewcontent.cgi"
    if cache.exists():
        l,m,c,s=np.loadtxt(cache,skiprows=9,unpack=True)
        g=np.zeros((451,451))
        h=g.copy()
        g[l.astype(int),m.astype(int)]=c
        h[l.astype(int),m.astype(int)]=s
    else:
        from pyshtools.datasets import Moon
        g,h=Moon.Ravat2020(lmax=450).to_array(normalization="schmidt",csphase=1,errors=False)
    m=np.arange(degree_max+1)
    lam=np.deg2rad(lon); phi=np.deg2rad(lat)
    z=np.sin(phi)[:,None]; c=np.cos(phi)[:,None]
    older=np.zeros((len(lat),len(m))); prev=older.copy();prev[:,0]=1.
    dolder=older.copy();dprev=older.copy()
    radial_cos=older.copy();radial_sin=older.copy()
    lat_cos=older.copy();lat_sin=older.copy()
    phi_cos=older.copy();phi_sin=older.copy()
    for l in range(1,degree_max+1):
        row=np.zeros_like(prev);dr=np.zeros_like(prev)
        a=np.sqrt(3. if l==1 else (2*l+1)/(2*l))
        row[:,l]=a*c[:,0]*prev[:,l-1]
        dr[:,l]=a*(c[:,0]*dprev[:,l-1]-z[:,0]*prev[:,l-1])
        a=np.sqrt(2*l+1)
        row[:,l-1]=a*z[:,0]*prev[:,l-1]
        dr[:,l-1]=a*(c[:,0]*prev[:,l-1]+z[:,0]*dprev[:,l-1])
        mm=m[:l-1]
        scale=(2*l+1)/((l-mm)*(l+mm))
        a=np.sqrt(scale*(2*l-1))
        b=np.sqrt(scale*((l-mm-1)*(l+mm-1))/(2*l-3))
        row[:,:l-1]=a*z*prev[:,:l-1]-b*older[:,:l-1]
        dr[:,:l-1]=a*(c*prev[:,:l-1]+z*dprev[:,:l-1])-b*dolder[:,:l-1]
        # Convert 4-pi normalized P_lm to Schmidt functions.
        arow=row/np.sqrt(2*l+1); ad=dr/np.sqrt(2*l+1)
        radial_cos+=(l+1)*arow*g[l]; radial_sin+=(l+1)*arow*h[l]
        lat_cos+=ad*g[l]; lat_sin+=ad*h[l]
        phi_cos-=arow*h[l]*m; phi_sin+=arow*g[l]*m
        older,prev=prev,row;dolder,dprev=dprev,dr
    phase=lam[:,None]*m
    ct,st=np.cos(phase),np.sin(phase)
    br=radial_cos@ct.T+radial_sin@st.T
    bt=lat_cos@ct.T+lat_sin@st.T
    bp=(phi_cos@ct.T+phi_sin@st.T)/c
    return np.sqrt(br**2+bt**2+bp**2)

def make_figure1(data_dir):
    # The 0.2-degree geographic grid resolves the degree-450 field; project onto the display sphere.
    mlon=np.linspace(-90.,90.,901)
    mlat=np.linspace(-89.9999,89.9999,901)
    total=synthesize_ravat(mlon,mlat)
    magnetic_field=project_nearside(mlon,mlat,total)
    lon, lat, elevation = read_lola()
    topography = project_nearside(lon, lat, elevation)
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 6), facecolor="white")
    fig.subplots_adjust(left=.016, right=.984, bottom=.145, top=.99, wspace=.02)
    extent = (-1, 1, -1, 1)
    elevation_map = axes[0].imshow(
        topography, extent=extent, origin="lower", interpolation="bilinear",
        cmap=topography_cmap(), norm=colors.TwoSlopeNorm(vmin=-7, vcenter=0, vmax=7),
    )
    magnetic_map = axes[1].imshow(
        magnetic_field, extent=extent, origin="lower", interpolation="bilinear",
        cmap="turbo", vmin=0, vmax=20,
    )
    for ax, letter in zip(axes, "ab"):
        draw_annotations(ax, letter)
    for ax, image, label, extend in zip(
        axes, (elevation_map, magnetic_map), ("Elevation (km)", "|B| (nT)"), ("both", "max"),
    ):
        box = ax.get_position()
        cax = fig.add_axes([box.x0 + .10 * box.width, .075, .80 * box.width, .021])
        bar = fig.colorbar(image, cax=cax, orientation="horizontal", extend=extend)
        bar.ax.tick_params(labelsize=8, length=2, pad=2)
        bar.set_label(label, fontsize=9, labelpad=2)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "figure1.png")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = make_figure1(args.data_dir)
        fig.savefig(args.output, dpi=400, facecolor="white")
        plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()

