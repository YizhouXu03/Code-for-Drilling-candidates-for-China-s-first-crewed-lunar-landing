"""Compute the vector-field RMSE for trial virtual pole positions around R01."""

from gravitydata import read_rows, write_grid

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
from argparse import ArgumentParser
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
from dataclasses import dataclass
from scipy.optimize import minimize, nnls


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"


MOON_RADIUS_KM = 1737.4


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


def to_xyz(lon_deg, lat_deg, height_km):
    lon, lat = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    r = 1000.0 * (MOON_RADIUS_KM + np.asarray(height_km))
    return np.stack((r * np.cos(lat) * np.cos(lon),
                     r * np.cos(lat) * np.sin(lon),
                     r * np.sin(lat)), axis=-1)


def angular_distance_km(lon1, lat1, lon2, lat2):
    dx = (lon_cont(lon1) - lon_cont(lon2)) * np.cos(np.deg2rad((lat1 + lat2) / 2))
    dy = np.asarray(lat1) - np.asarray(lat2)
    return np.hypot(dx, dy) * np.pi / 180.0 * MOON_RADIUS_KM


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


@dataclass(frozen=True)
class Geometry:
    depth: float = 10
    footprint: float = 1.0
    window: float = 2.0
    offset: float = 0.0


def offsets(lon, lat, center):
    return np.column_stack(((lon_cont(lon)-center[0])*np.cos(np.deg2rad(center[1])),
                            np.asarray(lat)-center[1]))


def nearby(obs, center, radius):
    return angular_distance_km(obs[:, 0], obs[:, 1], *center) <= 30.3*radius


def source_grid(center, geometry):
    limit = int(np.ceil(geometry.footprint/0.45))
    grid = np.arange(-limit, limit+1)*0.45
    x, y = np.meshgrid(grid+geometry.offset, grid+geometry.offset)
    use = np.hypot(x, y) <= geometry.footprint
    return np.column_stack((center[0]+x[use]/np.cos(np.deg2rad(center[1])),
                            center[1]+y[use], np.full(use.sum(), geometry.depth)))


def make_design(obs, sources, center, planar=True):
    xyz = to_xyz(obs[:, 0], obs[:, 1], obs[:, 2])
    source_xyz = to_xyz(sources[:, 0], sources[:, 1], -sources[:, 2])
    dr = xyz[:, None, :]-source_xyz[None, :, :]
    r2 = np.sum(dr**2, axis=-1)
    # 100 nT m^3 / (A m^2), with dipole moments fitted in 10^12 A m^2.
    kernel = 100e12 * (3*dr[..., :, None]*dr[..., None, :]/r2[..., None, None]**2.5
                       - np.eye(3)/r2[..., None, None]**1.5)
    kernel = kernel.transpose(0, 2, 1, 3).reshape(3*len(obs), len(sources), 3)
    coords = offsets(obs[:, 0], obs[:, 1], center)
    features = np.column_stack((np.ones(len(obs)), coords)) if planar else np.ones((len(obs), 1))
    background = np.einsum("nk,ij->nikj", features, np.eye(3)).reshape(3*len(obs), -1)
    return kernel, background


def unit(angles, basis):
    dec, inc = np.deg2rad(angles)
    return basis @ np.array([np.cos(inc)*np.sin(dec), np.cos(inc)*np.cos(dec), -np.sin(inc)])


def sphere_seeds(count):
    index = np.arange(count)+0.5
    return np.column_stack(((index*137.50776405)%360,
                            np.rad2deg(np.arcsin(2*index/count-1))))


class DirectionFit:
    def __init__(self, kernel, background, field, center):
        self.field = field.ravel()
        self.kernel = kernel
        self.background = background
        self.basis = local_basis(*center)
        # Remove the linear background before the constrained solve.
        design = np.column_stack((kernel.reshape(len(kernel), -1), self.field))
        residual = design-background @ np.linalg.lstsq(background, design, rcond=None)[0]
        self.projected = residual[:, :-1].reshape(kernel.shape)
        self.data = residual[:, -1]
        scale = np.linalg.norm(self.projected)/np.sqrt(3*kernel.shape[1])
        self.penalty = 0.02*scale*np.eye(kernel.shape[1])
        self.target = np.r_[self.data, np.zeros(kernel.shape[1])]

    def objective(self, angles):
        direction = unit(angles, self.basis)
        matrix = np.vstack((self.projected @ direction, self.penalty))
        weights, residual = nnls(matrix, self.target, maxiter=12*matrix.shape[1])
        return residual**2/len(self.data), weights

    def fit(self, warm=None, count=84):
        seeds = sphere_seeds(count)
        if warm is not None:
            seeds = np.vstack((warm, seeds))
        values = np.array([self.objective(x)[0] for x in seeds])
        def score(angles):
            return self.objective(angles)[0]
        best = seeds[np.argmin(values)]
        best_score = min(values)
        for i in np.argsort(values)[:2]:
            dec, inc = seeds[i]
            refined = minimize(score, seeds[i], method="Powell",
                               bounds=((dec-32, dec+32), (max(-90, inc-32), min(90, inc+32))),
                               options=dict(xtol=.06, ftol=1e-8, maxiter=35))
            if refined.fun < best_score:
                best, best_score = refined.x, refined.fun
        direction = unit(best, self.basis)
        _, amplitude = self.objective(best)
        remaining = self.field-(self.kernel @ direction) @ amplitude
        background = np.linalg.lstsq(self.background, remaining, rcond=None)[0]
        return best, direction, amplitude, background


def predict(design, fit):
    kernel, background = design
    _, direction, amplitude, beta = fit
    return ((kernel @ direction) @ amplitude+background @ beta).reshape(-1, 3)


def pole_grid(center, train):
    """Profile the actual data RMSE over possible pole coordinates, including polarity."""
    subset=train[nearby(train,center,2)]
    fitter=DirectionFit(*make_design(subset,source_grid(center,Geometry()),center),
                        subset[:,3:6],center)
    grid_lon=np.arange(-180,181,4)
    grid_lat=np.arange(-90,91,4.0)
    grid_lat=np.r_[grid_lat,90.] if grid_lat[-1]!=90 else grid_lat
    x,y=np.meshgrid(grid_lon,grid_lat)
    p=to_xyz(x,y,0)/(1737.4*1000)
    normal=local_basis(*center)[:,2]
    directions=p-3*(p@normal)[...,None]*normal
    directions/=np.linalg.norm(directions,axis=-1,keepdims=True)
    rmse=[]
    for u in directions.reshape(-1,3):
        matrix=fitter.projected@u
        w,_=nnls(np.vstack((matrix,fitter.penalty)),fitter.target,maxiter=12*matrix.shape[1])
        rmse.append(np.sqrt(np.mean((matrix@w-fitter.data)**2)))
    return grid_lon,grid_lat,np.array(rmse).reshape(x.shape)


INK="#263343"


def save(fig,out,name):
    for suffix in ("svg","png"):
        fig.savefig(out/f"{name}.{suffix}",dpi=450,facecolor="white",bbox_inches="tight",pad_inches=.09)
    plt.close(fig)


def pole_misfit(out, row, px, py, pr, *, name="FigureS3", colorbar_pad=0.025):
    fig,ax=plt.subplots(figsize=(7.1,3.7))
    field=ax.pcolormesh(px,py,pr,shading="nearest",cmap="viridis_r",rasterized=True)
    lon=(row["pole_lon_E"]+180)%360-180
    ax.scatter(lon,row["pole_lat_N"],marker="*",s=96,c="#ffda55",
               ec=INK,lw=.75,label="R01 reference pole",zorder=3)
    ax.set(xlabel="Longitude (°E)",ylabel="Latitude (°N)",ylim=(-90,90),
           xlim=(-180,180),xticks=np.arange(-180,181,60),yticks=np.arange(-90,91,30))
    ax.grid(color="white",lw=.45,alpha=.32)
    ax.legend(loc="upper right",framealpha=.95)
    cb=fig.colorbar(field,ax=ax,pad=colorbar_pad)
    cb.set_label("RMSE (nT)")
    save(fig,out,name)


plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                     "font.size":8,"axes.labelsize":8,"axes.titlesize":8,
                     "axes.edgecolor":"#526375","axes.linewidth":.6,
                     "text.color":INK,"xtick.color":INK,"ytick.color":INK,
                     "svg.fonttype":"none","pdf.fonttype":42})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = args.data_dir
    out = args.output_dir
    r = next(r for r in read_rows(data / "pole_candidates.xls") if r["candidate"]=="R01")
    row = {k: float(r[k]) for k in ("lon_E", "lat_N", "pole_lon_E", "pole_lat_N")}
    train = load_mat(data / "train_lpka50rbde.mat", "train_lpka50rbde")
    center = (float(lon_cont(row["lon_E"])), row["lat_N"])
    lon, lat, rmse = pole_grid(center, train)
    write_grid(out / "pole_direction_profile.xlsx", lon, lat, RMSE_nT=rmse)
    pole_misfit(out, row, lon, lat, rmse, name="figureS3", colorbar_pad=0.025)


if __name__ == "__main__":
    main()
