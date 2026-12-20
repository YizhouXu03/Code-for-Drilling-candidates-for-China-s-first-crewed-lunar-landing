"""Screen isolated sources, fit their common remanence directions and draw the published pole comparison."""

from gravitydata import read_rows, write_table

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
from dataclasses import dataclass
from collections import defaultdict
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import minimize, nnls
from matplotlib.lines import Line2D
from PIL import Image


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


def model_data(model_dir: Path):
    d = load_mat(model_dir / "dipole_location.mat", "D")
    x = load_mat(model_dir / "Xk_L1rb.mat", "Xk_L1rb").ravel()
    n = d.shape[0]
    # Moment components are stacked as all Mx, then all My, then all Mz.
    m = np.stack((x[:n], x[n:2*n], x[2*n:]), axis=1)
    train = load_mat(model_dir / "train_lpka50rbde.mat", "train_lpka50rbde")
    test = load_mat(model_dir / "test_lpka50rbde.mat", "test_lpka50rbde")
    return d, m, train, test


def field_from_dipoles(obs_xyz, src_xyz, moment, chunk=160):
    """Return nT using the same 100 multiplier as main_matrix_R.m.

    Coordinates are metres; moment is A m^2. 100 = 1e9 * mu0/(4*pi).
    """
    result = np.empty_like(obs_xyz)
    for i in range(0, len(obs_xyz), chunk):
        dr = obs_xyz[i:i+chunk, None, :] - src_xyz[None, :, :]
        r2 = np.einsum("ijk,ijk->ij", dr, dr)
        dot = np.einsum("ijk,jk->ij", dr, moment)
        result[i:i+chunk] = np.sum(
            100.0 * (3.0 * dr * dot[:, :, None] / r2[:, :, None]**2.5
                     - moment[None, :, :] / r2[:, :, None]**1.5), axis=1)
    return result


def map_grid(path: Path):
    a = load_mat(path, "bpc_xyzrb")
    lon = lon_cont(a[:, 0])
    ulon = np.unique(np.round(lon, 3))
    ulat = np.unique(np.round(a[:, 1], 3))
    amp = np.full((len(ulat), len(ulon)), np.nan)
    ix = np.searchsorted(ulon, np.round(lon, 3))
    iy = np.searchsorted(ulat, np.round(a[:, 1], 3))
    amp[iy, ix] = np.linalg.norm(a[:, 2:5], axis=1)
    return ulon, ulat, amp


def angular_distance_km(lon1, lat1, lon2, lat2):
    dx = (lon_cont(lon1) - lon_cont(lon2)) * np.cos(np.deg2rad((lat1 + lat2) / 2))
    dy = np.asarray(lat1) - np.asarray(lat2)
    return np.hypot(dx, dy) * np.pi / 180.0 * MOON_RADIUS_KM


def angular_sep(u, v):
    return float(np.rad2deg(np.arccos(np.clip(np.dot(u, v)/(np.linalg.norm(u)*np.linalg.norm(v)), -1, 1))))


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


def select_peaks(lon, lat, field, smoothing_deg=0.2):
    lon2, lat2 = np.meshgrid(lon, lat)
    dx = np.median(np.diff(lon))
    dy = np.median(np.diff(lat))
    smooth = gaussian_filter(field, (smoothing_deg/dy, smoothing_deg/dx))
    maxima = smooth == maximum_filter(smooth, size=(3, 3))
    points = []
    for iy, ix in np.argwhere(maxima):
        x, y = lon[ix], lat[iy]
        margin = 30.3*min(y-lat[0], lat[-1]-y,
                          (x-lon[0])*np.cos(np.deg2rad(y)),
                          (lon[-1]-x)*np.cos(np.deg2rad(y)))
        if margin < 30:
            continue
        dist = angular_distance_km(lon2, lat2, x, y)
        ring = (dist >= 36) & (dist <= 66)
        rms = np.sqrt(np.mean(smooth[ring]**2))
        points.append(dict(lon=x, lat=y, peak=smooth[iy, ix], annulus=rms,
                           isolation=smooth[iy, ix]/max(rms, 1e-12), edge=margin))
    selected = []
    for point in sorted(points, key=lambda p: p["peak"], reverse=True):
        if any(angular_distance_km(point["lon"], point["lat"], q["lon"], q["lat"]) < 55
               for q in selected):
            continue
        point["name"] = f"R{len(selected)+1:02d}"
        selected.append(point)
        if len(selected) == 8:
            break
    return selected


def run_case(train, test, center, geometry, planar=True, warm=None):
    train_design = make_design(train, source_grid(center, geometry), center, planar)
    test_design = make_design(test, source_grid(center, geometry), center, planar)
    model = DirectionFit(*train_design, train[:, 3:6], center)
    fit = model.fit(warm)
    beta0 = np.linalg.lstsq(train_design[1], train[:, 3:6].ravel(), rcond=None)[0]
    prediction = predict(test_design, fit)
    null = (test_design[1]@beta0).reshape(-1, 3)
    rmse = np.sqrt(np.mean((test[:, 3:6]-prediction)**2))
    null_rmse = np.sqrt(np.mean((test[:, 3:6]-null)**2))
    return fit, prediction, float(rmse), float(null_rmse), train_design


def bootstrap(train, center, train_design, seed, reference):
    xy = offsets(train[:, 0], train[:, 1], center)
    _, groups = np.unique(np.floor(xy/.45).astype(int), axis=0, return_inverse=True)
    blocks = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    rng = np.random.default_rng(seed)
    for i in range(64):
        ids = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        equations = (3*ids[:, None]+np.arange(3)).ravel()
        fit = DirectionFit(train_design[0][equations], train_design[1][equations],
                           train[ids, 3:6], center).fit(reference[0], count=32)
        if fit[2].sum() <= 0:
            continue
        yield dict(replicate=i+1, direction_shift_deg=angular_sep(fit[1], reference[1]),
                   **moment_to_pole(fit[1], *center))


def spatial_validation(train, center, reference):
    """Hold out each contiguous quadrant of the training window in turn."""
    xy = offsets(train[:, 0], train[:, 1], center)
    groups = 2*(xy[:, 0] >= 0)+(xy[:, 1] >= 0)
    checks = []
    for quadrant in range(4):
        hold = groups == quadrant
        if hold.sum() < 12 or (~hold).sum() < 40:
            continue
        fit, _, rmse, null, _ = run_case(train[~hold], train[hold], center, Geometry())
        checks.append(dict(quadrant=quadrant+1, heldout_n=int(hold.sum()), esd_rmse=rmse,
                           background_rmse=null, shift_deg=angular_sep(fit[1], reference[1])))
    return checks


def evaluate_candidate(point, train, test, index):
    center = (point["lon"], point["lat"])
    baseline = Geometry()
    tr, te = train[nearby(train, center, 2)], test[nearby(test, center, 2)]
    sectors = np.floor((np.arctan2(*offsets(te[:, 0], te[:, 1], center).T)+np.pi)/(np.pi/4))%8
    coverage = len(np.unique(sectors))
    if len(tr) < 40 or len(te) < 12:
        print(f"{point['name']}: insufficient orbital coverage", flush=True)
        return None
    fit, pred, rmse, null, design = run_case(tr, te, center, baseline)
    gain = 1-rmse/null
    pole = moment_to_pole(fit[1], *center)
    scenarios = [
        ("Reference", baseline, tr, te, True),
        ("Depth 2 km", Geometry(depth=2), tr, te, True),
        ("Depth 18 km", Geometry(depth=18), tr, te, True),
        ("Small footprint", Geometry(footprint=.75), tr, te, True),
        ("Large footprint", Geometry(footprint=1.25), tr, te, True),
        ("Offset grid", Geometry(offset=.225), tr, te, True),
        ("Larger window", Geometry(window=2.4), train[nearby(train, center, 2.4)], te, True),
        ("Constant background", baseline, tr, te, False),
    ]
    median = np.median(tr[:, 2])
    for label, subset in [("Lower altitude", tr[tr[:, 2] <= median]),
                          ("Upper altitude", tr[tr[:, 2] > median])]:
        if len(subset) >= 40:
            scenarios.append((label, baseline, subset, te, True))

    variants = []
    for label, geo, a, b, planar in scenarios:
        if label == "Reference":
            variant, error, nerror = fit, rmse, null
        else:
            variant, _, error, nerror, _ = run_case(a, b, center, geo, planar, warm=fit[0])
        vp = moment_to_pole(variant[1], *center)
        variants.append(dict(candidate=point["name"], scenario=label, depth_km=geo.depth,
                             window_deg=geo.window, footprint_deg=geo.footprint,
                             train_n=len(a), test_rmse=error, null_rmse=nerror,
                             direction_shift_deg=angular_sep(variant[1], fit[1]), **vp))

    potential = gain >= .10 and coverage >= 5
    boot = list(bootstrap(tr, center, design, 20261109+index, fit)) if potential else []
    blocked = spatial_validation(tr, center, fit) if potential else []
    blocked_gain = np.nan
    if blocked:
        model_sse = sum(v["heldout_n"]*v["esd_rmse"]**2 for v in blocked)
        null_sse = sum(v["heldout_n"]*v["background_rmse"]**2 for v in blocked)
        blocked_gain = 1-np.sqrt(model_sse/null_sse)
    p95 = float(np.quantile([r["direction_shift_deg"] for r in boot], .95)) if boot else np.nan
    spread = max(v["direction_shift_deg"] for v in variants)
    tier = "Weak prediction"
    if potential:
        tier = "Prediction only"
        if (len(boot) >= 48 and p95 <= 25 and spread <= 30 and len(variants) == 10
                and point["edge"] >= 60.6 and point["isolation"] >= 1.5
                and all(v["test_rmse"] < null for v in variants)
                and len(blocked) == 4 and blocked_gain > 0
                and max(v["shift_deg"] for v in blocked) <= 35):
            tier = "Stable in tested models"
    print(f"{point['name']} gain={gain:.1%} VGP=({pole['pole_lon_E']:.1f}, "
          f"{pole['pole_lat_N']:.1f}) {tier}", flush=True)
    row = dict(candidate=point["name"], lon_E=center[0]%360, lat_N=center[1],
               field_30km_nT=point["peak"], annulus_rms_nT=point["annulus"],
               isolation_ratio=point["isolation"], edge_km=point["edge"],
               train_n=len(tr), test_n=len(te), covered_octants=coverage, test_rmse=rmse,
               background_rmse=null, test_gain=gain, median_training_altitude_km=median,
               tier=tier, bootstrap_valid=len(boot), bootstrap_direction_p95_deg=p95,
               variant_direction_max_deg=spread, spatial_quadrant_gain=blocked_gain,
               spatial_quadrant_direction_max_deg=max((v["shift_deg"] for v in blocked),
                                                    default=np.nan), **pole)
    return row, variants, boot, te, pred, source_grid(center, baseline), fit[2], blocked, fit[3]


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


def fit_paleopole(data, out):
    """Fit the isolated peaks and write the reference pole and diagnostic grids."""
    out.mkdir(parents=True, exist_ok=True)
    d,m,train,test=model_data(data)
    x,y,_=map_grid(data/"bpc_xyzrb.mat")
    x,y=x[::2],y[::2]
    xx,yy=np.meshgrid(x,y)
    amp=np.linalg.norm(field_from_dipoles(to_xyz(xx.ravel(),yy.ravel(),30),d,m),axis=1).reshape(xx.shape)
    points=select_peaks(x,y,amp)
    results=[value for i,p in enumerate(points) if (value:=evaluate_candidate(p,train,test,i)) is not None]
    write_table(out/'pole_candidates.xlsx',[r[0] for r in results])
    retained=[r for r in results if r[0]["tier"]=="Stable in tested models"]
    row=next(r[0] for r in retained if r[0]["candidate"]=="R01")
    return row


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


def draw_figure(data_dir, row):
    groups = read_catalogue(data_dir / "literature_poles.xls")
    with Image.open(data_dir / "WAC_GLOBAL_E000N0000_008P.TIF") as image:
        wac = np.asarray(image, dtype=float)
    base = 0.14 + 0.63 * np.clip((wac - 12) / 145, 0, 1) ** 0.85
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.9, 5.1))
        fig.subplots_adjust(left=.075, right=.975, top=.975, bottom=.306)
        ax.imshow(base, extent=(-180, 180, -90, 90), cmap="gray", vmin=0, vmax=1)
        draw_literature(ax, groups, lambda lon, lat: (signed_lon(lon), lat))
        ax.scatter(signed_lon(row["pole_lon_E"]), row["pole_lat_N"], marker="*",
                   s=154, c=R01, ec=INK, lw=.9, zorder=8)
        ax.scatter(signed_lon(row["lon_E"]), row["lat_N"], marker="D",
                   s=43, c="white", ec=INK, lw=.9, zorder=8)
        ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude (°E)", ylabel="Latitude (°N)",
               xticks=np.arange(-180, 181, 60), yticks=np.arange(-60, 61, 30))
        ax.grid(alpha=.53, color="white", lw=.5)
        add_legends(fig, groups)
        return fig


def save_figure(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for suffix in ("svg", "png"):
            path = directory / f"{name}.{suffix}"
            fig.savefig(path, dpi=450, facecolor="white", bbox_inches="tight", pad_inches=.085)
            print(path)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--archived", action="store_true", help="Draw using the publication's saved pole coordinates")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.archived:
        row = next(r for r in read_rows(args.data_dir / "pole_candidates.xls") if r["candidate"]=="R01")
        row = {k: float(row[k]) for k in ("lon_E", "lat_N", "pole_lon_E", "pole_lat_N")}
    else:
        row = fit_paleopole(args.data_dir, args.output_dir)
    save_figure(draw_figure(args.data_dir, row), args.output_dir, "figure5")


if __name__ == "__main__":
    main()
