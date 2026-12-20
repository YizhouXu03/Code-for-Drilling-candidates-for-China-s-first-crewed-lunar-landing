"""Invert the processed training vectors and predict surface and validation fields."""

from gravitydata import write_numeric_table
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import h5py
from scipy.linalg.blas import dsymv, dsyrk
from scipy.io import savemat


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"


def dipole_positions():
    """52 x 52 regularly spaced equivalent dipoles, ten kilometres below the reference sphere."""
    lon = np.repeat(np.linspace(-10.15, 5.15, 52), 52)
    lat = np.tile(np.linspace(4.85, 20.15, 52), 52)
    return to_xyz(lon, lat, -10.)


MOON_RADIUS_KM = 1737.4


def load_mat(path: Path, variable: str) -> np.ndarray:
    try:
        with h5py.File(path, "r") as f:
            out = np.asarray(f[variable], dtype=float)
        return out.T if out.ndim == 2 else out
    except OSError:
        from scipy.io import loadmat
        return np.asarray(loadmat(path)[variable], dtype=float)


def to_xyz(lon_deg, lat_deg, height_km):
    lon, lat = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    r = 1000.0 * (MOON_RADIUS_KM + np.asarray(height_km))
    return np.stack((r * np.cos(lat) * np.cos(lon),
                     r * np.cos(lat) * np.sin(lon),
                     r * np.sin(lat)), axis=-1)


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


LAMBDA_L2 = 1e-23


LAMBDA_L1 = 1e-11


RELATIVE_RMS_TOLERANCE = 1e-6


COMPONENTS = ("Bx", "By", "Bz", "Br", "Btheta", "Bphi")


def equivalent_dipole_design(observation_xyz, source_xyz):
    """Map stacked source moments in A m² to stacked Cartesian field in nT."""
    n_obs = len(observation_xyz)
    n_src = len(source_xyz)
    displacement = observation_xyz[:, None, :] - source_xyz[None, :, :]
    dx, dy, dz = np.moveaxis(displacement, -1, 0)
    radius = np.sqrt(dx**2 + dy**2 + dz**2)
    inverse_r3 = 1.0 / radius**3
    inverse_r5 = 1.0 / radius**5
    design = np.empty((3 * n_obs, 3 * n_src), order="F")
    for obs_component in range(3):
        row = slice(obs_component * n_obs, (obs_component + 1) * n_obs)
        for src_component in range(3):
            col = slice(src_component * n_src, (src_component + 1) * n_src)
            block = design[row, col]
            block[:] = 300.0 * displacement[:, :, obs_component] * displacement[:, :, src_component] * inverse_r5
            if obs_component == src_component:
                block -= 100.0 * inverse_r3
    return design


def normal_equations(observation_xyz, source_xyz, field, block_size):
    """Accumulate the lower triangle of GᵀG and Gᵀb without storing the full G."""
    n_parameters = 3 * len(source_xyz)
    gram = np.zeros((n_parameters, n_parameters), order="F")
    rhs = np.zeros(n_parameters)
    for start in range(0, len(observation_xyz), block_size):
        section = slice(start, start + block_size)
        design = equivalent_dipole_design(observation_xyz[section], source_xyz)
        gram = dsyrk(1.0, design, beta=1.0, c=gram, trans=1, lower=1, overwrite_c=1)
        rhs += design.T @ field[section].T.ravel()
    return gram, rhs


def absolute_column_sum(gram, chunk=64):
    """Return max(sum(abs(GᵀG), axis=0)) from its stored lower triangle."""
    column_sum = np.zeros(len(gram))
    row_sum = np.zeros(len(gram))
    for start in range(0, len(gram), chunk):
        block = slice(start, start + chunk)
        absolute = np.abs(gram[:, block])
        column_sum[block] = absolute.sum(axis=0)
        row_sum += absolute.sum(axis=1)
    return np.max(column_sum + row_sum - np.abs(gram.diagonal()))


def solve_moments(gram, rhs, field):
    """Replicate MATLAB conjugate-gradient L₂ followed by warm-started L₁ FISTA."""
    data_norm_squared = np.dot(field.ravel(), field.ravel())

    def gram_product(vector):
        return dsymv(1.0, gram, vector, lower=1)

    def training_rms(vector):
        # Algebraically the norm of b − Gm. All observations contributed to gram and rhs.
        residual_squared = data_norm_squared + np.dot(vector, gram_product(vector) - 2.0 * rhs)
        return np.sqrt(max(0.0, residual_squared) / field.size)

    def stagnated(current, previous):
        return abs(current - previous) / (previous + np.finfo(float).eps) < RELATIVE_RMS_TOLERANCE

    l2_rms = []
    # Start with one A m² for each dipole moment component.
    moment = np.ones(len(rhs))
    residual = rhs - (gram_product(moment) + LAMBDA_L2 * moment)
    direction = residual.copy()
    for _ in range(500):
        normal_direction = gram_product(direction) + LAMBDA_L2 * direction
        old_residual_squared = np.dot(residual, residual)
        alpha = old_residual_squared / np.dot(direction, normal_direction)
        moment += alpha * direction
        residual -= alpha * normal_direction
        beta = np.dot(residual, residual) / old_residual_squared
        direction = residual + beta * direction
        l2_rms.append(training_rms(moment))
        if len(l2_rms) > 1 and (
            l2_rms[-1] < RELATIVE_RMS_TOLERANCE or stagnated(l2_rms[-1], l2_rms[-2])
        ):
            break
    l2_moment = moment.copy()

    step = 1.0 / absolute_column_sum(gram)
    threshold = LAMBDA_L1 * step
    accelerated = moment.copy()
    acceleration = 1.0
    l1_rms = []
    for _ in range(1_000):
        update = accelerated - step * (gram_product(accelerated) - rhs)
        next_moment = np.sign(update) * np.maximum(np.abs(update) - threshold, 0.0)
        next_acceleration = (1.0 + np.sqrt(1.0 + 4.0 * acceleration**2)) / 2.0
        accelerated = next_moment + ((acceleration - 1.0) / next_acceleration) * (next_moment - moment)
        acceleration = next_acceleration
        moment = next_moment
        l1_rms.append(training_rms(moment))
        if len(l1_rms) > 1 and stagnated(l1_rms[-1], l1_rms[-2]):
            break
    return l2_moment, moment, l2_rms, l1_rms


def six_components(work, longitude, latitude):
    """Match the supplied validation table's Bx, By, Bz, Br, Btheta, Bphi order."""
    east_north_up = np.einsum("ni,nij->nj", work, local_basis(longitude, latitude))
    return np.column_stack((work, east_north_up[:, 2], -east_north_up[:, 1], east_north_up[:, 0]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    data, out = args.data_dir, args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    training = load_mat(data / "train_lpka50rbde.mat", "train_lpka50rbde")
    validation = load_mat(data / "test_lpka50rbde.mat", "test_lpka50rbde")
    print(f"Training {len(training)}, validation {len(validation)}", flush=True)

    sources = dipole_positions()
    training_xyz = to_xyz(*training[:, :3].T)
    print("Forming the dipole normal equations", flush=True)
    gram, rhs = normal_equations(training_xyz, sources, training[:, 3:6], 256)
    print("Solving L2 and L1 regularization stages", flush=True)
    initial, moment, rms_l2, rms_l1 = solve_moments(gram, rhs, training[:, 3:6])
    savemat(out / 'regional_L2_warm_start.mat', {'X_L2_best': initial[:, None]}, do_compression=True)
    del gram
    moments = moment.reshape(3, -1).T
    savemat(out / "dipole_location.mat", {"D": sources}, do_compression=True)
    savemat(out / "Xk_L1rb.mat", {"Xk_L1rb": moment[:, None]}, do_compression=True)

    # The published surface grid has 151 x 151 points and longitude-major ordering.
    longitude = np.repeat(np.linspace(-10., 5., 151), 151)
    latitude = np.tile(np.linspace(5., 20., 151), 151)
    surface = field_from_dipoles(to_xyz(longitude, latitude, 0.), sources, moments)
    savemat(out / "bpc_xyzrb.mat", {"bpc_xyzrb": np.column_stack(
        (longitude % 360., latitude, surface))}, do_compression=True)

    lon, lat, height = validation[:, :3].T
    prediction = six_components(field_from_dipoles(to_xyz(lon, lat, height), sources, moments), lon, lat)
    observed = six_components(validation[:, 3:6], lon, lat)
    rmse = np.sqrt(np.mean((prediction - observed)**2, axis=0))
    write_numeric_table(out / 'regional_holdout.xlsx',
                        ['lon_E', 'lat_N', 'height_km',
                         *[f'regional_{c}_nT' for c in COMPONENTS]],
                        np.column_stack((lon%360., lat, height, prediction)))
    print(dict(zip(COMPONENTS, rmse)), flush=True)


if __name__ == "__main__":
    main()

