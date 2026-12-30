"""Ray-traced .lenspack v3 baker for Voigtlander Heliar 300mm f/4.5 on 8x10 (240x190 mm).

Optical prescription verbatim from U.S. Patent 2,645,154 (Albrecht Wilhelm Tronnier,
Voigtlander & Sohn AG, July 14, 1953) Example 1 [F = 1.0000, 1:4.5, p'_0 = 0.8663],
scaled to F = 300.0 mm across an 8x10 active image circle (R = 153.05 mm, 240x190 mm).

Traces in real 8x10 millimeters across 7 wavelengths (440-670 nm) and 8 field heights,
and exports in SOLBE full-frame equivalent mm (FF_EQUIV_SCALE = 21.633 / 153.05).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import functools
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import ConvexHull

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optical_sim.hc_prescriptions import hc_glass_refractive_index  # noqa: E402
from optical_sim.lens import LensSystem  # noqa: E402
from optical_sim.psf_baker import _compute_optical_character  # noqa: E402
from optical_sim.raytracer import (  # noqa: E402
    _launch_pupil_rays,
    compute_distortion_and_vignetting,
    find_best_focus_sensor_z,
    trace_psf,
    trace_rays_3d,
)
from optical_sim.surfaces import Surface  # noqa: E402

LENS_ID = "voigtlander_heliar_300_f45_8x10"
LENS_NAME = "Voigtländer Heliar 300mm f/4.5 (8×10)"
LENS_PATENT = "US 2,645,154 (A.W. Tronnier, 1953)"

REAL_FOCAL_LENGTH_MM = 300.0
REAL_MAX_F_NUMBER = 4.5
# 8x10 active area (240 x 190 mm) -> half-diagonal = sqrt(120^2 + 95^2) = 153.052 mm
REAL_IMAGE_CIRCLE_RADIUS_MM = 153.05
FF_IMAGE_CIRCLE_RADIUS_MM = 21.633
FF_EQUIV_SCALE = FF_IMAGE_CIRCLE_RADIUS_MM / REAL_IMAGE_CIRCLE_RADIUS_MM

REAL_F_STOPS: tuple[float, ...] = (4.5, 5.6, 8.0, 11.0, 16.0, 22.0)
FOCUS_DISTANCES_M: tuple[float, ...] = (1.50, 2.95, 100.0)
COC_POSITIVE_AXIS_MM: tuple[float, ...] = (0.07, 0.14, 0.22, 0.35, 0.55, 0.90, 1.40, 2.00, 3.00)
FIELD_HEIGHTS_NORM: tuple[float, ...] = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.88, 1.0)
KERNEL_SIZE = 96
DEFAULT_GRID_RES = 448
P3_LUMINANCE_WEIGHTS = np.array([0.2289746, 0.6917385, 0.0792869], dtype=np.float32)

# US 2,645,154 Example 1 scaled to F = 300.0 mm
# Semi-diameters match physical 82mm front / 75mm rear Compound #5 Heliar 300mm cells
# with positive physical edge thickness on every element and ~50% natural wide-open corner flux.
HELIAR_SURFACES: tuple[tuple[float, float, float, float, str, float], ...] = (
    ( 0.29207 * REAL_FOCAL_LENGTH_MM, 0.05403 * REAL_FOCAL_LENGTH_MM, 1.65953, 57.0, "sphere", 41.0),
    (-0.84699 * REAL_FOCAL_LENGTH_MM, 0.01402 * REAL_FOCAL_LENGTH_MM, 1.60266, 38.4, "sphere", 41.0),
    ( 0.0,                            0.03242 * REAL_FOCAL_LENGTH_MM, 1.0,     0.0,  "sphere", 41.0),
    (-0.63631 * REAL_FOCAL_LENGTH_MM, 0.01402 * REAL_FOCAL_LENGTH_MM, 1.64282, 47.9, "sphere", 33.0),
    ( 0.27162 * REAL_FOCAL_LENGTH_MM, 0.03885 * REAL_FOCAL_LENGTH_MM, 1.0,     0.0,  "sphere", 33.0),
    ( 0.0,                            0.02044 * REAL_FOCAL_LENGTH_MM, 1.0,     0.0,  "stop",   28.5),
    (-2.42415 * REAL_FOCAL_LENGTH_MM, 0.01402 * REAL_FOCAL_LENGTH_MM, 1.60266, 38.4, "sphere", 37.5),
    ( 0.23511 * REAL_FOCAL_LENGTH_MM, 0.05929 * REAL_FOCAL_LENGTH_MM, 1.66867, 47.5, "sphere", 37.5),
    (-0.40597 * REAL_FOCAL_LENGTH_MM, 0.86630 * REAL_FOCAL_LENGTH_MM, 1.0,     0.0,  "sphere", 37.5),
)

SOURCE_FINGERPRINT = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def equiv_f_numbers() -> list[float]:
    return [round(f * FF_EQUIV_SCALE, 3) for f in REAL_F_STOPS]


def defocus_coc_axis_mm() -> list[float]:
    pos = list(COC_POSITIVE_AXIS_MM)
    return [-x for x in reversed(pos)] + [0.0] + pos


@functools.lru_cache(maxsize=4)
def build_heliar_lens() -> LensSystem:
    surfaces = [
        Surface(id=i + 1, type=st, radius=r, thickness=t, n=n, v=v, semi_diameter=sd)
        for i, (r, t, n, v, st, sd) in enumerate(HELIAR_SURFACES)
    ]
    return LensSystem(
        lens_id=LENS_ID,
        name=LENS_NAME,
        patent=LENS_PATENT,
        reference_line="d",
        nominal_focal_length_mm=REAL_FOCAL_LENGTH_MM,
        max_f_number=REAL_MAX_F_NUMBER,
        nominal_f_number=REAL_MAX_F_NUMBER,
        image_circle_radius_mm=REAL_IMAGE_CIRCLE_RADIUS_MM,
        min_focus_distance_m=1.2,
        aperture_blades=12,
        aperture_blade_curvature=0.35,
        surfaces=surfaces,
        dispersion_fn=hc_glass_refractive_index,
    )


def sampling_f_number(real_f_number: float) -> float:
    return real_f_number * 1.45 / 1.65 if real_f_number >= 11.0 else real_f_number


def chunked_trace(lens, origins, dirs, wavelength_nm, sensor_z, f_number=None, record_paths=False, chunk_size=12000):
    if record_paths or len(origins) <= chunk_size:
        return trace_rays_3d(lens, origins, dirs, wavelength_nm, sensor_z, f_number, record_paths)
    results = [
        trace_rays_3d(lens, origins[i : i + chunk_size], dirs[i : i + chunk_size], wavelength_nm, sensor_z, f_number)[0]
        for i in range(0, len(origins), chunk_size)
    ]
    xy = np.concatenate([r.sensor_xy for r in results])
    valid = np.concatenate([r.valid_mask for r in results])
    from optical_sim.raytracer import RayTraceResult
    return (
        RayTraceResult(
            sensor_xy=xy,
            sensor_dirs=np.concatenate([r.sensor_dirs for r in results]),
            valid_mask=valid,
            transmission=float(np.mean(valid)),
            chief_xy=xy.mean(0) if len(xy) else None,
        ),
        None,
    )


@functools.lru_cache(maxsize=64)
def cached_best_focus_z(focus_distance_mm: float, real_f_number: float) -> float:
    return find_best_focus_sensor_z(build_heliar_lens(), focus_distance_mm, real_f_number)


def split_defocus_coc(focus_distance_mm: float, equiv_f_number: float, equiv_coc_radius_mm: float) -> tuple[float, float, float]:
    lens = build_heliar_lens()
    f_eq = lens.paraxial.efl_mm * FF_EQUIV_SCALE
    ci = f_eq * f_eq / (2.0 * equiv_f_number * (focus_distance_mm - f_eq))
    om = 1050.0  # 1.05 m near limit for foreground ray launch
    near_limit = 1100.0
    if equiv_coc_radius_mm >= ci:
        d_new = max(f_eq + f_eq * f_eq / (2.0 * equiv_f_number * equiv_coc_radius_mm), near_limit)
        extra_dz = (
            2.0
            * (equiv_f_number / FF_EQUIV_SCALE)
            * (equiv_coc_radius_mm - f_eq * f_eq / (2.0 * equiv_f_number * (d_new - f_eq)))
            / FF_EQUIV_SCALE
        )
        return 1e7, extra_dz, d_new
    obj_dist = focus_distance_mm / (1.0 - equiv_coc_radius_mm / ci)
    if obj_dist >= om or equiv_coc_radius_mm >= 0.0:
        return obj_dist, 0.0, focus_distance_mm
    cm = ci * (1.0 - focus_distance_mm / om)
    extra_dz = 2.0 * (equiv_f_number / FF_EQUIV_SCALE) * (equiv_coc_radius_mm - cm) / FF_EQUIV_SCALE
    return om, extra_dz, focus_distance_mm


def solve_field_height_for_chief_ray(
    lens: LensSystem, sensor_z: float, object_distance_mm: float, real_f_number: float, target_h_norm: float
) -> float:
    if target_h_norm == 0.0:
        return 0.0
    radius_ic = lens.image_circle_radius_mm
    z_ep = lens.paraxial.entrance_pupil_z_mm
    efl = lens.paraxial.efl_mm

    def chief_y(q: float) -> float:
        tan_t = q * radius_ic / efl
        dirs = np.array([[0.0, tan_t, 1.0]], dtype=np.float64)
        back = object_distance_mm + z_ep if object_distance_mm < 1e6 else 150.0 + z_ep
        origins = np.array([[0.0, -back * tan_t, z_ep - back]], dtype=np.float64)
        res, _ = chunked_trace(lens, origins, dirs, 587.56, sensor_z, real_f_number)
        return float(res.sensor_xy[0, 1]) if len(res.sensor_xy) else float("nan")

    a = target_h_norm
    for _ in range(6):
        y_hit = chief_y(a)
        if not np.isfinite(y_hit) or abs(y_hit) < 1e-6:
            return a
        a *= target_h_norm * radius_ic / y_hit
    return a


def trace_slice(
    focus_distance_mm: float, equiv_f_number: float, equiv_coc_radius_mm: float, field_height_norm: float, grid_res: int
) -> tuple[np.ndarray, float, float]:
    lens = build_heliar_lens()
    real_f = equiv_f_number / FF_EQUIV_SCALE
    obj_dist, extra_dz, focus_mm = split_defocus_coc(focus_distance_mm, equiv_f_number, equiv_coc_radius_mm)
    sensor_z = cached_best_focus_z(focus_mm, real_f)
    solved_h = solve_field_height_for_chief_ray(lens, sensor_z, obj_dist, real_f, field_height_norm)
    res = trace_psf(
        lens,
        solved_h,
        focus_mm,
        obj_dist,
        real_f,
        kernel_size=KERNEL_SIZE,
        grid_res=grid_res,
        sensor_z_override=sensor_z + extra_dz,
        sampling_f_number=sampling_f_number(real_f),
        trace_rays_fn=chunked_trace,
    )
    psf = res["psf"]
    rgba = np.concatenate([psf, (psf @ P3_LUMINANCE_WEIGHTS)[..., None]], axis=-1)
    return (
        rgba,
        float(res["half_extent_mm"]) * FF_EQUIV_SCALE,
        float(res["rms_radius_mm"]) * FF_EQUIV_SCALE,
    )


def row_path(out_dir: Path, grid_res: int, i: int, j: int, d: int) -> Path:
    return out_dir / "parts" / f"heliar_{grid_res}_{i}_{j}_{d}.npz"


def bake_row_job(args: tuple[int, int, int, str, int, bool]) -> tuple[int, int, int, float]:
    i, j, d, out_str, grid_res, overwrite = args
    t0 = time.time()
    out_dir = Path(out_str)
    p = row_path(out_dir, grid_res, i, j, d)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and p.exists():
        try:
            with np.load(p, allow_pickle=False) as q:
                if str(q["fp"].item()) == SOURCE_FINGERPRINT and q["a"].shape == (len(FIELD_HEIGHTS_NORM), KERNEL_SIZE, KERNEL_SIZE, 4):
                    return i, j, d, time.time() - t0
        except Exception:
            pass
    focus_mm = FOCUS_DISTANCES_M[i] * 1e3
    equiv_f = equiv_f_numbers()[j]
    equiv_coc = defocus_coc_axis_mm()[d]
    slices = [trace_slice(focus_mm, equiv_f, equiv_coc, h, grid_res) for h in FIELD_HEIGHTS_NORM]
    tmp = p.with_name(f"{p.stem}.{os.getpid()}.tmp.npz")
    np.savez(
        tmp,
        a=np.stack([x[0] for x in slices]).astype(np.float16),
        e=np.array([x[1] for x in slices], dtype=np.float64),
        s=np.array([x[2] for x in slices], dtype=np.float64),
        fp=SOURCE_FINGERPRINT,
    )
    os.replace(tmp, p)
    return i, j, d, time.time() - t0


def relative_irradiance_at_h(lens: LensSystem, focus_distance_mm: float, real_f: float, sensor_z: float, h: float) -> float:
    q = solve_field_height_for_chief_ray(lens, sensor_z, focus_distance_mm, real_f, h)
    field_angle = float(np.arctan(q * lens.image_circle_radius_mm / lens.paraxial.efl_mm))
    origins, dirs, _ = _launch_pupil_rays(lens, field_angle, focus_distance_mm, sampling_f_number(real_f), grid_res=161, jitter=False)
    res, _ = chunked_trace(lens, origins, dirs, 555.0, sensor_z, real_f)
    return float(ConvexHull(res.sensor_dirs[:, :2]).volume)


def assemble_lenspack(out_dir: Path, grid_res: int) -> Path:
    lens = build_heliar_lens()
    f_nums = equiv_f_numbers()
    coc_axis = defocus_coc_axis_mm()
    n_shape = (len(FOCUS_DISTANCES_M), len(f_nums), len(coc_axis), len(FIELD_HEIGHTS_NORM))

    atlas = np.zeros((*n_shape, KERNEL_SIZE, KERNEL_SIZE, 4), dtype=np.float16)
    extents = np.zeros(n_shape, dtype=np.float64)
    rms = np.zeros(n_shape, dtype=np.float64)
    rel_flux = np.zeros(n_shape, dtype=np.float64)

    for i, fm in enumerate(FOCUS_DISTANCES_M):
        for j, fn in enumerate(f_nums):
            real_f = fn / FF_EQUIV_SCALE
            sensor_z = cached_best_focus_z(fm * 1e3, real_f)
            vals = [relative_irradiance_at_h(lens, fm * 1e3, real_f, sensor_z, h) for h in FIELD_HEIGHTS_NORM]
            rel_flux[i, j] = np.array([v / vals[0] for v in vals])[None]
            for d in range(len(coc_axis)):
                with np.load(row_path(out_dir, grid_res, i, j, d), allow_pickle=False) as q:
                    atlas[i, j, d] = q["a"]
                    extents[i, j, d] = q["e"]
                    rms[i, j, d] = q["s"]

    p = lens.paraxial
    dv = {}
    for j, fn in enumerate(f_nums):
        real_f = fn / FF_EQUIV_SCALE
        samples = compute_distortion_and_vignetting(
            lens,
            f_number=real_f,
            image_heights_mm=[h * REAL_IMAGE_CIRCLE_RADIUS_MM for h in FIELD_HEIGHTS_NORM],
            grid_res=65,
            sampling_f_number=sampling_f_number(real_f),
            trace_rays_fn=chunked_trace,
        )["samples"]
        dv[f"{fn:.2f}"] = [
            {
                **s,
                **{k: s[k] * FF_EQUIV_SCALE for k in s if k.startswith("y_")},
                "rel_illum_pct": 100.0 * float(rel_flux[-1, j, 0, m]),
            }
            for m, s in enumerate(samples)
        ]

    atlas_bytes = int(atlas.nbytes)
    manifest = {
        "format": "lenspack",
        "version": 3,
        "units": f"full-frame equivalent mm (real 8x10 mm x {FF_EQUIV_SCALE:.5f})",
        "lens": {
            "id": LENS_ID,
            "name": LENS_NAME,
            "patent": LENS_PATENT,
            "focal_length_mm": round(p.efl_mm * FF_EQUIV_SCALE, 4),
            "nominal_focal_length_mm": round(p.efl_mm * FF_EQUIV_SCALE, 1),
            "max_f_number": round(f_nums[0], 3),
            "nominal_f_number": round(f_nums[0], 2),
            "image_circle_radius_mm": FF_IMAGE_CIRCLE_RADIUS_MM,
            "min_focus_distance_m": 1.2,
            "aperture_blades": lens.aperture_blades,
            "bfl_mm": round(p.bfl_mm * FF_EQUIV_SCALE, 4),
            "entrance_pupil_z_mm": round(p.entrance_pupil_z_mm * FF_EQUIV_SCALE, 4),
            "exit_pupil_z_rel_last_mm": round(p.exit_pupil_z_mm * FF_EQUIV_SCALE, 4),
        },
        "real_lens": {
            "focal_length_mm": round(p.efl_mm, 3),
            "max_f_number": REAL_MAX_F_NUMBER,
            "image_circle_radius_mm": REAL_IMAGE_CIRCLE_RADIUS_MM,
            "format_name": "8x10 (240x190 mm)",
            "real_f_numbers": list(REAL_F_STOPS),
        },
        "optical_character": _compute_optical_character(lens),
        "atlas": {
            "file": "psf_atlas.bin",
            "dtype": "float16",
            "metal_pixel_format": "rgba16Float",
            "color_space": "display_p3",
            "layout": "[focus_index][f_index][defocus_index][field_index][y][x][4]",
            "shape": [*n_shape, KERNEL_SIZE, KERNEL_SIZE, 4],
            "bytes": atlas_bytes,
            "focus_distances_m": list(FOCUS_DISTANCES_M),
            "f_numbers": [round(x, 3) for x in f_nums],
            "defocus_coc_radius_mm": coc_axis,
            "field_heights_norm": list(FIELD_HEIGHTS_NORM),
            "orientation": "+y points radially outward from optical axis; rotate by pixel azimuth atan2(y, x) - pi/2",
        },
        "slice_half_extent_mm": np.round(extents, 5).tolist(),
        "slice_relative_flux": np.round(rel_flux, 4).tolist(),
        "slice_rms_radius_mm": np.round(rms, 5).tolist(),
        "distortion_and_vignetting": dv,
    }

    bundle_dir = out_dir / f"{LENS_ID}.lenspack"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    atlas.tofile(bundle_dir / "psf_atlas.bin")
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float) + "\n", encoding="utf-8")

    sums = atlas.astype(np.float32).sum(axis=(4, 5))
    print(
        f"Assembled {bundle_dir}: shape={n_shape} size={atlas_bytes / 2**20:.1f} MiB "
        f"finite={bool(np.isfinite(atlas).all())} sum={sums.min():.4f}..{sums.max():.4f} "
        f"corner_flux_open={rel_flux[:, 0, 0, -1].round(3)}",
        flush=True,
    )
    return bundle_dir


def _low_prio() -> None:
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid-res", type=int, default=DEFAULT_GRID_RES)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    f_nums = equiv_f_numbers()
    coc_axis = defocus_coc_axis_mm()
    jobs = [
        (i, j, d, str(out_dir), args.grid_res, args.overwrite)
        for i in range(len(FOCUS_DISTANCES_M))
        for j in range(len(f_nums))
        for d in range(len(coc_axis))
    ]
    t0 = time.time()
    print(
        f"Baking {LENS_NAME}: rows={len(jobs)} grid_res={args.grid_res} workers={args.workers} "
        f"eq_efl={build_heliar_lens().paraxial.efl_mm * FF_EQUIV_SCALE:.2f}mm eq_f={f_nums}",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_low_prio) as ex:
        for n, _ in enumerate(ex.map(bake_row_job, jobs), 1):
            if n % 20 == 0 or n == len(jobs):
                print(f"{time.strftime('%H:%M:%S')} {n}/{len(jobs)} rows ({time.time() - t0:.1f}s)", flush=True)

    assemble_lenspack(out_dir, args.grid_res)
    print(f"Total bake time: {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
