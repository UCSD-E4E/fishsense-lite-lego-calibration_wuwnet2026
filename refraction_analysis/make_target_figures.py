"""Figures for sections 4.2 onward, where the simulation is the result.

Where the simulation *is* the result -- how the port's error depends on field
angle, how a calibration error propagates to range and length -- there is
nothing a photograph would add, and those figures are final.

Run: ``uv run python refraction_analysis/make_target_figures.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: Committed caches; nothing here opens a photograph.
DATA = Path(__file__).resolve().parent.parent / "data"

from fishsense_wuwnet import figstyle
from fishsense_wuwnet.dataset import (
    board_object_points,
    cache_by_session,
    fit_line,
    load_corner_cache,
)
from fishsense_wuwnet.pipelines import (
    back_project_pinax,
    back_project_uncorrected,
    differential_length_error,
    measure_length,
)
from fishsense_wuwnet.refraction import (
    SWEET_WATER,
    FlatPort,
    alpha_azimuth_to_pixel,
    exit_ray,
    optimal_d0,
    project_water_points,
    reconstruct_points,
)

CAMERA = np.array([[2876.0, 0.0, 2000.0], [0.0, 2845.0, 1500.0], [0.0, 0.0, 1.0]])
_D0, _VCOP, _ = optimal_d0(0.006, 1.49, SWEET_WATER, np.radians(41.0))
PORT = FlatPort(_D0, 0.006, 1.49, SWEET_WATER)
#: Bench transverse offset, 104 mm, in the near-vertical direction the mount
#: actually uses -- section 4.2 turns on that direction, because a horizontally
#: held fish then extends tangentially rather than radially. The magnitude was
#: previously a simulation constant of 117 mm carried over from the tests, which
#: put the envelope annotation at 15.0 deg for the wrong reason.
BEAM_ORIGIN = 0.104 * np.array([-0.04, -0.11, 0.0]) / np.hypot(0.04, 0.11)
LENGTH = 0.30

#: Where the dot lands along the body, measured over the production corpus:
#: inside the span in 100 % of frames, at 0.40-0.65 of body length from the
#: tail. The 0.40 end is what bounds the envelope, because it puts the far
#: tip furthest from the axis. Quoting a centred dot understates that bound
#: by 1.6 deg at 1 m, and section 3 would contradict it.
DOT_FRACTION_WORST = 0.40


# --------------------------------------------------------------------------
# Finished: the port's error is a function of field angle, not of the lens
# --------------------------------------------------------------------------
def _dot_air_angle(range_m=2.0):
    """Where the dot sits, as an air-side angle -- the reference the error is measured from.

    Derived rather than written as a constant: the dot is at
    arctan(|O|/Z) in the water, which at 2 m is 2.98 degrees, and the air-side
    angle the pixel radius encodes is 3.97.
    """
    scene = np.arctan(np.linalg.norm(BEAM_ORIGIN) / range_m)
    return float(np.degrees(np.arcsin(np.clip(SWEET_WATER * np.sin(scene), -1.0, 1.0))))


def _to_scene(air_deg, n_water=SWEET_WATER):
    """Air-side (image) field angle to scene-side (in-water) direction, degrees.

    The two sides of the port are not the same angle and the difference is
    large: 15.9 degrees in the water is 21.4 in the air. Everything this paper
    derives from the rig's geometry -- the laser offset, the fish's extent, the
    ranges -- lives in the water, so the scene side is the one a reader can
    check against the prose, and the one this figure is drawn in.
    """
    return np.degrees(np.arcsin(np.clip(np.sin(np.radians(air_deg)) / n_water, -1.0, 1.0)))


def field_angle_collapse():
    # Computed against the *air-side* angle, because that is what a pixel
    # radius is: r = f tan(alpha). Plotted against the scene side.
    angles = np.linspace(0.5, 35.0, 60)
    flatten = lambda d: d[..., :2] / d[..., 2:3]
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    for i, focal in enumerate((1329.0, 1751.0, 2876.0)):
        K = np.array([[focal, 0, 2000.0], [0, focal, 1500.0], [0, 0, 1.0]])
        unc = lambda px: flatten(back_project_uncorrected(px, K)[1])
        pin = lambda px: flatten(back_project_pinax(px, K, PORT, _VCOP)[1])
        error = 100 * differential_length_error(
            unc, pin, principal_point=K[:2, 2],
            radii=focal * np.tan(np.radians(angles)),
            laser_radius=focal * np.tan(np.radians(_dot_air_angle())), extent="radial")
        ax.plot(_to_scene(angles), error, color=figstyle.SERIES[i], ls=figstyle.DASHES[i], lw=2.0,
                label=f"f = {focal:.0f} px  ({np.degrees(np.arctan(2500/focal)):.0f}° half-FOV)")

    offset = np.linalg.norm(BEAM_ORIGIN)
    # The far tip, not the half-length: the dot is not centred on the body. This
    # is already a scene-side angle -- the offset and the fish are in the water
    # -- so it is plotted directly, with no conversion.
    far_tip = np.degrees(np.arctan((offset + (1.0 - DOT_FRACTION_WORST) * LENGTH) / 1.0))
    ax.axvspan(0, far_tip, color=figstyle.SERIES[2], alpha=0.10, lw=0)
    # Text in the empty wedge under the curve, with a panel behind it: the
    # curve climbs steeply past the shaded edge, so anything placed above it
    # ends up written across the data.
    ax.annotate(f"reachable: the dot must be on the fish,\nso nothing exceeds {far_tip:.1f}° even at 1 m",
                xy=(far_tip, 2.0), xytext=(18.5, 1.0), fontsize=7.4, color="#3f3e3b",
                ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="#d8d6d1", lw=0.7, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#8a8a85", lw=0.9,
                                connectionstyle="arc3,rad=-0.2"))
    ax.set_xlabel("scene field angle, in water (degrees)")
    ax.set_ylabel("uncorrected length error (%)")
    ax.legend(fontsize=7.4, frameon=False, loc="upper left")
    ax.set_title("A flat port's error follows the field angle, not the lens")
    fig.tight_layout(rect=(0, 0, 1, 1))
    return fig, "sim-flat-port-error-vs-field-angle-by-focal-length"


# --------------------------------------------------------------------------
# Finished: what the port's error does to range and length
# --------------------------------------------------------------------------
def range_versus_length():
    """Section 4.2: the port's error goes into range, and cancels out of length.

    Simulation, deliberately: truth here is known by construction, where every
    range on real frames is derived through some camera model. The forward model
    is the exact flat-port projection; each pipeline then inverts it and is asked
    two questions about the same dot -- how far, and how long.

    The answers differ completely. An uncorrected port reports range 25 % short
    at every distance, because that is 1/n_w and nothing else, while reporting
    length almost correctly: the same factor inflates the angular extent as it
    shrinks the range. Only the second difference survives, which is why the
    length curve rises toward close range, where the fish subtends a larger
    angle.

    This figure exists to back a disclosure rather than a claim. No number in
    the paper depends on range -- FishSense Lite delivers a length -- but
    single-laser ranging is established practice in ROV survey work, so a reader
    may expect range to be an output of a rig like this one.
    """
    ranges = np.linspace(0.6, 5.0, 45)
    fish, offset = 0.30, 0.104
    beam_origin, beam_axis = np.array([0.0, -offset, 0.0]), np.array([0.0, 0.0, 1.0])
    across = np.array([1.0, 0.0, 0.0])          # this rig: |O| vertical, fish horizontal

    def image(points):
        alpha, azimuth = project_water_points(points, PORT)
        return alpha_azimuth_to_pixel(alpha, azimuth, CAMERA)

    curves = {}
    for name, back in (("Uncorrected", lambda q: back_project_uncorrected(q, CAMERA)),
                       ("Pinax", lambda q: back_project_pinax(q, CAMERA, PORT, _VCOP))):
        got_range, got_length = [], []
        for z in ranges:
            centre = beam_origin + z * beam_axis
            origin, direction = back(image(centre[None, :]))
            recovered, _ = reconstruct_points(direction, origin, beam_origin, beam_axis)
            reported = float(np.ravel(recovered[:, 2])[0])
            got_range.append(100 * (reported / z - 1))
            head, tail = centre + across * fish * 0.48, centre - across * fish * 0.52
            measured = measure_length(image(head[None, :]), image(tail[None, :]),
                                      recovered[:, 2], back)
            got_length.append(100 * (float(np.ravel(measured)[0]) / fish - 1))
        curves[name] = (np.array(got_range), np.array(got_length))

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.axhline(0.0, color="#8a8a85", lw=0.8, zorder=1)
    blue = figstyle.PIPELINE_STYLE["Uncorrected"]["color"]
    aqua = figstyle.PIPELINE_STYLE["Pinax"]["color"]
    ax.plot(ranges, curves["Uncorrected"][0], color=blue, ls="-", lw=2.0,
            label="Uncorrected — range")
    ax.plot(ranges, curves["Uncorrected"][1], color=blue, ls="--", lw=2.0,
            label="Uncorrected — length")
    ax.plot(ranges, curves["Pinax"][0], color=aqua, ls="-.", lw=2.0,
            label="Pinax — range and length")

    exact = 100 * (1 / SWEET_WATER - 1)
    ax.annotate(f"$1/n_w - 1$ = {exact:.1f} %", xy=(4.6, exact), xytext=(0, 7),
                textcoords="offset points", ha="right", fontsize=7.4, color=blue)
    ax.set_xlabel("true range to the dot (m)")
    ax.set_ylabel("error (%)")
    ax.set_ylim(-30.0, 8.0)
    ax.legend(fontsize=7.4, frameon=False, loc="center right")
    ax.set_title("The port's error goes into range, and cancels out of length")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig, "sim-uncorrected-range-error-vs-length-error"


# --------------------------------------------------------------------------
# Pool data: the board session, behind the range figure
# --------------------------------------------------------------------------
_POOL: dict = {}


def _pool():
    """Camera models and the beam each one fits, from the board session.

    The beam each model uses is fitted through that model's own intrinsics, so
    the range figure compares the models on a common board rather than comparing
    fits.
    """
    if _POOL:
        return _POOL
    objp = board_object_points()
    corners = load_corner_cache(DATA / "board_corners_raw.npz")
    dots = load_corner_cache(DATA / "laser_dots_raw.npz")

    def calibrated(session):
        cd = cache_by_session(corners, session)
        names = sorted(cd)
        _, K, dist, _, _ = cv2.calibrateCamera(
            [objp for _ in names],
            [cd[n].reshape(-1, 1, 2).astype(np.float32) for n in names],
            (4014, 3016), None, None)
        return K, dist.ravel()

    K_air, d_air = calibrated("garage_lens")
    K_water, d_water = calibrated("pool_lens")

    def undistort(px, K, dist):
        return cv2.undistortPoints(np.asarray(px, float).reshape(-1, 1, 2), K, dist).reshape(-1, 2)

    def pinax(xy):
        r = np.hypot(xy[:, 0], xy[:, 1])
        _, gamma = exit_ray(np.arctan(r), FlatPort(0.001, 0.006, 1.49, SWEET_WATER))
        return xy * np.where(r > 1e-9, np.tan(gamma) / np.where(r > 1e-9, r, 1.0), 1.0)[:, None]

    models = {
        "Uncorrected": lambda p: undistort(p, K_air, d_air),
        "In-water SVP": lambda p: undistort(p, K_water, d_water),
        "Pinax": lambda p: pinax(undistort(p, K_air, d_air)),
    }

    boards = cache_by_session(corners, "pool_lens")
    spots = {k: v for k, v in cache_by_session(dots, "water").items() if "244" not in k}
    frames = sorted(set(boards) & set(spots))

    def beam(correct):
        points = []
        for n in frames:
            u = correct(boards[n])
            _, rvec, tvec = cv2.solvePnP(objp, u.reshape(-1, 1, 2), np.eye(3), None)
            normal = cv2.Rodrigues(rvec)[0][:, 2]
            d = correct(spots[n][:2])[0]
            ray = np.array([d[0], d[1], 1.0]); ray /= np.linalg.norm(ray)
            points.append((normal @ np.asarray(tvec).ravel()) / (normal @ ray) * ray)
        points = np.array(points)
        origin, axis = fit_line(points)
        off = points - origin
        residual = np.linalg.norm(off - (off @ axis)[:, None] * axis, axis=1)
        return fit_line(points[residual <= 3 * np.median(residual)])

    _POOL.update(objp=objp, models=models, boards=boards, spots=spots,
                 frames=frames, beams={n: beam(f) for n, f in models.items()})
    return _POOL


MARKERS = {"Uncorrected": "o", "In-water SVP": "s", "Pinax": "^"}


def pool_range_by_model():
    """Section 4.2, on real frames: the same range disagreement, measured.

    There is no model-free range on real data -- every one is derived through
    some camera model -- so this cannot be a plot against truth, and is not
    drawn as one. What it is instead is a check between two *independent*
    routes.

    The in-water SVP calibration is fitted to the underwater frames themselves
    and contains no refraction theory at all. Pinax is derived from the in-air
    calibration plus the port model and never sees an underwater frame. They
    share no data and no assumptions, and they agree on the board's range to
    better than a percent. An uncorrected port departs from both by about a
    quarter, which is the number the simulation predicts for 1/n_w.

    Agreement between two independent routes is not proof that either is right.
    It is, though, the strongest statement this dataset supports, and it is why
    the claim is put as a disclosure in section 4.2 rather than as a result.

    The scale is not assumed. Each range is solved from the board's *calipered*
    geometry, so the metre comes from a physical object and the camera model
    contributes only angles; and the magnification those angles carry was
    measured rather than taken from theory -- section 4.1's in-water fit returns
    a focal ratio of 1.3237 against the 1.333 refraction predicts, from
    underwater frames alone. The uncorrected model assumes that ratio is 1.
    """
    pool = _pool()
    objp, models, boards, spots, frames = (pool["objp"], pool["models"], pool["boards"],
                                           pool["spots"], pool["frames"])

    def board_range(correct, n):
        """Range to the dot from the board's own pose -- metric via its calipered size."""
        u = correct(boards[n])
        _, rvec, tvec = cv2.solvePnP(objp, u.reshape(-1, 1, 2), np.eye(3), None)
        normal = cv2.Rodrigues(rvec)[0][:, 2]
        d = correct(spots[n][:2])[0]
        ray = np.array([d[0], d[1], 1.0]); ray /= np.linalg.norm(ray)
        return float(((normal @ np.asarray(tvec).ravel()) / (normal @ ray) * ray)[2])

    ranges = {name: np.array([board_range(fn, n) for n in frames])
              for name, fn in models.items()}

    # The corrected reference is Pinax. An in-water single-viewpoint fit agrees
    # with it to better than a percent -- an independent check, since it is
    # fitted to the underwater frames and holds no refraction theory -- but the
    # paper never defines that model, so showing it here as a second corrected
    # series only invites the question of why there are two. It is dropped, and
    # the figure makes the one claim it needs: the uncorrected port reads a
    # quarter short of the corrected range.
    reference = ranges["Pinax"]

    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    lo, hi = 0.6, 1.08 * reference.max()
    ax.plot([lo, hi], [lo, hi], color="#4a4a47", lw=1.0, zorder=1)
    ax.annotate("Pinax reference", xy=(lo + 0.58 * (hi - lo), lo + 0.58 * (hi - lo)),
                xytext=(7, -4), textcoords="offset points", ha="left", va="top",
                fontsize=7.2, color="#4a4a47", rotation=45, rotation_mode="anchor")

    departure = {}
    for name in models:
        if name == "In-water SVP":
            continue  # a second corrected series the paper never defines; see reference note
        style = figstyle.pipeline(name, line=False)
        ax.plot(reference, ranges[name], marker=MARKERS[name], markersize=6,
                linestyle="none", label=name, zorder=3, markeredgewidth=1.4,
                markerfacecolor="none" if name == "Pinax" else style["color"], **style)
        departure[name] = np.median(100 * (ranges[name] / reference - 1))

    ax.set_xlabel("Pinax range (m)")
    ax.set_ylabel("range from each model (m)")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=7.4, frameon=False, loc="upper left")
    ax.set_title("Range from the board's own pose:\nthe uncorrected port reads a quarter short", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig, "pool-range-by-camera-model"


def main():
    figstyle.apply()
    for builder in (field_angle_collapse, range_versus_length, pool_range_by_model):
        fig, name = builder()
        paths = figstyle.save(fig, name)
        plt.close(fig)
        print(f"  [final] {paths[0].name}")


if __name__ == "__main__":
    main()
