"""A toy re-implementation of parts of the B-Human 2026 code release, for the figures.

Not the B-Human code. It is a small numpy port of the steps the walkthrough pages
explain, written from the C++ sources named in each docstring, so that the figures
come from a running computation. The camera is a toy (ideal pinhole, no body, no
motion blur). Lengths are in mm and angles in rad, as in B-Human.
"""
import numpy as np

# ---------------------------------------------------------------- field model
# Config/Locations/Default/fieldDimensions.cfg ("M" field of the HSL 2026 rule book)
X_GOAL_LINE, Y_TOUCH = 6975.0, 4475.0
X_PENALTY_AREA, Y_PENALTY_AREA = 4025.0, 2975.0
X_GOAL_AREA, Y_GOAL_AREA = 6025.0, 1975.0
X_PENALTY_MARK = 5000.0
X_BORDER, Y_BORDER = 8000.0, 5500.0
R_CIRCLE, LINE_W, R_MARK = 1475.0, 50.0, 50.0


def field_lines():
    """All straight field lines as (from, to), in field coordinates."""
    L = [((X_GOAL_LINE, -Y_TOUCH), (X_GOAL_LINE, Y_TOUCH)),
         ((X_GOAL_LINE, Y_TOUCH), (-X_GOAL_LINE, Y_TOUCH)),
         ((-X_GOAL_LINE, Y_TOUCH), (-X_GOAL_LINE, -Y_TOUCH)),
         ((-X_GOAL_LINE, -Y_TOUCH), (X_GOAL_LINE, -Y_TOUCH)),
         ((0, Y_TOUCH), (0, -Y_TOUCH))]
    for s in (-1, 1):
        for xa, ya in ((X_GOAL_AREA, Y_GOAL_AREA), (X_PENALTY_AREA, Y_PENALTY_AREA)):
            L += [((s * X_GOAL_LINE, ya), (s * xa, ya)),
                  ((s * xa, ya), (s * xa, -ya)),
                  ((s * xa, -ya), (s * X_GOAL_LINE, -ya))]
    return [(np.array(a, float), np.array(b, float)) for a, b in L]


LINES = field_lines()
MARKS = [np.array([X_PENALTY_MARK, 0.0]), np.array([-X_PENALTY_MARK, 0.0])]


def draw_field(ax, lw=1.4, color="white", grass="#3f8f55", margin=True, alpha=1.0):
    """Top view of the field on a matplotlib axis (x to the right, y up)."""
    from matplotlib.patches import Circle, Rectangle
    if grass:
        bx, by = (X_BORDER, Y_BORDER) if margin else (X_GOAL_LINE, Y_TOUCH)
        ax.add_patch(Rectangle((-bx, -by), 2 * bx, 2 * by, color=grass, zorder=0, alpha=alpha))
    for a, b in LINES:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=1, solid_capstyle="round")
    ax.add_patch(Circle((0, 0), R_CIRCLE, fill=False, color=color, lw=lw, zorder=1))
    for m in MARKS:
        ax.plot(*m, "o", color=color, ms=lw * 1.6, zorder=1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- poses in the plane
def rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def norm_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def to_field(pose, p):
    """Robot-relative point(s) -> field coordinates. pose = (x, y, theta)."""
    return np.asarray(p) @ rot2(pose[2]).T + np.asarray(pose[:2])


def to_robot(pose, p):
    """Field point(s) -> robot-relative coordinates."""
    return (np.asarray(p) - np.asarray(pose[:2])) @ rot2(pose[2])


# ---------------------------------------------------------------- camera
def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Camera:
    """Pinhole camera in B-Human's convention: camera x forward, y left, z up.

    The pose of the camera in the robot frame is built in the order of
    RobotCameraMatrix::computeRobotCameraMatrix and CameraMatrix::computeCameraMatrix
    (Src/Representations/Perception/ImagePreprocessing/CameraMatrix.cpp):
    torso, body correction (y then x), neck offset, head yaw, head pitch,
    camera offset, camera correction (y, x, z).
    """

    def __init__(self, width=640, height=480, opening_w=np.deg2rad(79.2), neck_height=1000.0,
                 neck_to_cam=(60.0, 0.0, 60.0), pan=0.0, tilt=0.45,
                 cam_corr=(0.0, 0.0, 0.0), body_corr=(0.0, 0.0), torso_tilt=0.0):
        self.W, self.H = width, height
        self.f = width / (2 * np.tan(opening_w / 2))
        self.cx, self.cy = width / 2, height / 2
        self.neck_height, self.neck_to_cam = neck_height, np.array(neck_to_cam, float)
        self.pan, self.tilt, self.torso_tilt = pan, tilt, torso_tilt
        self.set_calibration(cam_corr, body_corr)

    def set_calibration(self, cam_corr, body_corr):
        """cam_corr = (roll x, tilt y, pan z), body_corr = (roll x, tilt y)."""
        R = rot_y(self.torso_tilt)
        t = np.zeros(3)
        R = R @ rot_y(body_corr[1]) @ rot_x(body_corr[0])
        t = t + R @ np.array([0, 0, self.neck_height])
        R = R @ rot_z(self.pan) @ rot_y(self.tilt)
        t = t + R @ self.neck_to_cam
        R = R @ rot_y(cam_corr[1]) @ rot_x(cam_corr[0]) @ rot_z(cam_corr[2])
        self.R, self.t = R, t
        return self

    def image_to_robot(self, uv):
        """Pixel(s) -> point(s) on the ground, robot-relative. NaN above the horizon.
        Transformation::imageToRobot: ray (f, cx - u, cy - v), rotated, cut with z = 0."""
        uv = np.atleast_2d(np.asarray(uv, float))
        ray = np.stack([np.full(len(uv), self.f), self.cx - uv[:, 0], self.cy - uv[:, 1]], 1) @ self.R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -self.t[2] / ray[:, 2]
        out = self.t[:2] + ray[:, :2] * s[:, None]
        out[(ray[:, 2] >= 0) | (s <= 0)] = np.nan
        return out

    def robot_to_image(self, p, z=0.0):
        """Ground point(s), robot-relative -> pixel(s). NaN behind the camera."""
        p = np.atleast_2d(np.asarray(p, float))
        p3 = np.column_stack([p, np.full(len(p), z)])
        c = (p3 - self.t) @ self.R
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack([self.cx - self.f * c[:, 1] / c[:, 0], self.cy - self.f * c[:, 2] / c[:, 0]], 1)
        uv[c[:, 0] <= 1.0] = np.nan
        return uv

    def horizon_row(self):
        """Image row of the horizon at the image centre column."""
        fwd = self.R[:, 0]
        pitch_down = -np.arcsin(fwd[2])
        return self.cy - self.f * np.tan(pitch_down)


# ---------------------------------------------------------------- synthetic image
def _dist_to_lines(P):
    """Distance of field points P (N,2) to the nearest white marking, in mm."""
    d = np.full(len(P), np.inf)
    for a, b in LINES:
        ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    d = np.minimum(d, np.abs(np.linalg.norm(P, axis=1) - R_CIRCLE))
    for m in MARKS:
        d = np.minimum(d, np.maximum(np.linalg.norm(P - m, axis=1) - R_MARK + LINE_W / 2, 0))
    return d


def render(cam, pose, ss=3, seed=0, noise=0.012):
    """RGB image (H, W, 3) in [0, 1] that the toy camera sees from a pose on the field."""
    rng = np.random.default_rng(seed)
    W, H = cam.W * ss, cam.H * ss
    u, v = np.meshgrid((np.arange(W) + 0.5) / ss, (np.arange(H) + 0.5) / ss)
    g = cam.image_to_robot(np.column_stack([u.ravel(), v.ravel()]))
    ok = ~np.isnan(g[:, 0])
    F = to_field(pose, g[ok])
    img = np.zeros((H * W, 3))
    vv = v.ravel() / cam.H
    img[:] = np.stack([0.50 + 0.12 * vv, 0.53 + 0.10 * vv, 0.58 + 0.08 * vv], 1)   # hall above the horizon
    inside = (np.abs(F[:, 0]) < X_BORDER) & (np.abs(F[:, 1]) < Y_BORDER)
    dist = np.linalg.norm(g[ok], axis=1)
    stripes = 0.035 * np.sign(np.sin(F[:, 0] / 1000 * np.pi))                        # mown stripes
    shade = 1.0 - 0.12 * np.clip(dist / 9000, 0, 1) + 0.08 * np.sin(F[:, 1] / 2600)   # uneven light
    green = np.stack([0.16 + stripes, 0.50 + stripes, 0.22 + 0.5 * stripes], 1) * shade[:, None]
    white = np.stack([0.93, 0.94, 0.90]) * np.clip(shade, 0.8, 1.05)[:, None]
    wall = np.stack([0.30, 0.31, 0.35]) * np.ones((len(F), 1))
    col = np.where(inside[:, None], green, wall)
    col = np.where(((_dist_to_lines(F) < LINE_W / 2) & inside)[:, None], white, col)
    img[ok] = col
    img = img.reshape(H // ss, ss, W // ss, ss, 3).mean((1, 3))
    return np.clip(img + noise * rng.standard_normal(img.shape), 0, 1)


def rgb_to_yhs(img):
    """Y, hue, saturation planes as 0..255, in the manner of B-Human's ECImage:
    hue is the angle of the (U, V) chroma vector, saturation is its length
    divided by the luminance (see the perception page for the exact constants)."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb, cr = 0.564 * (b - y), 0.713 * (r - y)
    hue = (np.arctan2(cr, cb) / (2 * np.pi) % 1.0) * 255
    sat = np.clip(np.hypot(cb, cr) / np.maximum(y, 1e-3), 0, 1) * 255
    return y * 255, hue, sat


# ---------------------------------------------------------------- scan grid
def scan_grid(cam, field_limit_dist=None, line_width_ratio=0.9, object_width_ratio=0.8,
              min_vertical_step=12, min_low_res_step=8, min_num_low_res=25, radius=50.0):
    """Port of ScanGridProvider (Src/Modules/Perception/Scanlines/ScanGridProvider.cpp),
    without field boundary and body contour. Returns (ys, vertical) where ys are the rows
    of the horizontal scan lines and vertical is a list of (x, y_top, y_bottom)."""
    if field_limit_dist is None:
        field_limit_dist = float(np.hypot(2 * X_BORDER, 2 * Y_BORDER))
    limit = max(int(cam.robot_to_image([[field_limit_dist, 0]])[0, 1]), 0)
    left, right = cam.image_to_robot([[0, cam.H - 1], [cam.W, cam.H - 1]])
    centre = (left + right) / 2
    full, y, single = [], cam.H - 1, False
    step = LINE_W * line_width_ratio
    while y > limit:
        full.append(y)
        if single:
            y -= 1
        else:
            centre = centre + np.array([step, 0])
            y2 = y
            y = min(y2 - 1, int(round(cam.robot_to_image([centre])[0, 1])))
            single = (y2 - 1 == y)
    ys, i, y, min_steps = [], 0, full[0], False
    while y > limit:
        ys.append(y)
        if min_steps:
            y -= min_low_res_step
        else:
            i += 1
            if i >= len(full):
                break
            y2 = y
            y = min(y2 - min_low_res_step, full[i])
            min_steps = (y2 - min_low_res_step == y)
    upper_bound = cam.W // min_num_low_res
    max_step = min(upper_bound, int(cam.W * radius * 2 * object_width_ratio / np.linalg.norm(left - right)))
    tl, tr = cam.image_to_robot([[0, 0], [cam.W, 0]])
    min_step = min_vertical_step
    if not np.isnan(tl).any() and not np.isnan(tr).any():
        min_step = max(min_step, int(cam.W * radius * object_width_ratio / np.linalg.norm(tl - tr)))
    min_step = min(upper_bound, min_step)
    max2, starts = min_step, []
    while max2 * 2 <= max_step:
        d = radius * object_width_ratio * cam.f / max2            # Projection::getDistanceBySize
        starts.append(int(round(cam.robot_to_image([[d, 0]])[0, 1])))
        max2 *= 2
    starts.append(cam.H)
    pattern = [0] * (max2 // min_step)
    stp = 1
    for s in starts:
        for j in range(0, len(pattern), stp):
            pattern[j] = s
        stp *= 2
    x0 = cam.W % (cam.W // min_step - 1) // 2
    vertical, i = [], len(pattern) // 2
    for x in range(x0, cam.W, min_step):
        vertical.append((x, limit, min(pattern[i], cam.H)))
        i = (i + 1) % len(pattern)
    return np.array(ys), vertical, np.array(full)


# ---------------------------------------------------------------- UKF pose filter
class UKFPose:
    """Port of UKFPose2D (Src/Tools/Modeling/UKFPose2D.cpp) and of
    UKFRobotPoseHypothesis (Src/Modules/Modeling/SelfLocator/UKFRobotPoseHypothesis.cpp)."""

    def __init__(self, pose, dev, validity=0.5):
        self.mean = np.array(pose, float)
        self.cov = np.diag(np.square(np.array(dev, float)))
        self.validity = validity

    def copy(self):
        o = UKFPose(self.mean, (1, 1, 1), self.validity)
        o.cov = self.cov.copy()
        return o

    def sigma_points(self):
        a = (self.cov + self.cov.T) / 2
        L = np.zeros((3, 3))
        L[0, 0] = np.sqrt(max(a[0, 0], 0)) or 1e-10
        L[1, 0], L[2, 0] = a[1, 0] / L[0, 0], a[2, 0] / L[0, 0]
        L[1, 1] = np.sqrt(max(a[1, 1] - L[1, 0] ** 2, 0)) or 1e-10
        L[2, 1] = (a[2, 1] - L[2, 0] * L[1, 0]) / L[1, 1]
        L[2, 2] = np.sqrt(max(a[2, 2] - L[2, 0] ** 2 - L[2, 1] ** 2, 0))
        pts = [self.mean] + [self.mean + s * L[:, i] for i in range(3) for s in (1, -1)]
        return np.array(pts), L

    def motion_update(self, odo, process=(2.0, 2.0, 0.002), odo_dev=(0.2, 0.2, 0.3), odo_rot_dev=(0.00157, 0.00157)):
        pts, _ = self.sigma_points()
        for p in pts:
            p[:2] += rot2(p[2]) @ odo[:2]
            p[2] += odo[2]
        self.mean = pts.mean(0)
        d = pts - self.mean
        self.cov = 0.5 * d.T @ d
        o = rot2(self.mean[2]) @ odo[:2]
        self.cov[0, 0] += process[0] ** 2 + (o[0] * odo_dev[0]) ** 2
        self.cov[1, 1] += process[1] ** 2 + (o[1] * odo_dev[1]) ** 2
        self.cov[2, 2] += process[2] ** 2 + (odo[2] * odo_dev[2]) ** 2 + (o[0] * odo_rot_dev[0]) ** 2 + (o[1] * odo_rot_dev[1]) ** 2
        self.mean[2] = norm_angle(self.mean[2])

    def _update(self, readings, z, R, angle_idx=None):
        pts, L = self.sigma_points()
        zm = readings.mean(0)
        dz = readings - zm
        Pxz = np.zeros((readings.shape[1], 3))
        for i in range(3):
            Pxz += np.outer(dz[2 * i + 1], L[:, i]) - np.outer(dz[2 * i + 2], L[:, i])
        Pxz *= 0.5
        Pzz = 0.5 * dz.T @ dz
        K = Pxz.T @ np.linalg.inv(Pzz + R)
        innov = z - zm
        if angle_idx is not None:
            innov[angle_idx] = norm_angle(innov[angle_idx])
        self.mean = self.mean + K @ innov
        self.mean[2] = norm_angle(self.mean[2])
        self.cov = self.cov - K @ Pxz
        self.cov = (self.cov + self.cov.T) / 2

    def landmark_update(self, model, percept, cov):
        pts, _ = self.sigma_points()
        self._update(np.array([to_robot(p, model) for p in pts]), np.asarray(percept, float), cov)

    def pose_update(self, pose, cov):
        pts, _ = self.sigma_points()
        self._update(pts.copy(), np.asarray(pose, float), cov, angle_idx=2)

    def line_update(self, start, end, model_start, model_end, cov_centre):
        """updateByLine: the line gives one coordinate and the heading."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        d = (end - start) / np.linalg.norm(end - start)
        proj = start - d * (start @ d)                      # orthogonal projection of the robot on the line
        par_x = abs(model_start[1] - model_end[1]) < 1e-3     # model line parallel to the field's x axis
        ang = norm_angle(-np.arctan2(proj[1], proj[0]) + (np.pi / 2 if par_x else 0))
        alt = norm_angle(ang - np.pi)
        if abs(norm_angle(alt - self.mean[2])) < abs(norm_angle(ang - self.mean[2])):
            ang = alt
        Rm = rot2(ang)
        p = Rm @ proj
        c = Rm @ cov_centre @ Rm.T
        pts, _ = self.sigma_points()
        if par_x:
            var = c[1, 1]
            z = np.array([model_start[1] - p[1], ang])
            readings = pts[:, [1, 2]]
        else:
            var = c[0, 0]
            z = np.array([model_start[0] - p[0], ang])
            readings = pts[:, [0, 2]]
        avar = np.arctan(np.sqrt(4 * var / np.sum((start - end) ** 2))) ** 2
        self._update(readings.copy(), z, np.diag([var, avar]), angle_idx=1)
        return z, par_x


# ---------------------------------------------------------------- data association
def _seg_dist(a, d, length, p):
    t = np.clip((p - a) @ d, 0, length)
    return np.linalg.norm(a + d * t - p)


def register_line(pose, start, end, corridor=400.0, max_ang=np.deg2rad(15)):
    """Port of PerceptRegistrationProvider::getPointerToCorrespondingLineInWorldModel,
    without the corner arc and centre circle special cases. Returns the model line or None."""
    s, e = to_field(pose, start), to_field(pose, end)
    length = np.linalg.norm(e - s)
    d = (e - s) / length
    vertical = abs(d[0]) > abs(d[1])
    for a, b in LINES:
        md = (b - a) / np.linalg.norm(b - a)
        if (abs(md[0]) > abs(md[1])) != vertical:
            continue
        ml = np.linalg.norm(b - a)
        if length > 1.25 * ml:
            continue
        ds, de = _seg_dist(a, md, ml, s), _seg_dist(a, md, ml, e)
        ang = np.arccos(np.clip(d @ md, -1, 1))
        if ds < corridor and de < corridor and (ang < max_ang or ang > np.pi - max_ang):
            if a[0] == 0 and b[0] == 0 and length < 2 * R_CIRCLE and \
                    np.linalg.norm(start) > 2 * R_CIRCLE and np.linalg.norm(end) > 2 * R_CIRCLE:
                return None
            return a, b
    return None


def visible_lines(cam, pose, min_len=400.0, max_dist=7000.0, n=60):
    """Ideal line percepts: the parts of the field lines that fall into the image,
    robot-relative, as (start, end). Stands in for the whole perception page."""
    out = []
    for a, b in LINES:
        P = a + np.linspace(0, 1, n)[:, None] * (b - a)
        rel = to_robot(pose, P)
        uv = cam.robot_to_image(rel)
        ok = (~np.isnan(uv[:, 0])) & (uv[:, 0] > 0) & (uv[:, 0] < cam.W) & (uv[:, 1] > 0) & (uv[:, 1] < cam.H) \
            & (np.linalg.norm(rel, axis=1) < max_dist)
        idx = np.flatnonzero(ok)
        if len(idx) >= 2 and np.linalg.norm(rel[idx[-1]] - rel[idx[0]]) >= min_len:
            out.append((rel[idx[0]], rel[idx[-1]]))
    return out


def point_cov(p, cam_height=1060.0, sigma_pitch=0.06, sigma_yaw=0.02):
    """A simple model of the covariance of a point measured on the ground: a small
    angular error of the camera moves a far point much more along the viewing ray than
    across it. The page gives B-Human's own model (MeasurementCovarianceProvider)."""
    d = np.linalg.norm(p)
    ang = np.arctan2(p[1], p[0])
    sr = (d ** 2 + cam_height ** 2) / cam_height * sigma_pitch   # d(distance)/d(pitch)
    st = d * sigma_yaw
    Rm = rot2(ang)
    return Rm @ np.diag([sr ** 2, st ** 2]) @ Rm.T


# ---------------------------------------------------------------- camera calibration
def _angle(a1, a2, b1, b2):
    da, db = (a1 - a2) / np.linalg.norm(a1 - a2), (b1 - b2) / np.linalg.norm(b1 - b2)
    return np.arccos(np.clip(da @ db, -1, 1))


def _line_dist(a1, a2, p):
    d = (a2 - a1) / np.linalg.norm(a2 - a1)
    return abs(d[0] * (p - a1)[1] - d[1] * (p - a1)[0])


def calibration_residuals(params, samples, angle_div=np.deg2rad(6), dist_div=100.0):
    """Port of the four computeError functions of AutomaticCameraCalibrator
    (Src/Modules/Configuration/CameraCalibrator/AutomaticCameraCalibrator.cpp).
    params = (camera roll, camera tilt, body roll, body tilt). Each sample holds a Camera
    (head angles of that view) and the clicked image end points of the lines I, J, K, L."""
    r = []
    for cam, px in samples:
        cam.set_calibration((params[0], params[1], 0.0), (params[2], params[3]))
        I, J, K, L = (cam.image_to_robot(px[k]) for k in "IJKL")
        if any(np.isnan(x).any() for x in (I, J, K, L)):
            return np.full(4 * len(samples), 1e4)
        short = J if np.sum((J[1] - J[0]) ** 2) < np.sum((K[1] - K[0]) ** 2) else K
        r.append(abs(np.pi / 2 - _angle(I[0], I[1], short[0], short[1])) / angle_div)          # cornerAngle
        a = _angle(J[0], J[1], K[0], K[1])
        r.append(min(a, np.pi - a) / angle_div)                                                # parallelAngle
        want = X_GOAL_LINE - X_GOAL_AREA
        r.append(max(abs(_line_dist(J[0], J[1], K.mean(0)) - want),
                     abs(_line_dist(K[0], K[1], J.mean(0)) - want)) / dist_div)                # parallelLinesDistance
        want = 2 * Y_GOAL_AREA
        r.append((abs(_line_dist(I[0], I[1], L.mean(0)) - want)
                  + abs(_line_dist(L[0], L[1], I.mean(0)) - want)) * 0.5 / dist_div)           # ...DistanceShort
    return np.array(r)


def gauss_newton_step(params, samples, eps=1e-4):
    """Port of GaussNewtonOptimizer::iterate (Src/Libs/MathBase/GaussNewtonOptimizer.h)."""
    n = len(params)
    J = np.zeros((4 * len(samples), n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = eps
        J[:, j] = (calibration_residuals(params + e, samples) - calibration_residuals(params - e, samples)) / (2 * eps)
    r = calibration_residuals(params, samples)
    s = np.linalg.solve(J.T @ J, J.T @ r)
    return params - s, np.abs(s).sum()


# ---------------------------------------------------------------- self-locator
def is_mirror_closer(cur, last):
    """Port of SelfLocator::isMirrorCloser."""
    cur, last = np.asarray(cur, float), np.asarray(last, float)
    w = max(Y_TOUCH * 1.1 - min(abs(cur[0]), abs(last[0])), 0.0)
    goal = np.array([7000.0, 0.0])

    def rot(p):
        a = np.arctan2(*(to_robot(p, goal))[::-1])        # Geometry::angleTo(pose, goal)
        return rot2(a) @ np.array([w, 0.0])
    r, lr = rot(cur), rot(last)
    return np.linalg.norm(last[:2] - cur[:2]) + np.linalg.norm(lr - r) > \
        np.linalg.norm(last[:2] + cur[:2]) + np.linalg.norm(lr + r)


def resample(weights, rng):
    """Port of SelfLocator::resampling: one random offset, then equally spaced pointers.
    Returns the index of the old sample that each new slot copies."""
    avg = np.mean(weights)
    nxt, cur, out = rng.uniform() * avg, 0.0, []
    for i, w in enumerate(weights):
        cur += w
        while cur > nxt and len(out) < len(weights):
            out.append(i)
            nxt += avg
    return out, nxt


class SelfLocator:
    """A reduced port of SelfLocator (Src/Modules/Modeling/SelfLocator/SelfLocator.cpp):
    12 UKF samples, motion update with extra random noise per sample, line measurements
    only, validity as a running average over 60 frames, resampling."""

    def __init__(self, poses, dev, rng, n_frames=60, base_weight=0.1):
        self.s = [UKFPose(p, dev) for p in poses]
        self.rng, self.n_frames, self.base = rng, n_frames, base_weight
        self.best_id, self.ids, self.next_id = None, list(range(len(poses))), len(poses)

    def motion(self, odo):
        dist, ang = np.hypot(odo[0], odo[1]), abs(odo[2])
        rot_err = max(dist * 0.0003, ang * 0.25)
        ex = max(abs(odo[0] * 2), abs(odo[1] * 1))
        ey = max(abs(odo[1] * 2), abs(odo[0] * 1))
        for s in self.s:
            o = np.array([odo[0] - ex + 2 * ex * self.rng.uniform(), odo[1] - ey + 2 * ey * self.rng.uniform(),
                          odo[2] + self.rng.uniform(-rot_err, rot_err)])
            s.motion_update(o)

    def sense(self, lines, cov_fn=point_cov):
        matched = []
        for s in self.s:
            pose, n = s.mean.copy(), 0
            for a, b in lines:
                m = register_line(pose, a, b)
                if m is not None:
                    s.line_update(a, b, m[0], m[1], cov_fn((a + b) / 2))
                    n += 1
            if lines:
                s.validity = (s.validity * (self.n_frames - 1) + n / len(lines)) / self.n_frames
            if abs(s.mean[0]) > X_BORDER or abs(s.mean[1]) > Y_BORDER:
                s.validity = 0.0
            matched.append(n)
        return matched

    def weights(self):
        return np.array([self.base + (1 - self.base) * s.validity for s in self.s])

    def resample(self):
        idx, _ = resample(self.weights(), self.rng)
        new, ids, seen = [], [], set()
        for i in idx:
            new.append(self.s[i].copy())
            ids.append(self.ids[i] if i not in seen else self.next_id)
            self.next_id += i in seen
            seen.add(i)
        while len(new) < len(self.s):
            new.append(self.s[idx[0]].copy())
            ids.append(self.next_id)
            self.next_id += 1
        self.s, self.ids = new, ids

    def best(self):
        """getMostValidSample: highest validity, with a 10 % bonus for last frame's best."""
        v = np.array([s.validity for s in self.s])
        i = int(np.argmax(v))
        if self.best_id in self.ids:
            j = self.ids.index(self.best_id)
            if v[i] <= v[j] * 1.1:
                i = j
        self.best_id = self.ids[i]
        return i


def draw_robot(ax, pose, color="#e08a2c", size=260.0, alpha=1.0, zorder=5, lw=0.8, edge="white"):
    """A robot seen from above: a disc with a nose that shows the heading."""
    from matplotlib.patches import Circle, Polygon
    x, y, th = pose[:3]
    ax.add_patch(Circle((x, y), size * 0.55, color=color, alpha=alpha, zorder=zorder, ec=edge, lw=lw))
    nose = np.array([[size * 1.25, 0], [size * 0.35, size * 0.42], [size * 0.35, -size * 0.42]]) @ rot2(th).T + [x, y]
    ax.add_patch(Polygon(nose, color=color, alpha=alpha, zorder=zorder, ec=edge, lw=lw))


def draw_cov(ax, mean, cov, color, n_std=2.0, **kw):
    from matplotlib.patches import Ellipse
    w, v = np.linalg.eigh(cov[:2, :2])
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax.add_patch(Ellipse(mean[:2], 2 * n_std * np.sqrt(max(w[1], 0)), 2 * n_std * np.sqrt(max(w[0], 0)), angle=ang,
                         fc=kw.pop("fc", "none"), ec=color, **kw))


# ---------------------------------------------------------------- perception (simplified)
# The functions below follow the order of the modules in thread Color, but each is much
# shorter than the module it stands for. The perception page says what was left out.
FIELD_HUE, MIN_FIELD_SAT, MAX_FIELD_LUM = (120, 200), 35, 200     # relativeFieldColorsParameters.cfg
MAX_WHITE_SAT, MIN_WHITE_LUM = 100, 90


def measurement_cov(cam, p, sigma=(0.02, 0.06)):
    """Port of MeasurementCovarianceProvider::computeCovariance: the covariance of a ground
    point p (robot-relative) for angle deviations sigma of the camera."""
    h = cam.t[2]
    q = np.asarray(p, float) - cam.t[:2]
    d = np.linalg.norm(q)
    along = h / np.tan(np.arctan(h / d) - sigma[0]) - d
    across = np.tan(sigma[1]) * d
    Rm = rot2(np.arctan2(q[1], q[0]))
    return Rm @ np.diag([along ** 2, across ** 2]) @ Rm.T


def field_boundary(cam, pose, n=40):
    """Stands in for the network of FieldBoundaryProvider: for n columns, the image row
    where the green carpet ends. Here it is computed from the known pose."""
    xs = (np.arange(n) + 0.5) * cam.W / n
    rows = np.arange(cam.H)
    out = []
    for x in xs:
        g = cam.image_to_robot(np.column_stack([np.full(cam.H, x), rows + 0.5]))
        F = to_field(pose, np.nan_to_num(g, nan=1e9))
        inside = (np.abs(F[:, 0]) < X_BORDER) & (np.abs(F[:, 1]) < Y_BORDER)
        out.append(rows[inside][0] if inside.any() else cam.H)
    return xs, np.array(out, float)


def boundary_row(boundary, x):
    return float(np.interp(x, boundary[0], boundary[1]))


def regions_1d(y, h, s, edge_threshold=13):
    """One scan line -> regions (start, end, class). A reduced ScanLineRegionizer:
    smooth with [1,2,1], gradient [1,0,-1], an edge at each local extremum of the
    gradient that is larger than the threshold, then one class per region from its
    mean colour. Class: 0 none, 1 field, 2 white."""
    ys = np.convolve(np.pad(y, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    g = np.zeros(len(y))
    g[1:-1] = (ys[2:] - ys[:-2]) / 2
    edges, i, n = [], 1, len(y)
    while i < n - 1:
        if abs(g[i]) >= edge_threshold:
            j = i
            while j + 1 < n - 1 and abs(g[j + 1]) >= edge_threshold and np.sign(g[j + 1]) == np.sign(g[i]):
                j += 1
            edges.append(i + int(np.argmax(np.abs(g[i:j + 1]))))
            i = j + 1
        else:
            i += 1
    bounds = [0] + [e + 1 for e in edges] + [n]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        if b - a > 4:
            my, mh, ms = y[a + 1:b - 1].mean(), h[a + 1:b - 1].mean(), s[a + 1:b - 1].mean()
        else:                                   # a thin region: its brightest pixel stands for it
            k = a + int(np.argmax(y[a:b]))
            my, mh, ms = y[k], h[k], s[k]
        if my >= MIN_WHITE_LUM and ms <= MAX_WHITE_SAT:
            c = 2
        elif FIELD_HUE[0] <= mh <= FIELD_HUE[1] and ms >= MIN_FIELD_SAT and my <= MAX_FIELD_LUM:
            c = 1
        else:
            c = 0
        if out and out[-1][2] == c:
            out[-1] = (out[-1][0], b, c)
        else:
            out.append((a, b, c))
    return out, g


def scan_regions(cam, yhs, grid, boundary):
    """Regions on all vertical scan lines (below the field boundary) and on all
    horizontal ones. Returns two lists: (x, y0, regions) with rows counted from y0,
    and (y, regions) with columns counted from 0."""
    Y, Hh, S = yhs
    ys, vertical, _ = grid
    vert, hori = [], []
    for x, top, bottom in vertical:
        top = int(max(top, np.ceil(boundary_row(boundary, x))))
        bottom = int(min(bottom, cam.H))
        if bottom - top < 4:
            vert.append((x, top, []))
            continue
        r, _ = regions_1d(Y[top:bottom, x], Hh[top:bottom, x], S[top:bottom, x])
        vert.append((x, top, r))
    for y in ys:
        r, _ = regions_1d(Y[y], Hh[y], S[y])
        hori.append((int(y), r))
    return vert, hori


def line_spots(cam, vert, hori, boundary, max_dev_px=20, green_ratio=4):
    """Reduced LinePerceptor spot search: a white region with field on both sides.
    Horizontal scan lines also compare the width with the width a 50 mm line should have.
    Returns per scan line a list of (u, v, size_px)."""
    sv, sh = [], []
    for x, y0, regs in vert:
        spots = []
        for i in range(1, len(regs) - 1):
            a, b, c = regs[i]
            if c != 2 or regs[i - 1][2] != 1 or regs[i + 1][2] != 1:
                continue
            p = np.array([x + 0.5, y0 + (a + b) / 2])
            f = cam.image_to_robot(p)[0]
            if np.isnan(f).any():
                continue
            expected = np.linalg.norm(cam.robot_to_image(f + f / np.linalg.norm(f) * LINE_W)[0] - p)
            below, above = regs[i + 1], regs[i - 1]
            if below[1] - below[0] >= int(expected * green_ratio) or below[1] + y0 >= cam.H:
                if above[1] - above[0] >= int(expected * green_ratio):
                    spots.append((p[0], p[1], b - a))
        sv.append(spots)
    for y, regs in hori:
        spots = []
        for i in range(1, len(regs) - 1):
            a, b, c = regs[i]
            if c != 2 or regs[i - 1][2] != 1 or regs[i + 1][2] != 1:
                continue
            p = np.array([(a + b) / 2, y + 0.5])
            if boundary_row(boundary, p[0]) > y:
                continue
            f = cam.image_to_robot(p)[0]
            if np.isnan(f).any():
                continue
            side = np.array([-f[1], f[0]]) / np.linalg.norm(f) * LINE_W
            expected = np.linalg.norm(cam.robot_to_image(f + side)[0] - p)
            ok = abs(int(expected) - (b - a)) <= max_dev_px
            for nb in (regs[i - 1], regs[i + 1]):
                ok &= (nb[1] - nb[0] >= int(expected * green_ratio)) or nb[0] == 0 or nb[1] == cam.W
            if ok:
                spots.append((p[0], p[1], b - a))
        sh.append(spots)
    return sv, sh


def fit_line(P):
    """LeastSquares::LineFitter: total least squares. Returns (n0, d) with n0 . p = d."""
    P = np.asarray(P, float)
    m = P.mean(0)
    w, v = np.linalg.eigh((P - m).T @ (P - m))
    return v[:, 0], float(v[:, 0] @ m)


def fit_circle(P):
    """LeastSquares::CircleFitter: algebraic least-squares circle. Returns (centre, radius)."""
    P = np.asarray(P, float)
    m = P.mean(0)
    U = P - m
    S = U.T @ U
    b = 0.5 * (U * (U ** 2).sum(1, keepdims=True)).sum(0)
    if abs(np.linalg.det(S)) < 1e-6 * max(np.trace(S), 1.0) ** 2:      # the points are on one line
        return m, float("inf")
    c = np.linalg.solve(S, b)
    return c + m, float(np.sqrt(c @ c + np.trace(S) / len(P)))


def _white_between(cam, Y, S, a, b, step=20, min_ratio=0.75):
    """Reduced LinePerceptor::isWhite: sample the image between two spots."""
    a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
    n = max(2, int(np.ceil(np.abs(b - a).max() / step)) + 1)
    pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
    u = np.clip(pts[:, 0].astype(int), 0, cam.W - 1)
    v = np.clip(pts[:, 1].astype(int), 0, cam.H - 1)
    v0, v1, u0, u1 = np.clip(v - 1, 0, cam.H - 1), np.clip(v + 1, 0, cam.H - 1), \
        np.clip(u - 1, 0, cam.W - 1), np.clip(u + 1, 0, cam.W - 1)
    lum = np.max([Y[v, u], Y[v0, u], Y[v1, u], Y[v, u0], Y[v, u1]], axis=0)
    sat = np.min([S[v, u], S[v0, u], S[v1, u], S[v, u0], S[v, u1]], axis=0)
    white = (lum >= 120) & (sat <= 85)
    return (~white).sum() <= int(n * (1 - min_ratio))


def cluster_spots(cam, yhs, spots, horizontal, max_line_err=50.0, max_circle_err=150.0):
    """The incremental clustering of LinePerceptor (scanHorizontalScanLines /
    scanVerticalScanLines): each spot first tries the circle candidates, then the line
    candidates, then a single spot on the previous scan line. Works on the field."""
    Y, _, S = yhs
    lines, circles = [], []          # line: dict(img=[], fld=[], n0, d); circle: dict(fld=[], c, r)
    prev = []
    for sid, row in enumerate(spots):
        cur = []
        for sp in row:
            f = cam.image_to_robot(sp[:2])[0]
            circle_fitted = line_fitted = False
            if sid > 0:
                for cc in circles:
                    if np.isfinite(cc["r"]) and abs(np.linalg.norm(cc["c"] - f) - cc["r"]) <= max_circle_err:
                        cc["fld"].append(f)
                        cc["c"], cc["r"] = fit_circle(cc["fld"])
                        circle_fitted = True
                        break
                for L in lines:
                    if len(L["fld"]) > 1 and abs(L["n0"] @ f - L["d"]) <= max_line_err and \
                            _white_between(cam, Y, S, sp, L["img"][-1]):
                        if not circle_fitted and len(L["fld"]) >= 2:
                            pts = L["fld"] + [f]
                            c, r = fit_circle(pts)
                            if np.isfinite(r) and \
                                    np.mean(np.abs(np.linalg.norm(np.array(pts) - c, axis=1) - r)) <= max_circle_err:
                                circles.append({"fld": list(pts), "c": c, "r": r})
                                circle_fitted = True
                        if not line_fitted:
                            L["img"].append(sp)
                            L["fld"].append(f)
                            L["n0"], L["d"] = fit_line(L["fld"])
                            line_fitted = True
                if not line_fitted:
                    for L in prev:
                        if len(L["fld"]) != 1:
                            continue
                        dx, dy = abs(L["img"][0][0] - sp[0]), abs(L["img"][0][1] - sp[1])
                        if ((dx < dy) if horizontal else (dx > dy)) and _white_between(cam, Y, S, sp, L["img"][0]):
                            L["img"].append(sp)
                            L["fld"].append(f)
                            L["n0"], L["d"] = fit_line(L["fld"])
                            line_fitted = True
                            break
            if not line_fitted:
                L = {"img": [sp], "fld": [f], "n0": None, "d": None}
                lines.append(L)
                cur.append(L)
        prev = cur
    return lines, circles
