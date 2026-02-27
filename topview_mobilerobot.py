#!/usr/bin/env python3
import time
import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation as R

import sys
print("PYTHON:", sys.executable)

import cv2
print("CV2:", cv2.__file__)
print("VERSION:", cv2.__version__)


# =========================
# User settings
# =========================
CALIB_PATH = "calib_data_topview_v3.npz"
CAM_INDEX = 0

ARUCO_DICT = cv2.aruco.DICT_4X4_50
TARGET_ID = 2

MARKER_LENGTH_M = 0.06
DO_SUBPIX = True

PRINT_PERIOD_SEC = 0.4
WINDOW_SEC = 0.4


# =========================
# Fixed transform (constant): origin -> cam
# =========================
T_ORIGIN_CAM = np.array([
    [ 0.989111,  0.036269, -0.142629,  0.20409541],
    [ 0.01594 , -0.989857, -0.141171,  0.20045913],
    [-0.146302,  0.13736 , -0.979657,  1.34699311],
    [ 0.      ,  0.      ,  0.      ,  1.        ],
], dtype=float)

# # 4점 기반 보정 homography (cam-origin → real-map)
# H_corr = np.array([
#     [ 0.94640663,  0.09843445,  1.08290864],
#     [-0.01226465,  1.00628572, -0.03116215],
#     [-0.12231153,  0.09368219,  1.0]
# ], dtype=float)

# 9점 기반 보정 homography (cam-origin → real-map)
H_corr = np.array([
    [ 0.89847951,  0.10161037,  1.09134279],
    [-0.00931265,  1.00917373, -0.03433492],
    [-0.10240235,  0.09682792,  1.        ]
], dtype=float)


# =========================
# Helpers
# =========================

def apply_homography(H: np.ndarray, x: float, y: float):
    p = np.array([x, y, 1.0])
    q = H @ p
    q = q / q[2]
    return float(q[0]), float(q[1])


def refine_corners_subpix(gray, corners, do_subpix=True):
    if not do_subpix:
        return
    for c in corners:
        cv2.cornerSubPix(
            gray, c,
            winSize=(5, 5),
            zeroZone=(-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )

def circular_mean(angles_rad: np.ndarray) -> float:
    s = float(np.mean(np.sin(angles_rad)))
    c = float(np.mean(np.cos(angles_rad)))
    return float(np.arctan2(s, c))

def compute_H_img_to_origin(K: np.ndarray, T_origin_cam: np.ndarray) -> np.ndarray:
    """
    origin 평면 z=0 가정.
    origin의 (X,Y,0,1) -> image (u,v,1) 매핑의 역호모그래피 H_i2o 계산.
    H_o2i = K [r1 r2 t]
    """
    R_oc = T_origin_cam[:3, :3]
    t_oc = T_origin_cam[:3, 3:4]  # (3,1)

    r1 = R_oc[:, 0:1]
    r2 = R_oc[:, 1:2]

    H_o2i = K @ np.hstack([r1, r2, t_oc])   # 3x3
    H_i2o = np.linalg.inv(H_o2i)
    return H_i2o

def img_pts_to_origin_xy(H_i2o: np.ndarray, pts_uv: np.ndarray) -> np.ndarray:
    """
    pts_uv: (N,2) pixel
    return: (N,2) origin plane (meters)
    """
    pts = np.asarray(pts_uv, dtype=float).reshape(-1, 2)
    ones = np.ones((pts.shape[0], 1), dtype=float)
    p = np.hstack([pts, ones])  # (N,3)
    q = (H_i2o @ p.T).T         # (N,3)
    q = q / q[:, 2:3]
    return q[:, :2]

def yaw_from_origin_corners(c_xy: np.ndarray) -> float:
    """
    ArUco 코너 순서(일반적으로):
      0: top-left, 1: top-right, 2: bottom-right, 3: bottom-left
    map(yaw)은 0->1 변의 방향으로 정의.
    """
    v = c_xy[1] - c_xy[0]
    return float(np.arctan2(v[1], v[0]))


def main():
    # ---- load calibration
    data = np.load(CALIB_PATH)
    K = data["mtx"]
    dist = data["dist"]

    # ---- homography (image -> origin plane)
    H_i2o = compute_H_img_to_origin(K, T_ORIGIN_CAM)

    # ---- aruco detector
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    aruco_params = cv2.aruco.DetectorParameters()

    # 튜닝 파라미터 (유지)
    aruco_params.adaptiveThreshConstant = 9
    aruco_params.minMarkerPerimeterRate = 0.02
    aruco_params.maxMarkerPerimeterRate = 2.5
    aruco_params.polygonalApproxAccuracyRate = 0.03
    aruco_params.minCornerDistanceRate = 0.05
    aruco_params.minMarkerDistanceRate = 0.02
    aruco_params.minOtsuStdDev = 5.0
    aruco_params.perspectiveRemoveIgnoredMarginPerCell = 0.13

    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    # ---- camera
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"❌ Camera open failed (index={CAM_INDEX})")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("camera resolution:",
          cap.get(cv2.CAP_PROP_FRAME_WIDTH),
          cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
          "FPS:",
          cap.get(cv2.CAP_PROP_FPS))

    print("========================================")
    print(f"Tracking TARGET_ID={TARGET_ID}")
    print("Using fixed T_origin_cam (constant).")
    print("MAP pose = homography(plane) 기반: x,y,yaw만 계산 (PnP/tilt 무시)")
    print(f"Time-based MA filter: WINDOW_SEC={WINDOW_SEC:.2f}s")
    print("Keys: q or ESC to quit")
    print("========================================")

    last_print_t = 0.0
    buf = []  # list of (t, x, y, yaw)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Frame grab failed")
            break

        # (중요) 왜곡 보정 후 코너를 쓰면 위치별 왜곡 차이를 줄여줌
        frame_u = cv2.undistort(frame, K, dist)
        gray = cv2.cvtColor(frame_u, cv2.COLOR_BGR2GRAY)

        corners, ids, _ = detector.detectMarkers(gray)

        found_target = False
        x_raw = y_raw = yaw_raw = None

        if ids is not None:
            refine_corners_subpix(gray, corners, DO_SUBPIX)
            ids_flat = ids.flatten().astype(int)

            for i, marker_id in enumerate(ids_flat):
                # 시각화: 박스
                cv2.aruco.drawDetectedMarkers(
                    frame_u,
                    [corners[i]],
                    np.array([[marker_id]])
                )

                if marker_id != TARGET_ID:
                    continue

                found_target = True

                # target 코너(픽셀) -> origin 평면 XY
                c_uv = corners[i][0].astype(float)  # (4,2)
                c_xy = img_pts_to_origin_xy(H_i2o, c_uv)  # (4,2)


                # 🔥 각 코너에도 H_corr 적용
                c_xy_corr = np.array([
                    apply_homography(H_corr, pt[0], pt[1])
                    for pt in c_xy
                ])

                # position = corners 중심
                center = np.mean(c_xy_corr, axis=0)
                x_raw = float(center[0])
                y_raw = float(center[1])

                yaw_raw = yaw_from_origin_corners(c_xy_corr)


                # # 🔵 H_corr 제거 — origin 좌표 그대로 사용
                # center = np.mean(c_xy, axis=0)
                # x_raw = float(center[0])
                # y_raw = float(center[1])

                # yaw_raw = yaw_from_origin_corners(c_xy)


                # target만 쓰면 되니까 break
                break

        if found_target:
            now = time.time()

            buf.append((now, x_raw, y_raw, yaw_raw))

            # --- keep only last WINDOW_SEC ---
            tmin = now - WINDOW_SEC
            buf = [s for s in buf if s[0] >= tmin]

            xs = np.array([s[1] for s in buf], dtype=float)
            ys = np.array([s[2] for s in buf], dtype=float)
            yaws = np.array([s[3] for s in buf], dtype=float)

            # x,y는 median / yaw는 circular mean
            x_f = float(np.median(xs))
            y_f = float(np.median(ys))
            yaw_f = circular_mean(yaws)

            if now - last_print_t > PRINT_PERIOD_SEC:
                print(f"[MAP] x={x_f:+.3f} m, y={y_f:+.3f} m, yaw={np.degrees(yaw_f):+.2f} deg "
                      f"(raw={np.degrees(yaw_raw):+.2f} deg, N={len(buf)})")
                last_print_t = now

        cv2.imshow("aruco_target_pose", frame_u)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
