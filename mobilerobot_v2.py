#!/usr/bin/env python3
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

# =========================
# User settings
# =========================
CALIB_PATH = "calib_data_topview_v3.npz"
CAM_INDEX = 2

ARUCO_DICT = cv2.aruco.DICT_4X4_50

ORIGIN_ID = 1
TARGET_ID = 2

MARKER_LENGTH_M = 0.06
DO_SUBPIX = True

PRINT_PERIOD_SEC = 0.2


# =========================
# Helpers
# =========================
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

def solve_marker_pose_pnp(corner_4x2, marker_length, camera_matrix, dist_coeffs):
    L = marker_length / 2.0
    objp = np.array([
        [-L,  L, 0.0],
        [ L,  L, 0.0],
        [ L, -L, 0.0],
        [-L, -L, 0.0],
    ], dtype=np.float32)

    imgp = np.asarray(corner_4x2, dtype=np.float32)

    ok, rvec, tvec = cv2.solvePnP(
        objp, imgp, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(
            objp, imgp, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
    if not ok:
        return False, None, None

    return True, rvec.reshape(3), tvec.reshape(3)

def rt_to_T(rvec, tvec):                    # <<< ADDED
    R_mat, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R_mat
    T[:3, 3] = tvec
    return T


def format_pose_line(marker_id: int, rvec: np.ndarray, tvec: np.ndarray) -> str:
    rpy = R.from_rotvec(rvec).as_euler('xyz', degrees=True)
    return (f"ID={marker_id} | "
            f"x={tvec[0]:+.3f}, y={tvec[1]:+.3f}, z={tvec[2]:+.3f} m | "
            f"rpy={rpy[0]:+.1f}, {rpy[1]:+.1f}, {rpy[2]:+.1f}")


def main():
    # ---- load calibration
    data = np.load(CALIB_PATH)
    K = data["mtx"]
    dist = data["dist"]

    # ---- aruco detector
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    aruco_params = cv2.aruco.DetectorParameters()

    # 튜닝 파라미터 (원본 유지)
    aruco_params.adaptiveThreshConstant = 9
    aruco_params.minMarkerPerimeterRate = 0.02
    aruco_params.maxMarkerPerimeterRate = 2.5
    aruco_params.polygonalApproxAccuracyRate = 0.03
    aruco_params.minCornerDistanceRate = 0.05
    aruco_params.minMarkerDistanceRate = 0.02
    aruco_params.minOtsuStdDev = 5.0
    aruco_params.perspectiveRemoveIgnoredMarginPerCell = 0.13

    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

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
          cap.get(cv2.CAP_PROP_FPS)
          )

    print("========================================")
    print(f"Tracking TARGET_ID={TARGET_ID}")
    print("Keys: q or ESC to quit")
    print("========================================")

    last_print_t = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Frame grab failed")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

        T_cam_origin = None      # <<< ADDED
        T_cam_target = None      # <<< ADDED

        if ids is not None:
            refine_corners_subpix(gray, corners, DO_SUBPIX)
            ids_flat = ids.flatten().astype(int)

            for i, marker_id in enumerate(ids_flat):    # <<< MODIFIED

                ok, rvec, tvec = solve_marker_pose_pnp(
                    corners[i][0], MARKER_LENGTH_M, K, dist
                )

                if not ok:
                    continue

                # 기존 TARGET 출력 유지
                if marker_id == TARGET_ID:
                    now = time.time()
                    if now - last_print_t > PRINT_PERIOD_SEC:
                        print(format_pose_line(marker_id, rvec, tvec))
                        last_print_t = now

                # 4x4 변환 생성
                T = rt_to_T(rvec, tvec)      # <<< ADDED

                if marker_id == ORIGIN_ID:   # <<< ADDED
                    T_cam_origin = T
                elif marker_id == TARGET_ID: # <<< ADDED
                    T_cam_target = T

                # 시각화 유지
                cv2.aruco.drawDetectedMarkers(
                    frame,
                    [corners[i]],
                    np.array([[marker_id]])
                )

                cv2.drawFrameAxes(frame, K, dist, rvec, tvec, MARKER_LENGTH_M)

        # ====== MAP 좌표 계산 ======   # <<< ADDED BLOCK
        if T_cam_origin is not None and T_cam_target is not None:

            T_origin_target = np.linalg.inv(T_cam_origin) @ T_cam_target

            x = T_origin_target[0, 3]
            y = T_origin_target[1, 3]

            R_rel = T_origin_target[:3, :3]
            yaw = np.arctan2(R_rel[1, 0], R_rel[0, 0])

            now = time.time()
            if now - last_print_t > PRINT_PERIOD_SEC:
                print(f"[MAP] x={x:.3f}, y={y:.3f}, yaw={np.degrees(yaw):.2f} deg")
                last_print_t = now
        # =================================

        cv2.imshow("aruco_target_pose", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
