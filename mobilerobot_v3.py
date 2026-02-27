#!/usr/bin/env python3
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

# =========================
# User settings
# =========================
# CALIB_PATH = "Topviewcamera_calibration.npz"
# CALIB_PATH = "calib_data_topview_v2.npz"
CALIB_PATH = "calib_data_topview_v3.npz"
CAM_INDEX = 2

ARUCO_DICT = cv2.aruco.DICT_4X4_50

TARGET_ID = 1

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


# def format_pose_line(marker_id: int, rvec: np.ndarray, tvec: np.ndarray) -> str:
#     rpy = R.from_rotvec(rvec).as_euler('xyz', degrees=True)
#     return (f"ID={marker_id} | "
#             f"x={tvec[0]:+.3f}, y={tvec[1]:+.3f}, z={tvec[2]:+.3f} m | "
#             f"rpy={rpy[0]:+.1f}, {rpy[1]:+.1f}, {rpy[2]:+.1f}")
def format_pose_line(marker_id: int, rvec: np.ndarray, tvec: np.ndarray) -> str:
    # ---- RPY (기존)
    rpy = R.from_rotvec(rvec).as_euler('xyz', degrees=True)

    # ---- Rotation matrix
    R_cam_marker = R.from_rotvec(rvec).as_matrix()

    # ---- Marker normal (marker z-axis in camera frame)
    marker_normal = R_cam_marker @ np.array([0.0, 0.0, 1.0])
    nx, ny, nz = marker_normal

    # ---- Tilt angle (marker plane vs camera optical axis)
    tilt_rad = np.arctan2(np.sqrt(nx**2 + ny**2), abs(nz))
    tilt_deg = np.degrees(tilt_rad)

    return (f"ID={marker_id} | "
            f"x={tvec[0]:+.3f}, y={tvec[1]:+.3f}, z={tvec[2]:+.3f} m | "
            f"rpy={rpy[0]:+.1f}, {rpy[1]:+.1f}, {rpy[2]:+.1f} | "
            f"tilt={tilt_deg:.2f} deg | "
            f"n=[{nx:+.3f},{ny:+.3f},{nz:+.3f}]")



def main():
    # ---- load calibration
    data = np.load(CALIB_PATH)
    K = data["mtx"]
    dist = data["dist"]

    # ---- aruco detector
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    aruco_params = cv2.aruco.DetectorParameters()

    # 튜닝 파라미터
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

    # 해상도 및 FPS 강제 설정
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


        if ids is not None:
            refine_corners_subpix(gray, corners, DO_SUBPIX)
            ids_flat = ids.flatten().astype(int)

            if TARGET_ID in ids_flat:
                idx = int(np.where(ids_flat == TARGET_ID)[0][0])

                ok, rvec, tvec = solve_marker_pose_pnp(
                    corners[idx][0], MARKER_LENGTH_M, K, dist
                )

                if ok:
                    c = corners[idx][0]
                    side_px = np.linalg.norm(c[0] - c[1])
                    print(f"Marker pixel size: {side_px:.1f} px")

                    # draw marker border (TARGET_ID만)
                    cv2.aruco.drawDetectedMarkers(
                        frame,
                        [corners[idx]],
                        np.array([[TARGET_ID]])
                    )

                    # draw axes
                    cv2.drawFrameAxes(frame, K, dist, rvec, tvec, MARKER_LENGTH_M)

                    # 콘솔 출력
                    now = time.time()
                    if now - last_print_t > PRINT_PERIOD_SEC:
                        print(format_pose_line(TARGET_ID, rvec, tvec))
                        last_print_t = now

        cv2.imshow("aruco_target_pose", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()















# import numpy as np
# from scipy.spatial.transform import Rotation as R

# # ===== 평균값 입력 =====
# tx = -0.008
# ty = +0.006
# tz = 1.377

# roll  = -171.8
# pitch = 8.2
# yaw   = 2.1

# # ===== RPY → Rotation matrix =====
# rot = R.from_euler('xyz', [roll, pitch, yaw], degrees=True)
# R_mat = rot.as_matrix()

# # ===== 4x4 변환행렬 생성 =====
# T_cam_origin = np.eye(4)
# T_cam_origin[:3, :3] = R_mat
# T_cam_origin[:3, 3] = [tx, ty, tz]

# np.set_printoptions(precision=6, suppress=True)
# print("T_cam_origin =")
# print(T_cam_origin)


# (opencv) addinedu@addinedu-Katana-17-B13VFK:~/manipulator_attachments_pc$ python3 mobilerobot_v3.py 
# T_cam_origin =
# [[ 0.989111  0.01594  -0.146302 -0.008   ]
#  [ 0.036269 -0.989857  0.13736   0.006   ]
#  [-0.142629 -0.141171 -0.979657  1.377   ]
#  [ 0.        0.        0.        1.      ]]












# import numpy as np

# # 1. 원본 행렬 정의
# T = np.array([
#     [ 0.989111,  0.01594,  -0.146302, -0.008 ],
#     [ 0.036269, -0.989857,  0.13736,   0.006 ],
#     [-0.142629, -0.141171, -0.979657,  1.377 ],
#     [ 0.,        0.,        0.,        1.    ]
# ])

# # 2. R과 t 분리
# R = T[:3, :3]
# t = T[:3, 3]

# # 3. 역행렬 구성
# R_inv = R.T
# t_inv = -R_inv @ t

# # 4. 합치기
# T_inv = np.eye(4)
# T_inv[:3, :3] = R_inv
# T_inv[:3, 3] = t_inv

# print(T_inv)


# (opencv) addinedu@addinedu-Katana-17-B13VFK:~/manipulator_attachments_pc$ python3 mobilerobot_v3.py 
# [[ 0.989111    0.036269   -0.142629    0.20409541]
#  [ 0.01594    -0.989857   -0.141171    0.20045913]
#  [-0.146302    0.13736    -0.979657    1.34699311]
#  [ 0.          0.          0.          1.        ]]
