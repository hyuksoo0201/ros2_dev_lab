# import numpy as np
# import cv2

# # cam 계산 좌표 (LL, UL, LR, UR 순서 유지)
# P_cam = np.array([
#     [-1.146, 0.017],   # LL
#     [-1.242, 0.940],   # UL
#     [ 0.577, 0.038],   # LR
#     [ 0.619, 0.782],   # UR
# ], dtype=np.float32)

# # 실측 좌표 (LL, UL, LR, UR 순서 동일)
# P_real = np.array([
#     [0.00, 0.00],      # LL
#     [0.00, 0.75],      # UL
#     [1.75, 0.00],      # LR
#     [1.75, 0.75],      # UR
# ], dtype=np.float32)

# H_corr = cv2.getPerspectiveTransform(P_cam, P_real)

# print(f"H_corr :\n", H_corr)


# # H_corr :
# #  [[ 0.94640663  0.09843445  1.08290864]
# #  [-0.01226465  1.00628572 -0.03116215]
# #  [-0.12231153  0.09368219  1.        ]]



import numpy as np
import cv2

P_origin_raw = np.array([
    [-1.219,  0.021],
    [-1.264,  0.456],
    [-1.320,  0.932],

    [-0.217,  0.035],
    [-0.227,  0.432],
    [-0.236,  0.856],

    [ 0.613,  0.037],
    [ 0.635,  0.403],
    [ 0.663,  0.787],
], dtype=np.float32)

P_real = np.array([
    [0.00, 0.00],
    [0.00, 0.375],
    [0.00, 0.75],

    [0.875, 0.00],
    [0.875, 0.375],
    [0.875, 0.75],

    [1.75, 0.00],
    [1.75, 0.375],
    [1.75, 0.75],
], dtype=np.float32)

H_corr, mask = cv2.findHomography(
    P_origin_raw,
    P_real,
    method=cv2.RANSAC
)

print("H_corr =\n", H_corr)

P_pred = cv2.perspectiveTransform(
    P_origin_raw.reshape(-1,1,2),
    H_corr
).reshape(-1,2)

err = np.linalg.norm(P_pred - P_real, axis=1)

print("각 점 오차 (m):", err)
print("평균 오차 (m):", np.mean(err))

# H_corr =
#  [[ 0.89847951  0.10161037  1.09134279]
#  [-0.00931265  1.00917373 -0.03433492]
#  [-0.10240235  0.09682792  1.        ]]
