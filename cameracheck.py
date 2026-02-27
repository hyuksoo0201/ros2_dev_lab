# import cv2

# cap = cv2.VideoCapture(2)

# print("Current resolution:",
#       cap.get(cv2.CAP_PROP_FRAME_WIDTH),
#       cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# cap.release()



import cv2

# V4L2 백엔드로 열기 (리눅스에서 중요)
cap = cv2.VideoCapture(2, cv2.CAP_V4L2)

# MJPG 포맷 강제 (1280x720 @ 30fps 가능)
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*'MJPG'))

# 해상도 설정
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print("After set:",
      cap.get(cv2.CAP_PROP_FRAME_WIDTH),
      cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
      "FPS:",
      cap.get(cv2.CAP_PROP_FPS))

cap.release()
