#!/usr/bin/env python3
import cv2

CAM_INDEX = 3  # 카메라 번호

def main():
    print("[INFO] This tool should not run while topview_pose_node is using the same camera.")
    print("[INFO] Stop topview_pose_node first, or use the node's internal debug view.")

    cap = cv2.VideoCapture(CAM_INDEX)

    if not cap.isOpened():
        raise RuntimeError(
            f"❌ Camera open failed (index={CAM_INDEX}). "
            "The camera may already be in use by topview_pose_node."
        )

    # 해상도 설정 (선택)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    cv2.namedWindow("camera_view", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("camera_view", 1280, 720)

    print("Press 'q' or ESC to exit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Frame grab failed")
            break

        cv2.imshow("camera_view", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
