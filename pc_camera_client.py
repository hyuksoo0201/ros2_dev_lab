import cv2
import numpy as np
import requests
import threading
import time


class VideoStreamClient:
    def __init__(self, server_url):
        """
        비디오 스트림 클라이언트 초기화

        Args:
            server_url (str): 서버 스트림 URL
            예: 'http://192.168.0.42:5000/stream'
        """
        self.server_url = server_url
        self.stream_active = False
        self.stream_thread = None
        self.latest_frame = None
        self.frame_lock = threading.Lock()

    def start_stream(self):
        """스트림 수신 시작"""
        if self.stream_active:
            print("이미 스트림이 활성화되어 있습니다.")
            return

        self.stream_active = True
        self.stream_thread = threading.Thread(
            target=self._receive_stream, daemon=True
        )
        self.stream_thread.start()

    def stop_stream(self):
        """스트림 수신 중지"""
        self.stream_active = False
        if self.stream_thread:
            self.stream_thread.join(timeout=1.0)

    def get_latest_frame(self):
        """최신 수신된 프레임 반환"""
        with self.frame_lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def _receive_stream(self):
        """비디오 스트림 수신 및 처리"""
        try:
            # 스트림 연결
            response = requests.get(self.server_url, stream=True)
            if response.status_code != 200:
                print(f"서버 연결 실패: {response.status_code}")
                self.stream_active = False
                return

            bytes_data = bytes()

            # MJPEG 스트림 처리
            for chunk in response.iter_content(chunk_size=1024):
                bytes_data += chunk

                a = bytes_data.find(b'\xff\xd8')  # JPEG 시작
                b = bytes_data.find(b'\xff\xd9')  # JPEG 끝

                if a != -1 and b != -1:
                    jpg = bytes_data[a:b + 2]
                    bytes_data = bytes_data[b + 2:]

                    # JPEG → 이미지 디코딩
                    frame = cv2.imdecode(
                        np.frombuffer(jpg, dtype=np.uint8),
                        cv2.IMREAD_COLOR
                    )

                    with self.frame_lock:
                        self.latest_frame = frame

                if not self.stream_active:
                    break

        except Exception as e:
            print(f"스트림 수신 중 오류 발생: {e}")
        finally:
            self.stream_active = False


# =======================
# 사용 예시 (main)
# =======================
if __name__ == "__main__":
    # 🔴 반드시 JetCobot IP로 변경
    server_url = "http://192.168.5.1:5000/stream"

    client = VideoStreamClient(server_url)
    client.start_stream()

    try:
        while True:
            frame = client.get_latest_frame()
            if frame is not None:
                cv2.imshow("Jetcobot Camera Stream", frame)

            # 'q' 키 누르면 종료
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("종료 중...")

    finally:
        client.stop_stream()
        cv2.destroyAllWindows()
