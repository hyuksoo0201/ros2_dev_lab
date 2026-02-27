# manipulator_attachments_pc

카메라 기반 ArUco 인식, 보정, 위치 추정 실험을 위한 Python 스크립트 모음입니다.  
실습/랩 환경에서 빠르게 실행하고 튜닝할 수 있도록 구성되어 있습니다.

## 1) 프로젝트 개요

- 탑뷰 카메라 영상에서 마커를 검출하고 위치/방향을 계산합니다.
- 캘리브레이션 데이터(`*.npz`)와 이미지/노트북을 함께 사용해 보정 파이프라인을 관리합니다.
- 단일 스크립트 실행 중심으로 실험/디버깅이 가능합니다.

## 2) 주요 스크립트

- `topview_mobilerobot.py`: 탑뷰 카메라 + ArUco 기반 위치 추정 메인 스크립트
- `topviewcam.py`: 카메라 단독 뷰어(점유 상태 확인용)
- `pc_camera_client.py`: MJPEG 스트림 클라이언트(원격 카메라 확인)
- `calibration.ipynb`, `tool_2_capture_img.ipynb`, `handeyecalibration_param_refineray.ipynb`: 보정/데이터 점검 노트북
- `tool_3_ArUco_Marker_gen.py`: ArUco 마커 생성 보조 스크립트

## 3) 요구 환경

- Python: `3.10` 이상 권장
- OS: Ubuntu Linux 권장
- 필수 패키지(코드 사용 기준):
  - `opencv-python`
  - `opencv-contrib-python` (`cv2.aruco` 사용)
  - `numpy`
  - `requests`
  - `scipy`
  - `rclpy`
  - `geometry_msgs`

## 4) 빠른 시작

```bash
cd /home/addinedu/manipulator_attachments_pc
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install opencv-python opencv-contrib-python numpy requests scipy
```

ROS2 Python 패키지(`rclpy`, `geometry_msgs`)는 ROS2 설치 환경에서 사용합니다.

대표 실행 예시:

```bash
# 탑뷰 위치 추정 실행
python3 topview_mobilerobot.py

# 카메라 화면 확인
python3 topviewcam.py

# 원격 스트림 확인 (IP는 스크립트 내부 server_url 수정)
python3 pc_camera_client.py
```

## 5) 폴더 구조 (핵심)

```text
manipulator_attachments_pc/
├─ topview_mobilerobot.py
├─ topviewcam.py
├─ pc_camera_client.py
├─ calib_data_topview_v3.npz
├─ calibration.ipynb
├─ tool_2_capture_img.ipynb
├─ img_calib_topview/
└─ img_calib_topview_v3/
```

## 6) 주의사항

- 카메라 인덱스 충돌:
  - `topview_mobilerobot.py`와 `topviewcam.py`를 동시에 실행하면 카메라 오픈 실패가 날 수 있습니다.
- 보정 파일 경로 의존성:
  - `calib_data_topview_v3.npz`를 기준으로 동작합니다.
  - 파일명/위치가 바뀌면 스크립트의 `CALIB_PATH` 또는 로딩 부분을 수정해야 합니다.

## 7) 문제 해결 (짧게)

- 카메라 열기 실패:
  - 다른 프로세스가 카메라를 점유 중인지 확인
  - `CAM_INDEX` 값(예: `0`, `1`, `3`) 재확인
  - USB 연결/권한 점검
- 마커 미인식:
  - 조명/초점/해상도 개선
  - 마커 ID(`TARGET_ID`)와 실제 출력 마커 일치 여부 확인
  - 보정 파일(`*.npz`)이 현재 카메라 세팅과 맞는지 점검

## 8) 라이선스

`TODO: license to be decided`

