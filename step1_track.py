import math, time, cv2, mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
MODEL_PATH = 'hand_landmarker.task'
INDEX_TIP, THUMB_TIP = 8, 4
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError('Webcam konnte nicht geoeffnet werden.')
    options = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=MODEL_PATH), running_mode=vision.RunningMode.VIDEO, num_hands=1, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    t0, last_ts = time.perf_counter(), -1
    with vision.HandLandmarker.create_from_options(options) as det:
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1); h, w, _ = frame.shape
            ts = max(int((time.perf_counter() - t0) * 1000), last_ts + 1); last_ts = ts
            res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
            if res.hand_landmarks:
                hand = res.hand_landmarks[0]
                ix, iy = int(hand[INDEX_TIP].x * w), int(hand[INDEX_TIP].y * h)
                tx, ty = int(hand[THUMB_TIP].x * w), int(hand[THUMB_TIP].y * h)
                dist = math.hypot(ix - tx, iy - ty)
                cv2.circle(frame, (ix, iy), 10, (0, 255, 0), -1); cv2.circle(frame, (tx, ty), 8, (255, 180, 0), -1); cv2.line(frame, (tx, ty), (ix, iy), (200, 200, 200), 2)
                cv2.putText(frame, f'Index: ({ix}, {iy}) | Pinch-Dist: {dist:.1f}px', (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('FingerDashBoard - Step 1', frame)
            if (cv2.waitKey(1) & 0xFF) == ord('q'): break
    cap.release(); cv2.destroyAllWindows()
if __name__ == '__main__': main()
