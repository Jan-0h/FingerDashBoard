import math
import time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
INDEX_TIP = 8
THUMB_TIP = 4

# Stellschrauben zum manuellen Anpassen
PINCH_ON = 30.0       # Unter diesem Abstand (px) startet die Pinch-Aktion
PINCH_OFF = 45.0      # Ueber diesem Abstand (px) stoppt die Pinch-Aktion
SMOOTH_OLD = 0.65     # Glaettung: hoeher = ruhiger, niedriger = direkter
DRAW_COLOR = (0, 220, 255)
DRAW_THICKNESS = 6
ERASER_RADIUS = 24


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam konnte nicht geoeffnet werden.")

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    t0 = time.perf_counter()
    last_ts = -1
    canvas = None
    smooth_pt = None
    prev_pt = None
    pinching = False
    erase_mode = False

    smooth_new = 1.0 - SMOOTH_OLD

    with vision.HandLandmarker.create_from_options(options) as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            if canvas is None:
                canvas = np.zeros((h, w, 3), dtype=np.uint8)

            ts = max(int((time.perf_counter() - t0) * 1000), last_ts + 1)
            last_ts = ts

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            dist = -1.0
            if res.hand_landmarks:
                hand = res.hand_landmarks[0]
                ix, iy = int(hand[INDEX_TIP].x * w), int(hand[INDEX_TIP].y * h)
                tx, ty = int(hand[THUMB_TIP].x * w), int(hand[THUMB_TIP].y * h)
                dist = math.hypot(ix - tx, iy - ty)

                if not pinching and dist < PINCH_ON:
                    pinching = True
                elif pinching and dist > PINCH_OFF:
                    pinching = False

                smooth_pt = (
                    (ix, iy)
                    if smooth_pt is None
                    else (
                        int(SMOOTH_OLD * smooth_pt[0] + smooth_new * ix),
                        int(SMOOTH_OLD * smooth_pt[1] + smooth_new * iy),
                    )
                )

                if pinching:
                    if erase_mode:
                        if prev_pt is not None:
                            cv2.line(canvas, prev_pt, smooth_pt, (0, 0, 0), ERASER_RADIUS * 2)
                        cv2.circle(canvas, smooth_pt, ERASER_RADIUS, (0, 0, 0), -1)
                        cv2.circle(frame, smooth_pt, ERASER_RADIUS, (0, 0, 255), 2)
                    else:
                        if prev_pt is not None:
                            cv2.line(canvas, prev_pt, smooth_pt, DRAW_COLOR, DRAW_THICKNESS)
                        cv2.circle(frame, smooth_pt, 10, (0, 255, 0), -1)
                    prev_pt = smooth_pt
                else:
                    prev_pt = None
                    if erase_mode:
                        cv2.circle(frame, smooth_pt, ERASER_RADIUS, (0, 165, 255), 1)
                    else:
                        cv2.circle(frame, smooth_pt, 10, (255, 180, 0), -1)

                tool_name = "RADIERER" if erase_mode else "STIFT"
                cv2.putText(
                    frame,
                    f"Tool: {tool_name} | Dist: {dist:.1f}px | Pinch: {pinching} | e=Tool c=Clear q=Quit",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
            else:
                pinching = False
                prev_pt = None

            out = cv2.addWeighted(frame, 0.65, canvas, 0.85, 0)
            cv2.imshow("FingerDashBoard - Step 2", out)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                canvas = np.zeros((h, w, 3), dtype=np.uint8)
                prev_pt = None
            if key == ord("e"):
                erase_mode = not erase_mode
                prev_pt = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()