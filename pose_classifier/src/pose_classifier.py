
import cv2
import mediapipe as mp
import os

os.makedirs("screenshots", exist_ok=True)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    print("Camera could not open!")
    raise SystemExit

try:
    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Camera frame unavailable!")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            result = pose.process(rgb)
            label = "No Person Detected"

            if result.pose_landmarks:
                lm = result.pose_landmarks.landmark

                lw = lm[mp_pose.PoseLandmark.LEFT_WRIST]
                rw = lm[mp_pose.PoseLandmark.RIGHT_WRIST]
                ls = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
                rs = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
                nose = lm[mp_pose.PoseLandmark.NOSE]

                raised = (
                    lw.y < ls.y - 0.05 or
                    rw.y < rs.y - 0.05
                )

                shoulder_mid = (ls.y + rs.y) / 2
                distracted = nose.y > shoulder_mid + 0.03

                if raised:
                    label = "Hand Raised"
                elif distracted:
                    label = "Distracted"
                else:
                    label = "Attentive"

                mp_draw.draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

            cv2.putText(
                frame, "Pose: " + label,
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2
            )

            cv2.putText(
                frame, "S: Screenshot | Q: Quit",
                (20, 90), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2
            )

            cv2.imshow("Pose Classifier", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('s') or key == ord('S'):
                filename = label.lower().replace(" ", "_")
                path = f"screenshots/pose_{filename}.png"

                saved = cv2.imwrite(path, frame)

                if saved:
                    print("Screenshot saved:", os.path.abspath(path))
                else:
                    print("Screenshot could not be saved!")
                    
                cv2.imwrite(path, frame)
                print("Saved:", path)

            elif key == ord('q'):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Pose Classifier stopped!")
