# scripts/record_webcam_samples.py
import csv
import os
from datetime import datetime

import cv2
import mediapipe as mp

DATA_DIR = "data/raw"
os.makedirs(DATA_DIR, exist_ok=True)

mp_hands = mp.solutions.hands


def collect_for_label(label: str, num_samples: int = 300):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam")
        return

    filename = f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    csv_path = os.path.join(DATA_DIR, filename)
    print(f"[INFO] Saving samples to {csv_path}")

    with open(csv_path, "w", newline="") as f, mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        writer = csv.writer(f)
        header = ["label"] + [f"{i}_{axis}" for i in range(21) for axis in ("x", "y", "z")]
        writer.writerow(header)

        count = 0
        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                row = [label]
                for lm in hand.landmark:
                    row.extend([lm.x, lm.y, lm.z])
                writer.writerow(row)
                count += 1

            cv2.putText(
                frame,
                f"Label: {label}  Sample: {count}/{num_samples}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Collecting landmarks (press q to quit)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done collecting.")


if __name__ == "__main__":
    label = input("Enter label for this recording (e.g. A, B, C): ").strip().upper()
    collect_for_label(label, num_samples=300)
