
import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import sys
import time
from collections import Counter, deque

# ==========================================
# CONFIGURATION
# ==========================================

DATA_FILE = "gesture_samples.csv"
MODEL_FILE = "gesture_model.joblib"

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CONFIDENCE_THRESHOLD = 0.65

PHRASES = {
    "hello": "Hello",
    "yes": "Yes",
    "no": "No",
    "help": "I need help",
    "water": "I need water",
    "thank_you": "Thank you",
    "please": "Please",
    "stop": "Stop"
}

# ==========================================
# MEDIAPIPE INITIALIZATION
# ==========================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# ==========================================
# CAMERA INITIALIZATION
# ==========================================

def open_camera():

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Webcam not detected!")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap


# ==========================================
# HAND FEATURE EXTRACTION
# ==========================================

def extract_features(hand_landmarks):

    points = np.array(
        [[lm.x, lm.y, lm.z]
         for lm in hand_landmarks.landmark],
        dtype=np.float32
    )

    # Normalize relative to wrist
    points -= points[0]

    scale = np.max(np.abs(points))

    if scale > 0:
        points /= scale

    return points.flatten()


# ==========================================
# HAND DETECTION
# ==========================================

def detect_hands(frame, hands):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    features = []

    if result.multi_hand_landmarks:

        for hand in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            features.append(extract_features(hand))

    return features


# ==========================================
# COMMON DISPLAY FUNCTIONS
# ==========================================

def put_text(frame, text, position, color=(255, 255, 255),
             scale=0.7):

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA
    )


# ==========================================
# MODE 1: COLLECT GESTURE SAMPLES
# ==========================================

def collect():

    print("\n========== GESTURE COLLECTION ==========")

    label = input(
        "Enter gesture name (hello/yes/no/help): "
    ).strip().lower().replace(" ", "_")

    if not label:
        print("Invalid label!")
        return

    file_exists = os.path.exists(DATA_FILE)

    cap = open_camera()

    saved = 0
    last_message = ""

    try:

        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        ) as hands:

            with open(
                DATA_FILE,
                "a",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.writer(file)

                if not file_exists:
                    writer.writerow(
                        ["label"] +
                        [f"f{i}" for i in range(63)]
                    )

                print("\nCollection started!")
                print("S = SAVE SAMPLE")
                print("Q = FINISH")

                while True:

                    success, frame = cap.read()

                    if not success:
                        print("Camera frame error!")
                        break

                    frame = cv2.flip(frame, 1)

                    features = detect_hands(frame, hands)

                    # Interface background
                    overlay = frame.copy()

                    cv2.rectangle(
                        overlay,
                        (0, 0),
                        (640, 150),
                        (20, 20, 20),
                        -1
                    )

                    frame = cv2.addWeighted(
                        overlay, 0.65, frame, 0.35, 0
                    )

                    put_text(
                        frame,
                        "AI GESTURE COLLECTION",
                        (15, 30),
                        (0, 255, 255)
                    )

                    put_text(
                        frame,
                        f"GESTURE: {label}",
                        (15, 65),
                        (0, 255, 0)
                    )

                    put_text(
                        frame,
                        f"SAMPLES SAVED: {saved}",
                        (15, 100),
                        (255, 255, 0)
                    )

                    if features:

                        put_text(
                            frame,
                            "HAND DETECTED",
                            (15, 135),
                            (0, 255, 0),
                            0.55
                        )

                    else:

                        put_text(
                            frame,
                            "SHOW YOUR HAND",
                            (15, 135),
                            (0, 0, 255),
                            0.55
                        )

                    put_text(
                        frame,
                        "PRESS S TO SAVE | Q TO FINISH",
                        (15, 455),
                        (255, 255, 255),
                        0.55
                    )

                    # Save confirmation
                    if last_message:
                        put_text(
                            frame,
                            last_message,
                            (15, 185),
                            (0, 255, 0),
                            0.65
                        )

                    cv2.imshow(
                        "AI Gesture Collection",
                        frame
                    )

                    # Keyboard input
                    key = cv2.waitKey(10) & 0xFF

                    if key in (ord("q"), ord("Q")):
                        break

                    elif key in (ord("s"), ord("S")):

                        if features:

                            writer.writerow(
                                [label] +
                                features[0].tolist()
                            )

                            file.flush()
                            os.fsync(file.fileno())

                            saved += 1

                            last_message = "SAMPLE SAVED!"

                            print(
                                f"Saved sample {saved}"
                            )

                        else:

                            last_message = "NO HAND DETECTED!"

                    # Keep confirmation visible briefly
                    if last_message:
                        time.sleep(0.001)

    finally:

        cap.release()
        cv2.destroyAllWindows()

    print(f"\nTotal samples saved: {saved}")
    print(f"Data location: {os.path.abspath(DATA_FILE)}")


# ==========================================
# MODE 2: TRAIN MACHINE LEARNING MODEL
# ==========================================

def train():

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    import joblib

    if not os.path.exists(DATA_FILE):

        print("No training data found!")
        return

    X = []
    y = []

    with open(
        DATA_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            try:

                features = [
                    float(row[f"f{i}"])
                    for i in range(63)
                ]

                X.append(features)
                y.append(row["label"])

            except (ValueError, KeyError):
                continue

    if len(X) < 10:

        print("Not enough training samples!")
        return

    counts = Counter(y)

    if len(counts) < 2:

        print("You need at least TWO gesture classes!")
        return

    if min(counts.values()) < 2:

        print("Each gesture needs at least 2 samples!")
        return

    X = np.array(X)
    y = np.array(y)

    print("\nTRAINING DATA:")
    for label, count in counts.items():
        print(f"{label}: {count} samples")

    test_size = max(
        len(counts),
        int(round(len(y) * 0.2))
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    print("\nTraining AI model...")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\n========== RESULTS ==========")

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    joblib.dump(model, MODEL_FILE)

    print("Model saved successfully!")
    print(MODEL_FILE)


# ==========================================
# MODE 3: LIVE GESTURE RECOGNITION
# ==========================================

def run():

    import joblib

    if not os.path.exists(MODEL_FILE):

        print("Train the model first!")
        return

    try:
        import pyttsx3
        tts = pyttsx3.init()
        tts.setProperty("rate", 165)

    except Exception as error:

        print("Speech initialization failed:", error)
        tts = None

    model = joblib.load(MODEL_FILE)

    cap = open_camera()

    recent = deque(maxlen=8)

    sentence = []

    current_label = "Waiting..."
    confidence = 0

    print("\nAI GESTURE SYSTEM STARTED")

    try:

        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        ) as hands:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                features = detect_hands(frame, hands)

                current_label = "No hand"
                confidence = 0

                if features:

                    probabilities = model.predict_proba(
                        features[0].reshape(1, -1)
                    )[0]

                    best_index = np.argmax(probabilities)

                    confidence = float(
                        probabilities[best_index]
                    )

                    predicted = str(
                        model.classes_[best_index]
                    )

                    if confidence >= CONFIDENCE_THRESHOLD:

                        recent.append(predicted)

                        if len(recent) == 8:

                            most_common, count = (
                                Counter(recent).most_common(1)[0]
                            )

                            if count >= 6:
                                current_label = most_common
                            else:
                                current_label = "Uncertain"

                    else:

                        recent.clear()
                        current_label = "Uncertain"

                else:

                    recent.clear()

                # Interface
                overlay = frame.copy()

                cv2.rectangle(
                    overlay,
                    (0, 0),
                    (640, 155),
                    (15, 15, 15),
                    -1
                )

                frame = cv2.addWeighted(
                    overlay, 0.65, frame, 0.35, 0
                )

                put_text(
                    frame,
                    "AI GESTURE TO SPEECH",
                    (15, 30),
                    (0, 255, 255)
                )

                put_text(
                    frame,
                    f"GESTURE: {current_label}",
                    (15, 70),
                    (0, 255, 0)
                )

                put_text(
                    frame,
                    f"CONFIDENCE: {confidence:.1%}",
                    (15, 105),
                    (255, 255, 0)
                )

                text = " ".join(sentence)

                put_text(
                    frame,
                    f"TEXT: {text[:65]}",
                    (15, 145),
                    (255, 255, 255),
                    0.55
                )

                put_text(
                    frame,
                    "SPACE: ADD | ENTER: SPEAK | C: CLEAR | Q: EXIT",
                    (10, 455),
                    (255, 255, 255),
                    0.48
                )

                cv2.imshow(
                    "AI GESTURE TO SPEECH",
                    frame
                )

                key = cv2.waitKey(10) & 0xFF

                if key in (ord("q"), ord("Q")):
                    break

                elif key == 32:

                    if current_label not in (
                        "No hand",
                        "Uncertain",
                        "Waiting..."
                    ):

                        phrase = PHRASES.get(
                            current_label,
                            current_label.replace(
                                "_", " "
                            ).capitalize()
                        )

                        sentence.append(phrase)

                        print("TEXT:", " ".join(sentence))

                elif key in (ord("c"), ord("C")):

                    sentence.clear()

                elif key in (10, 13):

                    final_text = " ".join(sentence)

                    if final_text:

                        print("Speaking:", final_text)

                        if tts:

                            tts.say(final_text)
                            tts.runAndWait()

    finally:

        cap.release()
        cv2.destroyAllWindows()

        if tts:
            tts.stop()


# ==========================================
# MAIN MENU
# ==========================================

def main():

    print("\n================================")
    print("       AI GESTURE SYSTEM")
    print("================================")

    print("1. Collect gesture samples")
    print("2. Train AI model")
    print("3. Run live recognition")
    print("4. Exit")

    choice = input("\nChoose option: ").strip()

    if choice == "1":
        collect()

    elif choice == "2":
        train()

    elif choice == "3":
        run()

    elif choice == "4":
        sys.exit(0)

    else:
        print("Invalid option!")


if __name__ == "__main__":
    main()
