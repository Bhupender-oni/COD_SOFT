import cv2
import numpy as np
import os
import sys
import urllib.request
import time


class FaceDetectionRecognition:
    """
    Face Detection using Haar Cascades.
    Face Recognition using LBPH (Local Binary Patterns Histograms).
    """

    def __init__(self):
        self.face_cascade = None
        self.is_trained = False
        self.label_map = {}

        # Load the Haar cascade with fallback
        cascade_file = self._get_cascade_file()
        if cascade_file is None:
            print("❌ Could not load Haar cascade. Please run the script again after fixing.")
            sys.exit(1)

        self.face_cascade = cv2.CascadeClassifier(cascade_file)
        if self.face_cascade.empty():
            print("❌ Cascade file loaded but is empty. Check the file.")
            sys.exit(1)
        else:
            print("✅ Face cascade loaded successfully.")

        # Initialize LBPH recognizer
        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            print("✅ LBPH recognizer ready.")
        except AttributeError:
            print("⚠️ 'cv2.face' module not found. Install opencv-contrib-python:")
            print("   pip install opencv-contrib-python")
            sys.exit(1)

    def _get_cascade_file(self):
        """Try multiple locations; download if missing."""
        locations = [
            # Standard OpenCV path
            getattr(cv2.data, 'haarcascades', '') + 'haarcascade_frontalface_default.xml',
            # Local file
            'haarcascade_frontalface_default.xml',
            # User home
            os.path.join(os.path.expanduser("~"), 'haarcascade_frontalface_default.xml')
        ]

        for loc in locations:
            if os.path.exists(loc):
                print(f"✅ Found cascade file at: {loc}")
                return loc

        # Download
        print("🔽 Cascade file not found. Downloading from OpenCV repository...")
        url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        local_path = os.path.join(os.getcwd(), 'haarcascade_frontalface_default.xml')
        try:
            urllib.request.urlretrieve(url, local_path)
            print(f"✅ Downloaded cascade to: {local_path}")
            return local_path
        except Exception as e:
            print(f"❌ Download failed: {e}")
            print("Please manually download the file from the URL above and place it in this folder.")
            return None

    # ---------- DETECTION ----------
    def detect_faces(self, image_path, draw_boxes=True):
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not load image at {image_path}")
            return None

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        print(f"✅ Detected {len(faces)} face(s).")

        if draw_boxes:
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(img, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Face Detection", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return faces

    # ---------- RECOGNITION ----------
    def train_recognizer(self, dataset_path):
        if not os.path.exists(dataset_path):
            print(f"Error: Dataset folder '{dataset_path}' not found.")
            return

        print("Training face recognizer...")
        faces = []
        labels = []
        label_map = {}
        current_id = 0

        for person_name in os.listdir(dataset_path):
            person_path = os.path.join(dataset_path, person_name)
            if not os.path.isdir(person_path):
                continue

            label_map[current_id] = person_name
            for image_file in os.listdir(person_path):
                image_path = os.path.join(person_path, image_file)
                img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                faces_detected = self.face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5)
                for (x, y, w, h) in faces_detected:
                    face_roi = img[y:y + h, x:x + w]
                    faces.append(face_roi)
                    labels.append(current_id)
            current_id += 1

        if len(faces) == 0:
            print("No faces found in dataset. Training failed.")
            return

        self.recognizer.train(faces, np.array(labels))
        self.is_trained = True
        self.label_map = label_map
        print(f"✅ Training complete. {len(faces)} faces from {len(label_map)} people.")

    def recognize_faces(self, image_path):
        if not self.is_trained:
            print("⚠️ Recognizer not trained. Please run train_recognizer() first.")
            return

        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not load image at {image_path}")
            return

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            face_roi = gray[y:y + h, x:x + w]
            label_id, confidence = self.recognizer.predict(face_roi)

            name = self.label_map.get(label_id, "Unknown")
            confidence_text = f"{100 - confidence:.2f}%" if confidence < 100 else "Unknown"
            color = (0, 255, 0) if confidence < 60 else (0, 0, 255)

            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(img, f"{name} ({confidence_text})", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Face Recognition", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # ---------- REAL-TIME DETECTION (with clean exit) ----------
    def real_time_detection(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Could not open webcam. Check your camera connection and permissions.")
            return

        print("🔴 Real-time face detection started. Press 'q' to quit or Ctrl+C to interrupt.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Failed to capture frame. Exiting.")
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, "Face", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                cv2.imshow("Real-Time Face Detection", frame)

                # Exit on 'q' key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("👋 Exit requested by user (q key).")
                    break

        except KeyboardInterrupt:
            print("\n👋 Real-time detection interrupted by user (Ctrl+C). Exiting cleanly.")

        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Webcam released and windows closed.")


# ---------- MAIN ----------
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("👤 Face Detection & Recognition")
    print("=" * 50 + "\n")

    fr = FaceDetectionRecognition()

    # --- Uncomment to test with a single image ---
    # fr.detect_faces("path/to/your/image.jpg")

    # --- Uncomment to train and recognize ---
    # fr.train_recognizer("dataset")
    # fr.recognize_faces("path/to/test_image.jpg")

    # --- Real-time detection (default) ---
    print("Starting webcam detection in 3 seconds...")
    time.sleep(3)
    fr.real_time_detection()