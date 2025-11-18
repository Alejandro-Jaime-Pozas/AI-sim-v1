import cv2
import numpy as np
from PIL import Image
import os
from scipy import interpolate
import mediapipe as mp

class KissingSimulator:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

    def load_image(self, image_path):
        """Load image from file path"""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image_rgb, image

    def detect_face(self, image):
        """Detect face and return landmarks"""
        results = self.face_mesh.process(image)
        if not results.multi_face_landmarks:
            raise ValueError("No face detected in image")

        face_landmarks = results.multi_face_landmarks[0]
        h, w = image.shape[:2]

        # Extract key facial points
        landmarks = []
        for landmark in face_landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            landmarks.append([x, y])

        landmarks = np.array(landmarks)

        # Get bounding box
        x_min = int(np.min(landmarks[:, 0]))
        y_min = int(np.min(landmarks[:, 1]))
        x_max = int(np.max(landmarks[:, 0]))
        y_max = int(np.max(landmarks[:, 1]))

        # Get key facial features
        # Eye points
        left_eye = landmarks[33:61].mean(axis=0).astype(int)
        right_eye = landmarks[263:291].mean(axis=0).astype(int)
        eye_center = ((left_eye + right_eye) / 2).astype(int)

        # Mouth points
        mouth_outer = landmarks[61:84]
        mouth_inner = landmarks[78:96]
        mouth_center = mouth_outer.mean(axis=0).astype(int)

        # Nose tip
        nose_tip = landmarks[4]

        return {
            'landmarks': landmarks,
            'bbox': (x_min, y_min, x_max, y_max),
            'eye_center': eye_center,
            'mouth_center': mouth_center,
            'left_eye': left_eye,
            'right_eye': right_eye,
            'nose_tip': nose_tip,
            'face_landmarks': face_landmarks
        }

    def normalize_face_size(self, image1, face_info1, image2, face_info2):
        """Normalize face sizes so both faces are roughly the same size"""
        bbox1 = face_info1['bbox']
        bbox2 = face_info2['bbox']

        face_width1 = bbox1[2] - bbox1[0]
        face_height1 = bbox1[3] - bbox1[1]
        face_size1 = max(face_width1, face_height1)

        face_width2 = bbox2[2] - bbox2[0]
        face_height2 = bbox2[3] - bbox2[1]
        face_size2 = max(face_width2, face_height2)

        # Calculate target size (average of both)
        target_size = (face_size1 + face_size2) / 2

        # Scale factors
        scale1 = target_size / face_size1 if face_size1 > 0 else 1.0
        scale2 = target_size / face_size2 if face_size2 > 0 else 1.0

        # Resize images
        h1, w1 = image1.shape[:2]
        h2, w2 = image2.shape[:2]

        new_w1 = int(w1 * scale1)
        new_h1 = int(h1 * scale1)
        new_w2 = int(w2 * scale2)
        new_h2 = int(h2 * scale2)

        image1_scaled = cv2.resize(image1, (new_w1, new_h1))
        image2_scaled = cv2.resize(image2, (new_w2, new_h2))

        # Update face info with new positions
        face_info1_scaled = self._scale_face_info(face_info1, scale1)
        face_info2_scaled = self._scale_face_info(face_info2, scale2)

        return image1_scaled, face_info1_scaled, image2_scaled, face_info2_scaled

    def _scale_face_info(self, face_info, scale):
        """Scale face information after image resize"""
        scaled = face_info.copy()
        scaled['landmarks'] = (face_info['landmarks'] * scale).astype(int)
        scaled['bbox'] = tuple(int(x * scale) for x in face_info['bbox'])
        scaled['eye_center'] = (face_info['eye_center'] * scale).astype(int)
        scaled['mouth_center'] = (face_info['mouth_center'] * scale).astype(int)
        scaled['left_eye'] = (face_info['left_eye'] * scale).astype(int)
        scaled['right_eye'] = (face_info['right_eye'] * scale).astype(int)
        scaled['nose_tip'] = (face_info['nose_tip'] * scale).astype(int)
        return scaled

    def extract_face_region(self, image, face_info, expand=1.5):
        """Extract face region with some padding"""
        bbox = face_info['bbox']
        x_min, y_min, x_max, y_max = bbox

        h, w = image.shape[:2]

        # Expand bounding box
        width = x_max - x_min
        height = y_max - y_min
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2

        new_width = int(width * expand)
        new_height = int(height * expand)

        x_min = max(0, center_x - new_width // 2)
        y_min = max(0, center_y - new_height // 2)
        x_max = min(w, center_x + new_width // 2)
        y_max = min(h, center_y + new_height // 2)

        face_region = image[y_min:y_max, x_min:x_max].copy()

        # Update face info to be relative to cropped region
        face_info_cropped = face_info.copy()
        face_info_cropped['landmarks'] = face_info['landmarks'] - np.array([x_min, y_min])
        face_info_cropped['bbox'] = (0, 0, x_max - x_min, y_max - y_min)
        face_info_cropped['eye_center'] = face_info['eye_center'] - np.array([x_min, y_min])
        face_info_cropped['mouth_center'] = face_info['mouth_center'] - np.array([x_min, y_min])
        face_info_cropped['left_eye'] = face_info['left_eye'] - np.array([x_min, y_min])
        face_info_cropped['right_eye'] = face_info['right_eye'] - np.array([x_min, y_min])
        face_info_cropped['nose_tip'] = face_info['nose_tip'] - np.array([x_min, y_min])
        face_info_cropped['crop_offset'] = (x_min, y_min)

        return face_region, face_info_cropped

    def create_kissing_animation(self, image1, face_info1, image2, face_info2, duration=10, fps=30):
        """Create kissing animation frames"""
        total_frames = duration * fps

        # Extract face regions
        face1, face_info1_cropped = self.extract_face_region(image1, face_info1)
        face2, face_info2_cropped = self.extract_face_region(image2, face_info2)

        frames = []

        for frame_idx in range(total_frames):
            t = frame_idx / total_frames  # 0 to 1

            # Create frame
            frame = self._create_kissing_frame(
                face1, face_info1_cropped,
                face2, face_info2_cropped,
                t
            )
            frames.append(frame)

        return frames

    def _create_kissing_frame(self, face1, face_info1, face2, face_info2, t):
        """Create a single frame of the kissing animation"""
        h1, w1 = face1.shape[:2]
        h2, w2 = face2.shape[:2]

        # Create canvas
        canvas_width = max(w1, w2) * 2
        canvas_height = max(h1, h2) + 200  # Extra height for movement

        canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

        # Animation curves for natural movement
        # Approaching phase (0.0 - 0.4): faces move closer
        # Kissing phase (0.4 - 0.8): lips touch, movement
        # Retracting phase (0.8 - 1.0): slight separation

        if t < 0.4:
            # Approaching
            approach_t = t / 0.4
            distance = 1.0 - approach_t * 0.8  # Start far, get closer
            eye_close = approach_t * 0.3  # Eyes start closing
        elif t < 0.8:
            # Kissing
            kiss_t = (t - 0.4) / 0.4
            distance = 0.2 + np.sin(kiss_t * np.pi * 2) * 0.05  # Slight movement during kiss
            eye_close = 0.3 + kiss_t * 0.7  # Eyes continue closing
        else:
            # Retracting
            retract_t = (t - 0.8) / 0.2
            distance = 0.2 + retract_t * 0.3
            eye_close = 1.0 - retract_t * 0.2  # Eyes start opening

        # Position faces on canvas
        center_x = canvas_width // 2
        center_y = canvas_height // 2

        # Left person (face1) - positioned on left side
        face1_x = int(center_x - w1 * (0.5 + distance * 0.3))
        face1_y = center_y - h1 // 2

        # Right person (face2) - positioned on right side, flipped horizontally for kissing
        face2_x = int(center_x + w2 * (0.5 - distance * 0.3))
        face2_y = center_y - h2 // 2

        # Apply eye closing effect
        face1_modified = self._apply_eye_closing(face1, face_info1, eye_close)
        face2_modified = self._apply_eye_closing(face2, face_info2, eye_close)

        # Apply lip/mouth animation
        if t >= 0.35:
            kiss_intensity = min(1.0, (t - 0.35) / 0.3)
            face1_modified = self._apply_kissing_mouth(face1_modified, face_info1, kiss_intensity, 'left')
            face2_modified = self._apply_kissing_mouth(face2_modified, face_info2, kiss_intensity, 'right')

        # Place face1 on canvas
        face1_x = max(0, min(face1_x, canvas_width - w1))
        face1_y = max(0, min(face1_y, canvas_height - h1))
        canvas[face1_y:face1_y+h1, face1_x:face1_x+w1] = face1_modified

        # Flip face2 horizontally and place on canvas
        face2_flipped = cv2.flip(face2_modified, 1)
        face2_x = max(0, min(face2_x, canvas_width - w2))
        face2_y = max(0, min(face2_y, canvas_height - h2))
        canvas[face2_y:face2_y+h2, face2_x:face2_x+w2] = face2_flipped

        return canvas

    def _apply_eye_closing(self, face, face_info, close_ratio):
        """Apply eye closing effect"""
        face = face.copy()

        if close_ratio <= 0:
            return face

        left_eye = face_info['left_eye']
        right_eye = face_info['right_eye']

        # Get eye region
        eye_size = 30
        h, w = face.shape[:2]

        for eye in [left_eye, right_eye]:
            x, y = eye
            x_min = max(0, x - eye_size)
            y_min = max(0, y - eye_size // 2)
            x_max = min(w, x + eye_size)
            y_max = min(h, y + eye_size // 2)

            # Create eyelid overlay
            eye_region = face[y_min:y_max, x_min:x_max].copy()
            if eye_region.size == 0:
                continue

            # Calculate eyelid position
            eye_height = y_max - y_min
            eyelid_y = int(y_min + eye_height * (1 - close_ratio))
            eyelid_y = max(y_min, min(eyelid_y, y_max))

            # Get average skin color from around eyes
            skin_sample = face[max(0, y-20):min(h, y+5), max(0, x-20):min(w, x+20)]
            if skin_sample.size > 0:
                skin_color = np.mean(skin_sample, axis=(0, 1))
            else:
                skin_color = np.array([180, 160, 140])  # Default skin tone

            # Draw eyelid
            overlay = face.copy()
            cv2.ellipse(overlay,
                       (x, eyelid_y),
                       (eye_size, int(eye_height * close_ratio * 0.5)),
                       0, 0, 360,
                       skin_color.tolist(),
                       -1)

            # Blend
            alpha = 0.7
            face = cv2.addWeighted(face, 1 - alpha, overlay, alpha, 0)

        return face

    def _apply_kissing_mouth(self, face, face_info, intensity, side):
        """Apply kissing mouth animation"""
        face = face.copy()
        mouth_center = face_info['mouth_center']
        landmarks = face_info['landmarks']

        # Get mouth landmarks (MediaPipe mouth indices: 61-84 outer, 78-96 inner)
        mouth_outer = landmarks[61:84]
        mouth_inner = landmarks[78:96]

        h, w = face.shape[:2]
        x, y = mouth_center

        # Slight lip puckering and opening
        mouth_radius = 25
        x_min = max(0, x - mouth_radius)
        y_min = max(0, y - mouth_radius // 2)
        x_max = min(w, x + mouth_radius)
        y_max = min(h, y + mouth_radius)

        # Create slight mouth opening for kissing
        if intensity > 0:
            mouth_region = face[y_min:y_max, x_min:x_max].copy()
            if mouth_region.size > 0:
                # Slight darkening and opening effect
                mouth_opening = int(3 * intensity)

                # Draw slightly opened mouth
                overlay = face.copy()
                cv2.ellipse(overlay,
                           (x, y + mouth_opening // 2),
                           (mouth_radius - 5, mouth_opening),
                           0, 0, 360,
                           (80, 60, 60),  # Slightly darker
                           -1)

                alpha = 0.3 * intensity
                face = cv2.addWeighted(face, 1 - alpha, overlay, alpha, 0)

        return face

    def generate_video(self, frames, output_path, fps=30):
        """Generate video from frames"""
        if not frames:
            raise ValueError("No frames to write")

        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        for frame in frames:
            # Convert RGB to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)

        out.release()
        print(f"Video saved to {output_path}")


def main():
    # Initialize simulator
    simulator = KissingSimulator()

    # Load images
    left_image_path = "self/IMG_5355.PNG"
    right_image_path = "pics/IMG_1895.JPG"

    print("Loading images...")
    image1_rgb, image1_bgr = simulator.load_image(left_image_path)
    image2_rgb, image2_bgr = simulator.load_image(right_image_path)

    print("Detecting faces...")
    face_info1 = simulator.detect_face(image1_rgb)
    face_info2 = simulator.detect_face(image2_rgb)

    print("Normalizing face sizes...")
    image1_norm, face_info1_norm, image2_norm, face_info2_norm = simulator.normalize_face_size(
        image1_rgb, face_info1, image2_rgb, face_info2
    )

    print("Creating kissing animation (this may take a while)...")
    frames = simulator.create_kissing_animation(
        image1_norm, face_info1_norm,
        image2_norm, face_info2_norm,
        duration=10,
        fps=30
    )

    print("Generating video...")
    output_path = "kissing_simulation.mp4"
    simulator.generate_video(frames, output_path, fps=30)

    print("Done!")


if __name__ == "__main__":
    main()

