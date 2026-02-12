# ml_engine.py

import cv2
import numpy as np
from ultralytics import YOLO
import mediapipe as mp
from dataclasses import dataclass
from typing import List, Tuple, Dict
import math

@dataclass
class GuardMetrics:
    """Store all computed metrics"""
    alertness_score: float
    posture_score: float
    attention_score: float
    position_score: float
    turnout_score: float
    is_present: bool
    behaviors: List[str]
    alerts: List[str]

class GuardMonitoringEngine:
    def __init__(self, 
                 yolo_model_path: str = 'yolov8n.pt',
                 confidence_threshold: float = 0.5):
        """
        Initialize the monitoring engine
        
        Args:
            yolo_model_path: Path to YOLO weights
            confidence_threshold: Minimum confidence for detection
        """
        # Initialize YOLO for person detection
        self.yolo = YOLO(yolo_model_path)
        self.conf_threshold = confidence_threshold
        
        # Initialize MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Define vault zone (you'll set this based on your camera view)
        self.vault_zone = None
        
        # Tracking variables
        self.frame_count = 0
        self.behavior_buffer = []
        
    def detect_guard(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect person (guard) in frame using YOLO
        
        Returns:
            List of detections with bounding boxes
        """
        results = self.yolo(frame, classes=[0], verbose=False)  # class 0 = person
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                conf = float(box.conf[0])
                if conf > self.conf_threshold:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': conf,
                        'class': 'person'
                    })
        
        return detections
    
    def estimate_pose(self, frame: np.ndarray, bbox: List[int]) -> Dict:
        """
        Estimate pose within detected bounding box
        
        Returns:
            Dictionary with keypoints and landmarks
        """
        x1, y1, x2, y2 = bbox
        
        # Crop to person region
        person_roi = frame[y1:y2, x1:x2]
        
        # Convert to RGB for MediaPipe
        rgb_roi = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.pose.process(rgb_roi)
        
        keypoints = {}
        if results.pose_landmarks:
            # Convert normalized coordinates to frame coordinates
            h, w = person_roi.shape[:2]
            for idx, landmark in enumerate(results.pose_landmarks.landmark):
                keypoints[idx] = {
                    'x': int(landmark.x * w) + x1,
                    'y': int(landmark.y * h) + y1,
                    'z': landmark.z,
                    'visibility': landmark.visibility
                }
        
        return {
            'keypoints': keypoints,
            'landmarks': results.pose_landmarks
        }
    
    def calculate_angle(self, p1: Dict, p2: Dict, p3: Dict) -> float:
        """
        Calculate angle between three points (in degrees)
        Used for posture analysis
        """
        a = np.array([p1['x'], p1['y']])
        b = np.array([p2['x'], p2['y']])
        c = np.array([p3['x'], p3['y']])
        
        ba = a - b
        bc = c - b
        
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
        
        return np.degrees(angle)
    
    def analyze_posture(self, keypoints: Dict) -> Tuple[float, List[str]]:
        """
        Analyze body posture from keypoints
        
        Returns:
            (posture_score, behaviors_detected)
        """
        if not keypoints or len(keypoints) < 11:
            return 0.0, ["keypoints_not_detected"]
        
        score = 100.0
        behaviors = []
        
        # MediaPipe landmark indices
        # 0: nose, 11: left_shoulder, 12: right_shoulder
        # 23: left_hip, 24: right_hip, 15: left_wrist, 16: right_wrist
        
        try:
            # 1. Check if standing (hip-to-shoulder vertical distance)
            left_shoulder = keypoints.get(11)
            left_hip = keypoints.get(23)
            
            if left_shoulder and left_hip:
                vertical_distance = abs(left_shoulder['y'] - left_hip['y'])
                
                # If distance is too small, person might be sitting/slouching
                if vertical_distance < 100:  # Adjust threshold based on your camera
                    score -= 30
                    behaviors.append("sitting_or_slouching")
            
            # 2. Check spine alignment (shoulder-hip angle)
            if left_shoulder and left_hip and keypoints.get(12) and keypoints.get(24):
                right_shoulder = keypoints[12]
                right_hip = keypoints[24]
                
                # Calculate shoulder line angle
                shoulder_angle = math.atan2(
                    right_shoulder['y'] - left_shoulder['y'],
                    right_shoulder['x'] - left_shoulder['x']
                )
                
                # Check if shoulders are level (good posture)
                if abs(math.degrees(shoulder_angle)) > 15:
                    score -= 15
                    behaviors.append("poor_shoulder_alignment")
            
            # 3. Check head position (forward head posture)
            nose = keypoints.get(0)
            if nose and left_shoulder:
                head_forward_distance = nose['x'] - left_shoulder['x']
                
                # If head is too far forward
                if abs(head_forward_distance) > 50:  # Adjust threshold
                    score -= 20
                    behaviors.append("head_forward_posture")
            
            # 4. Check arm positions (hands in pockets, crossed arms)
            left_wrist = keypoints.get(15)
            right_wrist = keypoints.get(16)
            
            if left_wrist and right_wrist and left_hip:
                # If both wrists are near hips (potential hands in pockets)
                if (abs(left_wrist['y'] - left_hip['y']) < 50 and 
                    abs(right_wrist['y'] - left_hip['y']) < 50):
                    score -= 15
                    behaviors.append("hands_in_pockets")
            
            # 5. Overall stability check
            if all(kp in keypoints for kp in [11, 12, 23, 24]):
                # Check if person is stable/not moving excessively
                # This would require tracking across frames (implement in process_frame)
                pass
            
        except Exception as e:
            print(f"Error in posture analysis: {e}")
            score = 50.0
            behaviors.append("analysis_error")
        
        return max(0.0, min(100.0, score)), behaviors
    
    def analyze_attention(self, keypoints: Dict, frame_shape: Tuple) -> Tuple[float, List[str]]:
        """
        Analyze attention/alertness from head orientation and gaze
        
        Returns:
            (attention_score, behaviors_detected)
        """
        if not keypoints or len(keypoints) < 5:
            return 0.0, ["keypoints_not_detected"]
        
        score = 100.0
        behaviors = []
        
        try:
            # Get face landmarks
            nose = keypoints.get(0)
            left_eye = keypoints.get(2)
            right_eye = keypoints.get(5)
            left_ear = keypoints.get(7)
            right_ear = keypoints.get(8)
            
            if not all([nose, left_eye, right_eye]):
                return 50.0, ["face_not_visible"]
            
            # 1. Check head orientation (looking away?)
            # Calculate head yaw (left-right rotation)
            if left_ear and right_ear:
                ear_distance = abs(left_ear['x'] - right_ear['x'])
                eye_distance = abs(left_eye['x'] - right_eye['x'])
                
                # If one ear is much closer than the other, head is turned
                if ear_distance > eye_distance * 2:
                    score -= 30
                    behaviors.append("head_turned_away")
            
            # 2. Check if looking down (phone usage indicator)
            if nose and left_eye:
                nose_eye_vertical = nose['y'] - left_eye['y']
                
                # If nose is significantly below eyes, looking down
                if nose_eye_vertical > 30:  # Adjust threshold
                    score -= 40
                    behaviors.append("looking_down_phone")
            
            # 3. Check head tilt (drowsiness indicator)
            if left_eye and right_eye:
                eye_angle = math.atan2(
                    right_eye['y'] - left_eye['y'],
                    right_eye['x'] - left_eye['x']
                )
                
                # If head is tilted significantly
                if abs(math.degrees(eye_angle)) > 20:
                    score -= 25
                    behaviors.append("head_tilted_drowsy")
            
            # 4. Check visibility scores (if face is partially occluded)
            avg_visibility = np.mean([
                keypoints[i]['visibility'] 
                for i in [0, 2, 5] if i in keypoints
            ])
            
            if avg_visibility < 0.5:
                score -= 20
                behaviors.append("face_partially_hidden")
            
        except Exception as e:
            print(f"Error in attention analysis: {e}")
            score = 50.0
            behaviors.append("analysis_error")
        
        return max(0.0, min(100.0, score)), behaviors
    
    def check_position(self, bbox: List[int], frame_shape: Tuple) -> Tuple[float, bool]:
        """
        Check if guard is in correct position
        
        Returns:
            (position_score, is_in_zone)
        """
        if self.vault_zone is None:
            # Default: center third of the frame
            h, w = frame_shape[:2]
            self.vault_zone = {
                'x1': w // 3,
                'y1': 0,
                'x2': 2 * w // 3,
                'y2': h
            }
        
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        # Check if center is in vault zone
        in_zone = (
            self.vault_zone['x1'] <= center_x <= self.vault_zone['x2'] and
            self.vault_zone['y1'] <= center_y <= self.vault_zone['y2']
        )
        
        score = 100.0 if in_zone else 30.0
        
        return score, in_zone
    
    def analyze_turnout(self, frame: np.ndarray, bbox: List[int]) -> float:
        """
        Analyze uniform/appearance (basic implementation)
        More sophisticated version would use classification model
        
        Returns:
            turnout_score
        """
        # Placeholder - in production, you'd train a classifier for:
        # - Proper uniform color
        # - Complete uniform (shirt, pants, shoes)
        # - Badge/ID visibility
        
        # For now, return a default score
        # You can enhance this by checking dominant colors in the bbox region
        
        x1, y1, x2, y2 = bbox
        person_roi = frame[y1:y2, x1:x2]
        
        # Simple check: calculate color distribution
        # Guards typically wear dark uniforms
        hsv = cv2.cvtColor(person_roi, cv2.COLOR_BGR2HSV)
        
        # Check for dark colors (uniform-like)
        lower_dark = np.array([0, 0, 0])
        upper_dark = np.array([180, 255, 100])
        mask = cv2.inRange(hsv, lower_dark, upper_dark)
        
        dark_ratio = np.sum(mask > 0) / mask.size
        
        # Score based on dark clothing ratio
        score = min(100.0, dark_ratio * 150)  # Adjust multiplier
        
        return score
    
    def calculate_overall_alertness(self, 
                                    posture_score: float,
                                    attention_score: float,
                                    position_score: float,
                                    turnout_score: float) -> float:
        """
        Calculate weighted overall alertness score
        
        Weights can be adjusted based on priority
        """
        weights = {
            'posture': 0.25,
            'attention': 0.35,  # Most important
            'position': 0.30,   # Critical during operations
            'turnout': 0.10
        }
        
        overall = (
            posture_score * weights['posture'] +
            attention_score * weights['attention'] +
            position_score * weights['position'] +
            turnout_score * weights['turnout']
        )
        
        return round(overall, 2)
    
    def generate_alerts(self, metrics: GuardMetrics) -> List[str]:
        """
        Generate alerts based on metrics
        
        Returns:
            List of alert messages
        """
        alerts = []
        
        if not metrics.is_present:
            alerts.append("CRITICAL: Guard not detected in frame!")
            return alerts
        
        if metrics.alertness_score < 50:
            alerts.append("CRITICAL: Very low alertness detected!")
        elif metrics.alertness_score < 70:
            alerts.append("WARNING: Low alertness level")
        
        if metrics.posture_score < 60:
            alerts.append("WARNING: Poor posture detected")
        
        if metrics.attention_score < 60:
            alerts.append("WARNING: Guard appears inattentive")
        
        if "looking_down_phone" in metrics.behaviors:
            alerts.append("ALERT: Possible phone usage detected")
        
        if "sitting_or_slouching" in metrics.behaviors:
            alerts.append("ALERT: Guard not standing properly")
        
        if metrics.position_score < 80:
            alerts.append("WARNING: Guard not in designated position")
        
        return alerts
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, GuardMetrics]:
        """
        Main processing pipeline for each frame
        
        Returns:
            (annotated_frame, metrics)
        """
        self.frame_count += 1
        annotated_frame = frame.copy()
        
        # 1. Detect guard
        detections = self.detect_guard(frame)
        
        if not detections:
            # No guard detected
            metrics = GuardMetrics(
                alertness_score=0.0,
                posture_score=0.0,
                attention_score=0.0,
                position_score=0.0,
                turnout_score=0.0,
                is_present=False,
                behaviors=["guard_not_detected"],
                alerts=["CRITICAL: Guard not detected in frame!"]
            )
            
            # Draw warning on frame
            cv2.putText(annotated_frame, "NO GUARD DETECTED!", 
                       (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 0, 255), 2)
            
            return annotated_frame, metrics
        
        # Use first detection (highest confidence)
        detection = detections[0]
        bbox = detection['bbox']
        
        # 2. Draw bounding box
        x1, y1, x2, y2 = bbox
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Guard {detection['confidence']:.2f}", 
                   (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (0, 255, 0), 2)
        
        # 3. Estimate pose
        pose_data = self.estimate_pose(frame, bbox)
        keypoints = pose_data['keypoints']
        
        # 4. Draw skeleton
        if keypoints:
            self.draw_skeleton(annotated_frame, keypoints)
        
        # 5. Analyze metrics
        posture_score, posture_behaviors = self.analyze_posture(keypoints)
        attention_score, attention_behaviors = self.analyze_attention(
            keypoints, frame.shape
        )
        position_score, in_zone = self.check_position(bbox, frame.shape)
        turnout_score = self.analyze_turnout(frame, bbox)
        
        all_behaviors = posture_behaviors + attention_behaviors
        
        # 6. Calculate overall alertness
        alertness = self.calculate_overall_alertness(
            posture_score, attention_score, position_score, turnout_score
        )
        
        # 7. Create metrics object
        metrics = GuardMetrics(
            alertness_score=alertness,
            posture_score=posture_score,
            attention_score=attention_score,
            position_score=position_score,
            turnout_score=turnout_score,
            is_present=True,
            behaviors=all_behaviors,
            alerts=[]
        )
        
        # 8. Generate alerts
        metrics.alerts = self.generate_alerts(metrics)
        
        # 9. Draw metrics overlay
        self.draw_metrics_overlay(annotated_frame, metrics)
        
        return annotated_frame, metrics
    
    def draw_skeleton(self, frame: np.ndarray, keypoints: Dict):
        """Draw pose skeleton on frame"""
        # MediaPipe pose connections
        connections = [
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # Arms
            (11, 23), (12, 24), (23, 24),  # Torso
            (23, 25), (25, 27), (24, 26), (26, 28),  # Legs
            (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8)  # Face
        ]
        
        # Draw connections
        for start_idx, end_idx in connections:
            if start_idx in keypoints and end_idx in keypoints:
                start = keypoints[start_idx]
                end = keypoints[end_idx]
                
                if start['visibility'] > 0.5 and end['visibility'] > 0.5:
                    cv2.line(frame, 
                            (start['x'], start['y']), 
                            (end['x'], end['y']), 
                            (255, 0, 255), 2)
        
        # Draw keypoints
        for kp in keypoints.values():
            if kp['visibility'] > 0.5:
                cv2.circle(frame, (kp['x'], kp['y']), 5, (0, 255, 255), -1)
    
    def draw_metrics_overlay(self, frame: np.ndarray, metrics: GuardMetrics):
        """Draw metrics overlay on frame"""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (w - 300, 10), (w - 10, 250), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw metrics
        y_offset = 40
        
        # Alertness with color coding
        color = (0, 255, 0) if metrics.alertness_score >= 70 else \
                (0, 255, 255) if metrics.alertness_score >= 50 else (0, 0, 255)
        
        cv2.putText(frame, f"ALERTNESS: {metrics.alertness_score:.1f}%", 
                   (w - 290, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, color, 2)
        
        y_offset += 30
        cv2.putText(frame, f"Posture: {metrics.posture_score:.1f}%", 
                   (w - 290, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (255, 255, 255), 1)
        
        y_offset += 25
        cv2.putText(frame, f"Attention: {metrics.attention_score:.1f}%", 
                   (w - 290, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (255, 255, 255), 1)
        
        y_offset += 25
        cv2.putText(frame, f"Position: {metrics.position_score:.1f}%", 
                   (w - 290, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (255, 255, 255), 1)
        
        y_offset += 25
        cv2.putText(frame, f"Turnout: {metrics.turnout_score:.1f}%", 
                   (w - 290, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (255, 255, 255), 1)
        
        # Draw alerts
        y_offset += 40
        if metrics.alerts:
            cv2.putText(frame, "ALERTS:", 
                       (w - 290, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 0, 255), 2)
            y_offset += 20
            
            for alert in metrics.alerts[:3]:  # Show max 3 alerts
                # Truncate long alerts
                alert_text = alert[:35] + "..." if len(alert) > 35 else alert
                cv2.putText(frame, alert_text, 
                           (w - 290, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.4, (0, 0, 255), 1)
                y_offset += 20
    
    def set_vault_zone(self, x1: int, y1: int, x2: int, y2: int):
        """Set the designated vault zone coordinates"""
        self.vault_zone = {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
    
    def cleanup(self):
        """Cleanup resources"""
        self.pose.close()
        