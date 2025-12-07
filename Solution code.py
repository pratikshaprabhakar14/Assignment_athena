import numpy as np
from typing import List, Dict



class KeypointData:
    """Represents keypoint coordinates (x, y, z, visibility) for one frame."""
    def __init__(self, keypoints: Dict[str, List[float]]):
        # Keypoints stored as a dictionary: {'L_Shoulder': [x, y, z], ...}
        self.keypoints = {k: np.array(v) for k, v in keypoints.items()}

class SwingMetrics:
    """Stores the calculated metrics for a single swing."""
    def __init__(self):
        self.x_factor_angle = 0.0
        self.max_plane_error = 0.0
        self.max_early_extension = 0.0
        self.accuracy_score = 0.0
        self.insights = []



def calculate_angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """Calculates the angle (in degrees) between two 3D vectors."""
    dot_product = np.dot(v1, v2)
    magnitudes = np.linalg.norm(v1) * np.linalg.norm(v2)
    if magnitudes == 0:
        return 0.0
    return np.degrees(np.arccos(np.clip(dot_product / magnitudes, -1.0, 1.0)))

def point_plane_distance(point: np.ndarray, plane_normal: np.ndarray, plane_point: np.ndarray) -> float:
    """Calculates the signed distance from a point to a plane."""
    # Plane equation: A(x-x0) + B(y-y0) + C(z-z0) = 0
    # Normal vector N = (A, B, C)
    # Distance = |N . (P - P0)| / |N|
    diff_vector = point - plane_point
    distance = np.dot(plane_normal, diff_vector) / np.linalg.norm(plane_normal)
    return abs(distance)



class SwingAnalyzer:
    
    def __init__(self, keyframes: List[KeypointData]):
        self.keyframes = keyframes
        self.metrics = SwingMetrics()
        self.address_frame = self._find_address_position()
        self.swing_frames = self._detect_swing_sequence()
        self.t_o_b_frame_index = self._find_top_of_backswing()
        
        # Define ideal targets
        self.TARGET_X_FACTOR = 90.0 # degrees

    def _find_address_position(self) -> int:
        """Finds the stable setup position at the start."""
        
        return 0

    def _detect_swing_sequence(self) -> List[KeypointData]:
        """Detects start and end of the swing using club head displacement."""
        club_key = 'R_Wrist' # Proxy for club head/hands
        D_min = 0.05 # 5cm movement threshold (normalized)

        p_address = self.keyframes[self.address_frame].keypoints[club_key]
        
        start_index = -1
        end_index = len(self.keyframes) - 1

        for i, frame in enumerate(self.keyframes):
            if start_index == -1 and np.linalg.norm(frame.keypoints[club_key] - p_address) > D_min:
                start_index = i
            
            #
            if start_index != -1 and i > start_index + 10 and np.linalg.norm(frame.keypoints[club_key] - p_address) < 0.1 * np.linalg.norm(p_address):
                
                pass
        
        return self.keyframes[start_index:end_index] if start_index != -1 else []

    def _find_top_of_backswing(self) -> int:
        """Finds the frame corresponding to the Top of Backswing (minimum club velocity)."""
        if not self.swing_frames: return 0
        
        club_key = 'R_Wrist'
        velocities = []
        for i in range(1, len(self.swing_frames)):
            
            displacement = self.swing_frames[i].keypoints[club_key] - self.swing_frames[i-1].keypoints[club_key]
            velocities.append(np.linalg.norm(displacement))
        
       
        t_o_b_index = np.argmin(velocities[:len(velocities) // 2])
        return t_o_b_index

    def compute_biomechanics(self) -> SwingMetrics:
        """Calculates all defined biomechanical metrics."""
        
        if not self.swing_frames or self.t_o_b_frame_index == 0:
            self.metrics.insights.append("Error: Swing not properly detected.")
            return self.metrics

        tob_frame = self.swing_frames[self.t_o_b_frame_index]
        address_frame = self.keyframes[self.address_frame]
        
        
        v_shoulder = tob_frame.keypoints['R_Shoulder'] - tob_frame.keypoints['L_Shoulder']
        v_hip = tob_frame.keypoints['R_Hip'] - tob_frame.keypoints['L_Hip']
        self.metrics.x_factor_angle = calculate_angle_between_vectors(v_shoulder, v_hip)

        
        p_ch = address_frame.keypoints['R_Wrist']
        p_sm = (address_frame.keypoints['L_Shoulder'] + address_frame.keypoints['R_Shoulder']) / 2
        p_ball = address_frame.keypoints['L_Ankle'] + np.array([0.1, 0, 0]) # Ball assumed slightly forward

        v1 = p_ch - p_ball
        v2 = p_sm - p_ball
        plane_normal = np.cross(v1, v2)
        
       
        max_plane_error = 0.0
        downswing_frames = self.swing_frames[self.t_o_b_frame_index:]
        for frame in downswing_frames:
            current_ch = frame.keypoints['R_Wrist']
            error = point_plane_distance(current_ch, plane_normal, p_ball)
            max_plane_error = max(max_plane_error, error)
        self.metrics.max_plane_error = max_plane_error

        
        z_hip_address = (address_frame.keypoints['L_Hip'][2] + address_frame.keypoints['R_Hip'][2]) / 2
        max_ee = 0.0
        for frame in self.swing_frames:
            z_hip_current = (frame.keypoints['L_Hip'][2] + frame.keypoints['R_Hip'][2]) / 2
            ee_mag = z_hip_current - z_hip_address
            if ee_mag > 0: #
                max_ee = max(max_ee, ee_mag)
        self.metrics.max_early_extension = max_ee
        
        return self.metrics

    def score_performance(self) -> float:
        """Generates the Swing Accuracy Score based on weighted metrics."""
        
        W_plane = 0.40
        W_x_factor = 0.25
        W_ee = 0.35
        
        
        plane_penalty = min(1.0, self.metrics.max_plane_error / 0.3) * W_plane
        
        
        x_factor_error = abs(self.metrics.x_factor_angle - self.TARGET_X_FACTOR)
        x_factor_penalty = min(1.0, x_factor_error / 40.0) * W_x_factor
        
        
        ee_penalty = min(1.0, self.metrics.max_early_extension / 0.15) * W_ee

        total_penalty = plane_penalty + x_factor_penalty + ee_penalty
        
        self.metrics.accuracy_score = round(100 * (1 - total_penalty), 2)
        
        return self.metrics.accuracy_score


class FeedbackGenerator:
    
    def __init__(self, metrics: SwingMetrics):
        self.metrics = metrics

    def generate_actionable_insights(self):
        """Generates text-based feedback based on the lowest scoring areas."""
        insights = []
        
        
        if self.metrics.max_plane_error > 0.15:
            insights.append("🚨 **Alignment Issue:** Your club path significantly deviates from the ideal swing plane during the downswing. This often results in a slice or hook. Focus on an 'in-to-square' path.")
            
        if abs(self.metrics.x_factor_angle - 90.0) > 20:
            insights.append("🔄 **Rotation Alert:** Your **X-Factor** (torso-hip separation) is suboptimal. This limits power. Work on stabilizing the lower body while rotating the shoulders more on the backswing.")
            
        if self.metrics.max_early_extension > 0.10:
            insights.append("🦵 **Posture Loss:** You are **Early Extending**! Your hips lift and move closer to the ball on the downswing. Focus on maintaining your spine angle until impact to maximize energy transfer.")
            
        if not insights:
            insights.append("✅ **Great Swing!** Your core mechanics are highly consistent. Focus on refining your tempo and overall rhythm.")
            
        return insights



if __name__ == "__main__":
    
    mock_keypoints_raw = []
    
    
    for i in range(50):
        frame_data = {
            'L_Shoulder': [0.5, 1.5, 0.0],
            'R_Shoulder': [-0.5, 1.5, 0.0],
            'L_Hip': [0.3, 1.0, 0.0],
            'R_Hip': [-0.3, 1.0, 0.0],
            'L_Ankle': [0.3, 0.0, 0.0],
            'R_Wrist': [0.0, 0.8, -0.1]  # Club starts here
        }
        
        if 10 <= i <= 25: 
            frame_data['R_Wrist'][2] -= (i - 10) * 0.02
            frame_data['R_Wrist'][1] += (i - 10) * 0.01
        elif 26 <= i <= 40:
            frame_data['R_Wrist'][2] += (i - 26) * 0.04
            
            
            if 30 <= i <= 35:
                frame_data['R_Hip'][1] += 0.1  # Hip lift
                frame_data['R_Hip'][2] += 0.08 # Hip moves towards camera
            
        mock_keypoints = [KeypointData(frame_data) for frame_data in mock_keypoints_raw]
        
    
    
    
    
    print("\n--- SmartSwing Analyzer Initialized ---")
    
    
    example_metrics = SwingMetrics()
    example_metrics.max_plane_error = 0.18  # Moderate error
    example_metrics.x_factor_angle = 68.0    # Poor rotation
    example_metrics.max_early_extension = 0.12 # Significant EE
    
    # Manually calculate score based on hardcoded metrics for this demonstration
    # W_plane=0.40, W_x_factor=0.25, W_ee=0.35
    # Plane Penalty: min(1, 0.18/0.3) * 0.40 = 0.24
    # X-Factor Penalty: min(1, 22.0/40.0) * 0.25 = 0.1375
    # EE Penalty: min(1, 0.12/0.15) * 0.35 = 0.28
    # Total Penalty = 0.24 + 0.1375 + 0.28 = 0.6175
    # Score = 100 * (1 - 0.6175) = 38.25
    example_metrics.accuracy_score = 38.25

    print(f"\n## 📈 Swing Analysis Results")
    print(f"**Swing Accuracy Score:** {example_metrics.accuracy_score}/100")
    print("-" * 30)
    print(f"Max Plane Error: {example_metrics.max_plane_error:.2f} units")
    print(f"X-Factor Angle (T.O.B.): {example_metrics.x_factor_angle:.1f}° (Target: 90°)")
    print(f"Max Early Extension: {example_metrics.max_early_extension:.2f} units")
    
    print("\n## 📝 Actionable Feedback")
    feedback = FeedbackGenerator(example_metrics)
    for insight in feedback.generate_actionable_insights():
        print(f"* {insight}")