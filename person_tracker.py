#!/usr/bin/env python3
"""
Stable Person Tracker
Maintains consistent person IDs across frames to prevent identification glitches
"""

import numpy as np
import time
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class PersonTracker:
    """Maintains stable tracking of persons across frames"""
    
    def __init__(self, position_threshold: float = 2.0, time_threshold: float = 5.0):
        self.tracked_persons = {}  # id -> person_data
        self.next_id = 1000  # Start with consistent base ID
        self.position_threshold = position_threshold  # meters
        self.time_threshold = time_threshold  # seconds
        self.last_cleanup = time.time()
        
    
    def _calculate_movement_confidence(self, track_id: str, detection: Dict) -> float:
        """Calculate confidence based on movement consistency"""
        track_data = self.tracked_persons.get(track_id)
        if not track_data:
            return 0.5
        
        # Check position history
        history = track_data.get('position_history', [])
        if len(history) > 1:
            # Calculate movement velocity
            recent_positions = history[-3:] + [detection['position']]
            velocities = []
            
            for i in range(1, len(recent_positions)):
                pos1 = np.array(recent_positions[i-1])
                pos2 = np.array(recent_positions[i])
                velocity = np.linalg.norm(pos2 - pos1)
                velocities.append(velocity)
            
            # Consistent movement increases confidence
            if velocities:
                velocity_consistency = 1.0 - np.std(velocities) / (np.mean(velocities) + 0.1)
                return min(1.0, max(0.3, velocity_consistency))
        
        return 0.7  # Default confidence
    
    def _calculate_tracking_confidence(self, track_id: str) -> float:
        """Calculate overall tracking confidence for a person"""
        track_data = self.tracked_persons.get(track_id)
        if not track_data:
            return 0.0
        
        current_time = time.time()
        track_age = current_time - track_data['first_seen']
        
        # Confidence increases with track stability
        age_confidence = min(1.0, track_age / 10.0)  # Full confidence after 10 seconds
        
        # Signal strength consistency
        signal_strength = track_data.get('signal_strength', -50)
        signal_confidence = max(0.3, min(1.0, (signal_strength + 80) / 30))  # -80 to -50 dBm range
        
        # Recent detection confidence
        recent_confidence = track_data.get('confidence', 0) / 100.0
        
        return (age_confidence * 0.4 + signal_confidence * 0.3 + recent_confidence * 0.3)
    
    def _cleanup_old_tracks(self, current_time: float):
        """Remove tracks that haven't been updated recently"""
        to_remove = []
        
        for track_id, track_data in self.tracked_persons.items():
            time_since_update = current_time - track_data['last_seen']
            
            if time_since_update > self.time_threshold:
                to_remove.append(track_id)
                logger.info(f"🗑️ Removing stale track {track_id} (not seen for {time_since_update:.1f}s)")
        
        for track_id in to_remove:
            del self.tracked_persons[track_id]
    
    def get_active_tracks(self) -> List[Dict]:
        """Get all currently active person tracks"""
        current_time = time.time()
        active_tracks = []
        
        for track_id, track_data in self.tracked_persons.items():
            time_since_update = current_time - track_data['last_seen']
            
            if time_since_update <= self.time_threshold:
                track_info = track_data.copy()
                track_info['id'] = track_id
                track_info['time_since_update'] = time_since_update
                active_tracks.append(track_info)
        
        return active_tracks
    
    def get_track_count(self) -> int:
        """Get number of active tracks"""
        return len(self.tracked_persons)
    
    def get_status(self) -> Dict:
        """Get tracker status information"""
        current_time = time.time()
        active_count = 0
        
        for track_data in self.tracked_persons.values():
            time_since_update = current_time - track_data['last_seen']
            if time_since_update <= self.time_threshold:
                active_count += 1
        
        return {
            'total_tracks': len(self.tracked_persons),
            'active_tracks': active_count,
            'next_id': self.next_id,
            'position_threshold': self.position_threshold,
            'time_threshold': self.time_threshold
        }
    
    def force_single_person_mode(self, enable: bool = True):
        """Force single person tracking mode to prevent multiple detections"""
        if enable:
            self.max_tracks = 1
            # Remove extra tracks if they exist
            if len(self.tracked_persons) > 1:
                # Keep the most recently updated track
                most_recent = max(self.tracked_persons.items(), 
                                key=lambda x: x[1]['last_seen'])
                
                # Remove all others
                to_remove = [tid for tid in self.tracked_persons.keys() 
                           if tid != most_recent[0]]
                
                for tid in to_remove:
                    del self.tracked_persons[tid]
                    logger.info(f"🗑️ Removed track {tid} for single person mode")
        else:
            self.max_tracks = 5  # Allow multiple persons
            
    def update_tracks(self, detected_persons: List[Dict]) -> List[Dict]:
        """Update person tracks with new detections, maintaining stable IDs"""
        current_time = time.time()
        
        # Clean up old tracks periodically
        if current_time - self.last_cleanup > 10.0:
            self._cleanup_old_tracks(current_time)
            self.last_cleanup = current_time
        
        # If no detections, return empty
        if not detected_persons:
            return []
        
        tracked_detections = []
        
        # Enforce single person mode if enabled
        if hasattr(self, 'max_tracks') and self.max_tracks == 1:
            detected_persons = detected_persons[:1]  # Only process first detection
        
        for detection in detected_persons:
            detection_pos = np.array(detection['position'])
            matched_id = None
            min_distance = float('inf')
            
            # Try to match with existing tracks
            for track_id, track_data in self.tracked_persons.items():
                track_pos = np.array(track_data['position'])
                distance = np.linalg.norm(detection_pos - track_pos)
                
                # Check if this detection matches an existing track
                if distance < self.position_threshold and distance < min_distance:
                    min_distance = distance
                    matched_id = track_id
            
            # Update existing track or create new one
            if matched_id is not None:
                # Update existing track
                self.tracked_persons[matched_id].update({
                    'position': detection['position'],
                    'confidence': detection['confidence'],
                    'signal_strength': detection.get('signal_strength', -50),
                    'last_seen': current_time,
                    'detection_method': detection.get('detection_method', 'real_csi'),
                    'movement_confidence': self._calculate_movement_confidence(matched_id, detection)
                })
                
                # Create output detection with stable ID
                stable_detection = detection.copy()
                stable_detection['id'] = matched_id
                stable_detection['tracking_confidence'] = self._calculate_tracking_confidence(matched_id)
                tracked_detections.append(stable_detection)
                
                logger.debug(f"👥 Updated track {matched_id} at position {detection['position']}")
                
            else:
                # Create new track only if we have high confidence and under limit
                if (detection.get('confidence', 0) > 65.0 and 
                    (not hasattr(self, 'max_tracks') or len(self.tracked_persons) < self.max_tracks)):
                    
                    new_id = self.next_id
                    self.next_id += 1
                    
                    self.tracked_persons[new_id] = {
                        'position': detection['position'],
                        'confidence': detection['confidence'],
                        'signal_strength': detection.get('signal_strength', -50),
                        'first_seen': current_time,
                        'last_seen': current_time,
                        'detection_method': detection.get('detection_method', 'real_csi'),
                        'position_history': [detection['position']],
                        'confidence_history': [detection['confidence']]
                    }
                    
                    # Create output detection with new stable ID
                    stable_detection = detection.copy()
                    stable_detection['id'] = new_id
                    stable_detection['tracking_confidence'] = 0.8  # New track confidence
                    tracked_detections.append(stable_detection)
                    
                    logger.info(f"👤 New person track {new_id} created at position {detection['position']}")
        
        return tracked_detections