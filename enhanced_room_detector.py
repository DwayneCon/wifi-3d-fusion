#!/usr/bin/env python3

import json
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from collections import defaultdict, deque
from datetime import datetime
import logging
import time
import math
import os
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, asdict
from scipy.spatial import ConvexHull

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class PersonTrack:
    id: int
    position: List[float]
    confidence: float
    timestamp: float
    signal_strength: float
    room_assignment: Optional[str] = None

@dataclass
class CSIData:
    timestamp: float
    network_ssid: str
    rssi: int
    snr: int
    channel: int
    movement_detected: bool
    movement_strength: float

@dataclass
class RoomSignature:
    room_id: str
    center: List[float]
    vertices: List[List[float]]
    area: float
    signal_characteristics: Dict
    confidence: float
    person_tracks: List[PersonTrack]
    
class EnhancedRoomDetector:
    def __init__(self):
        self.room_database = {}
        self.person_history = defaultdict(deque)
        self.signal_history = defaultdict(deque)
        self.csi_history = deque(maxlen=1000)
        self.detection_threshold = 0.7
        self.max_history_length = 500
        
    def load_live_data(self) -> Tuple[List[PersonTrack], List[CSIData], Dict]:
        """Load live data from multiple sources."""
        persons = []
        csi_data = []
        house_layout = {}
        
        # Load person detection data
        if os.path.exists('data.json'):
            try:
                with open('data.json', 'r') as f:
                    data = json.load(f)
                    
                # Extract person tracks
                if 'persons' in data and data['persons']:
                    for person in data['persons']:
                        persons.append(PersonTrack(
                            id=person['id'],
                            position=person['position'],
                            confidence=person['confidence'],
                            timestamp=person['timestamp'],
                            signal_strength=person.get('signal_strength', -50)
                        ))
                
                # Extract CSI data
                if 'csi_data' in data and data['csi_data']:
                    for csi in data['csi_data']:
                        csi_data.append(CSIData(
                            timestamp=csi['timestamp'],
                            network_ssid=csi['network_ssid'],
                            rssi=csi['rssi'],
                            snr=csi['snr'],
                            channel=csi['channel'],
                            movement_detected=csi['movement_detected'],
                            movement_strength=csi['movement_strength']
                        ))
            except Exception as e:
                logger.warning(f"Error loading data.json: {e}")
        
        # Load existing room layout
        if os.path.exists('house_layout_calibrated.json'):
            try:
                with open('house_layout_calibrated.json', 'r') as f:
                    house_layout = json.load(f)
            except Exception as e:
                logger.warning(f"Error loading house_layout_calibrated.json: {e}")
                
        return persons, csi_data, house_layout
    
    def analyze_room_occupancy(self, persons: List[PersonTrack], rooms: List[Dict]) -> Dict[str, List[PersonTrack]]:
        """Assign persons to rooms based on position and signal characteristics."""
        room_assignments = defaultdict(list)
        
        for person in persons:
            best_room = None
            min_distance = float('inf')
            
            for room in rooms:
                room_center = room.get('center', [0, 0])
                room_vertices = room.get('vertices', [])
                
                # Calculate distance to room center
                person_pos_2d = person.position[:2]  # Use x,y coordinates
                distance = math.sqrt(
                    (person_pos_2d[0] - room_center[0])**2 + 
                    (person_pos_2d[1] - room_center[1])**2
                )
                
                # Check if person is within room boundary
                if self._point_in_polygon(person_pos_2d, room_vertices):
                    best_room = room['room_id']
                    min_distance = 0
                    break
                elif distance < min_distance:
                    min_distance = distance
                    best_room = room['room_id']
            
            if best_room and min_distance < 5.0:  # 5 meter max assignment distance
                person.room_assignment = best_room
                room_assignments[best_room].append(person)
        
        return room_assignments
    
    def _point_in_polygon(self, point: List[float], polygon: List[List[float]]) -> bool:
        """Check if point is inside polygon using ray casting algorithm."""
        if len(polygon) < 3:
            return False
            
        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def analyze_signal_patterns(self, csi_data: List[CSIData], room_assignments: Dict[str, List[PersonTrack]]) -> Dict[str, Dict]:
        """Analyze CSI signal patterns for each room."""
        room_patterns = {}
        
        # Group CSI data by time proximity to person detections
        for room_id, persons in room_assignments.items():
            if not persons:
                continue
                
            room_signals = []
            for person in persons:
                # Find CSI data close in time to this person detection
                person_time = person.timestamp
                for csi in csi_data:
                    time_diff = abs(csi.timestamp - person_time)
                    if time_diff < 5.0:  # Within 5 seconds
                        room_signals.append(csi)
            
            if room_signals:
                # Calculate signal characteristics
                rssi_values = [csi.rssi for csi in room_signals]
                movement_strengths = [csi.movement_strength for csi in room_signals]
                
                room_patterns[room_id] = {
                    'avg_rssi': np.mean(rssi_values),
                    'rssi_variance': np.var(rssi_values),
                    'movement_activity': np.mean(movement_strengths),
                    'signal_count': len(room_signals),
                    'occupancy_confidence': min(len(persons) * 0.2, 1.0)
                }
        
        return room_patterns
    
    def enhance_room_boundaries(self, rooms: List[Dict], room_assignments: Dict[str, List[PersonTrack]]) -> List[Dict]:
        """Enhance room boundary detection using person positions."""
        enhanced_rooms = []
        
        for room in rooms:
            room_id = room['room_id']
            enhanced_room = room.copy()
            
            # Get persons in this room
            room_persons = room_assignments.get(room_id, [])
            
            if room_persons:
                # Add person position data to improve boundary estimation
                person_positions = [p.position[:2] for p in room_persons]
                
                # Calculate enhanced center based on person positions
                if len(person_positions) >= 2:
                    positions_array = np.array(person_positions)
                    person_center = np.mean(positions_array, axis=0).tolist()
                    
                    # Weighted average of original center and person-based center
                    original_center = room.get('center', [0, 0])
                    enhanced_center = [
                        0.7 * original_center[0] + 0.3 * person_center[0],
                        0.7 * original_center[1] + 0.3 * person_center[1]
                    ]
                    enhanced_room['center'] = enhanced_center
                    
                # Add occupancy information
                enhanced_room['current_occupancy'] = len(room_persons)
                enhanced_room['occupants'] = [
                    {
                        'person_id': p.id,
                        'position': p.position,
                        'confidence': p.confidence,
                        'signal_strength': p.signal_strength
                    } for p in room_persons
                ]
            else:
                enhanced_room['current_occupancy'] = 0
                enhanced_room['occupants'] = []
            
            enhanced_rooms.append(enhanced_room)
        
        return enhanced_rooms
    
    def detect_new_rooms(self, persons: List[PersonTrack], existing_rooms: List[Dict]) -> List[Dict]:
        """Detect potential new rooms based on person clustering."""
        if len(persons) < 2:
            return []
            
        # Get positions of unassigned persons
        unassigned_persons = []
        for person in persons:
            assigned = False
            for room in existing_rooms:
                if self._point_in_polygon(person.position[:2], room.get('vertices', [])):
                    assigned = True
                    break
            if not assigned:
                unassigned_persons.append(person)
        
        if len(unassigned_persons) < 2:
            return []
        
        # Cluster unassigned persons
        positions = np.array([p.position[:2] for p in unassigned_persons])
        
        # Use DBSCAN for clustering
        clustering = DBSCAN(eps=3.0, min_samples=2).fit(positions)
        labels = clustering.labels_
        
        new_rooms = []
        unique_labels = set(labels) - {-1}  # Remove noise label
        
        for label in unique_labels:
            cluster_positions = positions[labels == label]
            cluster_persons = [unassigned_persons[i] for i in range(len(unassigned_persons)) if labels[i] == label]
            
            if len(cluster_positions) >= 2:
                # Create convex hull for room boundary
                try:
                    hull = ConvexHull(cluster_positions)
                    vertices = cluster_positions[hull.vertices].tolist()
                    center = np.mean(cluster_positions, axis=0).tolist()
                    area = hull.volume  # In 2D, volume is actually area
                    
                    room_id = f"detected_room_{int(time.time())}_{label}"
                    
                    new_room = {
                        'room_id': room_id,
                        'vertices': vertices,
                        'center': center,
                        'area': area,
                        'detection_confidence': min(len(cluster_persons) * 0.3, 1.0),
                        'detection_method': 'person_clustering',
                        'current_occupancy': len(cluster_persons),
                        'occupants': [
                            {
                                'person_id': p.id,
                                'position': p.position,
                                'confidence': p.confidence
                            } for p in cluster_persons
                        ]
                    }
                    new_rooms.append(new_room)
                    
                except Exception as e:
                    logger.warning(f"Could not create convex hull for cluster {label}: {e}")
        
        return new_rooms
    
    def process_enhanced_detection(self) -> Dict:
        """Main processing function for enhanced room detection."""
        logger.info("🏠 Enhanced Room Detection with Live Data Integration")
        
        # Load all live data sources
        persons, csi_data, house_layout = self.load_live_data()
        
        logger.info(f"📡 Loaded {len(persons)} person tracks, {len(csi_data)} CSI measurements")
        
        # Get existing rooms from house layout
        existing_rooms = house_layout.get('rooms', [])
        logger.info(f"🏠 Found {len(existing_rooms)} existing rooms in layout")
        
        # Analyze room occupancy
        room_assignments = self.analyze_room_occupancy(persons, existing_rooms)
        logger.info(f"👥 Assigned persons to {len(room_assignments)} rooms")
        
        # Analyze signal patterns
        signal_patterns = self.analyze_signal_patterns(csi_data, room_assignments)
        logger.info(f"📶 Analyzed signal patterns for {len(signal_patterns)} rooms")
        
        # Enhance existing room boundaries
        enhanced_rooms = self.enhance_room_boundaries(existing_rooms, room_assignments)
        
        # Detect potential new rooms
        new_rooms = self.detect_new_rooms(persons, existing_rooms)
        if new_rooms:
            logger.info(f"🆕 Detected {len(new_rooms)} potential new rooms")
            enhanced_rooms.extend(new_rooms)
        
        # Compile comprehensive analysis
        analysis_result = {
            'timestamp': time.time(),
            'scan_time': datetime.now().isoformat(),
            'algorithm_version': '3.0-enhanced-live',
            'data_sources': {
                'person_tracks': len(persons),
                'csi_measurements': len(csi_data),
                'existing_rooms': len(existing_rooms),
                'new_rooms_detected': len(new_rooms)
            },
            'room_analysis': {
                'total_rooms': len(enhanced_rooms),
                'occupied_rooms': len([r for r in enhanced_rooms if r.get('current_occupancy', 0) > 0]),
                'total_occupants': sum(r.get('current_occupancy', 0) for r in enhanced_rooms),
                'avg_room_confidence': np.mean([r.get('detection_confidence', r.get('signal_characteristics', {}).get('confidence', 0)) 
                                              for r in enhanced_rooms]) if enhanced_rooms else 0
            },
            'enhanced_rooms': enhanced_rooms,
            'signal_patterns': signal_patterns,
            'person_assignments': {
                room_id: [{'id': p.id, 'position': p.position, 'confidence': p.confidence} 
                         for p in persons_list]
                for room_id, persons_list in room_assignments.items()
            }
        }
        
        return analysis_result

def main():
    """Main execution function."""
    print("🏠 Enhanced WiFi Room Detection with Live Data Integration")
    print("=" * 60)
    
    detector = EnhancedRoomDetector()
    
    try:
        result = detector.process_enhanced_detection()
        
        # Display results
        print(f"🏠 Enhanced Room Detection Results:")
        print(f"   Total rooms analyzed: {result['room_analysis']['total_rooms']}")
        print(f"   Occupied rooms: {result['room_analysis']['occupied_rooms']}")
        print(f"   Total occupants: {result['room_analysis']['total_occupants']}")
        print(f"   Average room confidence: {result['room_analysis']['avg_room_confidence']:.3f}")
        print(f"   New rooms detected: {result['data_sources']['new_rooms_detected']}")
        
        # Save enhanced analysis
        output_file = 'enhanced_room_analysis.json'
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"💾 Enhanced analysis exported to: {output_file}")
        
        # Display room details
        if result['enhanced_rooms']:
            print(f"\n🏠 Room Details:")
            for room in result['enhanced_rooms']:
                room_id = room['room_id']
                occupancy = room.get('current_occupancy', 0)
                confidence = room.get('detection_confidence', 
                           room.get('signal_characteristics', {}).get('confidence', 0))
                area = room.get('area', 0)
                
                print(f"   {room_id}:")
                print(f"     Occupancy: {occupancy} persons")
                print(f"     Confidence: {confidence:.3f}")
                print(f"     Area: {area:.2f} sq units")
                
                if room.get('occupants'):
                    print(f"     Occupants: {[occ['person_id'] for occ in room['occupants']]}")
        
        if result['signal_patterns']:
            print(f"\n📶 Signal Pattern Analysis:")
            for room_id, pattern in result['signal_patterns'].items():
                print(f"   {room_id}:")
                print(f"     Avg RSSI: {pattern['avg_rssi']:.1f} dBm")
                print(f"     Signal Variance: {pattern['rssi_variance']:.2f}")
                print(f"     Movement Activity: {pattern['movement_activity']:.2f}")
                print(f"     Occupancy Confidence: {pattern['occupancy_confidence']:.2f}")
        
    except Exception as e:
        logger.error(f"Enhanced detection failed: {e}")
        raise

if __name__ == "__main__":
    main()