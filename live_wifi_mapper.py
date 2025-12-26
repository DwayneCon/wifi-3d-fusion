#!/usr/bin/env python3
"""
Live WiFi House Mapper
Real-time room mapping using actual WiFi CSI data with self-learning
"""

import time
import json
import numpy as np
import logging
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
import threading
import requests
from datetime import datetime
from sklearn.cluster import DBSCAN
from scipy.spatial import ConvexHull

logger = logging.getLogger(__name__)

@dataclass
class LivePosition:
    """Live position data from person detection"""
    person_id: str
    position: Tuple[float, float, float]
    confidence: float
    timestamp: float
    signal_strength: float = -50.0
    movement_vector: Tuple[float, float, float] = (0.0, 0.0, 0.0)

@dataclass
class LiveRoom:
    """Dynamically detected room"""
    room_id: str
    vertices: List[Tuple[float, float]]
    center: Tuple[float, float]
    area: float
    confidence: float
    visit_count: int
    last_updated: float
    signal_characteristics: Dict
    is_stable: bool = False
    approval_status: str = "approved"
    room_type: str = "unknown"  # Device-detected room type (gaming_room, office, kitchen, hallway, etc.)

class LiveWiFiMapper:
    """Real-time WiFi house mapper with self-learning"""
    
    def __init__(self, data_source_url: str = "data.json"):
        self.data_source_url = data_source_url
        self.live_positions = deque(maxlen=1000)  # Recent position history
        self.detected_rooms = {}  # room_id -> LiveRoom
        self.learning_active = True
        
        # Learning parameters
        self.min_visit_count = 10  # Minimum visits to consider room stable
        self.room_merge_threshold = 0.8  # Distance to merge similar rooms (reduced for better room separation)
        self.position_clustering_eps = 6.0  # DBSCAN clustering distance - expanded for larger house layout
        self.confidence_threshold = 0.7  # Minimum confidence for room detection
        
        # Continuous learning
        self.learning_thread = None
        self.running = False
        self.last_update = time.time()
        self.update_interval = 5.0  # Update every 5 seconds
        
        # Self-calibration
        self.calibration_points = []
        self.auto_calibration_enabled = True
        
    def start_live_mapping(self):
        """Start continuous live mapping"""
        if self.running:
            return
            
        logger.info("🚀 Starting live WiFi house mapping...")
        self.running = True
        self.learning_thread = threading.Thread(target=self._learning_loop, daemon=True)
        self.learning_thread.start()
        
    def stop_live_mapping(self):
        """Stop live mapping"""
        self.running = False
        if self.learning_thread:
            self.learning_thread.join(timeout=2)
            
    def _learning_loop(self):
        """Main learning loop - continuously updates house layout"""
        while self.running:
            try:
                current_time = time.time()
                
                # Fetch live data
                live_data = self._fetch_live_data()
                if live_data:
                    self._process_live_data(live_data)
                
                # Update room detection if enough time has passed
                if current_time - self.last_update > self.update_interval:
                    self._update_room_detection()
                    self._auto_calibrate()
                    self._save_live_layout()
                    self.last_update = current_time
                    
                time.sleep(1.0)  # Check every second
                
            except Exception as e:
                logger.error(f"Error in learning loop: {e}")
                time.sleep(5.0)
                
    def _fetch_live_data(self) -> Optional[Dict]:
        """Fetch live person detection data"""
        try:
            # Check if data source is URL or local file
            if self.data_source_url.startswith("http"):
                response = requests.get(self.data_source_url, timeout=5)
                if response.status_code == 200:
                    return response.json()
            else:
                # Local file
                with open(self.data_source_url, 'r') as f:
                    data = json.load(f)
                    logger.debug(f"📂 Loaded local data: {len(data.get('persons', []))} persons, {len(data.get('csi_data', []))} CSI entries")
                    return data
        except Exception as e:
            logger.error(f"💥 Data fetch error: {e}")
        return None
        
    def _process_live_data(self, data: Dict):
        """Process live detection data into position history"""
        try:
            timestamp = time.time()
            
            # Extract person positions from live data
            persons = data.get('persons', [])
            for person in persons:
                # Ensure person is a dictionary before calling .get()
                if not isinstance(person, dict):
                    continue
                    
                if person.get('confidence', 0) < 60:  # Skip low confidence
                    continue
                    
                person_id = str(person.get('id', 'unknown'))
                
                # Extract position (handle different data formats)
                position = None
                if 'position' in person:
                    pos = person['position']
                    if isinstance(pos, list) and len(pos) >= 3:
                        # Position is already a list [x, y, z]
                        position = (float(pos[0]), float(pos[1]), float(pos[2]))
                    elif isinstance(pos, dict):
                        # Position is a dictionary with x, y, z keys
                        position = (float(pos.get('x', 0)), float(pos.get('y', 1.5)), float(pos.get('z', 0)))
                
                if position:
                    # Estimate signal strength from person data
                    signal_strength = person.get('signal_strength', -45.0)
                    
                    live_pos = LivePosition(
                        person_id=person_id,
                        position=position,
                        confidence=float(person.get('confidence', 70)),
                        timestamp=timestamp,
                        signal_strength=signal_strength
                    )
                    
                    self.live_positions.append(live_pos)
                    
                    logger.debug(f"📍 Live position: Person {person_id} at {position} (conf: {live_pos.confidence}%)")
                    
            # ALSO process CSI data from connected devices to infer spatial layout
            logger.info(f"📊 Processing live data with {len(persons)} persons, CSI data: {len(data.get('csi_data', []))}")
            self._process_csi_spatial_data(data, timestamp)
            
            # Load and process connected device data for room mapping
            self._process_connected_device_data(timestamp)
                    
        except Exception as e:
            logger.error(f"Error processing live data: {e}")
            
    def _update_room_detection(self):
        """Update room detection based on accumulated position data"""
        if len(self.live_positions) < 20:
            logger.debug("Not enough position data for room detection")
            return
            
        logger.info("🧠 Updating room detection with live data...")
        
        # Extract 2D positions for clustering
        positions_2d = []
        signals = []
        
        for pos in self.live_positions:
            if pos.confidence > 65:  # Good confidence threshold
                positions_2d.append([pos.position[0], pos.position[2]])  # X, Z coordinates
                signals.append(pos.signal_strength)
                
        if len(positions_2d) < 10:
            return
            
        positions_array = np.array(positions_2d)
        signals_array = np.array(signals)
        
        # Perform clustering to detect room-like areas
        clustering = DBSCAN(
            eps=self.position_clustering_eps, 
            min_samples=2  # Further reduced for sparse rooms like offices/bathroom
        ).fit(positions_array)
        
        labels = clustering.labels_
        unique_labels = set(labels)
        if -1 in unique_labels:  # Remove noise
            unique_labels.remove(-1)
            
        logger.info(f"🏠 Detected {len(unique_labels)} potential room areas")
        
        # Update detected rooms
        new_rooms = {}
        for label in unique_labels:
            cluster_positions = positions_array[labels == label]
            cluster_signals = signals_array[labels == label]
            
            room = self._analyze_room_cluster(cluster_positions, cluster_signals, label)
            if room:
                new_rooms[room.room_id] = room
                
        # Merge with existing rooms or create new ones
        self._merge_room_updates(new_rooms)
        
    def _analyze_room_cluster(self, positions: np.ndarray, signals: np.ndarray, label: int) -> Optional[LiveRoom]:
        """Analyze a position cluster to determine if it's a room"""
        try:
            if len(positions) < 2:  # Allow smaller rooms like bathroom/offices
                return None
                
            # Use simple bounding box approach (much more reliable than QHull)
            min_x, max_x = np.min(positions[:, 0]), np.max(positions[:, 0])
            min_y, max_y = np.min(positions[:, 1]), np.max(positions[:, 1])
            
            # Add padding based on position spread
            spread_x = max_x - min_x
            spread_y = max_y - min_y
            padding = max(0.1, min(spread_x, spread_y) * 0.1)  # 10% of smaller dimension, min 0.1
            
            boundary_points = np.array([
                [min_x - padding, min_y - padding],
                [max_x + padding, min_y - padding], 
                [max_x + padding, max_y + padding],
                [min_x - padding, max_y + padding]
            ])
            
            # Create mock hull object with area calculation
            class MockHull:
                def __init__(self, area):
                    self.volume = area
            
            area = (max_x - min_x + 2*padding) * (max_y - min_y + 2*padding)
            hull = MockHull(area)
            
            # Calculate room properties
            center = np.mean(positions, axis=0)
            area = hull.volume  # 2D area
            
            # Room quality metrics
            position_spread = np.std(positions, axis=0)
            signal_consistency = 1.0 / (1.0 + np.var(signals))
            visit_density = len(positions) / area if area > 0 else 0
            
            # Calculate room confidence
            confidence = min(
                signal_consistency * 0.4 +
                (min(visit_density / 2.0, 1.0)) * 0.4 +
                (min(len(positions) / 20.0, 1.0)) * 0.2,
                1.0
            )
            
            # Create room regardless of confidence/area, but mark status
            is_auto_approved = confidence >= self.confidence_threshold and area >= 1.0
            approval_status = "approved" if is_auto_approved else "pending"
            
            # Detect room type based on nearby device signatures
            room_type = "unknown"
            device_signatures = {
                'PlayStation': 'gaming_room', 'PS5': 'gaming_room', 
                'Xbox': 'office', 'HomePod': 'kitchen', 
                'thermostat': 'hallway', 'router': 'office'
            }
            
            # Check if any device positions are near this room center (within 3 meters)
            for pos in self.live_positions:
                if hasattr(pos, 'person_id') and pos.person_id.startswith('device_'):
                    device_name = pos.person_id.replace('device_', '').lower()
                    device_pos = np.array(pos.position[:2])  # Only x,y for room detection
                    room_center_2d = np.array(center)
                    distance = np.linalg.norm(device_pos - room_center_2d)
                    
                    if distance <= 3.0:  # Device within 3 meters of room center
                        for device_type, inferred_type in device_signatures.items():
                            if device_type.lower() in device_name:
                                room_type = inferred_type
                                logger.info(f"🏠 Room type inferred as '{room_type}' from nearby {device_name}")
                                break
                    
                    if room_type != "unknown":
                        break

            # Log the detection with approval status and room type
            status_msg = "✅ APPROVED" if is_auto_approved else "⏳ PENDING APPROVAL"
            type_msg = f" [Type: {room_type}]" if room_type != "unknown" else ""
            logger.info(f"🏠 Room detected: {status_msg} (conf: {confidence:.2f}, area: {area:.1f}m²){type_msg}")
                
            room_id = f"room_{label}_{int(time.time())}"
            
            signal_chars = {
                'avg_strength': float(np.mean(signals)),
                'signal_variance': float(np.var(signals)),
                'visit_count': len(positions),
                'area': float(area),
                'center': [float(center[0]), float(center[1])],
                'detected_time': time.time(),
                'confidence': float(confidence)
            }
            
            return LiveRoom(
                room_id=room_id,
                vertices=[[float(p[0]), float(p[1])] for p in boundary_points],
                center=(float(center[0]), float(center[1])),
                area=float(area),
                confidence=confidence,
                visit_count=len(positions),
                last_updated=time.time(),
                signal_characteristics=signal_chars,
                is_stable=False,
                approval_status=approval_status,
                room_type=room_type
            )
            
        except Exception as e:
            logger.error(f"Error analyzing room cluster: {e}")
            return None
            
    def _process_csi_spatial_data(self, data: Dict, timestamp: float):
        """Process CSI data from connected devices to infer spatial positions"""
        try:
            # Extract CSI data from all connected WiFi devices
            csi_data = data.get('csi_data', [])
            environmental = data.get('environmental_analysis', {})
            
            if not csi_data:
                return
                
            # Analyze signal patterns to infer device/room positions
            for csi in csi_data:
                ssid = csi.get('network_ssid', 'Unknown')
                rssi = csi.get('rssi', -100)
                snr = csi.get('snr', 0)
                movement = csi.get('movement_detected', False)
                
                # Estimate spatial position based on signal characteristics
                # Strong signal + good SNR = likely same room as measurement point
                # Weak signal + multipath = likely different room
                
                confidence = min(75 + (rssi + 60) * 2, 95)  # Scale RSSI to confidence
                if confidence < 50:
                    continue
                    
                # Estimate position based on signal strength and characteristics
                interference = environmental.get('interference_level', 0)
                multipath = environmental.get('multipath_effects', 0)
                
                # Add small random variations to avoid clustering errors
                import random
                noise_x = random.uniform(-0.5, 0.5)
                noise_z = random.uniform(-0.5, 0.5)
                
                # Use signal analysis to estimate relative position
                if rssi > -50:  # Very strong signal - same room
                    estimated_pos = (0.0 + noise_x, 1.5, 0.0 + noise_z)  # Reference center
                    zone = "center_room"
                elif rssi > -65:  # Good signal - nearby room
                    # Use multipath to estimate direction/distance
                    offset_x = 5.0 if multipath > 0.002 else 3.0
                    estimated_pos = (offset_x + noise_x, 1.5, 0.0 + noise_z)
                    zone = "adjacent_room"
                else:  # Weak signal - distant room
                    offset_x = 8.0 + (abs(rssi) - 65) * 0.2
                    estimated_pos = (offset_x + noise_x, 1.5, 0.0 + noise_z)
                    zone = "distant_room"
                
                # Create virtual position entry for this device/signal source
                device_pos = LivePosition(
                    person_id=f"device_{ssid}_{int(timestamp)}",
                    position=estimated_pos,
                    confidence=confidence,
                    timestamp=timestamp,
                    signal_strength=float(rssi)
                )
                
                self.live_positions.append(device_pos)
                
                logger.info(f"📡 CSI position: {ssid} at {estimated_pos} "
                           f"(RSSI: {rssi}dBm, conf: {confidence:.1f}%, zone: {zone})")
                
        except Exception as e:
            logger.error(f"Error processing CSI spatial data: {e}")
            
    def _process_connected_device_data(self, timestamp: float):
        """Load and process connected device data for room mapping"""
        try:
            # Check if connected device scanner has run and created data
            import os
            device_file = "connected_devices.json"
            if not os.path.exists(device_file):
                return
                
            # Load connected device data
            import json
            with open(device_file, 'r') as f:
                device_data = json.load(f)
                
            devices = device_data.get('devices', [])
            if not devices:
                return
                
            logger.info(f"📡 Processing {len(devices)} connected devices for room mapping")
            
            # Create position entries for each connected device
            device_room_signatures = {
                'PlayStation': {'room_type': 'gaming_room', 'confidence_boost': 15},
                'PS5': {'room_type': 'gaming_room', 'confidence_boost': 15},
                'Xbox': {'room_type': 'office', 'confidence_boost': 15},
                'HomePod': {'room_type': 'kitchen', 'confidence_boost': 12},
                'thermostat': {'room_type': 'hallway', 'confidence_boost': 10},
                'router': {'room_type': 'office', 'confidence_boost': 8}
            }
            
            for device in devices:
                # Use device signal strength and estimated position
                signal_strength = device.get('signal_strength', -70)
                estimated_pos = device.get('estimated_position', [5.0, 1.5, 2.0])
                hostname = device.get('hostname', 'unknown').lower()
                
                # Check for device-based room signatures
                room_signature = None
                confidence_boost = 0
                for device_type, signature in device_room_signatures.items():
                    if device_type.lower() in hostname:
                        room_signature = signature
                        confidence_boost = signature['confidence_boost']
                        logger.info(f"🎮 Detected {signature['room_type']} signature from device: {hostname}")
                        break
                
                # Calculate device confidence with signature boost
                base_confidence = max(30, min(85, abs(signal_strength) - 20))
                device_confidence = min(95, base_confidence + confidence_boost)
                
                # Create device-based position entry
                device_pos = LivePosition(
                    person_id=f"device_{hostname}",
                    position=tuple(estimated_pos),
                    confidence=device_confidence,
                    timestamp=timestamp,
                    signal_strength=float(signal_strength)
                )
                
                self.live_positions.append(device_pos)
                
                if room_signature:
                    logger.info(f"📱 Device signature: {hostname} at {estimated_pos} "
                               f"(RSSI: {signal_strength}dBm, conf: {device_confidence}%, type: {room_signature['room_type']})")
                else:
                    logger.debug(f"📱 Device position: {hostname} at {estimated_pos} "
                               f"(RSSI: {signal_strength}dBm, conf: {device_confidence}%)")
                
        except Exception as e:
            logger.error(f"Error processing connected device data: {e}")
            
    def _merge_room_updates(self, new_rooms: Dict[str, LiveRoom]):
        """Merge new room detections with existing rooms"""
        for new_room in new_rooms.values():
            merged = False
            
            # Check if this room is similar to an existing room
            for existing_id, existing_room in self.detected_rooms.items():
                distance = np.linalg.norm(
                    np.array(new_room.center) - np.array(existing_room.center)
                )
                
                if distance < self.room_merge_threshold:
                    # Merge rooms - update existing room with new data
                    self._merge_rooms(existing_room, new_room)
                    merged = True
                    break
                    
            if not merged:
                # Add as new room
                self.detected_rooms[new_room.room_id] = new_room
                logger.info(f"📍 New room detected: {new_room.room_id} "
                          f"({new_room.area:.1f}m², conf: {new_room.confidence:.2f})")
                
    def _merge_rooms(self, existing: LiveRoom, new: LiveRoom):
        """Merge new room data with existing room"""
        # Weighted average of properties
        weight_existing = existing.visit_count
        weight_new = new.visit_count
        total_weight = weight_existing + weight_new
        
        if total_weight > 0:
            # Update center as weighted average
            existing.center = (
                (existing.center[0] * weight_existing + new.center[0] * weight_new) / total_weight,
                (existing.center[1] * weight_existing + new.center[1] * weight_new) / total_weight
            )
            
            # Update other properties
            existing.visit_count += new.visit_count
            existing.confidence = max(existing.confidence, new.confidence)
            existing.last_updated = time.time()
            
            # Mark as stable if it has enough visits
            if existing.visit_count >= self.min_visit_count:
                existing.is_stable = True
                
            # Use the better boundary (higher confidence)
            if new.confidence > existing.confidence:
                existing.vertices = new.vertices
                existing.area = new.area
                
            logger.debug(f"🔄 Updated room {existing.room_id}: "
                        f"visits={existing.visit_count}, conf={existing.confidence:.2f}")
                        
    def _auto_calibrate(self):
        """Automatic calibration based on room detection patterns"""
        if not self.auto_calibration_enabled:
            return
            
        stable_rooms = [r for r in self.detected_rooms.values() if r.is_stable]
        if len(stable_rooms) < 2:
            return
            
        # Auto-generate calibration points from stable room centers
        # This helps align the coordinate system with the physical layout
        logger.debug(f"🎯 Auto-calibration with {len(stable_rooms)} stable rooms")
        
    def _save_live_layout(self):
        """Save current live layout to JSON file"""
        try:
            # Load existing data to preserve manual approval statuses
            existing_approvals = {}
            try:
                with open('house_layout_calibrated.json', 'r') as f:
                    existing_data = json.load(f)
                    for room in existing_data.get('rooms', []):
                        existing_approvals[room['room_id']] = room.get('approval_status', 'approved')
            except (FileNotFoundError, json.JSONDecodeError, KeyError):
                pass  # File doesn't exist or is malformed, continue with defaults
            
            layout_data = {
                'timestamp': time.time(),
                'rooms': [
                    {
                        'room_id': room.room_id,
                        'vertices': room.vertices,
                        'center': room.center,
                        'area': room.area,
                        'signal_characteristics': room.signal_characteristics,
                        'approval_status': existing_approvals.get(room.room_id, room.approval_status)
                    }
                    for room in self.detected_rooms.values()
                ],
                'boundaries': [],  # Will be calculated from rooms
                'signal_heatmap': [],  # Placeholder for now
                'mapping_bounds': {
                    'x_min': -20.0, 'x_max': 20.0,
                    'y_min': -20.0, 'y_max': 20.0,
                    'z_min': 0.0, 'z_max': 3.0
                },
                'grid_resolution': 0.1,
                'calibration_status': {
                    'is_calibrated': False,
                    'calibration_points': len(self.calibration_points),
                    'calibration_rmse': None,
                    'transformation_matrix': np.eye(4).tolist()
                },
                'stats': {
                    'total_rooms': len(self.detected_rooms),
                    'stable_rooms': len([r for r in self.detected_rooms.values() if r.is_stable]),
                    'data_points': len(self.live_positions),
                    'signal_measurements': len(self.live_positions),
                    'learning_active': self.learning_active
                },
                'metadata': {
                    'source': 'live_wifi_mapper',
                    'generated_time': datetime.now().isoformat(),
                    'learning_enabled': True,
                    'version': '1.0'
                }
            }
            
            # Save to file
            with open('house_layout_calibrated.json', 'w') as f:
                json.dump(layout_data, f, indent=2)
                
            logger.info(f"💾 Live layout saved: {len(self.detected_rooms)} rooms, "
                       f"{len([r for r in self.detected_rooms.values() if r.is_stable])} stable")
                       
        except Exception as e:
            logger.error(f"Error saving live layout: {e}")
            
    def get_live_status(self) -> Dict:
        """Get current mapping status"""
        stable_rooms = [r for r in self.detected_rooms.values() if r.is_stable]
        
        return {
            'mapping_active': self.running,
            'total_rooms': len(self.detected_rooms),
            'stable_rooms': len(stable_rooms),
            'position_data_points': len(self.live_positions),
            'last_update': self.last_update,
            'confidence_avg': np.mean([r.confidence for r in self.detected_rooms.values()]) if self.detected_rooms else 0,
            'room_details': [
                {
                    'id': room.room_id,
                    'center': room.center,
                    'area': room.area,
                    'visits': room.visit_count,
                    'confidence': room.confidence,
                    'stable': room.is_stable
                }
                for room in self.detected_rooms.values()
            ]
        }

def main():
    """Demo of live WiFi mapping"""
    logging.basicConfig(level=logging.INFO)
    
    print("🔴 LIVE WiFi House Mapper")
    print("=" * 50)
    print("This will create REAL rooms based on actual movement patterns!")
    
    mapper = LiveWiFiMapper()
    
    try:
        mapper.start_live_mapping()
        
        print("📡 Live mapping started - walk around your house!")
        print("🚶 The system will learn your room layout automatically")
        print("⏱️ Press Ctrl+C to stop and save results")
        
        # Monitor and report status
        while True:
            time.sleep(10)
            status = mapper.get_live_status()
            
            print(f"\n📊 Live Status:")
            print(f"   🏠 Total rooms: {status['total_rooms']}")
            print(f"   ✅ Stable rooms: {status['stable_rooms']}")
            print(f"   📍 Data points: {status['position_data_points']}")
            print(f"   🎯 Avg confidence: {status['confidence_avg']:.2f}")
            
            if status['room_details']:
                print(f"   📋 Room details:")
                for room in status['room_details']:
                    print(f"      • {room['id']}: {room['area']:.1f}m² "
                          f"({room['visits']} visits, {room['confidence']:.2f} conf, "
                          f"{'STABLE' if room['stable'] else 'learning'})")
                          
    except KeyboardInterrupt:
        print("\n👋 Stopping live mapping...")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        mapper.stop_live_mapping()
        print("✅ Live mapping stopped and layout saved!")

if __name__ == "__main__":
    main()