#!/usr/bin/env python3
"""
WiFi-Based House Layout Mapper
Creates an accurate house layout map using WiFi signal analysis and person detection data
"""

import numpy as np
import matplotlib.pyplot as plt
import json
import time
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict, deque
import threading
from scipy.spatial import ConvexHull, Delaunay
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from sklearn.cluster import DBSCAN
import cv2

logger = logging.getLogger(__name__)

@dataclass
class WifiSignalData:
    """WiFi signal measurement data point"""
    timestamp: float
    position: Tuple[float, float, float]  # (x, y, z)
    signal_strength: float
    signal_variance: float
    interference_level: float
    multipath_effects: float
    channel_quality: str

@dataclass
class PersonPosition:
    """Person detection data point"""
    person_id: int
    position: Tuple[float, float, float]
    confidence: float
    timestamp: float
    
@dataclass
class RoomBoundary:
    """Detected room boundary"""
    room_id: str
    vertices: List[Tuple[float, float]]
    center: Tuple[float, float]
    area: float
    signal_characteristics: Dict

@dataclass
class CalibrationPoint:
    """Known reference point for coordinate system calibration"""
    wifi_coords: Tuple[float, float, float]  # Coordinates in WiFi system
    real_coords: Tuple[float, float, float]  # Real world coordinates
    description: str  # Human-readable description
    confidence: float = 1.0  # Confidence weight for calibration

class WiFiHouseMapper:
    """Main class for WiFi-based house layout mapping"""
    
    def __init__(self):
        # Data will be read directly from CSI detector output file
        self.wifi_signal_history = deque(maxlen=1000)
        self.person_position_history = deque(maxlen=500)
        self.signal_strength_map = defaultdict(list)
        self.room_boundaries = []
        self.house_layout = None
        
        # Mapping parameters
        self.grid_resolution = 0.1  # meters
        self.min_room_area = 4.0    # square meters
        self.wall_detection_threshold = -10  # dB signal drop for wall detection
        self.mapping_bounds = {
            'x_min': -12.0, 'x_max': 12.0,
            'y_min': -12.0, 'y_max': 12.0,
            'z_min': 0.0, 'z_max': 3.0
        }
        
        # Coordinate system calibration
        self.calibration_points = []
        self.transformation_matrix = np.eye(4)  # 3D homogeneous transformation
        self.is_calibrated = False
        self.calibration_residual = float('inf')
        
        # Data collection
        self.running = False
        self.data_thread = None
        
    def start_data_collection(self):
        """Start collecting WiFi and position data"""
        if self.running:
            return
            
        logger.info("🏠 Starting WiFi house mapping data collection...")
        self.running = True
        self.data_thread = threading.Thread(target=self._data_collection_loop, daemon=True)
        self.data_thread.start()
        
    def stop_data_collection(self):
        """Stop data collection"""
        self.running = False
        if self.data_thread:
            self.data_thread.join(timeout=2)
            
    def _data_collection_loop(self):
        """Main data collection loop using real CSI data"""
        while self.running:
            try:
                # Read data directly from the CSI extractor's output file
                with open('data.json', 'r') as f:
                    data = json.load(f)
                    self._process_new_data(data)
                    
            except FileNotFoundError:
                logger.warning("CSI data file not found, waiting for detector to start...")
            except json.JSONDecodeError:
                logger.warning("Invalid JSON in CSI data file")
            except Exception as e:
                logger.error(f"Data collection error: {e}")
                
            time.sleep(1.0)  # Collect data every second
            
    def _process_new_data(self, data: Dict):
        """Process incoming data and extract useful mapping information"""
        timestamp = data.get('timestamp', time.time())
        
        # Extract comprehensive WiFi signal characteristics from real CSI data
        if 'signal_strength' in data and 'environmental_analysis' in data:
            env_data = data['environmental_analysis']
            
            # Create comprehensive signal measurement with enhanced CSI data
            signal_data = WifiSignalData(
                timestamp=timestamp,
                position=(0, 0, 0),  # Router position - can be calibrated
                signal_strength=data['signal_strength'],
                signal_variance=data['metrics']['environment'].get('signal_variance', 0),
                interference_level=env_data.get('interference_level', 0),
                multipath_effects=env_data.get('multipath_effects', 0),
                channel_quality=env_data.get('channel_quality', 'UNKNOWN')
            )
            self.wifi_signal_history.append(signal_data)
            
            # Process individual CSI measurements for detailed spatial analysis
            if 'csi_data' in data and isinstance(data['csi_data'], list):
                if not hasattr(self, 'network_signal_maps'):
                    self.network_signal_maps = defaultdict(list)
                    
                for csi_measurement in data['csi_data']:
                    if isinstance(csi_measurement, dict):
                        # Extract per-network signal characteristics safely
                        network_signal = {
                            'timestamp': csi_measurement.get('timestamp', timestamp),
                            'ssid': csi_measurement.get('network_ssid', 'unknown'),
                            'rssi': csi_measurement.get('rssi', -50),
                            'snr': csi_measurement.get('snr', 0),
                            'channel': csi_measurement.get('channel', 0),
                            'movement_detected': csi_measurement.get('movement_detected', False),
                            'movement_strength': csi_measurement.get('movement_strength', 0.0),
                            'interference_level': env_data.get('interference_level', 0),
                            'multipath_effects': env_data.get('multipath_effects', 0),
                            'doppler_shift': env_data.get('doppler_shift', 0),
                            'channel_quality': env_data.get('channel_quality', 'UNKNOWN'),
                            'noise_floor': data.get('metrics', {}).get('environment', {}).get('noise_floor', 0)
                        }
                        
                        # Store network-specific signal data for room boundary analysis
                        network_ssid = network_signal['ssid']
                        self.network_signal_maps[network_ssid].append(network_signal)
                        
                        # Keep only recent measurements (last 100 per network)
                        if len(self.network_signal_maps[network_ssid]) > 100:
                            self.network_signal_maps[network_ssid] = \
                                self.network_signal_maps[network_ssid][-100:]
            
        # Extract person positions
        if 'persons' in data and isinstance(data['persons'], list):
            for person in data['persons']:
                if isinstance(person, dict):
                    try:
                        # Safely extract person data
                        person_id = person.get('id', 0)
                        position_data = person.get('position', [0.0, 0.0, 0.0])
                        confidence = person.get('confidence', 0.0)
                        
                        # Ensure position is valid
                        if isinstance(position_data, list) and len(position_data) >= 3:
                            person_pos = PersonPosition(
                                person_id=person_id,
                                position=tuple(float(x) for x in position_data[:3]),
                                confidence=float(confidence),
                                timestamp=timestamp
                            )
                            self.person_position_history.append(person_pos)
                            
                            # Enhanced signal strength mapping with comprehensive CSI data
                            pos_key = self._quantize_position(person_pos.position)
                            signal_measurement = {
                                'signal_strength': data.get('signal_strength', -50.0),
                                'timestamp': timestamp,
                                'interference': data.get('environmental_analysis', {}).get('interference_level', 0),
                                'multipath': data.get('environmental_analysis', {}).get('multipath_effects', 0),
                                'person_confidence': float(confidence),
                                'detection_method': person.get('detection_method', 'unknown'),
                                'signal_variance': data.get('metrics', {}).get('environment', {}).get('signal_variance', 0),
                                'doppler_shift': data.get('environmental_analysis', {}).get('doppler_shift', 0),
                                'snr_db': data.get('environmental_analysis', {}).get('snr_db', 0),
                                'movement_strength': data.get('environmental_analysis', {}).get('movement_strength', 0),
                                'networks_count': data.get('environmental_analysis', {}).get('networks_count', 1),
                                'channel_quality': data.get('environmental_analysis', {}).get('channel_quality', 'UNKNOWN')
                            }
                            self.signal_strength_map[pos_key].append(signal_measurement)
                            
                            # Analyze signal changes for room boundary detection
                            self._analyze_signal_boundaries(person_pos, data)
                    except (ValueError, TypeError) as e:
                        logger.warning(f"Error processing person data: {e}")
                
        # Perform periodic room boundary analysis if we have sufficient data
        if len(self.signal_strength_map) > 20:  # Need enough spatial data points
            self._update_room_boundary_detection()
                
        logger.debug(f"Processed CSI data: {len(self.person_position_history)} positions, "
                    f"{len(self.wifi_signal_history)} signal measurements, "
                    f"{len(getattr(self, 'network_signal_maps', {})) if hasattr(self, 'network_signal_maps') else 0} networks")
                    
    def _analyze_signal_boundaries(self, person_pos: PersonPosition, data: Dict):
        """Analyze signal patterns around person position for boundary detection"""
        if not hasattr(self, 'boundary_analysis'):
            self.boundary_analysis = []
            
        # Extract signal characteristics at this position
        env_data = data['environmental_analysis']
        boundary_data = {
            'position': person_pos.position,
            'timestamp': person_pos.timestamp,
            'signal_strength': data['signal_strength'],
            'signal_variance': data['metrics']['environment'].get('signal_variance', 0),
            'interference': env_data.get('interference_level', 0),
            'multipath': env_data.get('multipath_effects', 0),
            'doppler_shift': env_data.get('doppler_shift', 0),
            'movement_strength': env_data.get('movement_strength', 0),
            'person_confidence': person_pos.confidence
        }
        
        self.boundary_analysis.append(boundary_data)
        
        # Keep only recent analysis data
        if len(self.boundary_analysis) > 200:
            self.boundary_analysis = self.boundary_analysis[-200:]
    
    def _update_room_boundary_detection(self):
        """Update room boundary detection based on accumulated signal data"""
        if not hasattr(self, 'boundary_analysis') or len(self.boundary_analysis) < 10:
            return
            
        # Analyze signal gradients across different positions
        signal_gradients = []
        
        for i in range(1, len(self.boundary_analysis)):
            prev_data = self.boundary_analysis[i-1]
            curr_data = self.boundary_analysis[i]
            
            # Calculate spatial and temporal signal changes
            pos_change = np.linalg.norm(
                np.array(curr_data['position']) - np.array(prev_data['position'])
            )
            
            if pos_change > 0.5:  # Significant position change
                signal_change = abs(curr_data['signal_strength'] - prev_data['signal_strength'])
                interference_change = abs(curr_data['interference'] - prev_data['interference'])
                multipath_change = abs(curr_data['multipath'] - prev_data['multipath'])
                
                if signal_change > 3.0 or interference_change > 0.15:  # Potential boundary
                    gradient_data = {
                        'position': curr_data['position'],
                        'signal_gradient': signal_change / pos_change,
                        'interference_gradient': interference_change / pos_change,
                        'multipath_gradient': multipath_change / pos_change,
                        'timestamp': curr_data['timestamp'],
                        'boundary_strength': signal_change + (interference_change * 10)
                    }
                    signal_gradients.append(gradient_data)
        
        if signal_gradients:
            # Update boundary detection with new gradients
            if not hasattr(self, 'detected_boundaries'):
                self.detected_boundaries = []
                
            # Filter and cluster boundary detections
            for gradient in signal_gradients:
                if gradient['boundary_strength'] > 5.0:  # Strong boundary indicator
                    self.detected_boundaries.append(gradient)
            
            # Keep only recent boundary detections
            if len(self.detected_boundaries) > 50:
                self.detected_boundaries = self.detected_boundaries[-50:]
                
            logger.info(f"Detected {len(signal_gradients)} signal gradients, "
                       f"{len(self.detected_boundaries)} total boundaries")
    
    def _quantize_position(self, position: Tuple[float, float, float]) -> Tuple[int, int]:
        """Quantize position to grid coordinates"""
        x, y, z = position
        grid_x = int(x / self.grid_resolution)
        grid_y = int(y / self.grid_resolution)
        return (grid_x, grid_y)
        
    # Coordinate System Calibration Methods
    
    def add_calibration_point(self, wifi_coords: Tuple[float, float, float], 
                             real_coords: Tuple[float, float, float], 
                             description: str, confidence: float = 1.0):
        """Add a known calibration point for coordinate system alignment"""
        calib_point = CalibrationPoint(
            wifi_coords=wifi_coords,
            real_coords=real_coords, 
            description=description,
            confidence=confidence
        )
        self.calibration_points.append(calib_point)
        logger.info(f"Added calibration point: {description} - WiFi{wifi_coords} -> Real{real_coords}")
        
        # Auto-calibrate if we have enough points
        if len(self.calibration_points) >= 3:
            self.calibrate_coordinate_system()
            
    def calibrate_coordinate_system(self) -> bool:
        """Calibrate coordinate system using known reference points"""
        if len(self.calibration_points) < 3:
            logger.warning("Need at least 3 calibration points for coordinate system calibration")
            return False
            
        try:
            # Extract coordinate arrays
            wifi_points = np.array([cp.wifi_coords for cp in self.calibration_points])
            real_points = np.array([cp.real_coords for cp in self.calibration_points])
            weights = np.array([cp.confidence for cp in self.calibration_points])
            
            # Solve for transformation using weighted least squares
            self.transformation_matrix = self._solve_transformation(wifi_points, real_points, weights)
            
            # Calculate calibration residual error
            transformed_points = self._transform_coordinates_bulk(wifi_points)
            residuals = np.linalg.norm(transformed_points - real_points, axis=1)
            self.calibration_residual = np.sqrt(np.mean(residuals**2 * weights))
            
            self.is_calibrated = True
            
            logger.info(f"✅ Coordinate system calibrated with {len(self.calibration_points)} points")
            logger.info(f"   Calibration RMSE: {self.calibration_residual:.3f} meters")
            
            # Log transformation details
            scale = np.linalg.norm(self.transformation_matrix[:3, :3])
            logger.info(f"   Scale factor: {scale:.3f}")
            logger.info(f"   Translation: {self.transformation_matrix[:3, 3]}")
            
            return True
            
        except Exception as e:
            logger.error(f"Coordinate system calibration failed: {e}")
            return False
            
    def _solve_transformation(self, wifi_points: np.ndarray, real_points: np.ndarray, 
                             weights: np.ndarray) -> np.ndarray:
        """Solve for 3D rigid transformation (rotation + translation + uniform scale)"""
        
        def transformation_residual(params):
            # Extract parameters: [rx, ry, rz, tx, ty, tz, scale]
            rx, ry, rz, tx, ty, tz, scale = params
            
            # Create rotation matrix from Euler angles
            R_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
            R_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
            R_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
            R = R_z @ R_y @ R_x
            
            # Create transformation matrix
            T = np.eye(4)
            T[:3, :3] = scale * R
            T[:3, 3] = [tx, ty, tz]
            
            # Apply transformation to WiFi points
            wifi_homogeneous = np.column_stack([wifi_points, np.ones(len(wifi_points))])
            transformed = (T @ wifi_homogeneous.T).T[:, :3]
            
            # Calculate weighted residuals
            residuals = np.linalg.norm(transformed - real_points, axis=1)
            return residuals * np.sqrt(weights)
            
        # Initial parameter guess: no rotation, zero translation, unit scale
        initial_params = [0, 0, 0, 0, 0, 0, 1.0]
        
        # Solve optimization
        result = least_squares(transformation_residual, initial_params)
        
        if not result.success:
            raise ValueError("Transformation optimization failed")
            
        # Construct final transformation matrix
        rx, ry, rz, tx, ty, tz, scale = result.x
        R_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        R_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        R_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        R = R_z @ R_y @ R_x
        
        T = np.eye(4)
        T[:3, :3] = scale * R
        T[:3, 3] = [tx, ty, tz]
        
        return T
        
    def transform_coordinates(self, wifi_coords: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Transform WiFi coordinates to calibrated real-world coordinates"""
        if not self.is_calibrated:
            logger.warning("Coordinate system not calibrated, returning original coordinates")
            return wifi_coords
            
        # Convert to homogeneous coordinates
        wifi_homogeneous = np.array([*wifi_coords, 1.0])
        
        # Apply transformation
        transformed = self.transformation_matrix @ wifi_homogeneous
        
        return tuple(transformed[:3])
        
    def _transform_coordinates_bulk(self, wifi_points: np.ndarray) -> np.ndarray:
        """Transform multiple WiFi coordinate points to real-world coordinates"""
        if not self.is_calibrated:
            return wifi_points
            
        # Convert to homogeneous coordinates
        wifi_homogeneous = np.column_stack([wifi_points, np.ones(len(wifi_points))])
        
        # Apply transformation
        transformed = (self.transformation_matrix @ wifi_homogeneous.T).T
        
        return transformed[:, :3]
        
    def get_calibration_status(self) -> Dict:
        """Get calibration system status and accuracy"""
        return {
            'is_calibrated': self.is_calibrated,
            'calibration_points': len(self.calibration_points),
            'calibration_rmse': self.calibration_residual if self.is_calibrated else None,
            'transformation_matrix': self.transformation_matrix.tolist(),
            'calibration_details': [
                {
                    'description': cp.description,
                    'wifi_coords': cp.wifi_coords,
                    'real_coords': cp.real_coords,
                    'confidence': cp.confidence
                } for cp in self.calibration_points
            ]
        }
        
    def generate_signal_strength_heatmap(self) -> np.ndarray:
        """Generate a heatmap of signal strength across the mapped area"""
        # Create grid
        x_range = np.arange(self.mapping_bounds['x_min'], 
                           self.mapping_bounds['x_max'], 
                           self.grid_resolution)
        y_range = np.arange(self.mapping_bounds['y_min'], 
                           self.mapping_bounds['y_max'], 
                           self.grid_resolution)
        
        heatmap = np.zeros((len(y_range), len(x_range)))
        
        # Fill heatmap with signal strength data
        for (grid_x, grid_y), measurements in self.signal_strength_map.items():
            if not measurements:
                continue
                
            # Calculate position in heatmap array
            real_x = grid_x * self.grid_resolution
            real_y = grid_y * self.grid_resolution
            
            if (self.mapping_bounds['x_min'] <= real_x <= self.mapping_bounds['x_max'] and
                self.mapping_bounds['y_min'] <= real_y <= self.mapping_bounds['y_max']):
                
                x_idx = int((real_x - self.mapping_bounds['x_min']) / self.grid_resolution)
                y_idx = int((real_y - self.mapping_bounds['y_min']) / self.grid_resolution)
                
                if 0 <= x_idx < len(x_range) and 0 <= y_idx < len(y_range):
                    # Average signal strength at this location
                    avg_signal = np.mean([m['signal_strength'] for m in measurements])
                    heatmap[y_idx, x_idx] = avg_signal
        
        # Apply Gaussian smoothing to fill gaps
        heatmap_smoothed = gaussian_filter(heatmap, sigma=2.0)
        
        return heatmap_smoothed
        
    def detect_walls_and_boundaries(self) -> List[List[Tuple[float, float]]]:
        """Detect walls and room boundaries using signal strength analysis"""
        heatmap = self.generate_signal_strength_heatmap()
        
        # Detect significant signal drops (potential walls)
        # Calculate gradients to find signal strength edges
        grad_x = np.gradient(heatmap, axis=1)
        grad_y = np.gradient(heatmap, axis=0)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Threshold to find wall boundaries
        wall_threshold = np.percentile(gradient_magnitude[gradient_magnitude > 0], 85)
        wall_mask = gradient_magnitude > wall_threshold
        
        # Find contours of wall regions
        wall_mask_uint8 = (wall_mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(wall_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Convert contours back to real coordinates
        boundaries = []
        for contour in contours:
            if len(contour) >= 3:  # Valid boundary needs at least 3 points
                real_coords = []
                for point in contour:
                    x_idx, y_idx = point[0]
                    real_x = x_idx * self.grid_resolution + self.mapping_bounds['x_min']
                    real_y = y_idx * self.grid_resolution + self.mapping_bounds['y_min']
                    real_coords.append((real_x, real_y))
                boundaries.append(real_coords)
                
        return boundaries
        
    def detect_rooms(self) -> List[RoomBoundary]:
        """Detect individual rooms using advanced clustering and signal analysis"""
        # Get person positions and cluster them into rooms
        if len(self.person_position_history) < 20:  # Increased minimum data requirement
            logger.warning("Not enough position data for room detection (need at least 20 points)")
            return []
            
        # Extract 2D positions for clustering (use calibrated coordinates if available)
        positions_2d = []
        signal_strengths = []
        timestamps = []
        
        for person_pos in self.person_position_history:
            if person_pos.confidence > 60:  # Lower threshold to capture more data
                # Transform coordinates if calibrated
                if self.is_calibrated:
                    calibrated_pos = self.transform_coordinates(person_pos.position)
                    positions_2d.append([calibrated_pos[0], calibrated_pos[1]])
                else:
                    positions_2d.append([person_pos.position[0], person_pos.position[1]])
                
                # Get corresponding signal data
                signal_strengths.append(self._get_signal_strength_at_position(person_pos.position, person_pos.timestamp))
                timestamps.append(person_pos.timestamp)
                
        if len(positions_2d) < 10:
            logger.warning("Insufficient valid position data for room detection")
            return []
            
        positions_2d = np.array(positions_2d)
        signal_strengths = np.array(signal_strengths)
        
        # Multi-scale clustering for better room detection
        rooms = self._multi_scale_room_detection(positions_2d, signal_strengths, timestamps)
        
        return rooms
    
    def _get_signal_strength_at_position(self, position: Tuple[float, float, float], timestamp: float) -> float:
        """Get signal strength at a specific position and time"""
        # Find nearest signal measurement in time
        closest_signal = -50.0  # Default signal strength
        min_time_diff = float('inf')
        
        for signal in self.wifi_signal_history:
            time_diff = abs(signal.timestamp - timestamp)
            if time_diff < min_time_diff:
                min_time_diff = time_diff
                closest_signal = signal.signal_strength
                
        return closest_signal
    
    def _multi_scale_room_detection(self, positions: np.ndarray, signals: np.ndarray, timestamps: List[float]) -> List[RoomBoundary]:
        """Advanced multi-scale room detection algorithm"""
        rooms = []
        
        # Try multiple clustering scales to detect rooms of different sizes
        eps_values = [1.0, 1.5, 2.0, 2.5, 3.0]  # Different room size scales
        min_samples_values = [3, 4, 5]
        
        best_clustering = None
        best_score = -1
        
        for eps in eps_values:
            for min_samples in min_samples_values:
                clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(positions)
                
                # Evaluate clustering quality
                score = self._evaluate_clustering_quality(positions, signals, clustering)
                
                if score > best_score:
                    best_score = score
                    best_clustering = clustering
        
        if best_clustering is None:
            logger.warning("No valid clustering found")
            return []
            
        # Generate room boundaries from best clustering
        labels = best_clustering.labels_
        unique_labels = set(labels)
        
        if -1 in unique_labels:  # Remove noise points
            unique_labels.remove(-1)
            
        logger.info(f"🏠 Detected {len(unique_labels)} room clusters")
        
        for i, label in enumerate(unique_labels):
            room_positions = positions[labels == label]
            room_signals = signals[labels == label]
            
            if len(room_positions) < 3:
                continue
                
            # Create room boundary using convex hull with signal-weighted expansion
            room_boundary = self._create_smart_room_boundary(room_positions, room_signals)
            
            if room_boundary:
                # Calculate room characteristics
                center = np.mean(room_positions, axis=0)
                area = self._calculate_polygon_area(room_boundary.vertices)
                
                # Analyze signal characteristics for this room
                signal_chars = {
                    'avg_strength': np.mean(room_signals),
                    'signal_variance': np.var(room_signals),
                    'position_spread': np.std(room_positions, axis=0).tolist(),
                    'sample_count': len(room_positions)
                }
                
                room_boundary.center = tuple(center)
                room_boundary.area = area
                room_boundary.signal_characteristics = signal_chars
                
                rooms.append(room_boundary)
                logger.info(f"   Room {room_boundary.room_id}: {area:.1f}m², {len(room_positions)} samples")
                
        return rooms
    
    def _evaluate_clustering_quality(self, positions: np.ndarray, signals: np.ndarray, clustering) -> float:
        """Evaluate the quality of a clustering result"""
        labels = clustering.labels_
        unique_labels = set(labels)
        
        if -1 in unique_labels:
            unique_labels.remove(-1)
            
        if len(unique_labels) == 0:
            return 0
            
        score = 0
        
        # Evaluate based on multiple criteria
        for label in unique_labels:
            cluster_positions = positions[labels == label]
            cluster_signals = signals[labels == label]
            
            if len(cluster_positions) < 3:
                continue
                
            # 1. Spatial cohesion - prefer compact clusters
            spatial_cohesion = 1.0 / (1.0 + np.var(cluster_positions))
            
            # 2. Signal consistency - prefer similar signal strengths in a room
            signal_consistency = 1.0 / (1.0 + np.var(cluster_signals))
            
            # 3. Size appropriateness - prefer room-sized clusters
            cluster_size = len(cluster_positions)
            size_score = min(cluster_size / 20.0, 1.0)  # Normalize to 20 samples
            
            cluster_score = (spatial_cohesion + signal_consistency + size_score) / 3.0
            score += cluster_score
            
        return score / len(unique_labels)
    
    def _create_smart_room_boundary(self, positions: np.ndarray, signals: np.ndarray) -> Optional[RoomBoundary]:
        """Create room boundary using signal-aware algorithm"""
        if len(positions) < 3:
            return None
            
        try:
            # Create convex hull of positions
            hull = ConvexHull(positions)
            hull_points = positions[hull.vertices]
            
            # Expand boundary based on signal characteristics
            # Stronger signals suggest more open areas, weaker signals suggest boundaries
            avg_signal = np.mean(signals)
            signal_factor = max(0.5, min(2.0, (avg_signal + 100) / 50))  # Scale expansion
            
            # Calculate centroid
            centroid = np.mean(hull_points, axis=0)
            
            # Expand boundary points away from centroid
            expanded_points = []
            for point in hull_points:
                direction = point - centroid
                distance = np.linalg.norm(direction)
                if distance > 0:
                    unit_direction = direction / distance
                    # Expand by signal-dependent factor (0.5m to 2.0m)
                    expanded_point = point + unit_direction * signal_factor * 0.8
                    expanded_points.append(expanded_point.tolist())
                else:
                    expanded_points.append(point.tolist())
            
            # Generate room ID
            room_id = f"room_{len(expanded_points)}pts_{int(avg_signal)}"
            
            return RoomBoundary(
                room_id=room_id,
                vertices=expanded_points,
                center=(0.0, 0.0),  # Will be calculated later
                area=0.0,  # Will be calculated later
                signal_characteristics={}
            )
            
        except Exception as e:
            logger.warning(f"Failed to create room boundary: {e}")
            return None
    
    def _calculate_polygon_area(self, vertices: List[Tuple[float, float]]) -> float:
        """Calculate area of polygon using shoelace formula"""
        if len(vertices) < 3:
            return 0.0
            
        vertices = np.array(vertices)
        x = vertices[:, 0]
        y = vertices[:, 1]
        
        return 0.5 * abs(sum(x[i]*y[i+1] - x[i+1]*y[i] for i in range(-1, len(x)-1)))
        labels = clustering.labels_
        
        rooms = []
        unique_labels = set(labels)
        
        for label in unique_labels:
            if label == -1:  # Skip noise points
                continue
                
            # Get positions in this cluster
            cluster_positions = positions_2d[labels == label]
            
            if len(cluster_positions) < 3:
                continue
                
            # Create convex hull for room boundary
            try:
                hull = ConvexHull(cluster_positions)
                vertices = [(cluster_positions[i][0], cluster_positions[i][1]) 
                           for i in hull.vertices]
                
                # Calculate room characteristics
                center = np.mean(cluster_positions, axis=0)
                area = hull.volume  # In 2D, volume is area
                
                if area >= self.min_room_area:
                    # Get signal characteristics for this room
                    signal_chars = self._analyze_room_signals(cluster_positions)
                    
                    room = RoomBoundary(
                        room_id=f"room_{label}",
                        vertices=vertices,
                        center=(center[0], center[1]),
                        area=area,
                        signal_characteristics=signal_chars
                    )
                    rooms.append(room)
                    
            except Exception as e:
                logger.warning(f"Failed to create room boundary for cluster {label}: {e}")
                
        self.room_boundaries = rooms
        return rooms
        
    def _analyze_room_signals(self, positions: np.ndarray) -> Dict:
        """Analyze signal characteristics for a room"""
        signals = []
        interference = []
        multipath = []
        
        for pos in positions:
            pos_key = self._quantize_position((pos[0], pos[1], 0))
            if pos_key in self.signal_strength_map:
                measurements = self.signal_strength_map[pos_key]
                signals.extend([m['signal_strength'] for m in measurements])
                interference.extend([m['interference'] for m in measurements])
                multipath.extend([m['multipath'] for m in measurements])
                
        return {
            'avg_signal_strength': np.mean(signals) if signals else 0,
            'signal_variance': np.var(signals) if signals else 0,
            'avg_interference': np.mean(interference) if interference else 0,
            'avg_multipath': np.mean(multipath) if multipath else 0,
            'position_count': len(positions)
        }
        
    def generate_house_layout(self) -> Dict:
        """Generate complete house layout with rooms and boundaries"""
        logger.info("🏠 Generating house layout...")
        
        # Detect rooms
        rooms = self.detect_rooms()
        
        # Detect walls/boundaries
        boundaries = self.detect_walls_and_boundaries()
        
        # Generate signal heatmap
        heatmap = self.generate_signal_strength_heatmap()
        
        layout = {
            'timestamp': time.time(),
            'rooms': [
                {
                    'room_id': room.room_id,
                    'vertices': room.vertices,
                    'center': room.center,
                    'area': room.area,
                    'signal_characteristics': room.signal_characteristics
                }
                for room in rooms
            ],
            'boundaries': boundaries,
            'signal_heatmap': heatmap.tolist(),
            'mapping_bounds': self.mapping_bounds,
            'grid_resolution': self.grid_resolution,
            'calibration_status': self.get_calibration_status(),
            'stats': {
                'total_rooms': len(rooms),
                'total_boundaries': len(boundaries),
                'data_points': len(self.person_position_history),
                'signal_measurements': len(self.wifi_signal_history)
            }
        }
        
        self.house_layout = layout
        logger.info(f"✅ House layout generated: {len(rooms)} rooms, {len(boundaries)} boundaries")
        
        return layout
        
    def save_layout(self, filename: str):
        """Save the house layout to a file"""
        if not self.house_layout:
            self.generate_house_layout()
            
        with open(filename, 'w') as f:
            json.dump(self.house_layout, f, indent=2)
        logger.info(f"💾 House layout saved to {filename}")
        
    def visualize_layout(self, save_path: Optional[str] = None):
        """Create a visualization of the detected house layout"""
        if not self.house_layout:
            self.generate_house_layout()
            
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('WiFi-Based House Layout Analysis', fontsize=16)
        
        # 1. Signal Heatmap
        heatmap = np.array(self.house_layout['signal_heatmap'])
        bounds = self.house_layout['mapping_bounds']
        
        im1 = ax1.imshow(heatmap, extent=[bounds['x_min'], bounds['x_max'], 
                                         bounds['y_min'], bounds['y_max']],
                        origin='lower', cmap='viridis', alpha=0.8)
        ax1.set_title('WiFi Signal Strength Heatmap')
        ax1.set_xlabel('X Position (m)')
        ax1.set_ylabel('Y Position (m)')
        plt.colorbar(im1, ax=ax1, label='Signal Strength (dBm)')
        
        # 2. Detected Rooms
        ax2.set_xlim(bounds['x_min'], bounds['x_max'])
        ax2.set_ylim(bounds['y_min'], bounds['y_max'])
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.house_layout['rooms'])))
        for i, room in enumerate(self.house_layout['rooms']):
            vertices = np.array(room['vertices'] + [room['vertices'][0]])  # Close polygon
            ax2.plot(vertices[:, 0], vertices[:, 1], 'o-', color=colors[i], 
                    linewidth=2, markersize=4, label=f"{room['id']} ({room['area']:.1f}m²)")
            
            # Mark room center
            ax2.plot(room['center'][0], room['center'][1], 'x', color=colors[i], 
                    markersize=10, markeredgewidth=3)
            
        ax2.set_title('Detected Rooms')
        ax2.set_xlabel('X Position (m)')
        ax2.set_ylabel('Y Position (m)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Wall Boundaries
        ax3.set_xlim(bounds['x_min'], bounds['x_max'])
        ax3.set_ylim(bounds['y_min'], bounds['y_max'])
        
        for i, boundary in enumerate(self.house_layout['boundaries']):
            boundary_array = np.array(boundary + [boundary[0]])  # Close polygon
            ax3.plot(boundary_array[:, 0], boundary_array[:, 1], '-', 
                    linewidth=2, label=f'Boundary {i+1}')
            
        ax3.set_title('Detected Wall Boundaries')
        ax3.set_xlabel('X Position (m)')
        ax3.set_ylabel('Y Position (m)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Person Movement History
        if self.person_position_history:
            person_ids = set(p.person_id for p in self.person_position_history)
            colors = plt.cm.tab10(np.linspace(0, 1, len(person_ids)))
            
            for i, person_id in enumerate(person_ids):
                # Use calibrated coordinates if available
                positions = []
                for p in self.person_position_history:
                    if p.person_id == person_id and p.confidence > 70:
                        if self.is_calibrated:
                            calibrated_pos = self.transform_coordinates(p.position)
                            positions.append((calibrated_pos[0], calibrated_pos[1]))
                        else:
                            positions.append((p.position[0], p.position[1]))
                
                if positions:
                    positions = np.array(positions)
                    ax4.scatter(positions[:, 0], positions[:, 1], 
                              c=[colors[i]], alpha=0.6, s=30, 
                              label=f'Person {person_id}')
                    
                    # Draw movement path
                    if len(positions) > 1:
                        ax4.plot(positions[:, 0], positions[:, 1], 
                               color=colors[i], alpha=0.3, linewidth=1)
        
        ax4.set_title('Person Movement History')
        ax4.set_xlabel('X Position (m)')
        ax4.set_ylabel('Y Position (m)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_xlim(bounds['x_min'], bounds['x_max'])
        ax4.set_ylim(bounds['y_min'], bounds['y_max'])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"📊 Layout visualization saved to {save_path}")
            
        plt.show()

def setup_calibration_example(mapper: WiFiHouseMapper):
    """Setup example calibration points for demonstration"""
    print("\n🎯 Setting up coordinate system calibration...")
    
    # Add example calibration points (WiFi coords -> Real world coords)
    # These would normally be measured by walking to known locations
    mapper.add_calibration_point(
        wifi_coords=(0.0, 0.0, 1.5),     # WiFi system origin
        real_coords=(5.0, 3.0, 1.5),    # Real world: center of living room
        description="Living room center",
        confidence=1.0
    )
    
    mapper.add_calibration_point(
        wifi_coords=(2.0, 1.5, 1.5),    # WiFi coordinates  
        real_coords=(8.0, 4.5, 1.5),   # Real world: kitchen corner
        description="Kitchen corner",
        confidence=0.9
    )
    
    mapper.add_calibration_point(
        wifi_coords=(-1.5, -2.0, 1.5),  # WiFi coordinates
        real_coords=(2.5, 1.0, 1.5),   # Real world: bedroom entrance
        description="Bedroom entrance", 
        confidence=0.8
    )
    
    mapper.add_calibration_point(
        wifi_coords=(1.0, -1.0, 1.5),   # WiFi coordinates
        real_coords=(6.5, 2.0, 1.5),   # Real world: hallway
        description="Hallway center",
        confidence=0.7
    )
    
    # Print calibration status
    status = mapper.get_calibration_status()
    print(f"✅ Coordinate system calibrated:")
    print(f"   Points: {status['calibration_points']}")
    print(f"   RMSE: {status['calibration_rmse']:.3f}m")
    print(f"   Ready for accurate house mapping!")

def main():
    """Demo of the WiFi house mapper with coordinate system calibration"""
    logging.basicConfig(level=logging.INFO)
    
    print("🏠 WiFi House Mapper - Demo")
    print("=" * 50)
    
    mapper = WiFiHouseMapper()
    
    # Setup coordinate system calibration
    setup_calibration_example(mapper)
    
    try:
        # Start data collection
        mapper.start_data_collection()
        
        print("\n📡 Collecting WiFi and position data...")
        print("💡 Walk around your house to map different rooms")
        print("🎯 Positions will be automatically calibrated to real-world coordinates")
        print("⏱️  Collecting data for 60 seconds...")
        
        # Collect data for a while
        time.sleep(60)
        
        print("\n📊 Analyzing collected data...")
        
        # Generate layout with calibrated coordinates
        layout = mapper.generate_house_layout()
        
        print(f"\n✅ Mapping complete!")
        print(f"   📍 {layout['stats']['total_rooms']} rooms detected")
        print(f"   🧱 {layout['stats']['total_boundaries']} boundaries found") 
        print(f"   📈 {layout['stats']['data_points']} position data points")
        print(f"   📡 {layout['stats']['signal_measurements']} signal measurements")
        
        # Show calibration accuracy
        if mapper.is_calibrated:
            print(f"   🎯 Coordinate calibration RMSE: {mapper.calibration_residual:.3f}m")
        
        # Save results with calibrated coordinates
        mapper.save_layout('house_layout_calibrated.json')
        mapper.visualize_layout('house_layout_calibrated_visualization.png')
        
        print(f"\n📋 Files saved:")
        print(f"   📄 house_layout_calibrated.json")
        print(f"   📊 house_layout_calibrated_visualization.png")
        
    except KeyboardInterrupt:
        print("\n👋 Mapping stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        mapper.stop_data_collection()

if __name__ == "__main__":
    main()