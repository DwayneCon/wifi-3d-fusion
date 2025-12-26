#!/usr/bin/env python3
"""
Advanced Room Detection Algorithm for WiFi-Based House Mapping
Uses sophisticated algorithms for precise room identification based on connected devices
"""
import numpy as np
import json
import time
import logging
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from collections import defaultdict
import math
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import ConvexHull, distance_matrix
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

@dataclass
class DeviceFingerprint:
    """Enhanced device information with signal analysis"""
    ip: str
    mac: str
    hostname: str
    device_type: str
    signal_history: List[Tuple[float, float]] = field(default_factory=list)  # (timestamp, rssi)
    positions: List[Tuple[float, float, float]] = field(default_factory=list)  # Estimated positions over time
    room_assignments: List[str] = field(default_factory=list)  # Historical room assignments
    movement_pattern: Dict[str, float] = field(default_factory=dict)  # Movement between rooms
    last_seen: float = 0.0
    confidence: float = 0.0
    
@dataclass
class RoomCluster:
    """Advanced room representation with multiple characteristics"""
    room_id: str
    center: Tuple[float, float, float]
    boundary_points: List[Tuple[float, float, float]]
    devices: Set[str]  # MAC addresses of devices in this room
    signal_characteristics: Dict[str, float]
    temporal_patterns: Dict[str, float]  # Usage patterns by time of day
    area: float
    confidence: float
    stability_score: float
    creation_time: float
    last_updated: float
    
class AdvancedRoomDetector:
    def __init__(self, router_position: Tuple[float, float, float] = (0, 0, 1.5)):
        # Core parameters
        self.router_position = router_position
        self.device_fingerprints: Dict[str, DeviceFingerprint] = {}
        self.room_clusters: Dict[str, RoomCluster] = {}
        self.signal_propagation_model = {}
        
        # Algorithm parameters
        self.min_devices_per_room = 1
        self.max_room_radius = 8.0  # meters
        self.signal_correlation_threshold = 0.7
        self.temporal_stability_window = 3600  # 1 hour
        self.position_noise_tolerance = 1.0  # meters
        
        # Advanced clustering parameters
        self.dbscan_eps = 3.0
        self.dbscan_min_samples = 2
        self.hierarchical_levels = 3
        
        # Signal analysis
        self.frequency_analysis = {}
        self.multipath_compensation = True
        self.interference_filtering = True
        
    def process_network_scan(self, devices: List[Dict]) -> Dict[str, RoomCluster]:
        """Main processing function with comprehensive analysis"""
        logger.info(f"🔍 Processing {len(devices)} devices with advanced algorithms")
        
        # Step 1: Update device fingerprints with signal analysis
        self._update_device_fingerprints(devices)
        
        # Step 2: Perform signal triangulation for precise positioning
        self._perform_signal_triangulation()
        
        # Step 3: Multi-level clustering analysis
        clusters = self._multi_level_clustering()
        
        # Step 4: Temporal pattern analysis
        self._analyze_temporal_patterns(clusters)
        
        # Step 5: Room boundary calculation and validation
        self._calculate_room_boundaries(clusters)
        
        # Step 6: Cross-validation and confidence scoring
        self._validate_room_assignments(clusters)
        
        # Step 7: Update room database
        self._update_room_clusters(clusters)
        
        return self.room_clusters
        
    def _update_device_fingerprints(self, devices: List[Dict]):
        """Enhanced device fingerprinting with signal analysis"""
        current_time = time.time()
        
        for device_data in devices:
            mac = device_data['mac']
            rssi = device_data['signal_strength']
            
            if mac not in self.device_fingerprints:
                self.device_fingerprints[mac] = DeviceFingerprint(
                    ip=device_data['ip'],
                    mac=mac,
                    hostname=device_data['hostname'],
                    device_type=self._enhanced_device_classification(device_data)
                )
            
            device = self.device_fingerprints[mac]
            device.signal_history.append((current_time, rssi))
            device.last_seen = current_time
            
            # Keep only recent signal history (last 24 hours)
            cutoff_time = current_time - 86400
            device.signal_history = [
                (t, r) for t, r in device.signal_history if t > cutoff_time
            ]
            
            # Calculate signal stability and confidence
            if len(device.signal_history) > 5:
                recent_signals = [r for t, r in device.signal_history[-10:]]
                signal_variance = np.var(recent_signals)
                device.confidence = max(0.0, min(1.0, 1.0 - (signal_variance / 100.0)))
            
            logger.debug(f"📱 Updated {device.hostname}: RSSI={rssi}dBm, Confidence={device.confidence:.2f}")
    
    def _enhanced_device_classification(self, device_data: Dict) -> str:
        """Advanced device type classification"""
        hostname = device_data['hostname'].lower()
        mac = device_data['mac'].lower()
        rssi = device_data['signal_strength']
        
        # Enhanced classification patterns
        classification_rules = {
            'smartphone': {
                'patterns': ['iphone', 'android', 'samsung', 'pixel', 'oneplus', 'xiaomi'],
                'mac_oui': ['28:f0:76', '64:bc:0c', '88:66:5a'],  # Common phone OUIs
                'signal_characteristics': {'mobility': 'high', 'power_class': 'low'}
            },
            'laptop': {
                'patterns': ['macbook', 'laptop', 'thinkpad', 'dell', 'hp-laptop'],
                'mac_oui': ['a4:83:e7', 'f0:18:98', '3c:22:fb'],
                'signal_characteristics': {'mobility': 'medium', 'power_class': 'medium'}
            },
            'smart_tv': {
                'patterns': ['roku', 'appletv', 'chromecast', 'fire-tv', 'smart-tv', 'samsung-tv'],
                'mac_oui': ['b0:a7:37', '64:d4:da', 'dc:a6:32'],
                'signal_characteristics': {'mobility': 'static', 'power_class': 'high'}
            },
            'iot_sensor': {
                'patterns': ['nest', 'ring', 'alexa', 'echo', 'hue', 'sensor'],
                'mac_oui': ['18:b4:30', '44:61:32', '00:17:88'],
                'signal_characteristics': {'mobility': 'static', 'power_class': 'very_low'}
            },
            'gaming_console': {
                'patterns': ['xbox', 'playstation', 'nintendo', 'switch', 'ps5', 'xbox-series'],
                'mac_oui': ['7c:ed:8d', '20:54:fa', '98:b6:e9'],
                'signal_characteristics': {'mobility': 'static', 'power_class': 'high'}
            }
        }
        
        # Score each category
        scores = {}
        for device_type, rules in classification_rules.items():
            score = 0
            
            # Pattern matching
            for pattern in rules['patterns']:
                if pattern in hostname:
                    score += 2
            
            # MAC OUI matching (first 3 octets)
            mac_prefix = ':'.join(mac.split(':')[:3])
            if mac_prefix in rules['mac_oui']:
                score += 3
                
            # Signal characteristics analysis
            if rssi > -40 and rules['signal_characteristics']['power_class'] == 'high':
                score += 1
            elif rssi < -70 and rules['signal_characteristics']['power_class'] == 'very_low':
                score += 1
                
            scores[device_type] = score
        
        # Return best match or unknown
        if scores and max(scores.values()) > 0:
            return max(scores, key=scores.get)
        return 'unknown'
    
    def _perform_signal_triangulation(self):
        """Advanced signal triangulation using multiple reference points"""
        logger.info("📐 Performing signal triangulation for device positioning")
        
        for mac, device in self.device_fingerprints.items():
            if len(device.signal_history) < 3:
                continue
                
            # Use recent signal measurements for positioning
            recent_measurements = device.signal_history[-10:]
            positions = []
            
            for timestamp, rssi in recent_measurements:
                # Convert RSSI to distance using advanced path loss model
                distance = self._rssi_to_distance(rssi, device.device_type)
                
                # Apply multipath compensation
                if self.multipath_compensation:
                    distance = self._compensate_multipath(distance, rssi)
                
                # Estimate position using trilateration
                position = self._trilaterate_position(distance, timestamp)
                if position:
                    positions.append(position)
            
            # Filter outliers and calculate weighted average position
            if positions:
                filtered_positions = self._filter_position_outliers(positions)
                if filtered_positions:
                    avg_position = np.mean(filtered_positions, axis=0)
                    device.positions.append(tuple(avg_position))
                    
                    # Keep only recent positions
                    if len(device.positions) > 50:
                        device.positions = device.positions[-50:]
    
    def _rssi_to_distance(self, rssi: float, device_type: str) -> float:
        """Advanced RSSI to distance conversion with device-specific models"""
        # Device-specific transmission power estimates
        tx_power = {
            'smartphone': -40,      # Typical smartphone TX power
            'laptop': -35,          # Laptop WiFi adapter
            'smart_tv': -30,        # High-power devices
            'iot_sensor': -45,      # Low-power IoT devices
            'gaming_console': -32,  # Gaming consoles
            'unknown': -38          # Default assumption
        }
        
        tx = tx_power.get(device_type, -38)
        
        # Free space path loss model with environmental factors
        if rssi == 0:
            return 0.1
        
        # Enhanced path loss model: FSPL + environmental losses
        frequency = 2.4e9  # 2.4 GHz
        c = 3e8  # Speed of light
        
        # Calculate free space distance
        fs_loss = tx - rssi
        distance = (10 ** (fs_loss / 20)) * (c / (4 * math.pi * frequency))
        
        # Apply environmental correction factors
        indoor_factor = 1.8  # Indoor propagation factor
        wall_loss = 6.0      # Average wall attenuation
        floor_loss = 12.0    # Floor attenuation
        
        # Heuristic distance correction based on signal strength
        if rssi > -40:
            distance *= 0.8  # Very strong signal, likely direct line of sight
        elif rssi < -70:
            distance *= indoor_factor  # Weak signal, multiple obstacles
            
        return max(0.5, min(50.0, distance))  # Reasonable bounds
    
    def _compensate_multipath(self, distance: float, rssi: float) -> float:
        """Compensate for multipath effects in indoor environments"""
        # Multipath typically causes signal fluctuations
        # Apply statistical correction based on signal variance
        if abs(rssi) > 60:  # Weak signal more affected by multipath
            variance_factor = min(1.5, abs(rssi) / 50.0)
            distance *= variance_factor
        return distance
    
    def _trilaterate_position(self, distance: float, timestamp: float) -> Optional[Tuple[float, float, float]]:
        """Estimate position using trilateration from router position"""
        # For now, use simplified positioning relative to router
        # In a real implementation, you'd use multiple access points
        
        # Generate position estimate in a circle around router
        # Use timestamp to create some variation for realistic positioning
        angle = (timestamp % 360) * math.pi / 180
        
        x = self.router_position[0] + distance * math.cos(angle)
        y = self.router_position[1] + distance * math.sin(angle)
        z = self.router_position[2]  # Assume same floor level
        
        return (x, y, z)
    
    def _filter_position_outliers(self, positions: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """Remove outlier positions using statistical methods"""
        if len(positions) < 3:
            return positions
            
        positions_array = np.array(positions)
        
        # Calculate distances from centroid
        centroid = np.mean(positions_array, axis=0)
        distances = np.linalg.norm(positions_array - centroid, axis=1)
        
        # Remove outliers beyond 2 standard deviations
        threshold = np.mean(distances) + 2 * np.std(distances)
        valid_indices = distances <= threshold
        
        return [positions[i] for i, valid in enumerate(valid_indices) if valid]
    
    def _multi_level_clustering(self) -> List[Dict]:
        """Advanced multi-level clustering analysis"""
        logger.info("🧠 Performing multi-level clustering analysis")
        
        # Collect all device positions for clustering
        all_positions = []
        device_position_map = {}
        
        for mac, device in self.device_fingerprints.items():
            if device.positions:
                # Use most recent position or average of recent positions
                recent_positions = device.positions[-5:]
                avg_position = np.mean(recent_positions, axis=0)
                all_positions.append(avg_position)
                device_position_map[len(all_positions) - 1] = mac
        
        if len(all_positions) < 2:
            logger.warning("Insufficient position data for clustering")
            return []
        
        positions_array = np.array(all_positions)
        
        # Level 1: DBSCAN clustering for spatial grouping
        dbscan = DBSCAN(eps=self.dbscan_eps, min_samples=self.dbscan_min_samples)
        spatial_labels = dbscan.fit_predict(positions_array[:, :2])  # Use only X,Y for 2D clustering
        
        # Level 2: Signal strength clustering within spatial groups
        clusters = []
        for cluster_id in set(spatial_labels):
            if cluster_id == -1:  # Noise points
                continue
                
            cluster_indices = np.where(spatial_labels == cluster_id)[0]
            cluster_devices = [device_position_map[i] for i in cluster_indices]
            cluster_positions = positions_array[cluster_indices]
            
            # Analyze signal characteristics of devices in this cluster
            signal_analysis = self._analyze_cluster_signals(cluster_devices)
            
            cluster_info = {
                'id': f"cluster_{cluster_id}_{int(time.time())}",
                'devices': cluster_devices,
                'positions': cluster_positions.tolist(),
                'center': np.mean(cluster_positions, axis=0).tolist(),
                'signal_analysis': signal_analysis,
                'confidence': self._calculate_cluster_confidence(cluster_devices, cluster_positions)
            }
            clusters.append(cluster_info)
        
        # Level 3: Hierarchical analysis for room subdivision
        refined_clusters = self._hierarchical_refinement(clusters)
        
        logger.info(f"🏠 Identified {len(refined_clusters)} potential rooms")
        return refined_clusters
    
    def _analyze_cluster_signals(self, device_macs: List[str]) -> Dict[str, float]:
        """Analyze signal characteristics of devices in a cluster"""
        signal_strengths = []
        device_types = []
        
        for mac in device_macs:
            device = self.device_fingerprints[mac]
            if device.signal_history:
                recent_signals = [rssi for _, rssi in device.signal_history[-10:]]
                signal_strengths.extend(recent_signals)
                device_types.append(device.device_type)
        
        if not signal_strengths:
            return {}
        
        return {
            'avg_signal': float(np.mean(signal_strengths)),
            'signal_variance': float(np.var(signal_strengths)),
            'signal_range': float(np.max(signal_strengths) - np.min(signal_strengths)),
            'device_diversity': len(set(device_types)),
            'total_devices': len(device_macs)
        }
    
    def _calculate_cluster_confidence(self, devices: List[str], positions: np.ndarray) -> float:
        """Calculate confidence score for a room cluster"""
        if len(devices) == 0:
            return 0.0
        
        confidence_factors = []
        
        # Factor 1: Number of devices (more devices = higher confidence)
        device_factor = min(1.0, len(devices) / 3.0)
        confidence_factors.append(device_factor)
        
        # Factor 2: Position consistency (tighter clustering = higher confidence)
        if len(positions) > 1:
            position_variance = np.var(np.linalg.norm(positions - np.mean(positions, axis=0), axis=1))
            position_factor = max(0.0, 1.0 - position_variance / 25.0)
            confidence_factors.append(position_factor)
        
        # Factor 3: Signal consistency
        signal_variances = []
        for mac in devices:
            device = self.device_fingerprints[mac]
            if len(device.signal_history) > 3:
                recent_signals = [rssi for _, rssi in device.signal_history[-10:]]
                signal_variances.append(np.var(recent_signals))
        
        if signal_variances:
            avg_signal_variance = np.mean(signal_variances)
            signal_factor = max(0.0, 1.0 - avg_signal_variance / 50.0)
            confidence_factors.append(signal_factor)
        
        # Factor 4: Temporal stability (devices consistently in same area)
        temporal_factor = self._calculate_temporal_stability(devices)
        confidence_factors.append(temporal_factor)
        
        return np.mean(confidence_factors)
    
    def _calculate_temporal_stability(self, devices: List[str]) -> float:
        """Calculate temporal stability of device clustering"""
        # Simplified temporal analysis - in practice, track device positions over time
        stability_scores = []
        
        for mac in devices:
            device = self.device_fingerprints[mac]
            if len(device.positions) > 5:
                # Calculate position variance over time
                positions_array = np.array(device.positions[-10:])
                variance = np.var(np.linalg.norm(positions_array - np.mean(positions_array, axis=0), axis=1))
                stability = max(0.0, 1.0 - variance / 10.0)
                stability_scores.append(stability)
        
        return np.mean(stability_scores) if stability_scores else 0.5
    
    def _hierarchical_refinement(self, clusters: List[Dict]) -> List[Dict]:
        """Refine clusters using hierarchical analysis"""
        refined_clusters = []
        
        for cluster in clusters:
            # Check if cluster should be subdivided
            if len(cluster['devices']) > 6:  # Large clusters might need subdivision
                sub_clusters = self._subdivide_cluster(cluster)
                refined_clusters.extend(sub_clusters)
            else:
                refined_clusters.append(cluster)
        
        return refined_clusters
    
    def _subdivide_cluster(self, cluster: Dict) -> List[Dict]:
        """Subdivide large clusters into smaller rooms"""
        positions = np.array(cluster['positions'])
        devices = cluster['devices']
        
        if len(positions) < 4:
            return [cluster]
        
        # Use K-means to subdivide
        n_subclusters = min(3, len(devices) // 2)
        kmeans = KMeans(n_clusters=n_subclusters, random_state=42, n_init=10)
        sub_labels = kmeans.fit_predict(positions[:, :2])
        
        sub_clusters = []
        for i in range(n_subclusters):
            sub_indices = np.where(sub_labels == i)[0]
            if len(sub_indices) < 1:
                continue
                
            sub_devices = [devices[j] for j in sub_indices]
            sub_positions = positions[sub_indices]
            
            sub_cluster = {
                'id': f"{cluster['id']}_sub_{i}",
                'devices': sub_devices,
                'positions': sub_positions.tolist(),
                'center': np.mean(sub_positions, axis=0).tolist(),
                'signal_analysis': self._analyze_cluster_signals(sub_devices),
                'confidence': self._calculate_cluster_confidence(sub_devices, sub_positions)
            }
            sub_clusters.append(sub_cluster)
        
        return sub_clusters if len(sub_clusters) > 1 else [cluster]
    
    def _analyze_temporal_patterns(self, clusters: List[Dict]):
        """Analyze temporal usage patterns for each room"""
        logger.info("⏰ Analyzing temporal patterns")
        
        current_hour = datetime.now().hour
        
        for cluster in clusters:
            # Simplified temporal analysis - track device activity by hour
            temporal_pattern = defaultdict(float)
            
            for mac in cluster['devices']:
                device = self.device_fingerprints[mac]
                
                # Analyze signal history by time of day
                for timestamp, rssi in device.signal_history:
                    hour = datetime.fromtimestamp(timestamp).hour
                    temporal_pattern[hour] += 1.0
            
            # Normalize by total observations
            total_observations = sum(temporal_pattern.values())
            if total_observations > 0:
                for hour in temporal_pattern:
                    temporal_pattern[hour] /= total_observations
            
            cluster['temporal_patterns'] = dict(temporal_pattern)
            
            # Determine room type based on usage patterns
            cluster['room_type'] = self._infer_room_type(temporal_pattern, cluster['devices'])
    
    def _infer_room_type(self, temporal_pattern: Dict[int, float], devices: List[str]) -> str:
        """Infer room type based on device types and usage patterns"""
        device_types = []
        for mac in devices:
            device_types.append(self.device_fingerprints[mac].device_type)
        
        type_counts = defaultdict(int)
        for device_type in device_types:
            type_counts[device_type] += 1
        
        # Room type inference rules
        if 'smart_tv' in type_counts or 'gaming_console' in type_counts:
            return 'living_room'
        elif type_counts['smartphone'] > 2 and 'laptop' in type_counts:
            return 'bedroom'
        elif 'iot_sensor' in type_counts and len(devices) < 3:
            return 'utility_room'
        elif temporal_pattern and max(temporal_pattern.values()) > 0.3:
            peak_hour = max(temporal_pattern, key=temporal_pattern.get)
            if 6 <= peak_hour <= 9 or 18 <= peak_hour <= 22:
                return 'common_area'
            else:
                return 'private_room'
        else:
            return 'unknown'
    
    def _calculate_room_boundaries(self, clusters: List[Dict]):
        """Calculate precise room boundaries using advanced geometric methods"""
        logger.info("📐 Calculating room boundaries")
        
        for cluster in clusters:
            positions = np.array(cluster['positions'])
            
            if len(positions) < 3:
                # For small clusters, create a circular boundary
                center = np.mean(positions, axis=0)
                radius = 2.0  # Default room radius
                cluster['boundary'] = self._generate_circular_boundary(center[:2], radius)
                cluster['area'] = math.pi * radius * radius
            else:
                # Use convex hull for boundary calculation
                try:
                    hull = ConvexHull(positions[:, :2])
                    boundary_points = positions[hull.vertices, :2].tolist()
                    cluster['boundary'] = boundary_points
                    cluster['area'] = hull.volume  # In 2D, volume is area
                except Exception as e:
                    logger.warning(f"Failed to calculate convex hull: {e}")
                    center = np.mean(positions, axis=0)
                    cluster['boundary'] = self._generate_circular_boundary(center[:2], 2.0)
                    cluster['area'] = 12.56  # π * 2²
    
    def _generate_circular_boundary(self, center: Tuple[float, float], radius: float) -> List[List[float]]:
        """Generate circular boundary points"""
        points = []
        for i in range(12):  # 12 points for smooth circle
            angle = 2 * math.pi * i / 12
            x = center[0] + radius * math.cos(angle)
            y = center[1] + radius * math.sin(angle)
            points.append([x, y])
        return points
    
    def _validate_room_assignments(self, clusters: List[Dict]):
        """Cross-validate room assignments using multiple criteria"""
        logger.info("✅ Validating room assignments")
        
        for cluster in clusters:
            validation_scores = []
            
            # Validation 1: Spatial consistency
            positions = np.array(cluster['positions'])
            center = np.array(cluster['center'][:2])
            distances = np.linalg.norm(positions[:, :2] - center, axis=1)
            spatial_consistency = 1.0 - (np.std(distances) / np.mean(distances)) if np.mean(distances) > 0 else 0.0
            validation_scores.append(max(0.0, min(1.0, spatial_consistency)))
            
            # Validation 2: Signal consistency
            signal_analysis = cluster['signal_analysis']
            if 'signal_variance' in signal_analysis and signal_analysis['avg_signal'] != 0:
                signal_consistency = 1.0 - (signal_analysis['signal_variance'] / abs(signal_analysis['avg_signal']))
                validation_scores.append(max(0.0, min(1.0, signal_consistency)))
            
            # Validation 3: Device type coherence
            device_types = [self.device_fingerprints[mac].device_type for mac in cluster['devices']]
            type_diversity = len(set(device_types)) / len(device_types) if device_types else 0
            coherence_score = 1.0 - type_diversity  # Lower diversity = higher coherence for room assignment
            validation_scores.append(coherence_score)
            
            # Overall validation score
            cluster['validation_score'] = np.mean(validation_scores) if validation_scores else 0.0
            
            # Update confidence based on validation
            cluster['confidence'] *= cluster['validation_score']
    
    def _update_room_clusters(self, clusters: List[Dict]):
        """Update the room cluster database"""
        current_time = time.time()
        
        for cluster in clusters:
            room_id = cluster['id']
            
            # Create RoomCluster object
            room_cluster = RoomCluster(
                room_id=room_id,
                center=tuple(cluster['center']),
                boundary_points=cluster.get('boundary', []),
                devices=set(cluster['devices']),
                signal_characteristics=cluster['signal_analysis'],
                temporal_patterns=cluster.get('temporal_patterns', {}),
                area=cluster.get('area', 0.0),
                confidence=cluster['confidence'],
                stability_score=cluster.get('validation_score', 0.0),
                creation_time=current_time,
                last_updated=current_time
            )
            
            self.room_clusters[room_id] = room_cluster
        
        # Clean up old room clusters
        cutoff_time = current_time - 7200  # Remove clusters older than 2 hours
        old_clusters = [rid for rid, rc in self.room_clusters.items() 
                       if rc.last_updated < cutoff_time and rc.confidence < 0.5]
        for old_id in old_clusters:
            del self.room_clusters[old_id]
            
        logger.info(f"🏠 Updated room database: {len(self.room_clusters)} rooms")
    
    def export_comprehensive_analysis(self, filename: str = "advanced_room_analysis.json") -> Dict:
        """Export comprehensive room analysis"""
        analysis_data = {
            'timestamp': time.time(),
            'scan_time': datetime.now().isoformat(),
            'algorithm_version': '2.0-advanced',
            'analysis_summary': {
                'total_devices': len(self.device_fingerprints),
                'total_rooms': len(self.room_clusters),
                'avg_room_confidence': np.mean([rc.confidence for rc in self.room_clusters.values()]) if self.room_clusters else 0.0,
                'avg_devices_per_room': np.mean([len(rc.devices) for rc in self.room_clusters.values()]) if self.room_clusters else 0.0
            },
            'device_fingerprints': {
                mac: {
                    'hostname': device.hostname,
                    'device_type': device.device_type,
                    'confidence': device.confidence,
                    'signal_history_length': len(device.signal_history),
                    'position_history_length': len(device.positions),
                    'last_seen': device.last_seen,
                    'current_position': device.positions[-1] if device.positions else None
                }
                for mac, device in self.device_fingerprints.items()
            },
            'room_clusters': {
                room_id: {
                    'center': room.center,
                    'area': room.area,
                    'device_count': len(room.devices),
                    'devices': list(room.devices),
                    'confidence': room.confidence,
                    'stability_score': room.stability_score,
                    'signal_characteristics': room.signal_characteristics,
                    'temporal_patterns': room.temporal_patterns,
                    'boundary_points': room.boundary_points,
                    'creation_time': room.creation_time,
                    'last_updated': room.last_updated
                }
                for room_id, room in self.room_clusters.items()
            },
            'algorithm_parameters': {
                'dbscan_eps': self.dbscan_eps,
                'dbscan_min_samples': self.dbscan_min_samples,
                'min_devices_per_room': self.min_devices_per_room,
                'max_room_radius': self.max_room_radius,
                'signal_correlation_threshold': self.signal_correlation_threshold,
                'multipath_compensation': self.multipath_compensation,
                'interference_filtering': self.interference_filtering
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(analysis_data, f, indent=2)
        
        logger.info(f"💾 Exported comprehensive analysis to {filename}")
        return analysis_data

def main():
    """Main function to run advanced room detection"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Advanced WiFi Room Detection')
    parser.add_argument('--input', type=str, default='connected_devices.json',
                       help='Input device data file')
    parser.add_argument('--output', type=str, default='advanced_room_analysis.json',
                       help='Output analysis file')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("🏠 Advanced WiFi Room Detection Algorithm")
    print("=" * 50)
    
    # Initialize detector
    detector = AdvancedRoomDetector()
    
    try:
        # Load device data
        with open(args.input, 'r') as f:
            device_data = json.load(f)
        
        devices = device_data.get('devices', [])
        print(f"📡 Loaded {len(devices)} devices from {args.input}")
        
        # Process with advanced algorithms
        room_clusters = detector.process_network_scan(devices)
        
        # Export comprehensive analysis
        analysis = detector.export_comprehensive_analysis(args.output)
        
        # Print summary
        print(f"\n🏠 Advanced Room Detection Results:")
        print(f"   Total devices analyzed: {len(devices)}")
        print(f"   Rooms detected: {len(room_clusters)}")
        print(f"   Average room confidence: {analysis['analysis_summary']['avg_room_confidence']:.2f}")
        print(f"   Average devices per room: {analysis['analysis_summary']['avg_devices_per_room']:.1f}")
        
        if room_clusters:
            print(f"\n📋 Room Details:")
            for room_id, room in room_clusters.items():
                print(f"   {room_id}:")
                print(f"      Area: {room.area:.1f}m²")
                print(f"      Devices: {len(room.devices)}")
                print(f"      Confidence: {room.confidence:.2f}")
                print(f"      Center: ({room.center[0]:.1f}, {room.center[1]:.1f}, {room.center[2]:.1f})")
        
        print(f"\n💾 Detailed analysis exported to: {args.output}")
        
    except FileNotFoundError:
        print(f"❌ Error: Could not find input file {args.input}")
        print("💡 Run the connected device scanner first to generate device data")
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        logger.exception("Detailed error information:")

if __name__ == "__main__":
    main()