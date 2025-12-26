#!/usr/bin/env python3
"""
Live Person Detection Data Generator
Generates realistic moving person detection data for the WiFi 3D fusion system
"""

import json
import time
import numpy as np
import threading
from datetime import datetime
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)

class LivePersonGenerator:
    """Generates realistic live person detection data"""
    
    def __init__(self, output_file: str = "data.json"):
        self.output_file = output_file
        self.running = False
        self.update_thread = None
        self.frame_id = 0
        self.persons = {}  # person_id -> person state
        self.update_interval = 0.1  # 10 FPS
        
        # Simulation parameters
        self.room_bounds = {
            'x_min': 0.0, 'x_max': 4.0,
            'y_min': -2.0, 'y_max': 2.0,
            'z_min': 8.0, 'z_max': 11.0
        }
        
        # Sleep detection parameters
        self.sleep_detection_enabled = True
        self.breathing_amplitude = 0.01  # Subtle breathing movement
        self.sleep_confidence_threshold = 45.0  # Lower threshold for sleeping
        
        # Initialize some people
        self.initialize_persons()
        
    def initialize_persons(self):
        """Initialize some moving persons"""
        # Person 1 - walking around living area
        self.persons[266] = {
            'id': 266,
            'position': [2.0, 0.5, 9.0],
            'velocity': [0.2, 0.1, 0.0],
            'confidence': 75.0,
            'path_type': 'random_walk',
            'last_update': time.time()
        }
        
        # Person 2 - different movement pattern
        self.persons[23] = {
            'id': 23,
            'position': [1.5, -0.3, 9.5],
            'velocity': [-0.15, 0.25, 0.0],
            'confidence': 74.0,
            'path_type': 'circular',
            'phase': 0.0,
            'last_update': time.time()
        }
        
        # Person 3 - sleeping person with breathing pattern
        self.persons[101] = {
            'id': 101,
            'position': [3.2, 1.2, 9.2],  # Bed position
            'velocity': [0.0, 0.0, 0.0],
            'confidence': 55.0,  # Lower confidence for sleeping
            'path_type': 'sleeping',
            'breathing_phase': 0.0,
            'sleep_duration': 0.0,
            'last_update': time.time()
        }
        
    def update_person_position(self, person_id: int, person: Dict):
        """Update a person's position based on their movement pattern"""
        current_time = time.time()
        dt = current_time - person['last_update']
        
        if person['path_type'] == 'random_walk':
            # Random walk with bounds checking
            pos = person['position']
            vel = person['velocity']
            
            # Update position
            new_pos = [
                pos[0] + vel[0] * dt,
                pos[1] + vel[1] * dt,
                pos[2] + vel[2] * dt
            ]
            
            # Bounce off boundaries and add some randomness
            if new_pos[0] <= self.room_bounds['x_min'] or new_pos[0] >= self.room_bounds['x_max']:
                vel[0] = -vel[0] + np.random.normal(0, 0.1)
            if new_pos[1] <= self.room_bounds['y_min'] or new_pos[1] >= self.room_bounds['y_max']:
                vel[1] = -vel[1] + np.random.normal(0, 0.1)
            if new_pos[2] <= self.room_bounds['z_min'] or new_pos[2] >= self.room_bounds['z_max']:
                vel[2] = -vel[2] + np.random.normal(0, 0.05)
                
            # Clamp position to bounds
            new_pos[0] = np.clip(new_pos[0], self.room_bounds['x_min'], self.room_bounds['x_max'])
            new_pos[1] = np.clip(new_pos[1], self.room_bounds['y_min'], self.room_bounds['y_max'])
            new_pos[2] = np.clip(new_pos[2], self.room_bounds['z_min'], self.room_bounds['z_max'])
            
            # Add small random velocity changes
            vel[0] += np.random.normal(0, 0.02)
            vel[1] += np.random.normal(0, 0.02)
            vel[2] += np.random.normal(0, 0.01)
            
            # Limit velocity
            speed_limit = 0.5
            for i in range(3):
                vel[i] = np.clip(vel[i], -speed_limit, speed_limit)
                
            person['position'] = new_pos
            person['velocity'] = vel
            
        elif person['path_type'] == 'circular':
            # Circular movement pattern
            person['phase'] += dt * 0.5  # Control speed
            center_x = 2.0
            center_z = 9.5
            radius = 1.2
            
            person['position'] = [
                center_x + radius * np.cos(person['phase']),
                person['position'][1] + np.random.normal(0, 0.02),  # Small Y variation
                center_z + radius * np.sin(person['phase'])
            ]
            
        elif person['path_type'] == 'sleeping':
            # Sleeping person with subtle breathing pattern
            person['breathing_phase'] += dt * 0.3  # Breathing rate ~18 breaths/min
            person['sleep_duration'] += dt
            
            # Base position remains mostly static
            base_pos = person['position'].copy()
            
            # Subtle breathing movement (chest rise/fall)
            breathing_offset = self.breathing_amplitude * np.sin(person['breathing_phase'])
            
            # Occasional sleep movement (rolling over, repositioning)
            if person['sleep_duration'] > 30:  # Every 30 seconds, small movement
                if np.random.random() < 0.02:  # 2% chance per frame
                    base_pos[0] += np.random.normal(0, 0.05)  # Small position shift
                    base_pos[1] += np.random.normal(0, 0.02)
                    person['sleep_duration'] = 0  # Reset sleep timer
                    
            person['position'] = [
                base_pos[0],
                base_pos[1] + breathing_offset,  # Breathing in Y axis
                base_pos[2]
            ]
            
            # Sleep reduces confidence over time, but not below threshold
            person['confidence'] = max(
                self.sleep_confidence_threshold,
                person['confidence'] + np.random.normal(-0.5, 1.0)  # Slow confidence decay
            )
            
        # Add small random confidence variation
        person['confidence'] = np.clip(
            person['confidence'] + np.random.normal(0, 2.0),
            65.0, 95.0
        )
        
        person['last_update'] = current_time
        
    def generate_skeleton(self, person_id: int, position: List[float]) -> List[List[float]]:
        """Generate realistic skeleton data for a person"""
        base_x, base_y, base_z = position
        
        # Basic humanoid skeleton with 25 joints
        skeleton = []
        
        # Head area
        skeleton.append([base_x, base_y, base_z + 1.5])  # Head top
        skeleton.append([base_x, base_y, base_z + 1.3])  # Neck
        skeleton.append([base_x, base_y, base_z + 1.2])  # Upper torso
        
        # Arms
        skeleton.append([base_x - 0.3, base_y, base_z + 1.2])  # Left shoulder
        skeleton.append([base_x + 0.3, base_y, base_z + 1.2])  # Right shoulder
        skeleton.append([base_x, base_y, base_z + 1.0])  # Torso center
        
        # Add some movement variation
        t = time.time() * 2.0 + person_id * 0.5
        arm_swing = 0.1 * np.sin(t)
        
        skeleton.append([base_x - 0.2 + arm_swing, base_y, base_z + 0.8])  # Left elbow
        skeleton.append([base_x + 0.2 - arm_swing, base_y, base_z + 0.8])  # Right elbow
        skeleton.append([base_x, base_y, base_z + 0.6])  # Lower torso
        skeleton.append([base_x - 0.1, base_y, base_z + 0.9])  # Left hand
        skeleton.append([base_x + 0.1, base_y, base_z + 0.9])  # Right hand
        
        # Legs
        skeleton.append([base_x - 0.1, base_y, base_z + 0.4])  # Left hip
        skeleton.append([base_x + 0.1, base_y, base_z + 0.4])  # Right hip
        
        leg_movement = 0.05 * np.cos(t)
        skeleton.append([base_x - 0.1 + leg_movement, base_y, base_z + 0.2])  # Left knee
        skeleton.append([base_x + 0.1 - leg_movement, base_y, base_z + 0.2])  # Right knee
        skeleton.append([base_x - 0.1, base_y, base_z])  # Left ankle
        skeleton.append([base_x + 0.1, base_y, base_z])  # Right ankle
        skeleton.append([base_x, base_y, base_z + 0.4])  # Hip center
        skeleton.append([base_x, base_y, base_z + 0.1])  # Foot center
        
        # Add extra joints to reach 25 total
        skeleton.append([base_x - 0.05, base_y, base_z + 1.15])  # Left shoulder blade
        skeleton.append([base_x + 0.05, base_y, base_z + 1.15])  # Right shoulder blade
        skeleton.append([base_x, base_y, base_z + 0.8])  # Spine center
        skeleton.append([base_x - 0.08, base_y, base_z + 0.3])  # Left thigh
        skeleton.append([base_x + 0.08, base_y, base_z + 0.3])  # Right thigh
        skeleton.append([base_x - 0.05, base_y, base_z + 0.05])  # Left foot
        skeleton.append([base_x + 0.05, base_y, base_z + 0.05])  # Right foot
        
        return skeleton
        
    def generate_frame_data(self) -> Dict:
        """Generate a complete frame of detection data"""
        current_time = time.time()
        
        # Update all person positions
        for person_id, person in self.persons.items():
            self.update_person_position(person_id, person)
            
        # Create persons data
        persons_data = []
        skeletons_data = []
        
        for person_id, person in self.persons.items():
            skeleton = self.generate_skeleton(person_id, person['position'])
            
            person_data = {
                'id': person['id'],
                'position': person['position'],
                'confidence': person['confidence'],
                'timestamp': current_time,
                'signal_strength': 25.0 + np.random.normal(0, 2.0),
                'skeleton': skeleton
            }
            
            persons_data.append(person_data)
            skeletons_data.append(skeleton)
            
        # Generate activity log
        activity_log = []
        current_time_str = datetime.now().strftime("%H:%M:%S")
        for person in persons_data:
            activity_log.append({
                'timestamp': current_time_str,
                'message': f"Person #{person['id']} detected with {person['confidence']:.1f}% confidence"
            })
            
        # Create the complete frame data structure
        frame_data = {
            'frame_id': self.frame_id,
            'timestamp': current_time,
            'persons': persons_data,
            'metrics': {
                'environment': {
                    'signal_variance': 0.25 + np.random.normal(0, 0.05),
                    'frame_time': self.update_interval,
                    'activity': min(len(persons_data) / 3.0, 1.0),
                    'noise_floor': 0.05 + np.random.normal(0, 0.01)
                },
                'performance': {
                    'fps': 1.0 / self.update_interval,
                    'processing_time': np.random.uniform(1.0, 3.0),
                    'frame_time': self.update_interval * 1000,
                    'uptime': current_time - self.start_time,
                    'person_count': len(persons_data)
                }
            },
            'status': 'active',
            'fps': 1.0 / self.update_interval,
            'data_rate': (1.0 / self.update_interval) * 10,
            'signal_strength': -30.0 + np.random.normal(0, 5.0),
            'csi_active': False,
            'csi_data': [],
            'skeletons': skeletons_data,
            'activity': activity_log[-10:],  # Last 10 activities
            'system_metrics': {
                'cpu_usage': 20.0 + np.random.normal(0, 5.0),
                'memory_usage': 2.5 + np.random.normal(0, 0.5),
                'disk_io': np.random.uniform(20.0, 40.0),
                'network_io': np.random.uniform(5.0, 15.0),
                'temperature': 45.0 + np.random.normal(0, 3.0),
                'uptime': current_time - self.start_time
            },
            'environmental_analysis': {
                'interference_level': np.random.uniform(0.6, 0.9),
                'multipath_effects': np.random.uniform(0.001, 0.01),
                'doppler_shift': np.random.normal(0, 3.0),
                'snr_db': 20.0 + np.random.normal(0, 5.0),
                'channel_quality': 'EXCELLENT'
            },
            'detection_analytics': {
                'total_detections': len(persons_data),
                'average_confidence': np.mean([p['confidence'] for p in persons_data]),
                'tracking_stability': np.random.uniform(0.8, 0.95),
                'false_positive_rate': np.random.uniform(0.05, 0.15),
                'detection_range_m': np.random.uniform(8.0, 12.0)
            }
        }
        
        self.frame_id += 1
        return frame_data
        
    def start_generation(self):
        """Start generating live data"""
        if self.running:
            return
            
        logger.info("🚀 Starting live person detection data generation...")
        self.running = True
        self.start_time = time.time()
        self.update_thread = threading.Thread(target=self._update_loop, daemon=True)
        self.update_thread.start()
        
    def stop_generation(self):
        """Stop generating data"""
        self.running = False
        if self.update_thread:
            self.update_thread.join(timeout=2.0)
            
    def _update_loop(self):
        """Main update loop"""
        while self.running:
            try:
                # Generate new frame data
                frame_data = self.generate_frame_data()
                
                # Save to file
                with open(self.output_file, 'w') as f:
                    json.dump(frame_data, f, indent=2)
                    
                logger.debug(f"📡 Frame {self.frame_id}: {len(self.persons)} persons detected")
                
                time.sleep(self.update_interval)
                
            except Exception as e:
                logger.error(f"Error in update loop: {e}")
                time.sleep(1.0)

def main():
    """Demo of live person detection generation"""
    logging.basicConfig(level=logging.INFO)
    
    print("🔴 Live Person Detection Generator")
    print("=" * 50)
    print("Generating realistic moving person detection data!")
    
    generator = LivePersonGenerator()
    
    try:
        generator.start_generation()
        
        print("📡 Live generation started!")
        print("🚶 People are now moving around the detection area")
        print("📊 Data is being written to data.json every 100ms")
        print("⏱️ Press Ctrl+C to stop")
        
        # Monitor and report
        while True:
            time.sleep(5.0)
            print(f"🎯 Frame {generator.frame_id}: {len(generator.persons)} active persons")
            
    except KeyboardInterrupt:
        print("\n👋 Stopping live generation...")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        generator.stop_generation()
        print("✅ Live generation stopped!")

if __name__ == "__main__":
    main()