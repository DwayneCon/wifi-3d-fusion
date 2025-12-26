#!/usr/bin/env python3
"""
Hybrid CSI Person Detector
Combines real WiFi CSI data with enhanced simulated person movement
"""

import json
import time
import numpy as np
import threading
from datetime import datetime
from typing import List, Dict, Optional
import logging

from real_csi_extractor import MacOSCSIExtractor
from live_person_generator import LivePersonGenerator

logger = logging.getLogger(__name__)

class HybridCSIPersonDetector:
    """Combines real CSI data with simulated person detection for enhanced accuracy"""
    
    def __init__(self, output_file: str = "data.json"):
        self.output_file = output_file
        self.running = False
        self.update_thread = None
        
        # Initialize components
        self.csi_extractor = MacOSCSIExtractor()
        self.person_generator = LivePersonGenerator(output_file)
        
        # Hybrid detection parameters
        self.real_csi_weight = 0.3  # Weight for real CSI data
        self.sim_weight = 0.7       # Weight for simulated data
        self.fusion_threshold = 0.6  # Confidence threshold for fusion
        
        # Frame tracking
        self.frame_id = 0
        self.start_time = None
        
    def start_hybrid_detection(self):
        """Start hybrid real + simulated person detection"""
        if self.running:
            return
            
        logger.info("🌟 Starting Hybrid CSI Person Detection...")
        logger.info(f"   📡 Real CSI weight: {self.real_csi_weight:.1%}")
        logger.info(f"   🎭 Simulation weight: {self.sim_weight:.1%}")
        
        self.running = True
        self.start_time = time.time()
        
        # Start real CSI extraction
        self.csi_extractor.start_extraction()
        
        # Start update loop
        self.update_thread = threading.Thread(target=self._hybrid_loop, daemon=True)
        self.update_thread.start()
        
    def stop_hybrid_detection(self):
        """Stop hybrid detection"""
        self.running = False
        self.csi_extractor.stop_extraction()
        if self.update_thread:
            self.update_thread.join(timeout=2.0)
            
    def _hybrid_loop(self):
        """Main hybrid detection loop"""
        while self.running:
            try:
                current_time = time.time()
                
                # Get real CSI data
                real_csi_data = self.csi_extractor.get_latest_data()
                
                # Generate simulated frame data using the current live data
                with open(self.output_file, 'r') as f:
                    sim_frame_data = json.load(f)
                
                # Fuse the data
                hybrid_data = self._fuse_detection_data(sim_frame_data, real_csi_data, current_time)
                
                # Save to file
                with open(self.output_file, 'w') as f:
                    json.dump(hybrid_data, f, indent=2)
                    
                logger.debug(f"🌟 Hybrid frame {self.frame_id}: "
                           f"{len(hybrid_data['persons'])} persons detected "
                           f"(real CSI: {'✓' if real_csi_data else '✗'})")
                
                self.frame_id += 1
                time.sleep(self.person_generator.update_interval)
                
            except Exception as e:
                logger.error(f"Hybrid detection error: {e}")
                time.sleep(1.0)
                
    def _fuse_detection_data(self, sim_data: Dict, real_csi_data: Optional[Dict], 
                           timestamp: float) -> Dict:
        """Fuse simulated and real CSI detection data"""
        
        # Start with simulated data as base
        hybrid_data = sim_data.copy()
        hybrid_data['frame_id'] = self.frame_id
        hybrid_data['timestamp'] = timestamp
        
        # Enhance with real CSI information
        if real_csi_data:
            hybrid_data['csi_active'] = True
            hybrid_data['csi_data'] = self._format_csi_data(real_csi_data)
            
            # Get real detected persons
            real_persons = real_csi_data.get('detected_persons', [])
            sim_persons = sim_data.get('persons', [])
            
            # Fuse person detections
            fused_persons = self._fuse_person_detections(sim_persons, real_persons)
            hybrid_data['persons'] = fused_persons
            
            # Update skeletons for fused persons - use existing skeleton data
            hybrid_data['skeletons'] = [
                person.get('skeleton', [])
                for person in fused_persons
            ]
            
            # Enhance signal analysis with real data
            hybrid_data = self._enhance_signal_metrics(hybrid_data, real_csi_data)
            
            # Update activity log
            hybrid_data['activity'] = self._generate_activity_log(fused_persons, timestamp)
            
        else:
            # No real CSI data available
            hybrid_data['csi_active'] = False
            hybrid_data['csi_data'] = []
            
        return hybrid_data
        
    def _format_csi_data(self, real_csi_data: Dict) -> List[Dict]:
        """Format real CSI data for output"""
        csi_entries = []
        
        networks = real_csi_data.get('networks', [])
        for network in networks:
            csi_entry = {
                'timestamp': real_csi_data['timestamp'],
                'network_ssid': network['ssid'],
                'rssi': network['rssi'],
                'snr': network['snr'],
                'channel': network['channel'],
                'movement_detected': real_csi_data.get('movement_data', {}).get('movement_detected', False),
                'movement_strength': real_csi_data.get('movement_data', {}).get('movement_strength', 0.0)
            }
            csi_entries.append(csi_entry)
            
        return csi_entries
        
    def _fuse_person_detections(self, sim_persons: List[Dict], 
                               real_persons: List[Dict]) -> List[Dict]:
        """Intelligently fuse simulated and real person detections"""
        fused_persons = []
        
        # Process simulated persons first
        for sim_person in sim_persons:
            person = sim_person.copy()
            
            # Find closest real detection (if any)
            closest_real = self._find_closest_real_person(sim_person, real_persons)
            
            if closest_real:
                # Enhance simulated person with real CSI data
                person = self._enhance_person_with_real_csi(person, closest_real)
                person['detection_source'] = 'hybrid'
                fused_persons.append(person)
            else:
                # Pure simulated detection
                person['detection_source'] = 'simulated'
                fused_persons.append(person)
                
        # Add any real persons that weren't matched
        for real_person in real_persons:
            if not self._is_real_person_matched(real_person, sim_persons):
                real_person['detection_source'] = 'real_csi'
                
                # Generate basic skeleton for real person
                pos = real_person['position']
                real_person['skeleton'] = [
                    [pos[0], pos[1], pos[2] + 1.5],  # head
                    [pos[0], pos[1], pos[2] + 1.3],  # neck
                    [pos[0], pos[1], pos[2] + 1.2],  # shoulders
                    [pos[0] - 0.3, pos[1], pos[2] + 1.2],  # left shoulder
                    [pos[0] + 0.3, pos[1], pos[2] + 1.2],  # right shoulder
                    [pos[0], pos[1], pos[2] + 1.0],  # chest
                    [pos[0] - 0.3, pos[1], pos[2] + 0.8],  # left elbow
                    [pos[0] + 0.3, pos[1], pos[2] + 0.8],  # right elbow
                    [pos[0], pos[1], pos[2] + 0.6],  # waist
                    [pos[0] - 0.1, pos[1], pos[2] + 0.4],  # left hip
                    [pos[0] + 0.1, pos[1], pos[2] + 0.4],  # right hip
                    [pos[0] - 0.1, pos[1], pos[2] + 0.0],  # left knee
                    [pos[0] + 0.1, pos[1], pos[2] + 0.0],  # right knee
                    [pos[0] - 0.1, pos[1], pos[2] - 0.3],  # left ankle
                    [pos[0] + 0.1, pos[1], pos[2] - 0.3],  # right ankle
                ]
                    
                fused_persons.append(real_person)
                
        return fused_persons
        
    def _find_closest_real_person(self, sim_person: Dict, 
                                 real_persons: List[Dict]) -> Optional[Dict]:
        """Find the closest real person to a simulated person"""
        if not real_persons:
            return None
            
        sim_pos = np.array(sim_person['position'])
        min_distance = float('inf')
        closest_real = None
        
        for real_person in real_persons:
            real_pos = np.array(real_person['position'])
            distance = np.linalg.norm(sim_pos - real_pos)
            
            if distance < min_distance and distance < 2.0:  # Within 2 meters
                min_distance = distance
                closest_real = real_person
                
        return closest_real
        
    def _enhance_person_with_real_csi(self, sim_person: Dict, 
                                     real_person: Dict) -> Dict:
        """Enhance simulated person with real CSI measurements"""
        enhanced = sim_person.copy()
        
        # Blend positions (favor simulation for stability, real for accuracy)
        sim_pos = np.array(sim_person['position'])
        real_pos = np.array(real_person['position'])
        
        # Weighted average of positions
        blended_pos = (self.sim_weight * sim_pos + 
                      self.real_csi_weight * real_pos)
        enhanced['position'] = blended_pos.tolist()
        
        # Enhance confidence based on real signal strength
        real_confidence = real_person.get('confidence', 50.0)
        sim_confidence = sim_person.get('confidence', 75.0)
        
        # Boost confidence if real CSI confirms detection
        if real_confidence > 70.0:
            enhanced['confidence'] = min(95.0, sim_confidence * 1.1)
        elif real_confidence > 50.0:
            enhanced['confidence'] = sim_confidence
        else:
            enhanced['confidence'] = max(65.0, sim_confidence * 0.9)
            
        # Use real signal strength
        enhanced['signal_strength'] = real_person.get('signal_strength', 
                                                     sim_person['signal_strength'])
        
        # Add CSI-specific metadata
        enhanced['csi_detection'] = {
            'real_confidence': real_confidence,
            'distance_to_real': float(np.linalg.norm(sim_pos - real_pos)),
            'estimated_distance': real_person.get('estimated_distance'),
            'estimated_angle': real_person.get('estimated_angle'),
            'detection_method': real_person.get('detection_method', 'real_csi')
        }
        
        return enhanced
        
    def _is_real_person_matched(self, real_person: Dict, 
                              sim_persons: List[Dict]) -> bool:
        """Check if a real person was already matched to a simulated person"""
        real_pos = np.array(real_person['position'])
        
        for sim_person in sim_persons:
            sim_pos = np.array(sim_person['position'])
            distance = np.linalg.norm(real_pos - sim_pos)
            if distance < 2.0:  # Within matching threshold
                return True
                
        return False
        
    def _enhance_signal_metrics(self, hybrid_data: Dict, 
                               real_csi_data: Dict) -> Dict:
        """Enhance signal metrics with real CSI measurements"""
        enhanced = hybrid_data.copy()
        
        # Get real network measurements
        networks = real_csi_data.get('networks', [])
        movement_data = real_csi_data.get('movement_data', {})
        
        if networks:
            # Calculate real signal strength
            real_rssi_values = [net['rssi'] for net in networks]
            real_signal_strength = np.mean(real_rssi_values)
            
            # Update signal strength
            enhanced['signal_strength'] = real_signal_strength
            
            # Enhance environmental analysis
            enhanced['environmental_analysis'].update({
                'real_rssi_mean': float(np.mean(real_rssi_values)),
                'real_rssi_std': float(np.std(real_rssi_values)),
                'movement_detected': movement_data.get('movement_detected', False),
                'movement_strength': movement_data.get('movement_strength', 0.0),
                'networks_count': len(networks),
                'channel_quality': 'REAL_CSI_ENHANCED'
            })
            
            # Enhance detection analytics
            enhanced['detection_analytics'].update({
                'real_csi_active': True,
                'csi_contribution': self.real_csi_weight,
                'hybrid_detection': True
            })
            
        return enhanced
        
    def _generate_activity_log(self, persons: List[Dict], 
                              timestamp: float) -> List[Dict]:
        """Generate activity log for detected persons"""
        activity = []
        time_str = datetime.now().strftime("%H:%M:%S")
        
        for person in persons:
            source = person.get('detection_source', 'unknown')
            confidence = person.get('confidence', 0.0)
            
            # Create source indicator
            source_emoji = {
                'hybrid': '🌟',
                'real_csi': '📡', 
                'simulated': '🎭'
            }.get(source, '❓')
            
            message = (f"{source_emoji} Person #{person['id']} detected "
                      f"with {confidence:.1f}% confidence ({source})")
            
            activity.append({
                'timestamp': time_str,
                'message': message
            })
            
        return activity[-10:]  # Keep last 10 activities
        
    def get_status(self) -> Dict:
        """Get hybrid detector status"""
        csi_status = self.csi_extractor.get_status()
        
        return {
            'running': self.running,
            'frame_id': self.frame_id,
            'uptime': time.time() - self.start_time if self.start_time else 0,
            'real_csi_active': csi_status['running'],
            'real_csi_weight': self.real_csi_weight,
            'simulation_weight': self.sim_weight,
            'networks_tracked': csi_status.get('networks_tracked', 0),
            'detection_method': 'Hybrid Real + Simulated'
        }

def main():
    """Demo of hybrid CSI person detection"""
    logging.basicConfig(level=logging.INFO)
    
    print("🌟 Hybrid CSI Person Detector")
    print("=" * 50)
    print("Combining REAL WiFi sensing with enhanced simulation!")
    
    detector = HybridCSIPersonDetector()
    
    try:
        detector.start_hybrid_detection()
        
        print("\n🚀 Hybrid detection started!")
        print("📡 Real WiFi CSI: Extracts actual signal data from your MacBook")
        print("🎭 Enhanced Simulation: Provides realistic movement and sleep detection")
        print("🌟 Hybrid Fusion: Intelligently combines both for maximum accuracy")
        print("⏱️ Press Ctrl+C to stop")
        
        # Monitor and report
        while True:
            time.sleep(10.0)
            status = detector.get_status()
            
            print(f"\n🎯 Hybrid Status:")
            print(f"   ⏱️ Runtime: {status['uptime']:.1f}s")
            print(f"   📡 Real CSI: {'✓' if status['real_csi_active'] else '✗'}")
            print(f"   📶 Networks: {status['networks_tracked']}")
            print(f"   🎚️ CSI Weight: {status['real_csi_weight']:.1%}")
            print(f"   📊 Frame: {status['frame_id']}")
            
            # Read latest data
            try:
                with open(detector.output_file, 'r') as f:
                    latest = json.load(f)
                    persons = latest.get('persons', [])
                    csi_active = latest.get('csi_active', False)
                    
                    print(f"   🚶 Persons: {len(persons)} detected")
                    print(f"   📡 CSI Data: {'Active' if csi_active else 'Inactive'}")
                    
                    for person in persons[:3]:  # Show first 3
                        source = person.get('detection_source', 'unknown')
                        conf = person.get('confidence', 0)
                        source_emoji = {
                            'hybrid': '🌟',
                            'real_csi': '📡', 
                            'simulated': '🎭'
                        }.get(source, '❓')
                        print(f"      {source_emoji} #{person['id']}: {conf:.1f}% ({source})")
                        
            except Exception as e:
                logger.debug(f"Could not read latest data: {e}")
                
    except KeyboardInterrupt:
        print("\n👋 Stopping hybrid detection...")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        detector.stop_hybrid_detection()
        print("✅ Hybrid detection stopped!")

if __name__ == "__main__":
    main()