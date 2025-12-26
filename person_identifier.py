#!/usr/bin/env python3
"""
Person Identifier for WiFi CSI Detection
Learns and identifies specific individuals based on movement patterns and signal characteristics
"""

import json
import time
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class PersonIdentifier:
    """Identifies and labels specific people based on WiFi CSI patterns"""
    
    def __init__(self, profiles_file: str = "person_profiles.json"):
        self.profiles_file = profiles_file
        self.person_profiles = {}
        self.identification_history = []
        self.learning_mode = False
        self.current_learning_target = None
        
        # Load existing profiles
        self.load_profiles()
        
        # Movement pattern parameters
        self.min_observations = 5  # Minimum observations to create a profile
        self.confidence_threshold = 0.7  # Threshold for positive identification
        
    def load_profiles(self):
        """Load person profiles from file"""
        try:
            with open(self.profiles_file, 'r') as f:
                data = json.load(f)
                self.person_profiles = data.get('profiles', {})
                logger.info(f"📂 Loaded {len(self.person_profiles)} person profiles")
        except FileNotFoundError:
            logger.info("📂 No existing profiles found, starting fresh")
            self.person_profiles = {}
        except Exception as e:
            logger.error(f"Error loading profiles: {e}")
            self.person_profiles = {}
            
    def save_profiles(self):
        """Save person profiles to file"""
        try:
            data = {
                'profiles': self.person_profiles,
                'last_updated': datetime.now().isoformat(),
                'version': '1.0'
            }
            with open(self.profiles_file, 'w') as f:
                json.dump(data, f, indent=2)
            logger.info(f"💾 Saved {len(self.person_profiles)} person profiles")
        except Exception as e:
            logger.error(f"Error saving profiles: {e}")
            
    def start_learning(self, person_name: str):
        """Start learning mode for a specific person"""
        self.learning_mode = True
        self.current_learning_target = person_name
        logger.info(f"🎓 Started learning mode for '{person_name}'")
        logger.info("🚶 Please move around normally for 30-60 seconds...")
        
    def stop_learning(self):
        """Stop learning mode and create profile"""
        if self.learning_mode and self.current_learning_target:
            self._create_profile_from_history()
            self.learning_mode = False
            target = self.current_learning_target
            self.current_learning_target = None
            logger.info(f"✅ Finished learning profile for '{target}'")
            return target
        return None
        
    def identify_persons(self, persons: List[Dict], csi_data: List[Dict]) -> List[Dict]:
        """Identify persons in the current frame"""
        identified_persons = []
        
        for person in persons:
            # Extract features for identification
            features = self._extract_features(person, csi_data)
            
            # Learn if in learning mode
            if self.learning_mode:
                self._record_learning_observation(features)
                person['identified_as'] = f"{self.current_learning_target} (learning)"
                person['identification_confidence'] = 0.0
            else:
                # Try to identify the person
                identification = self._identify_person(features)
                if identification:
                    person['identified_as'] = identification['name']
                    person['identification_confidence'] = identification['confidence']
                else:
                    person['identified_as'] = "Unknown"
                    person['identification_confidence'] = 0.0
                    
            identified_persons.append(person)
            
        return identified_persons
        
    def _extract_features(self, person: Dict, csi_data: List[Dict]) -> Dict:
        """Extract identifying features from person and CSI data"""
        features = {
            'timestamp': time.time(),
            'position': person.get('position', [0, 0, 0]),
            'confidence': person.get('confidence', 0.0),
            'signal_strength': person.get('signal_strength', 0.0),
        }
        
        # Movement characteristics
        if 'velocity' in person:
            velocity = np.linalg.norm(person['velocity'])
            features['movement_speed'] = velocity
        else:
            features['movement_speed'] = 0.0
            
        # Signal characteristics from CSI data
        if csi_data:
            rssi_values = [net['rssi'] for net in csi_data if 'rssi' in net]
            movement_strengths = [net.get('movement_strength', 0) for net in csi_data]
            
            features.update({
                'rssi_mean': np.mean(rssi_values) if rssi_values else 0,
                'rssi_std': np.std(rssi_values) if len(rssi_values) > 1 else 0,
                'movement_pattern': np.mean(movement_strengths) if movement_strengths else 0,
                'signal_variability': np.std(movement_strengths) if len(movement_strengths) > 1 else 0
            })
        
        # Height estimation from position
        z_pos = person.get('position', [0, 0, 1.7])[2]
        features['estimated_height'] = z_pos
        
        return features
        
    def _record_learning_observation(self, features: Dict):
        """Record an observation during learning mode"""
        if not hasattr(self, '_learning_observations'):
            self._learning_observations = []
            
        self._learning_observations.append(features)
        
        # Limit observation history
        if len(self._learning_observations) > 200:
            self._learning_observations.pop(0)
            
    def _create_profile_from_history(self):
        """Create a person profile from learning observations"""
        if not hasattr(self, '_learning_observations') or len(self._learning_observations) < self.min_observations:
            logger.warning(f"Not enough observations ({len(getattr(self, '_learning_observations', []))}) to create profile")
            return
            
        observations = self._learning_observations
        
        # Calculate statistical features
        heights = [obs['estimated_height'] for obs in observations]
        speeds = [obs['movement_speed'] for obs in observations]
        rssi_means = [obs.get('rssi_mean', 0) for obs in observations]
        movement_patterns = [obs.get('movement_pattern', 0) for obs in observations]
        
        profile = {
            'name': self.current_learning_target,
            'created': datetime.now().isoformat(),
            'observations': len(observations),
            'characteristics': {
                'height': {
                    'mean': np.mean(heights),
                    'std': np.std(heights),
                    'range': [np.min(heights), np.max(heights)]
                },
                'movement_speed': {
                    'mean': np.mean(speeds),
                    'std': np.std(speeds),
                    'range': [np.min(speeds), np.max(speeds)]
                },
                'signal_interaction': {
                    'rssi_mean': np.mean(rssi_means),
                    'rssi_std': np.std(rssi_means),
                    'movement_signature': np.mean(movement_patterns)
                }
            }
        }
        
        self.person_profiles[self.current_learning_target] = profile
        self.save_profiles()
        
        # Clear learning observations
        self._learning_observations = []
        
        logger.info(f"👤 Created profile for '{self.current_learning_target}':")
        logger.info(f"   📏 Height: {profile['characteristics']['height']['mean']:.2f}m ± {profile['characteristics']['height']['std']:.2f}")
        logger.info(f"   🚶 Speed: {profile['characteristics']['movement_speed']['mean']:.2f} ± {profile['characteristics']['movement_speed']['std']:.2f}")
        logger.info(f"   📡 Signal signature: {profile['characteristics']['signal_interaction']['movement_signature']:.2f}")
        
    def _identify_person(self, features: Dict) -> Optional[Dict]:
        """Try to identify a person based on their features"""
        if not self.person_profiles:
            return None
            
        best_match = None
        best_confidence = 0.0
        
        for name, profile in self.person_profiles.items():
            confidence = self._calculate_match_confidence(features, profile)
            
            if confidence > best_confidence and confidence > self.confidence_threshold:
                best_confidence = confidence
                best_match = {
                    'name': name,
                    'confidence': confidence
                }
                
        return best_match
        
    def _calculate_match_confidence(self, features: Dict, profile: Dict) -> float:
        """Calculate confidence that features match a profile"""
        characteristics = profile['characteristics']
        confidence_scores = []
        
        # Height matching
        height = features.get('estimated_height', 0)
        height_profile = characteristics['height']
        height_diff = abs(height - height_profile['mean'])
        height_tolerance = height_profile['std'] * 2  # 2 sigma tolerance
        if height_tolerance > 0:
            height_score = max(0, 1 - (height_diff / height_tolerance))
            confidence_scores.append(height_score * 0.3)  # 30% weight
            
        # Movement speed matching  
        speed = features.get('movement_speed', 0)
        speed_profile = characteristics['movement_speed']
        speed_diff = abs(speed - speed_profile['mean'])
        speed_tolerance = max(speed_profile['std'] * 2, 0.1)  # Minimum tolerance
        speed_score = max(0, 1 - (speed_diff / speed_tolerance))
        confidence_scores.append(speed_score * 0.4)  # 40% weight
        
        # Signal interaction matching
        signal_pattern = features.get('movement_pattern', 0)
        signal_profile = characteristics['signal_interaction']['movement_signature']
        signal_diff = abs(signal_pattern - signal_profile)
        signal_tolerance = max(abs(signal_profile) * 0.5, 0.1)  # 50% tolerance or minimum
        signal_score = max(0, 1 - (signal_diff / signal_tolerance))
        confidence_scores.append(signal_score * 0.3)  # 30% weight
        
        # Overall confidence is weighted average
        if confidence_scores:
            return np.mean(confidence_scores)
        else:
            return 0.0
            
    def get_status(self) -> Dict:
        """Get identifier status"""
        return {
            'learning_mode': self.learning_mode,
            'current_target': self.current_learning_target,
            'profiles_count': len(self.person_profiles),
            'profile_names': list(self.person_profiles.keys()),
            'learning_observations': len(getattr(self, '_learning_observations', [])) if self.learning_mode else 0
        }
        
    def delete_profile(self, name: str) -> bool:
        """Delete a person profile"""
        if name in self.person_profiles:
            del self.person_profiles[name]
            self.save_profiles()
            logger.info(f"🗑️ Deleted profile for '{name}'")
            return True
        return False