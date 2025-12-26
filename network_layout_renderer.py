#!/usr/bin/env python3
"""
Network-Based House Layout Renderer
Renders house layout using WiFi signals from all connected devices throughout household
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from scipy.spatial import distance_matrix
import requests
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import threading

class NetworkLayoutRenderer:
    """Renders house layout using WiFi network analysis from all connected devices"""
    
    def __init__(self, data_source: str = "data.json"):
        self.data_source = data_source
        self.network_nodes = {}  # Track all WiFi nodes/devices
        self.signal_measurements = []  # Historical signal data
        self.device_positions = {}  # Estimated device positions
        self.room_boundaries = []  # Detected room boundaries
        
        # Network analysis parameters
        self.rssi_threshold = -70  # Minimum signal for room detection
        self.triangulation_points = 3  # Min points for position triangulation
        self.signal_variance_threshold = 5  # Signal variance for room boundaries
        
    def scan_network_topology(self) -> Dict:
        """Scan and analyze all connected devices in household network"""
        try:
            # Get current WiFi data
            if self.data_source.startswith("http"):
                response = requests.get(self.data_source, timeout=5)
                data = response.json()
            else:
                with open(self.data_source, 'r') as f:
                    data = json.load(f)
                    
            # Extract network information
            csi_data = data.get('csi_data', [])
            environmental = data.get('environmental_analysis', {})
            persons = data.get('persons', [])
            
            network_info = {
                'timestamp': time.time(),
                'active_networks': [],
                'signal_strength_map': {},
                'interference_level': environmental.get('interference_level', 0),
                'multipath_effects': environmental.get('multipath_effects', 0),
                'person_positions': [],
                'device_count': environmental.get('networks_count', 0)
            }
            
            # Process CSI data from all network devices
            for csi in csi_data:
                network = {
                    'ssid': csi.get('network_ssid', 'Unknown'),
                    'rssi': csi.get('rssi', -100),
                    'snr': csi.get('snr', 0),
                    'channel': csi.get('channel', 0),
                    'movement_detected': csi.get('movement_detected', False),
                    'movement_strength': csi.get('movement_strength', 0.0),
                    'timestamp': csi.get('timestamp', time.time())
                }
                network_info['active_networks'].append(network)
                
                # Build signal strength map by SSID
                ssid = network['ssid']
                if ssid not in network_info['signal_strength_map']:
                    network_info['signal_strength_map'][ssid] = []
                network_info['signal_strength_map'][ssid].append(network['rssi'])
            
            # Add person positions for reference
            for person in persons:
                pos = person.get('position', [0, 0, 0])
                network_info['person_positions'].append({
                    'id': person.get('id', 0),
                    'position': pos,
                    'confidence': person.get('confidence', 0),
                    'signal_strength': person.get('signal_strength', -100)
                })
                
            return network_info
            
        except Exception as e:
            print(f"Error scanning network: {e}")
            return {}
    
    def estimate_device_positions(self, network_data: Dict) -> Dict:
        """Estimate positions of WiFi devices throughout house using signal triangulation"""
        device_positions = {}
        
        # Use signal strength patterns to estimate device locations
        for ssid, rssi_values in network_data.get('signal_strength_map', {}).items():
            if len(rssi_values) >= 2:  # Multiple measurements
                avg_rssi = np.mean(rssi_values)
                rssi_var = np.var(rssi_values)
                
                # Estimate distance from signal strength (rough approximation)
                # RSSI to distance: d = 10^((TxPower - RSSI) / (10 * n))
                # Assume TxPower = 20dBm, path loss exponent n = 2
                estimated_distance = 10**((20 - abs(avg_rssi)) / 20)
                
                # Estimate position based on signal characteristics
                # Strong signal + low variance = likely in same room
                # Weak signal + high variance = likely in different room/floor
                
                if avg_rssi > -50:  # Very strong signal
                    zone = "same_room"
                    estimated_pos = [0, 0, 1.5]  # Reference position
                elif avg_rssi > -65:  # Good signal  
                    zone = "adjacent_room"
                    estimated_pos = [5, 0, 1.5]  # Nearby
                else:  # Weak signal
                    zone = "distant_room"
                    estimated_pos = [10, 0, 1.5]  # Far away
                
                device_positions[ssid] = {
                    'estimated_position': estimated_pos,
                    'estimated_distance': estimated_distance,
                    'zone': zone,
                    'signal_quality': avg_rssi,
                    'signal_stability': 1.0 / (1.0 + rssi_var),
                    'measurements': len(rssi_values)
                }
        
        return device_positions
    
    def detect_room_boundaries_via_signal(self, network_data: Dict) -> List:
        """Detect room boundaries using WiFi signal propagation patterns"""
        boundaries = []
        
        # Analyze signal patterns to infer physical boundaries
        interference = network_data.get('interference_level', 0)
        multipath = network_data.get('multipath_effects', 0)
        
        # High multipath effects suggest obstacles/walls
        if multipath > 0.005:  # Significant multipath
            boundaries.append({
                'type': 'wall_detected',
                'confidence': min(multipath * 100, 95),
                'estimated_position': [2, 0],  # Rough estimate
                'evidence': f'Multipath effects: {multipath:.4f}'
            })
        
        # Signal strength variations suggest room transitions
        for ssid, device in self.device_positions.items():
            if device['signal_stability'] < 0.7:  # Unstable signal
                boundaries.append({
                    'type': 'signal_transition',
                    'confidence': (1.0 - device['signal_stability']) * 100,
                    'near_device': ssid,
                    'evidence': f'Signal instability: {device["signal_stability"]:.2f}'
                })
        
        return boundaries
    
    def render_network_layout(self, save_file: str = "network_house_layout.png"):
        """Render the detected house layout using network analysis"""
        
        # Get latest network data
        network_data = self.scan_network_topology()
        if not network_data:
            print("❌ No network data available for rendering")
            return
            
        # Estimate device positions
        self.device_positions = self.estimate_device_positions(network_data)
        
        # Detect boundaries
        boundaries = self.detect_room_boundaries_via_signal(network_data)
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Left plot: Network topology and device positions
        ax1.set_title("🏠 WiFi Network Topology & Device Positions", fontsize=14, fontweight='bold')
        ax1.set_xlabel("X Position (meters)")
        ax1.set_ylabel("Z Position (meters)")
        ax1.grid(True, alpha=0.3)
        
        # Plot estimated device positions
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i, (ssid, device) in enumerate(self.device_positions.items()):
            pos = device['estimated_position']
            quality = device['signal_quality']
            
            color = colors[i % len(colors)]
            size = max(50, abs(quality))  # Stronger signal = larger marker
            
            ax1.scatter(pos[0], pos[2], s=size, c=color, alpha=0.7, 
                       label=f"{ssid[:15]}... ({quality:.0f}dBm)")
            
            # Add signal zone circle
            zone_radius = device['estimated_distance'] 
            circle = Circle((pos[0], pos[2]), zone_radius, 
                          fill=False, color=color, alpha=0.3, linestyle='--')
            ax1.add_patch(circle)
        
        # Plot person positions if available
        for person in network_data.get('person_positions', []):
            pos = person['position']
            ax1.scatter(pos[0], pos[2], s=100, c='black', marker='x', 
                       label=f"Person {person['id']}")
        
        # Plot detected boundaries
        for boundary in boundaries:
            if boundary['type'] == 'wall_detected':
                pos = boundary['estimated_position']
                ax1.axvline(x=pos[0], color='brown', linewidth=3, alpha=0.7,
                           label=f"Wall ({boundary['confidence']:.0f}%)")
        
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.set_xlim(-5, 15)
        ax1.set_ylim(-5, 15)
        
        # Right plot: Signal strength heatmap
        ax2.set_title("📡 Signal Strength & Coverage Map", fontsize=14, fontweight='bold')
        ax2.set_xlabel("X Position (meters)")
        ax2.set_ylabel("Z Position (meters)")
        
        # Create signal strength grid
        x = np.linspace(-5, 15, 50)
        z = np.linspace(-5, 15, 50)
        X, Z = np.meshgrid(x, z)
        signal_grid = np.zeros_like(X)
        
        # Calculate signal strength at each grid point
        for i, (ssid, device) in enumerate(self.device_positions.items()):
            device_pos = np.array(device['estimated_position'])
            device_power = device['signal_quality']
            
            for xi in range(len(x)):
                for zi in range(len(z)):
                    point = np.array([x[xi], 0, z[zi]])
                    dist = np.linalg.norm(point - device_pos)
                    # Simple path loss model
                    signal_at_point = device_power - 20 * np.log10(max(dist, 0.1))
                    signal_grid[zi, xi] = max(signal_grid[zi, xi], signal_at_point)
        
        # Plot heatmap
        im = ax2.contourf(X, Z, signal_grid, levels=20, cmap='RdYlGn', alpha=0.8)
        plt.colorbar(im, ax=ax2, label='Signal Strength (dBm)')
        
        # Add device positions on heatmap
        for ssid, device in self.device_positions.items():
            pos = device['estimated_position']
            ax2.scatter(pos[0], pos[2], s=100, c='black', marker='*')
            ax2.annotate(ssid[:8], (pos[0], pos[2]), xytext=(5, 5), 
                        textcoords='offset points', fontsize=8)
        
        ax2.set_xlim(-5, 15)
        ax2.set_ylim(-5, 15)
        
        # Add metadata
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        fig.suptitle(f"🏠 WiFi-Based House Layout Analysis - {timestamp}", 
                    fontsize=16, fontweight='bold')
        
        # Add network stats
        stats_text = f"""Network Stats:
• Active Networks: {len(network_data.get('active_networks', []))}
• Total Devices: {network_data.get('device_count', 0)}
• Interference: {network_data.get('interference_level', 0):.2f}
• Multipath: {network_data.get('multipath_effects', 0):.4f}
• Boundaries Found: {len(boundaries)}"""
        
        fig.text(0.02, 0.02, stats_text, fontsize=10, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(save_file, dpi=300, bbox_inches='tight')
        print(f"🎨 Network layout rendered and saved to: {save_file}")
        
        return {
            'devices_detected': len(self.device_positions),
            'boundaries_detected': len(boundaries),
            'network_coverage': len(network_data.get('active_networks', [])),
            'layout_file': save_file
        }

def main():
    """Demo network-based house layout rendering"""
    print("🔴 WiFi Network-Based House Layout Renderer")
    print("=" * 60)
    
    renderer = NetworkLayoutRenderer()
    
    try:
        # Render current layout based on network topology
        result = renderer.render_network_layout()
        
        print(f"\n✅ Layout Analysis Complete:")
        print(f"   📱 Devices detected: {result['devices_detected']}")
        print(f"   🚧 Boundaries found: {result['boundaries_detected']}")  
        print(f"   📡 Network coverage: {result['network_coverage']}")
        print(f"   🎨 Layout saved to: {result['layout_file']}")
        
    except Exception as e:
        print(f"❌ Error rendering layout: {e}")

if __name__ == "__main__":
    main()