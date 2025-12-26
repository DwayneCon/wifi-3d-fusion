#!/usr/bin/env python3
"""
Connected Device Scanner for WiFi Room Mapping
Scans for WiFi connected devices throughout the household to map room locations
"""
import subprocess
import json
import time
import logging
import socket
import requests
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import threading
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class ConnectedDevice:
    """Represents a connected WiFi device"""
    ip: str
    mac: str
    hostname: str
    signal_strength: float  # RSSI in dBm
    last_seen: float
    device_type: str = "unknown"
    room_assignment: str = "unknown"

class ConnectedDeviceScanner:
    def __init__(self):
        self.devices: Dict[str, ConnectedDevice] = {}
        self.network_range = "10.0.0"  # Your home network range
        self.scan_active = False
        self.scan_thread = None
        
        # Device type identification patterns
        self.device_patterns = {
            'phone': ['iphone', 'android', 'samsung', 'pixel'],
            'laptop': ['macbook', 'laptop', 'thinkpad', 'desktop'],
            'tablet': ['ipad', 'tablet'],
            'tv': ['roku', 'appletv', 'chromecast', 'fire-tv', 'smart-tv'],
            'iot': ['nest', 'ring', 'alexa', 'echo', 'phillips', 'hue'],
            'gaming': ['xbox', 'playstation', 'nintendo', 'switch'],
            'printer': ['hp', 'canon', 'epson', 'printer'],
            'router': ['router', 'gateway', 'access-point', 'ap']
        }
        
    def start_continuous_scan(self):
        """Start continuous device scanning"""
        if not self.scan_active:
            self.scan_active = True
            self.scan_thread = threading.Thread(target=self._continuous_scan_loop)
            self.scan_thread.daemon = True
            self.scan_thread.start()
            logger.info("🌐 Started continuous connected device scanning")
            
    def stop_continuous_scan(self):
        """Stop continuous device scanning"""
        self.scan_active = False
        if self.scan_thread:
            self.scan_thread.join(timeout=5)
        logger.info("🛑 Stopped continuous device scanning")
        
    def _continuous_scan_loop(self):
        """Main scanning loop"""
        while self.scan_active:
            try:
                self.scan_network_devices()
                time.sleep(30)  # Scan every 30 seconds
            except Exception as e:
                logger.error(f"Error in scan loop: {e}")
                time.sleep(10)  # Wait before retrying
                
    def scan_network_devices(self) -> List[ConnectedDevice]:
        """Scan for connected devices on the network"""
        logger.info("📡 Scanning for connected devices...")
        
        # Get router device list (if accessible)
        router_devices = self._get_router_device_list()
        
        # Perform network ping sweep
        active_ips = self._ping_sweep()
        
        # Combine and analyze results
        current_time = time.time()
        new_devices = []
        
        for ip in active_ips:
            try:
                # Get MAC address
                mac = self._get_mac_address(ip)
                if not mac:
                    continue
                    
                # Get hostname
                hostname = self._get_hostname(ip)
                
                # Estimate signal strength based on ping response time
                signal_strength = self._estimate_signal_strength(ip)
                
                # Identify device type
                device_type = self._identify_device_type(hostname)
                
                # Create or update device record
                device = ConnectedDevice(
                    ip=ip,
                    mac=mac,
                    hostname=hostname,
                    signal_strength=signal_strength,
                    last_seen=current_time,
                    device_type=device_type
                )
                
                self.devices[mac] = device
                new_devices.append(device)
                
                logger.info(f"📱 Found device: {hostname} ({ip}) - {device_type} - {signal_strength:.1f}dBm")
                
            except Exception as e:
                logger.debug(f"Error processing IP {ip}: {e}")
                
        # Remove stale devices (not seen for 5 minutes)
        stale_threshold = current_time - 300
        stale_devices = [mac for mac, device in self.devices.items() 
                        if device.last_seen < stale_threshold]
        for mac in stale_devices:
            del self.devices[mac]
            
        logger.info(f"📊 Network scan complete: {len(new_devices)} active devices found")
        return new_devices
        
    def _get_router_device_list(self) -> List[Dict]:
        """Try to get device list directly from router (if supported)"""
        try:
            # Common router admin interfaces
            router_ips = ['192.168.1.1', '192.168.0.1', '10.0.0.1', '192.168.1.254']
            
            for router_ip in router_ips:
                try:
                    # Try to ping router first
                    result = subprocess.run(['ping', '-c', '1', '-W', '1000', router_ip], 
                                          capture_output=True, timeout=2)
                    if result.returncode == 0:
                        logger.info(f"🔍 Found router at {router_ip}")
                        # Note: Most home routers require authentication to access device lists
                        # For now, we'll rely on network scanning
                        return []
                        
                except subprocess.TimeoutExpired:
                    continue
                    
        except Exception as e:
            logger.debug(f"Router device list query failed: {e}")
            
        return []
        
    def _ping_sweep(self) -> List[str]:
        """Perform ping sweep to find active devices"""
        active_ips = []
        
        # Use faster ping sweep with limited range
        # Scan common DHCP range (usually .100-.200 for most home routers)
        start_range = 100
        end_range = 200
        
        logger.debug(f"🔄 Ping sweeping {self.network_range}.{start_range}-{end_range}")
        
        # Use threading for faster scanning
        threads = []
        results = []
        
        def ping_ip(ip):
            try:
                result = subprocess.run(['ping', '-c', '1', '-W', '500', ip], 
                                      capture_output=True, timeout=1)
                if result.returncode == 0:
                    results.append(ip)
            except:
                pass
                
        # Start ping threads
        for i in range(start_range, end_range + 1):
            ip = f"{self.network_range}.{i}"
            thread = threading.Thread(target=ping_ip, args=(ip,))
            threads.append(thread)
            thread.start()
            
        # Wait for all pings to complete
        for thread in threads:
            thread.join(timeout=2)
            
        # Also check common static IPs
        static_ips = [f"{self.network_range}.1", f"{self.network_range}.2", 
                     f"{self.network_range}.10", f"{self.network_range}.20"]
        for ip in static_ips:
            if ip not in results:
                try:
                    result = subprocess.run(['ping', '-c', '1', '-W', '500', ip], 
                                          capture_output=True, timeout=1)
                    if result.returncode == 0:
                        results.append(ip)
                except:
                    pass
        
        logger.debug(f"📍 Found {len(results)} active IPs: {results}")
        return results
        
    def _get_mac_address(self, ip: str) -> Optional[str]:
        """Get MAC address for IP using ARP table"""
        try:
            # Use arp command to get MAC address
            result = subprocess.run(['arp', '-n', ip], capture_output=True, text=True)
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                for line in lines:
                    if ip in line and ':' in line:
                        parts = line.split()
                        for part in parts:
                            if ':' in part and len(part) == 17:  # MAC address format
                                return part.lower()
        except Exception as e:
            logger.debug(f"Failed to get MAC for {ip}: {e}")
            
        return None
        
    def _get_hostname(self, ip: str) -> str:
        """Get hostname for IP address"""
        try:
            # Try reverse DNS lookup
            hostname = socket.gethostbyaddr(ip)[0]
            return hostname.lower()
        except:
            try:
                # Try nslookup as fallback
                result = subprocess.run(['nslookup', ip], capture_output=True, text=True, timeout=2)
                if result.returncode == 0:
                    lines = result.stdout.split('\n')
                    for line in lines:
                        if 'name =' in line.lower():
                            return line.split('=')[1].strip().lower()
            except:
                pass
                
        return f"device-{ip.split('.')[-1]}"
        
    def _estimate_signal_strength(self, ip: str) -> float:
        """Estimate signal strength based on ping response time"""
        try:
            # Ping and measure response time
            result = subprocess.run(['ping', '-c', '3', '-i', '0.2', ip], 
                                  capture_output=True, text=True, timeout=3)
            if result.returncode == 0:
                # Extract average ping time
                lines = result.stdout.split('\n')
                for line in lines:
                    if 'avg' in line or 'mean' in line:
                        # Parse ping statistics
                        parts = line.split('/')
                        if len(parts) >= 4:
                            avg_time = float(parts[-2])
                            # Convert ping time to estimated RSSI
                            # Lower ping time = stronger signal
                            # This is a rough approximation
                            if avg_time < 1:
                                return -30.0  # Very strong
                            elif avg_time < 5:
                                return -45.0  # Strong
                            elif avg_time < 10:
                                return -60.0  # Good
                            elif avg_time < 20:
                                return -70.0  # Fair
                            else:
                                return -80.0  # Weak
        except Exception as e:
            logger.debug(f"Failed to estimate signal for {ip}: {e}")
            
        return -65.0  # Default assumption
        
    def _identify_device_type(self, hostname: str) -> str:
        """Identify device type based on hostname"""
        hostname_lower = hostname.lower()
        
        for device_type, patterns in self.device_patterns.items():
            for pattern in patterns:
                if pattern in hostname_lower:
                    return device_type
                    
        return "unknown"
        
    def export_device_data(self, filename: str = "connected_devices.json"):
        """Export device data for room mapping integration"""
        device_data = {
            'timestamp': time.time(),
            'scan_time': datetime.now().isoformat(),
            'devices': [
                {
                    'ip': device.ip,
                    'mac': device.mac,
                    'hostname': device.hostname,
                    'device_type': device.device_type,
                    'signal_strength': device.signal_strength,
                    'last_seen': device.last_seen,
                    'room_assignment': device.room_assignment,
                    # Estimate position based on signal strength
                    'estimated_position': self._estimate_device_position(device)
                }
                for device in self.devices.values()
            ],
            'device_count': len(self.devices),
            'room_mapping_data': self._generate_room_mapping_data()
        }
        
        with open(filename, 'w') as f:
            json.dump(device_data, f, indent=2)
            
        logger.info(f"💾 Exported {len(self.devices)} devices to {filename}")
        return device_data
        
    def _estimate_device_position(self, device: ConnectedDevice) -> Tuple[float, float, float]:
        """Estimate device position based on signal characteristics"""
        # This is a simplified estimation based on signal strength
        # In a real implementation, you'd use triangulation with multiple access points
        
        rssi = device.signal_strength
        
        # Estimate distance based on signal strength (rough approximation)
        if rssi > -40:
            distance = 2.0  # Very close (same room as router)
            x, z = 0.0, 0.0
        elif rssi > -55:
            distance = 5.0  # Adjacent room
            x, z = 5.0, 2.0
        elif rssi > -70:
            distance = 8.0  # Nearby room
            x, z = 8.0, 3.0
        else:
            distance = 12.0  # Distant room
            x, z = 12.0, 5.0
            
        # Add some variation based on device type
        if device.device_type == 'tv':
            y = 0.5  # TVs are typically mounted lower
        elif device.device_type == 'phone':
            y = 1.2  # Phone height
        else:
            y = 1.0  # Default device height
            
        return (x, y, z)
        
    def _generate_room_mapping_data(self) -> Dict:
        """Generate room mapping data based on device clustering"""
        if not self.devices:
            return {}
            
        # Group devices by signal strength ranges (rough room estimation)
        rooms = {}
        room_id = 1
        
        # Sort devices by signal strength
        sorted_devices = sorted(self.devices.values(), 
                              key=lambda d: d.signal_strength, reverse=True)
        
        current_room_devices = []
        current_signal_range = None
        
        for device in sorted_devices:
            rssi = device.signal_strength
            
            # Define signal strength ranges for room grouping
            if rssi > -50:
                signal_range = "strong"  # Same room as router
            elif rssi > -65:
                signal_range = "medium"  # Adjacent rooms
            else:
                signal_range = "weak"    # Distant rooms
                
            if current_signal_range != signal_range:
                # Start new room group
                if current_room_devices:
                    room_name = f"room_{room_id}_{current_signal_range}"
                    rooms[room_name] = {
                        'device_count': len(current_room_devices),
                        'devices': [
                            {
                                'ip': d.ip,
                                'mac': d.mac,
                                'hostname': d.hostname,
                                'device_type': d.device_type,
                                'signal_strength': d.signal_strength,
                                'estimated_position': self._estimate_device_position(d)
                            }
                            for d in current_room_devices
                        ],
                        'signal_range': current_signal_range,
                        'avg_signal': sum(d.signal_strength for d in current_room_devices) / len(current_room_devices),
                        'room_id': room_id
                    }
                    room_id += 1
                    
                current_room_devices = [device]
                current_signal_range = signal_range
            else:
                current_room_devices.append(device)
                
        # Add final room
        if current_room_devices:
            room_name = f"room_{room_id}_{current_signal_range}"
            rooms[room_name] = {
                'device_count': len(current_room_devices),
                'devices': [
                    {
                        'ip': d.ip,
                        'mac': d.mac,
                        'hostname': d.hostname,
                        'device_type': d.device_type,
                        'signal_strength': d.signal_strength,
                        'estimated_position': self._estimate_device_position(d)
                    }
                    for d in current_room_devices
                ],
                'signal_range': current_signal_range,
                'avg_signal': sum(d.signal_strength for d in current_room_devices) / len(current_room_devices),
                'room_id': room_id
            }
            
        return rooms

def main():
    """Main function to run connected device scanner"""
    import argparse
    
    parser = argparse.ArgumentParser(description='WiFi Connected Device Scanner')
    parser.add_argument('--continuous', action='store_true', 
                       help='Run continuous scanning')
    parser.add_argument('--export', type=str, default='connected_devices.json',
                       help='Export filename for device data')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    scanner = ConnectedDeviceScanner()
    
    print("🏠 WiFi Connected Device Scanner for Room Mapping")
    print("=" * 50)
    
    try:
        if args.continuous:
            print("🔄 Starting continuous scanning...")
            print("Press Ctrl+C to stop")
            
            scanner.start_continuous_scan()
            
            while True:
                time.sleep(5)
                # Export data every 60 seconds
                if int(time.time()) % 60 == 0:
                    data = scanner.export_device_data(args.export)
                    print(f"📊 Active devices: {len(scanner.devices)}")
                    for room_name, room_data in data['room_mapping_data'].items():
                        print(f"   {room_name}: {room_data['device_count']} devices "
                              f"(avg signal: {room_data['avg_signal']:.1f}dBm)")
                        
        else:
            # Single scan
            print("📡 Performing single network scan...")
            devices = scanner.scan_network_devices()
            data = scanner.export_device_data(args.export)
            
            print(f"\n📊 Scan Results:")
            print(f"   Total devices: {len(devices)}")
            print(f"   Exported to: {args.export}")
            
            if data['room_mapping_data']:
                print(f"\n🏠 Estimated room layout:")
                for room_name, room_data in data['room_mapping_data'].items():
                    print(f"   {room_name}: {room_data['device_count']} devices "
                          f"(avg signal: {room_data['avg_signal']:.1f}dBm)")
                    for device in room_data['devices']:
                        print(f"      - {device['hostname']} ({device['device_type']}): {device['signal_strength']:.1f}dBm")
                        
    except KeyboardInterrupt:
        print("\n🛑 Stopping scanner...")
        scanner.stop_continuous_scan()
        print("✅ Scanner stopped successfully")

if __name__ == "__main__":
    main()