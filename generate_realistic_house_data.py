#!/usr/bin/env python3
"""
Generate realistic house layout data with more rooms
Creates a comprehensive house map for better visualization testing
"""

import json
import time
import numpy as np
from typing import List, Tuple

def create_comprehensive_house_layout():
    """Create a realistic house layout with multiple rooms"""
    print("🏗️ Generating comprehensive house layout...")
    
    # Define realistic room layouts for a typical house
    rooms_data = [
        {
            "room_id": "living_room",
            "name": "Living Room", 
            "vertices": [[3.0, 2.0], [9.0, 2.0], [9.0, 7.0], [3.0, 7.0]],
            "center": [6.0, 4.5],
            "area": 30.0,
            "signal_strength": -42.5,
            "typical_activities": ["watching TV", "reading", "socializing"]
        },
        {
            "room_id": "kitchen",
            "name": "Kitchen",
            "vertices": [[9.0, 2.0], [13.0, 2.0], [13.0, 6.0], [9.0, 6.0]],
            "center": [11.0, 4.0],
            "area": 16.0,
            "signal_strength": -45.3,
            "typical_activities": ["cooking", "eating", "cleaning"]
        },
        {
            "room_id": "dining_room", 
            "name": "Dining Room",
            "vertices": [[9.0, 6.0], [13.0, 6.0], [13.0, 9.0], [9.0, 9.0]],
            "center": [11.0, 7.5],
            "area": 12.0,
            "signal_strength": -44.1,
            "typical_activities": ["dining", "family meetings"]
        },
        {
            "room_id": "master_bedroom",
            "name": "Master Bedroom", 
            "vertices": [[1.0, 8.0], [6.0, 8.0], [6.0, 12.0], [1.0, 12.0]],
            "center": [3.5, 10.0],
            "area": 20.0,
            "signal_strength": -48.7,
            "typical_activities": ["sleeping", "dressing", "relaxing"]
        },
        {
            "room_id": "guest_bedroom",
            "name": "Guest Bedroom",
            "vertices": [[6.0, 8.0], [10.0, 8.0], [10.0, 11.0], [6.0, 11.0]],
            "center": [8.0, 9.5],
            "area": 12.0,
            "signal_strength": -49.2,
            "typical_activities": ["sleeping", "storage"]
        },
        {
            "room_id": "bathroom_main",
            "name": "Main Bathroom",
            "vertices": [[10.0, 8.0], [13.0, 8.0], [13.0, 10.0], [10.0, 10.0]],
            "center": [11.5, 9.0],
            "area": 6.0,
            "signal_strength": -52.1,
            "typical_activities": ["bathing", "personal care"]
        },
        {
            "room_id": "hallway",
            "name": "Hallway",
            "vertices": [[6.0, 7.0], [9.0, 7.0], [9.0, 8.0], [6.0, 8.0]],
            "center": [7.5, 7.5],
            "area": 3.0,
            "signal_strength": -46.8,
            "typical_activities": ["transitioning", "storage"]
        },
        {
            "room_id": "office",
            "name": "Home Office",
            "vertices": [[1.0, 2.0], [3.0, 2.0], [3.0, 5.0], [1.0, 5.0]],
            "center": [2.0, 3.5],
            "area": 6.0,
            "signal_strength": -41.2,
            "typical_activities": ["working", "studying", "computer use"]
        },
        {
            "room_id": "laundry_room",
            "name": "Laundry Room",
            "vertices": [[13.0, 10.0], [15.0, 10.0], [15.0, 12.0], [13.0, 12.0]],
            "center": [14.0, 11.0],
            "area": 4.0,
            "signal_strength": -53.5,
            "typical_activities": ["washing", "drying", "folding"]
        }
    ]
    
    # Generate wall boundaries based on room layouts
    boundaries = [
        # Outer perimeter
        [[1.0, 2.0], [15.0, 2.0], [15.0, 12.0], [1.0, 12.0]],
        
        # Internal walls
        [[3.0, 2.0], [3.0, 7.0]],  # Office - Living room divider
        [[9.0, 2.0], [9.0, 9.0]], # Living room - Kitchen/Dining divider
        [[1.0, 8.0], [10.0, 8.0]], # Bedrooms hallway wall
        [[6.0, 7.0], [6.0, 8.0]], # Hallway section
        [[10.0, 8.0], [10.0, 11.0]], # Guest bedroom - bathroom wall
        [[13.0, 6.0], [13.0, 10.0]], # Kitchen - dining room divider
        [[13.0, 10.0], [13.0, 12.0]] # Bathroom - laundry room wall
    ]
    
    # Convert room data to expected format
    rooms = []
    for room_data in rooms_data:
        rooms.append({
            "room_id": room_data["room_id"],
            "vertices": room_data["vertices"],
            "center": room_data["center"],
            "area": room_data["area"],
            "signal_characteristics": {
                "avg_strength": room_data["signal_strength"],
                "variance": np.random.uniform(1.5, 4.0),  # Random variance
                "dominant_frequency": 2.4,
                "typical_activities": room_data["typical_activities"],
                "name": room_data["name"]
            }
        })
    
    # Generate realistic signal heatmap
    heatmap_size = 100
    heatmap = generate_signal_heatmap(rooms_data, heatmap_size)
    
    # Create calibration data with multiple reference points
    calibration_status = {
        "is_calibrated": True,
        "calibration_points": 6,
        "calibration_rmse": 0.087,
        "transformation_matrix": [
            [1.15, 0.02, 0.0, 2.3],
            [-0.01, 1.18, 0.0, 1.2], 
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ],
        "calibration_details": [
            {
                "description": "Living room center",
                "wifi_coords": [0.0, 0.0, 1.5],
                "real_coords": [6.0, 4.5, 1.5],
                "confidence": 1.0
            },
            {
                "description": "Kitchen corner", 
                "wifi_coords": [3.5, 1.2, 1.5],
                "real_coords": [11.0, 4.0, 1.5],
                "confidence": 0.95
            },
            {
                "description": "Master bedroom center",
                "wifi_coords": [-2.5, 4.8, 1.5],
                "real_coords": [3.5, 10.0, 1.5],
                "confidence": 0.9
            },
            {
                "description": "Home office",
                "wifi_coords": [-3.0, -1.0, 1.5],
                "real_coords": [2.0, 3.5, 1.5],
                "confidence": 0.85
            },
            {
                "description": "Front door entrance",
                "wifi_coords": [-1.5, -2.5, 1.5],
                "real_coords": [7.0, 2.0, 1.5],
                "confidence": 0.8
            },
            {
                "description": "Dining room",
                "wifi_coords": [4.2, 3.1, 1.5],
                "real_coords": [11.0, 7.5, 1.5],
                "confidence": 0.85
            }
        ]
    }
    
    comprehensive_layout = {
        "timestamp": time.time(),
        "rooms": rooms,
        "boundaries": boundaries,
        "signal_heatmap": heatmap,
        "mapping_bounds": {
            "x_min": 0.0, "x_max": 16.0,
            "y_min": 0.0, "y_max": 13.0, 
            "z_min": 0.0, "z_max": 3.0
        },
        "grid_resolution": 0.1,
        "calibration_status": calibration_status,
        "stats": {
            "total_rooms": len(rooms),
            "total_boundaries": len(boundaries),
            "data_points": 450,  # Simulated data points
            "signal_measurements": 1200,
            "total_area": sum(room["area"] for room in rooms),
            "house_type": "Single-family home"
        },
        "metadata": {
            "generated_by": "Enhanced WiFi House Mapper",
            "version": "2.0",
            "features": ["multi_scale_clustering", "signal_aware_boundaries", "calibrated_coordinates"],
            "house_description": "Modern single-family home with 9 rooms including living spaces, bedrooms, and utility areas"
        }
    }
    
    return comprehensive_layout

def generate_signal_heatmap(rooms_data: List, size: int) -> List[List[float]]:
    """Generate realistic signal strength heatmap"""
    heatmap = []
    
    for i in range(size):
        row = []
        for j in range(size):
            # Convert grid position to real coordinates
            x = (i / size) * 16.0
            y = (j / size) * 13.0
            
            # Find which room this point belongs to
            signal = -60.0  # Default outside/wall signal
            
            for room in rooms_data:
                if point_in_room((x, y), room["vertices"]):
                    # Inside room - use room's signal strength with some noise
                    signal = room["signal_strength"] + np.random.normal(0, 2.0)
                    break
            
            row.append(signal)
        heatmap.append(row)
    
    return heatmap

def point_in_room(point: Tuple[float, float], vertices: List[List[float]]) -> bool:
    """Check if point is inside room using ray casting algorithm"""
    x, y = point
    n = len(vertices)
    inside = False
    
    j = n - 1
    for i in range(n):
        xi, yi = vertices[i]
        xj, yj = vertices[j]
        
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    
    return inside

def main():
    """Generate comprehensive house layout"""
    print("🏠 Comprehensive House Layout Generator")
    print("=" * 50)
    
    # Generate the layout
    layout = create_comprehensive_house_layout()
    
    # Save to file
    filename = "house_layout_calibrated.json"
    with open(filename, 'w') as f:
        json.dump(layout, f, indent=2)
    
    print(f"✅ Comprehensive house layout generated!")
    print(f"   📄 Saved to: {filename}")
    print(f"   🏠 Total rooms: {layout['stats']['total_rooms']}")
    print(f"   🧱 Boundaries: {layout['stats']['total_boundaries']}")
    print(f"   📐 Total area: {layout['stats']['total_area']:.1f} m²")
    print(f"   🎯 Calibrated: {layout['calibration_status']['is_calibrated']}")
    print(f"   📊 RMSE: {layout['calibration_status']['calibration_rmse']:.3f}m")
    
    print(f"\n🏠 Room Details:")
    for room in layout['rooms']:
        name = room['signal_characteristics'].get('name', room['room_id'])
        area = room['area']
        signal = room['signal_characteristics']['avg_strength']
        print(f"   • {name}: {area:.1f}m² (signal: {signal:.1f}dBm)")
    
    print(f"\n📋 Next steps:")
    print(f"   1. Copy to visualization: cp {filename} env/visualization/")
    print(f"   2. Refresh browser to see new layout")
    print(f"   3. Use 'House Layout' toggle in visualization")

if __name__ == "__main__":
    main()