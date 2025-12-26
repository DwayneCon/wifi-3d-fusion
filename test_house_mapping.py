#!/usr/bin/env python3
"""
Test script for WiFi house mapping integration
Creates sample house layout data for testing the visualization integration
"""

import json
import time
from wifi_house_mapper import WiFiHouseMapper, CalibrationPoint

def create_test_house_layout():
    """Create a test house layout for demonstration"""
    print("🧪 Creating test house layout...")
    
    # Create a simple test layout with predefined rooms
    test_layout = {
        "timestamp": time.time(),
        "rooms": [
            {
                "room_id": "living_room",
                "vertices": [[2.0, 1.0], [8.0, 1.0], [8.0, 5.0], [2.0, 5.0]],
                "center": [5.0, 3.0],
                "area": 24.0,
                "signal_characteristics": {
                    "avg_strength": -45.5,
                    "variance": 2.1,
                    "dominant_frequency": 2.4
                }
            },
            {
                "room_id": "kitchen", 
                "vertices": [[8.0, 1.0], [12.0, 1.0], [12.0, 4.0], [8.0, 4.0]],
                "center": [10.0, 2.5],
                "area": 12.0,
                "signal_characteristics": {
                    "avg_strength": -42.3,
                    "variance": 3.2,
                    "dominant_frequency": 2.4
                }
            },
            {
                "room_id": "bedroom",
                "vertices": [[2.0, 5.0], [6.0, 5.0], [6.0, 8.0], [2.0, 8.0]],
                "center": [4.0, 6.5], 
                "area": 12.0,
                "signal_characteristics": {
                    "avg_strength": -48.7,
                    "variance": 1.8,
                    "dominant_frequency": 2.4
                }
            }
        ],
        "boundaries": [
            # Outer walls
            [[2.0, 1.0], [12.0, 1.0], [12.0, 8.0], [2.0, 8.0]],
            # Internal walls
            [[8.0, 1.0], [8.0, 5.0]],  # Living room - Kitchen divider
            [[2.0, 5.0], [8.0, 5.0]]   # Living room - Bedroom divider
        ],
        "signal_heatmap": [[0 for _ in range(100)] for _ in range(100)],
        "mapping_bounds": {
            "x_min": 0.0, "x_max": 14.0,
            "y_min": 0.0, "y_max": 10.0, 
            "z_min": 0.0, "z_max": 3.0
        },
        "grid_resolution": 0.1,
        "calibration_status": {
            "is_calibrated": True,
            "calibration_points": 4,
            "calibration_rmse": 0.142,
            "transformation_matrix": [
                [1.2, 0.0, 0.0, 2.5],
                [0.0, 1.2, 0.0, 1.0], 
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]
            ],
            "calibration_details": [
                {
                    "description": "Living room center",
                    "wifi_coords": [0.0, 0.0, 1.5],
                    "real_coords": [5.0, 3.0, 1.5],
                    "confidence": 1.0
                },
                {
                    "description": "Kitchen corner", 
                    "wifi_coords": [2.0, 1.5, 1.5],
                    "real_coords": [10.0, 2.5, 1.5],
                    "confidence": 0.9
                }
            ]
        },
        "stats": {
            "total_rooms": 3,
            "total_boundaries": 3,
            "data_points": 150,
            "signal_measurements": 320
        }
    }
    
    # Save test layout
    filename = "env/visualization/house_layout_calibrated.json"
    with open(filename, 'w') as f:
        json.dump(test_layout, f, indent=2)
    
    print(f"✅ Test house layout saved to: {filename}")
    print(f"   🏠 {test_layout['stats']['total_rooms']} rooms")
    print(f"   🧱 {test_layout['stats']['total_boundaries']} boundaries")
    print(f"   🎯 Calibrated coordinates: {test_layout['calibration_status']['is_calibrated']}")
    print(f"   📊 RMSE: {test_layout['calibration_status']['calibration_rmse']:.3f}m")
    
    return test_layout

def test_real_mapping():
    """Test real WiFi house mapping with calibration"""
    print("\n🔬 Testing real WiFi house mapping...")
    
    mapper = WiFiHouseMapper()
    
    # Add calibration points for testing
    print("🎯 Adding calibration points...")
    mapper.add_calibration_point(
        wifi_coords=(0.0, 0.0, 1.5),
        real_coords=(5.0, 3.0, 1.5),
        description="Living room center",
        confidence=1.0
    )
    
    mapper.add_calibration_point(
        wifi_coords=(2.0, 1.5, 1.5),
        real_coords=(10.0, 2.5, 1.5), 
        description="Kitchen corner",
        confidence=0.9
    )
    
    mapper.add_calibration_point(
        wifi_coords=(-1.0, 2.5, 1.5),
        real_coords=(4.0, 6.5, 1.5),
        description="Bedroom center",
        confidence=0.8
    )
    
    # Get calibration status
    status = mapper.get_calibration_status()
    print(f"✅ Calibration complete:")
    print(f"   Points: {status['calibration_points']}")
    print(f"   RMSE: {status['calibration_rmse']:.3f}m")
    
    return mapper

def main():
    """Main test function"""
    print("🧪 WiFi House Mapping Integration Test")
    print("=" * 50)
    
    # Create test layout for visualization
    test_layout = create_test_house_layout()
    
    # Test real mapping components
    mapper = test_real_mapping()
    
    print(f"\n✅ Integration test complete!")
    print(f"📋 Next steps:")
    print(f"   1. Open visualization: env/visualization/index.html")
    print(f"   2. Toggle 'House Layout' control to see room boundaries")
    print(f"   3. Check 'House Mapping' panel for status")
    print(f"   4. Run real mapping: python wifi_house_mapper.py")

if __name__ == "__main__":
    main()