#!/usr/bin/env python3
"""
Person Learning Tool
Interactive command-line interface for the Person Identification system
"""

import time
import logging
from pure_csi_person_detector import PureCSIPersonDetector

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

def main():
    print("👤 Person Learning Tool")
    print("=" * 50)
    print("This tool helps you train the system to recognize you!")
    print()
    
    # Check if the pure CSI detector is already running
    try:
        with open("data.json", "r") as f:
            import json
            data = json.load(f)
            if data.get("csi_active", False):
                print("✅ Pure CSI system is running!")
            else:
                print("❌ Pure CSI system is not running. Please start it first:")
                print("   python3 pure_csi_person_detector.py")
                return
    except FileNotFoundError:
        print("❌ No data.json found. Please start the pure CSI system first:")
        print("   python3 pure_csi_person_detector.py")
        return
    
    # Connect to detector for learning control
    detector = PureCSIPersonDetector()
    
    while True:
        print("\n📋 Available Commands:")
        print("1. 🎓 start_learning <name>  - Start learning your movement patterns")
        print("2. ⏹️  stop_learning         - Stop learning and create your profile") 
        print("3. 📊 status               - Show current system status")
        print("4. 🗑️  delete <name>        - Delete a person profile")
        print("5. 👋 quit                 - Exit")
        
        try:
            command = input("\n> ").strip().split()
            
            if not command:
                continue
                
            if command[0] == "start_learning":
                if len(command) < 2:
                    print("❌ Usage: start_learning <your_name>")
                    continue
                    
                name = " ".join(command[1:])
                print(f"🎓 Starting learning mode for '{name}'...")
                print("🚶 Please move around normally for 30-60 seconds while staying near your computer")
                print("💡 The system will learn your movement patterns and WiFi signal characteristics")
                print("⏱️  Type 'stop_learning' when done")
                
                detector.start_learning(name)
                
            elif command[0] == "stop_learning":
                result = detector.stop_learning()
                if result:
                    print(f"✅ Successfully created profile for '{result}'!")
                    print("🎯 The system can now identify you when you move around")
                else:
                    print("❌ No active learning session to stop")
                    
            elif command[0] == "status":
                status = detector.get_status()
                ident_status = status.get('identification', {})
                
                print(f"\n📊 System Status:")
                print(f"   🏃 Running: {'✅' if status['running'] else '❌'}")
                print(f"   📡 Real CSI: {'✅' if status['real_csi_active'] else '❌'}")
                print(f"   📶 Networks: {status['networks_tracked']}")
                print(f"   ⏱️  Uptime: {status['uptime']:.1f}s")
                print(f"   🆔 Frame: {status['frame_id']}")
                
                print(f"\n👤 Person Identification:")
                print(f"   🎓 Learning: {'✅' if ident_status.get('learning_mode') else '❌'}")
                if ident_status.get('current_target'):
                    print(f"   🎯 Target: {ident_status['current_target']}")
                    print(f"   📝 Observations: {ident_status.get('learning_observations', 0)}")
                print(f"   👥 Profiles: {ident_status.get('profiles_count', 0)}")
                
                if ident_status.get('profile_names'):
                    print(f"   📋 Known People: {', '.join(ident_status['profile_names'])}")
                    
            elif command[0] == "delete":
                if len(command) < 2:
                    print("❌ Usage: delete <name>")
                    continue
                    
                name = " ".join(command[1:])
                if detector.delete_profile(name):
                    print(f"🗑️ Deleted profile for '{name}'")
                else:
                    print(f"❌ No profile found for '{name}'")
                    
            elif command[0] == "quit":
                print("👋 Goodbye!")
                break
                
            else:
                print("❌ Unknown command. Try 'status' or 'start_learning <name>'")
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()