#!/usr/bin/env python3
"""
Person Control Interface
Simple file-based communication with the running Pure CSI detector
"""

import json
import time
from datetime import datetime
from person_identifier import PersonIdentifier

def main():
    print("👤 Person Learning Interface")
    print("=" * 50)
    
    # Check if the pure CSI detector is running
    try:
        with open("data.json", "r") as f:
            data = json.load(f)
            if not data.get("csi_active", False):
                print("❌ Pure CSI system is not running. Please start it first:")
                print("   python3 pure_csi_person_detector.py")
                return
            print(f"✅ Pure CSI system is running! (Frame #{data.get('frame_id', 0)})")
            if data.get('persons'):
                print(f"🚶 Currently detecting {len(data['persons'])} person(s)")
    except FileNotFoundError:
        print("❌ No data.json found. Please start the pure CSI system first:")
        print("   python3 pure_csi_person_detector.py")
        return
    
    # Create identifier for local control
    identifier = PersonIdentifier()
    
    while True:
        print("\n📋 Available Commands:")
        print("1. 🎓 learn <name>     - Start learning movement patterns")
        print("2. ⏹️  stop           - Stop learning and save profile") 
        print("3. 📊 status          - Show current status")
        print("4. 🗑️  delete <name>  - Delete a person profile")
        print("5. 🎯 identify        - Try to identify current detections")
        print("6. 👋 quit           - Exit")
        
        try:
            command = input("\n> ").strip().split()
            
            if not command:
                continue
                
            if command[0] == "learn":
                if len(command) < 2:
                    print("❌ Usage: learn <your_name>")
                    continue
                    
                name = " ".join(command[1:])
                print(f"🎓 Starting learning mode for '{name}'...")
                print("🚶 Move around normally for 30-60 seconds")
                print("💡 The system will learn your movement patterns")
                print("⏱️  Type 'stop' when done")
                
                identifier.start_learning(name)
                
            elif command[0] == "stop":
                result = identifier.stop_learning()
                if result:
                    print(f"✅ Successfully created profile for '{result}'!")
                    print("🎯 Profile saved for future identification")
                else:
                    print("❌ No active learning session to stop")
                    
            elif command[0] == "status":
                # Show both system and identifier status
                try:
                    with open("data.json", "r") as f:
                        data = json.load(f)
                    
                    print(f"\n📊 System Status:")
                    print(f"   🏃 CSI Active: {'✅' if data.get('csi_active') else '❌'}")
                    print(f"   🆔 Frame: {data.get('frame_id', 0)}")
                    print(f"   🚶 Detected: {len(data.get('persons', []))} person(s)")
                    print(f"   📶 Signal: {data.get('signal_strength', 'N/A')} dBm")
                    
                    if data.get('persons'):
                        for person in data['persons']:
                            pid = person['id']
                            conf = person['confidence']
                            identified = person.get('identified_as', 'Unknown')
                            print(f"      👤 Person {pid}: {conf:.1f}% confidence")
                            if identified != 'Unknown':
                                print(f"         🎯 Identified as: {identified}")
                    
                except Exception as e:
                    print(f"❌ Error reading system status: {e}")
                
                # Show identifier status
                ident_status = identifier.get_status()
                print(f"\n👤 Person Identification:")
                print(f"   🎓 Learning: {'✅' if ident_status.get('learning_mode') else '❌'}")
                if ident_status.get('current_target'):
                    print(f"   🎯 Target: {ident_status['current_target']}")
                    print(f"   📝 Observations: {ident_status.get('learning_observations', 0)}")
                print(f"   👥 Profiles: {ident_status.get('profiles_count', 0)}")
                
                if ident_status.get('profile_names'):
                    print(f"   📋 Known People: {', '.join(ident_status['profile_names'])}")
                    
            elif command[0] == "identify":
                try:
                    with open("data.json", "r") as f:
                        data = json.load(f)
                    
                    persons = data.get('persons', [])
                    if not persons:
                        print("🤷 No persons currently detected")
                        continue
                    
                    print(f"🎯 Analyzing {len(persons)} detected person(s)...")
                    
                    # Try to identify each person
                    for person in persons:
                        # Create fake CSI data from current detection
                        fake_csi = [{
                            'rssi': person.get('signal_strength', -50),
                            'movement_strength': data.get('environmental_analysis', {}).get('movement_strength', 0)
                        }]
                        
                        identified = identifier.identify_persons([person], fake_csi)
                        if identified:
                            p = identified[0]
                            name = p.get('identified_as', 'Unknown')
                            conf = p.get('identification_confidence', 0)
                            
                            if name != 'Unknown':
                                print(f"   👤 Person {p['id']}: {name} ({conf:.1f}% confidence)")
                            else:
                                print(f"   👤 Person {p['id']}: Unknown person")
                        
                except Exception as e:
                    print(f"❌ Error during identification: {e}")
                    
            elif command[0] == "delete":
                if len(command) < 2:
                    print("❌ Usage: delete <name>")
                    continue
                    
                name = " ".join(command[1:])
                if identifier.delete_profile(name):
                    print(f"🗑️ Deleted profile for '{name}'")
                else:
                    print(f"❌ No profile found for '{name}'")
                    
            elif command[0] == "quit":
                print("👋 Goodbye!")
                break
                
            else:
                print("❌ Unknown command. Try 'status' or 'learn <name>'")
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()