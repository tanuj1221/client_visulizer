
import sys
import os
import pickle
import numpy as np

# Add current directory to path
sys.path.append(r'e:\car_let\deep-oc\tracking_visualizer')

try:
    from lane_manager import LaneManager
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

def test_lane_manager():
    print("Testing LaneManager...")
    lm = LaneManager()
    
    # Path to existing lanes file
    lanes_path = r"e:\car_let\deep-oc\user_lanes.pkl"
    
    if not os.path.exists(lanes_path):
        print(f"Skipping load test: {lanes_path} not found.")
        return

    if lm.load_lanes(lanes_path):
        print(f"✅ Loaded {len(lm.prototypes)} lanes.")
    else:
        print("❌ Failed to load lanes.")
        return

    # Create dummy trajectories
    # Format: {tid: [(frame, cx, cy, cls), ...]}
    # Let's create a track that follows the first prototype roughly
    if lm.prototype_paths:
        proto = lm.prototype_paths[0]
        dummy_track = []
        for i, pt in enumerate(proto):
            dummy_track.append((i, pt[0], pt[1], 2)) # class 2
        
        trajectories = {101: dummy_track}
        
        print("Assigning dummy track...")
        assignments = lm.assign_lanes(trajectories)
        
        if 101 in assignments:
            lane_idx = assignments[101]
            print(f"✅ Track 101 assigned to Lane {lane_idx+1}.")
            assert lane_idx == 0
        else:
            print("❌ Track 101 not assigned.")
            
        counts = lm.get_lane_count(0)
        print(f"Lane 0 count: {counts}")
    
    print("LaneManager Test Complete.")

if __name__ == "__main__":
    test_lane_manager()
