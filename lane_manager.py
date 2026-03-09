"""
Lane Manager Module
===================
Handles loading lane prototypes, assigning tracks to lanes, and calculating statistics.
"""

import pickle
import numpy as np
import os

class LaneManager:
    """Manages lane prototypes and track assignment"""
    
    def __init__(self):
        self.prototypes = []      # List of feature vectors for each lane
        self.prototype_paths = [] # List of list of points [(x,y),...] for visualization
        self.lane_names = {}      # {index: name_string}
        self.assignments = {}     # {track_id: lane_index}
        self.lane_counts = {}     # {lane_index: count}
        self.allowed_classes = {} # {lane_index: [cls_id, ...]}  empty list = all classes allowed
        
    def load_lanes(self, filepath: str) -> bool:
        """Load lane prototypes from pickle file"""
        if not os.path.exists(filepath):
            print(f"Lane file not found: {filepath}")
            return False
            
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                
            # Handle different formats
            if isinstance(data, dict):
                self.prototypes = data.get('prototypes', [])
                self.prototype_paths = data.get('paths', [])
                self.lane_names = data.get('names', {})
                raw_ac = data.get('allowed_classes', {})
                # Normalise keys to int
                self.allowed_classes = {int(k): v for k, v in raw_ac.items()} if raw_ac else {}
                print(f"DEBUG: Loaded {len(self.prototypes)} prototypes, {len(self.prototype_paths)} paths, allowed_classes={self.allowed_classes}")
            else:
                print("Unknown lane file format.")
                return False

            print(f"Loaded {len(self.prototypes)} lanes from {filepath}")
            return True
        except Exception as e:
            print(f"Error loading lanes: {e}")
            return False

    def load_from_data(self, data: dict) -> bool:
        """Load lanes directly from a data dictionary.
        
        Handles multiple key naming conventions:
          - 'prototypes' / 'paths'  (saved by save_lanes / _user_lanes.pkl)
          - 'lane_prototypes' / 'lane_paths'  (embedded in tracking PKL)
        """
        try:
            # Convention 1: direct keys (from _user_lanes.pkl or embedded_lane_data)
            if 'prototypes' in data:
                self.prototypes = data['prototypes']
                self.prototype_paths = data.get('paths', [])
                self.lane_names = data.get('names', {})
                raw_ac = data.get('allowed_classes', {})
                self.allowed_classes = {int(k): v for k, v in raw_ac.items()} if raw_ac else {}
                print(f"Loaded {len(self.prototypes)} lanes from data dictionary (prototypes key).")
                return len(self.prototypes) > 0
            # Convention 2: 'lane_*' prefixed keys (full tracking PKL dict)
            if 'lane_prototypes' in data:
                self.prototypes = data['lane_prototypes']
                self.prototype_paths = data.get('lane_paths', [])
                self.lane_names = data.get('lane_names', {})
                raw_ac = data.get('allowed_classes', {})
                self.allowed_classes = {int(k): v for k, v in raw_ac.items()} if raw_ac else {}
                print(f"Loaded {len(self.prototypes)} lanes from data dictionary (lane_prototypes key).")
                return len(self.prototypes) > 0
            # Convention 3: bare 'lanes' list (legacy)
            if 'lanes' in data:
                self.prototype_paths = data['lanes']
                self.prototypes = []
                return True
            return False
        except Exception as e:
            print(f"Error loading lanes from data: {e}")
            return False

    def extract_feature(self, points):
        """Extract geometric feature vector from a track's points"""
        points = np.array(points)
        if len(points) < 2: return None
        
        p_start = points[0]
        p_end = points[-1]
        p_mid = points[len(points)//2]
        
        dx = p_end[0] - p_start[0]
        dy = p_end[1] - p_start[1]
        mag = np.sqrt(dx**2 + dy**2)
        if mag == 0: return None
        
        w_dir = 200.0
        # Feature: [StartX, StartY, MidX, MidY, EndX, EndY, DirX, DirY]
        return np.array([
            p_start[0], p_start[1], 
            p_mid[0], p_mid[1], 
            p_end[0], p_end[1],
            (dx/mag) * w_dir, (dy/mag) * w_dir
        ], dtype=np.float32)

    def assign_lanes(self, trajectories, dist_threshold=1500.0):
        """
        Assign each track to the closest lane prototype.
        Matches webapp's UserDefinedLaneClassifier.assign_lanes logic:
        - Respects per-lane allowed_classes filtering
        - Falls back to ignoring class filter if all lanes reject the track
        trajectories: dict {track_id: [(frame, cx, cy, cls), ...]} 
        """
        self.assignments = {}
        self.lane_counts = {i: 0 for i in range(len(self.prototypes))}
        
        if not self.prototypes:
            return
            
        for tid, points in trajectories.items():
            if len(points) < 5: continue
            
            coords = [(p[1], p[2]) for p in points]
            track_cls = points[0][3] if len(points[0]) > 3 else None
            
            feat = self.extract_feature(coords)
            if feat is None: continue
            
            # First pass: respect per-lane class filters
            min_dist = float('inf')
            label = -1
            
            for i, proto in enumerate(self.prototypes):
                allowed = self.allowed_classes.get(i, [])
                if allowed and track_cls is not None and track_cls not in allowed:
                    continue
                dist = np.linalg.norm(feat - proto)
                if dist < min_dist:
                    min_dist = dist
                    label = i
            
            # Fallback: if class filtering rejected all lanes, ignore class filter
            if label == -1:
                for i, proto in enumerate(self.prototypes):
                    dist = np.linalg.norm(feat - proto)
                    if dist < min_dist:
                        min_dist = dist
                        label = i
            
            if min_dist < dist_threshold:
                self.assignments[tid] = label
                self.lane_counts[label] += 1
                
        print(f"Assigned {len(self.assignments)} tracks to {len(self.prototypes)} lanes.")
        return self.assignments

    def is_class_allowed(self, lane_idx: int, cls_id: int) -> bool:
        """Return True if cls_id is allowed in lane_idx.
        An empty (or missing) allowed_classes list means all classes are permitted."""
        allowed = self.allowed_classes.get(lane_idx, [])
        if not allowed:  # empty list ⟹ all allowed
            return True
        return cls_id in allowed

    def get_lane_count(self, lane_index):
        return self.lane_counts.get(lane_index, 0)

    def get_track_lane(self, track_id):
        return self.assignments.get(track_id, -1)

    def get_lane_name(self, index):
        """Get display name for a lane"""
        return self.lane_names.get(index, f"L{index+1}")

    def rename_lane(self, index, name):
        """Set custom name for a lane"""
        self.lane_names[index] = name
        
    def save_lanes(self, filepath):
        """Save lanes and names to PKL file"""
        data = {
            'prototypes': self.prototypes,
            'paths': self.prototype_paths,
            'names': self.lane_names
        }
        try:
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
            print(f"Saved lanes to {filepath}")
            return True
        except Exception as e:
            print(f"Error saving lanes: {e}")
            return False
