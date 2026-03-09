"""
Frame Renderer Module
=====================
Renders tracking visualizations on video frames.
"""

import numpy as np
import cv2
import colorsys

from data_loader import TrackingDataLoader


def _smooth_points(pts, kernel=5):
    """Smooth a list of (x, y) tuples with a moving-average kernel."""
    if len(pts) < kernel:
        return pts
    arr = np.array(pts, dtype=np.float64)
    k = np.ones(kernel) / kernel
    sx = np.convolve(arr[:, 0], k, mode='valid')
    sy = np.convolve(arr[:, 1], k, mode='valid')
    return [(int(x), int(y)) for x, y in zip(sx, sy)]


class FrameRenderer:
    """Renders tracking visualizations on video frames"""
    
    def __init__(self, data_loader: TrackingDataLoader):
        self.loader = data_loader
        
        # Default class colors (BGR format for OpenCV) — extended dynamically
        self.class_colors = {
            2: (219, 152, 52),   # Car
            3: (15, 196, 241),   # Motorcycle
            5: (113, 204, 46),   # Bus
            7: (60, 76, 231)     # Truck
        }
        
        # Display settings
        self.show_masks = True
        self.show_ids = True
        self.show_classes = True
        self.show_trajectories = True
        self.show_bboxes = True
        
        # Visual settings
        self.mask_opacity = 0.4
        self.trail_length = 30
    
    def get_color(self, class_id: int) -> tuple:
        """Get BGR color for a class, auto-generating one for unknown IDs."""
        if class_id not in self.class_colors:
            # Generate a stable color from class_id using golden-ratio hue
            h = (class_id * 0.618033988749895) % 1.0
            r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
            self.class_colors[class_id] = (int(b * 255), int(g * 255), int(r * 255))
        return self.class_colors[class_id]

    def get_class_name(self, class_id: int) -> str:
        """Get display name for a class ID from the loaded PKL or fallback."""
        class_map = self.loader.class_map
        if class_map:
            return class_map.get(class_id, f'Class {class_id}')
        # Legacy fallback
        _fallback = {2: 'Car', 3: 'Motorcycle', 5: 'Bus', 7: 'Truck'}
        return _fallback.get(class_id, f'Class {class_id}')
    
    def render_frame(self, frame_num: int) -> np.ndarray:
        """Render a complete frame with all visualizations"""
        frame = self.loader.get_frame(frame_num)
        if frame is None:
            return None
        
        tracks = self.loader.get_frame_tracking(frame_num)
        
        # Determine which tracks have mask data
        tracks_with_mask = set()

        # Draw in order (back to front)
        if self.show_trajectories:
            self._draw_trajectories(frame, tracks, frame_num)
        
        if self.show_masks:
            tracks_with_mask = self._draw_masks(frame, tracks)
        
        # Bounding boxes:
        #   - Always draw for tracks that have NO mask (so they're never invisible)
        #   - Also draw for all tracks when bbox toggle is on
        self._draw_bboxes(frame, tracks, force_ids=None if self.show_bboxes else tracks_with_mask)
        
        if self.show_ids or self.show_classes:
            self._draw_labels(frame, tracks)
        
        return frame
    
    def _draw_trajectories(self, frame: np.ndarray, tracks: list, frame_num: int):
        """Draw trajectory trails from tracking data"""
        if not self.loader.tracking_data:
            return
        
        frames_data = self.loader.tracking_data.get('frames', [])
        frame_index = self.loader._frame_index  # {absolute_frame_num: frame_data}
        chunk_start = self.loader.chunk_start_frame

        def _get_frame_tracks(local_fn: int) -> list:
            """Return tracks for a video-local frame number."""
            if frame_index:
                # Try with chunk offset first, then without (chunk video case)
                fd = frame_index.get(local_fn + chunk_start) or frame_index.get(local_fn)
                return fd.get('tracks', []) if fd else []
            if local_fn < len(frames_data):
                return frames_data[local_fn].get('tracks', [])
            return []

        for track in tracks:
            track_id = track['id']
            class_id = track.get('cls', 2)
            color = self.get_color(class_id)
            
            # Build trajectory by looking back through previous frames
            points = []
            start_frame = max(0, frame_num - self.trail_length)
            
            for fn in range(start_frame, frame_num + 1):
                for t in _get_frame_tracks(fn):
                    if t['id'] == track_id:
                        bbox = t.get('bbox', [])
                        if len(bbox) >= 4:
                            # Calculate centroid
                            cx = int((bbox[0] + bbox[2]) / 2)
                            cy = int((bbox[1] + bbox[3]) / 2)
                            points.append((cx, cy))
                        break
            
            # Draw trajectory line
            if len(points) >= 2:
                for i in range(len(points) - 1):
                    # Fade effect - older points are more transparent
                    alpha = (i + 1) / len(points)
                    line_color = tuple(int(c * (0.3 + 0.7 * alpha)) for c in color)
                    thickness = max(2, int(4 * alpha))
                    cv2.line(frame, points[i], points[i + 1], line_color, thickness, cv2.LINE_AA)
    
    def _draw_masks(self, frame: np.ndarray, tracks: list) -> set:
        """Draw segmentation masks. Returns set of track IDs that had a mask drawn."""
        overlay = frame.copy()
        drawn_ids = set()
        
        for track in tracks:
            mask_points = track.get('mask')
            if mask_points is None or len(mask_points) == 0:
                continue
            
            class_id = track.get('cls', 2)
            color = self.get_color(class_id)
            
            try:
                points = np.array(mask_points, dtype=np.int32)
                cv2.fillPoly(overlay, [points], color)
                drawn_ids.add(track['id'])
            except:
                pass
        
        cv2.addWeighted(overlay, self.mask_opacity, frame, 1 - self.mask_opacity, 0, frame)
        return drawn_ids
    
    def _draw_bboxes(self, frame: np.ndarray, tracks: list, force_ids: set = None):
        """Draw bounding boxes.
        
        Args:
            force_ids: If provided, only skip tracks whose ID is in this set
                       (used to skip tracks that already have a mask drawn).
                       If None, draw bboxes for all tracks.
        """
        for track in tracks:
            bbox = track.get('bbox', [])
            if len(bbox) < 4:
                continue
            
            track_id = track['id']
            # Skip tracks that already have a mask, unless bbox toggle is on
            if force_ids is not None and track_id in force_ids:
                continue

            class_id = track.get('cls', 2)
            color = self.get_color(class_id)
            
            x1, y1, x2, y2 = map(int, bbox[:4])
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    def _draw_labels(self, frame: np.ndarray, tracks: list):
        """Draw labels (ID, class)"""
        for track in tracks:
            bbox = track.get('bbox', [])
            if len(bbox) < 4:
                continue
            
            track_id = track['id']
            class_id = track.get('cls', 2)
            
            x1, y1, x2, y2 = bbox[:4]
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            parts = []
            if self.show_ids:
                parts.append(f"ID:{track_id}")
            if self.show_classes:
                parts.append(self.get_class_name(class_id))
            
            if not parts:
                continue
            
            label = " | ".join(parts)
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            cv2.rectangle(frame, 
                         (cx - text_w//2 - 5, cy - text_h - 5),
                         (cx + text_w//2 + 5, cy + 5),
                         (0, 0, 0), -1)
            cv2.putText(frame, label, (cx - text_w//2, cy), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def draw_all_trajectories(self, frame: np.ndarray):
        """Draw ALL complete trajectories on the frame (for counting mode)"""
        trajectories = self.loader.get_all_trajectories()
        
        for track_id, points in trajectories.items():
            if len(points) < 2:
                continue
            
            class_id = points[0][3]
            color = self.get_color(class_id)
            
            raw = [(points[i][1], points[i][2]) for i in range(len(points))]
            smooth = _smooth_points(raw)
            
            for i in range(len(smooth) - 1):
                alpha = (i + 1) / len(smooth)
                line_color = tuple(int(c * (0.4 + 0.6 * alpha)) for c in color)
                cv2.line(frame, smooth[i], smooth[i + 1], line_color, 2, cv2.LINE_AA)
    
    def draw_incomplete_trajectories(self, frame: np.ndarray, incomplete_list: list, 
                                      valid_tracks: set = None, inferred_tracks: set = None):
        """Draw incomplete trajectories in a distinctive style.
        
        Args:
            frame: The frame to draw on
            incomplete_list: List of (track_id, points, class_id) tuples
            valid_tracks: Set of track_ids that are valid (crossed lines properly)
            inferred_tracks: Set of track_ids that were inferred via enhancement
        """
        valid_tracks = valid_tracks or set()
        inferred_tracks = inferred_tracks or set()
        
        for track_id, points, class_id in incomplete_list:
            if len(points) < 2:
                continue
            
            # Choose color based on status
            if track_id in inferred_tracks:
                # Inferred - purple/magenta dashed
                color = (230, 100, 200)  # Magenta in BGR
            else:
                # Not yet inferred - orange dashed  
                color = (0, 165, 255)  # Orange in BGR
            
            # Draw dashed line for incomplete trajectories
            for i in range(len(points) - 1):
                p1 = points[i]
                p2 = points[i + 1]
                
                # Only draw every other segment for dashed effect
                if i % 2 == 0:
                    cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)
            
            # Draw a circle at start and end
            if len(points) > 0:
                cv2.circle(frame, points[0], 5, color, -1, cv2.LINE_AA)
                cv2.circle(frame, points[-1], 5, color, 2, cv2.LINE_AA)
    
    def draw_filtered_trajectories(self, frame: np.ndarray, track_list: list, 
                                     is_enhanced: bool = False):
        """Draw only specific trajectories from a list."""
        for track_id, points, class_id in track_list:
            if len(points) < 2:
                continue
            
            if is_enhanced:
                color = (200, 100, 230)
            else:
                color = self.get_color(class_id)
            
            dim_color = tuple(int(c * 0.4) for c in color)
            smooth = _smooth_points(points)
            for i in range(len(smooth) - 1):
                cv2.line(frame, smooth[i], smooth[i + 1], dim_color, 1, cv2.LINE_AA)

    def draw_lanes(self, frame: np.ndarray, lane_manager, lane_colors: dict = None, active_lane_idx: int = None):
        """Draw lane prototypes — same sleek style for single-lane and all-lanes views."""
        if not lane_manager.prototype_paths:
            return
        
        for i, path in enumerate(lane_manager.prototype_paths):
            if active_lane_idx is not None and i != active_lane_idx:
                continue
            
            if not path or len(path) < 2:
                continue
            
            try:
                pts = np.array(path, dtype=np.int32).reshape((-1, 1, 2))
            except Exception:
                continue
            
            color = (0, 255, 0)
            if lane_colors and i in lane_colors:
                color = tuple(lane_colors[i])
            
            # Sleek line: thin dark outline + colored core
            cv2.polylines(frame, [pts], False, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)
            
            # Label at start point
            start_pt = (int(path[0][0]), int(path[0][1]))
            label = lane_manager.get_lane_name(i)
            count = lane_manager.get_lane_count(i)
            if count > 0:
                label += f" ({count})"
            
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx, ty = start_pt[0] + 8, start_pt[1] - 4
            cv2.rectangle(frame, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2), (0, 0, 0), -1)
            cv2.putText(frame, label, (tx, ty), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    def draw_trajectories_with_lanes(self, frame: np.ndarray, lane_manager, lane_colors: dict = None):
        """Draw assigned trajectories, colored by their lane.
        Only tracks with a lane assignment are drawn (matches webapp behaviour)."""
        trajectories = self.loader.get_all_trajectories()
        
        for track_id, points in trajectories.items():
            if len(points) < 5:
                continue
            
            lane_idx = lane_manager.get_track_lane(track_id)
            if lane_idx == -1:
                continue  # skip unassigned — webapp only shows assigned tracks
            
            if lane_colors and lane_idx in lane_colors:
                color = tuple(lane_colors[lane_idx])  # already BGR
            else:
                color = (0, 255, 0)
            
            dim_color = tuple(int(c * 0.4) for c in color)
            raw = [(int(points[j][1]), int(points[j][2])) for j in range(len(points))]
            smooth = _smooth_points(raw)
            for j in range(len(smooth) - 1):
                cv2.line(frame, smooth[j], smooth[j + 1], dim_color, 1, cv2.LINE_AA)
