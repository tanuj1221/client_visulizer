"""
Data Loader Module
==================
Handles loading and accessing video and PKL tracking data.
"""

import pickle
import numpy as np
import cv2
import threading
import os

# COCO class name defaults (superset — covers custom models that reuse COCO IDs)
_COCO_NAMES = {
    0: 'Person', 1: 'Bicycle', 2: 'Car', 3: 'Motorcycle', 4: 'Airplane',
    5: 'Bus', 6: 'Train', 7: 'Truck', 8: 'Boat', 9: 'Traffic Light',
    10: 'Fire Hydrant', 11: 'Stop Sign', 12: 'Parking Meter', 13: 'Bench',
    14: 'Bird', 15: 'Cat', 16: 'Dog', 17: 'Horse', 18: 'Sheep', 19: 'Cow',
    # extend as needed
}


class TrackingDataLoader:
    """Handles loading and accessing PKL tracking data"""
    
    def __init__(self):
        self.video_path = None
        self.trajectories = None
        self.tracking_data = None
        self.video_cap = None
        self.current_frame = 0
        self.total_frames = 0
        self.fps = 30.0
        self.width = 0
        self.height = 0
        self._lock = threading.Lock()  # Thread lock for video access
        self._frame_cache = {}  # Simple frame cache
        self._cache_size = 10  # Max cached frames
        self.embedded_lane_data = {} # Stores embedded lane info if found
        self.chunk_start_frame = 0  # Absolute start frame of this chunk in the original video
        self._frame_index = {}  # {absolute_frame_num: frame_data_dict} for O(1) lookup
        self.class_map = {}  # {cls_id: name} populated from PKL data
        self.pkl_path = None   # path to the loaded PKL (for file-neighbour searches)
        self._session = None  # MultiVideoSession when session mode is active
        
    def load_video(self, path: str) -> bool:
        """Load video file"""
        try:
            with self._lock:
                if self.video_cap:
                    self.video_cap.release()
                self.video_path = path
                self.video_cap = cv2.VideoCapture(path)
                if not self.video_cap.isOpened():
                    return False
                
                self.total_frames = int(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.fps = self.video_cap.get(cv2.CAP_PROP_FPS) or 30.0
                self.width = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.height = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self._frame_cache.clear()
            return True
        except Exception as e:
            print(f"Error loading video: {e}")
            return False
    
    def load_trajectories(self, path: str) -> bool:
        """Load trajectories PKL file"""
        try:
            with open(path, 'rb') as f:
                self.trajectories = pickle.load(f)
            return True
        except Exception as e:
            print(f"Error loading trajectories: {e}")
            return False
    
    def load_tracking_data(self, path: str) -> bool:
        """Load tracking data PKL file. Handles embedded lane metadata and chunk offsets."""
        try:
            with open(path, 'rb') as f:
                self.tracking_data = pickle.load(f)
            
            # Reset chunk state
            self.chunk_start_frame = 0
            self._frame_index = {}

            if isinstance(self.tracking_data, dict):
                print(f"DEBUG: Keys in loaded pickle: {list(self.tracking_data.keys())}")

                # --- Chunk metadata: extract absolute start frame ---
                meta = self.tracking_data.get('metadata', {})
                if meta:
                    self.chunk_start_frame = meta.get('process_start_frame', 0)
                    if self.chunk_start_frame:
                        print(f"✅ Chunk PKL detected: starts at absolute frame {self.chunk_start_frame}")

                # --- Build frame index keyed by absolute frame_num ---
                frames = self.tracking_data.get('frames', [])
                if frames and isinstance(frames[0], dict) and 'frame_num' in frames[0]:
                    self._frame_index = {f['frame_num']: f for f in frames}
                    print(f"✅ Frame index built: {len(self._frame_index)} frames "
                          f"({min(self._frame_index)} → {max(self._frame_index)})")

                # --- Overlay companion progress PKL if it exists ---
                # Progress PKL has post-processed lane_assignments and corrections
                # but may lack full frame data, so we always load base PKL first.
                _progress_path = path.replace('.pkl', '_tracking_progress.pkl')
                if _progress_path != path and os.path.isfile(_progress_path):
                    try:
                        with open(_progress_path, 'rb') as _pf:
                            _prog = pickle.load(_pf)
                        _pmeta = _prog.get('metadata', {})
                        for _key in ('lane_assignments', 'manual_lane_overrides',
                                     'corrected_ids', 'class_verified_ids',
                                     'edit_history', 'anomaly_okay', 'anomaly_solved'):
                            if _pmeta.get(_key):
                                meta[_key] = _pmeta[_key]
                                self.tracking_data.setdefault('metadata', {})[_key] = _pmeta[_key]
                        # Push lane_assignments to top-level so it's found first
                        if _pmeta.get('lane_assignments'):
                            self.tracking_data['lane_assignments'] = _pmeta['lane_assignments']
                        # Progress PKL may also have top-level lane_assignments
                        if _prog.get('lane_assignments'):
                            self.tracking_data['lane_assignments'] = _prog['lane_assignments']
                        # Prefer progress frames (they carry per-frame lane info from post-processing)
                        _prog_frames = _prog.get('frames', [])
                        if _prog_frames:
                            self.tracking_data['frames'] = _prog_frames
                            frames = _prog_frames
                            self._frame_index = {f['frame_num']: f for f in frames}
                        print(f'✅ Overlaid progress PKL from {os.path.basename(_progress_path)}: '
                              f'{len(_pmeta.get("lane_assignments", {}))} lane assignments, '
                              f'{len(_prog_frames)} frames')
                    except Exception as _pe:
                        print(f'Warning: could not overlay progress PKL: {_pe}')

                # --- Lane metadata (New Unified Format) ---
                assignments = self.tracking_data.get('lane_assignments', {}) or \
                              meta.get('lane_assignments', {})
                names = self.tracking_data.get('lane_names', {})
                protos = self.tracking_data.get('lane_prototypes', [])
                paths = self.tracking_data.get('lane_paths', [])
                
                if assignments or names or protos:
                    print("✅ Found embedded lane assignments/names/geometry in tracking file.")
                    self.embedded_lane_data = {
                        'assignments': assignments,
                        'names': names,
                        'prototypes': protos,
                        'paths': paths
                    }
            self.pkl_path = path
            self._build_class_map()
            return True
        except Exception as e:
            print(f"Error loading tracking data: {e}")
            return False

    def _build_class_map(self):
        """Build {cls_id: name} mapping.

        Priority:
          1. *_class_names.json next to the PKL, the video dir, or sibling _chunks dirs
          2. metadata['class_names'] inside the PKL
          3. COCO default names for known IDs
          4. Generic 'Class N' fallback
        """
        if self.tracking_data is None:
            return

        self.class_map = {}

        # 1. Look for *_class_names.json in PKL dir, video dir, and sibling _chunks dirs
        import json as _json
        import glob as _glob

        search_dirs = set()

        # Always search the PKL's own directory
        if self.pkl_path:
            pkl_dir = os.path.dirname(os.path.abspath(self.pkl_path))
            search_dirs.add(pkl_dir)
            # For merged PKLs in the video dir, also search sibling _chunks dirs
            # by extracting the video stem from the PKL name.
            # e.g. '404249_0010_all_merged_tracking_data.pkl' → stem '404249_0010'
            pkl_stem = os.path.splitext(os.path.basename(self.pkl_path))[0]
            # Strip common suffixes to recover the video stem
            for _suffix in ('_tracking_progress', '_all_merged_tracking_data',
                            '_merged_tracking_data'):
                if _suffix in pkl_stem:
                    pkl_stem = pkl_stem[:pkl_stem.index(_suffix)]
                    break
            if pkl_stem:
                for item in os.listdir(pkl_dir):
                    if item.startswith(pkl_stem) and item.endswith('_chunks') and os.path.isdir(os.path.join(pkl_dir, item)):
                        search_dirs.add(os.path.join(pkl_dir, item))

        # Also search from video_path
        if self.video_path and not self.video_path.startswith('['):
            vid_dir = os.path.dirname(os.path.abspath(self.video_path))
            search_dirs.add(vid_dir)
            vid_base = os.path.splitext(os.path.basename(self.video_path))[0]
            for item in os.listdir(vid_dir):
                if item.startswith(vid_base) and item.endswith('_chunks') and os.path.isdir(os.path.join(vid_dir, item)):
                    search_dirs.add(os.path.join(vid_dir, item))

        if search_dirs:
            for d in search_dirs:
                for candidate in _glob.glob(os.path.join(d, '*_class_names.json')):
                    try:
                        with open(candidate, 'r') as _f:
                            data = _json.load(_f)
                        names = data if isinstance(data, list) else data.get('names', [])
                        if names:
                            self.class_map = {i: n for i, n in enumerate(names)}
                            print(f"✅ Class names from JSON: {candidate} → {self.class_map}")
                            return
                    except Exception as _e:
                        print(f"Warning: could not read {candidate}: {_e}")

        # 2. Try metadata key inside the PKL
        meta = self.tracking_data.get('metadata', {})
        saved_names = meta.get('class_names', {})
        if saved_names:
            self.class_map = {int(k): v for k, v in saved_names.items()}
            print(f"✅ Class map from PKL metadata: {self.class_map}")
            return

        # 3. Discover unique cls IDs from all frames and map via COCO defaults
        unique_ids = set()
        if self._frame_index:
            for fd in self._frame_index.values():
                for t in fd.get('tracks', []):
                    cid = t.get('cls', -1)
                    if cid != -1:
                        unique_ids.add(int(cid))
        else:
            for fd in self.tracking_data.get('frames', []):
                for t in fd.get('tracks', []):
                    cid = t.get('cls', -1)
                    if cid != -1:
                        unique_ids.add(int(cid))

        for cid in sorted(unique_ids):
            self.class_map[cid] = _COCO_NAMES.get(cid, f'Class {cid}')

        print(f"✅ Class map discovered from tracks: {self.class_map}")
    
    def get_frame(self, frame_num: int) -> np.ndarray:
        """Get a specific frame from video (thread-safe)"""
        # Session mode — dispatch to the merged session
        if self._session is not None:
            return self._session.get_frame(frame_num)

        # Check cache first
        if frame_num in self._frame_cache:
            return self._frame_cache[frame_num].copy()
        
        with self._lock:
            if self.video_cap is None:
                return None
            
            try:
                self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = self.video_cap.read()
                if ret:
                    self.current_frame = frame_num
                    # Cache the frame
                    if len(self._frame_cache) >= self._cache_size:
                        # Remove oldest cached frame
                        oldest_key = min(self._frame_cache.keys())
                        del self._frame_cache[oldest_key]
                    self._frame_cache[frame_num] = frame.copy()
                    return frame
            except Exception as e:
                print(f"Error reading frame {frame_num}: {e}")
            return None
    
    def get_frame_tracking(self, frame_num: int) -> list:
        """Get tracking data for a specific frame.
        
        frame_num is the video-local frame index (0-based within the loaded video).
        If a chunk PKL is loaded, we add chunk_start_frame to get the absolute
        frame number used as the index key.
        """
        if self.tracking_data is None:
            return []

        # Use the O(1) index if available
        if self._frame_index:
            absolute = frame_num + self.chunk_start_frame
            frame_data = self._frame_index.get(absolute)
            if frame_data is None:
                # Fallback: try without offset (chunk video where frame 0 == chunk start)
                frame_data = self._frame_index.get(frame_num)
            return frame_data.get('tracks', []) if frame_data else []

        # Legacy list-index fallback
        frames = self.tracking_data.get('frames', [])
        if frame_num < len(frames):
            return frames[frame_num].get('tracks', [])
        return []
    
    def get_all_trajectories(self) -> dict:
        """Build complete trajectories from tracking_data.
        Returns: {track_id: [(video_local_frame_num, cx, cy, class_id), ...], ...}
        """
        # Session mode — delegate to session
        if self._session is not None:
            return self._session.get_all_trajectories()

        if self.tracking_data is None:
            return {}
        
        trajectories = {}

        if self._frame_index:
            # Use index: convert absolute frame_num back to video-local
            for abs_fn, frame_data in self._frame_index.items():
                local_fn = abs_fn - self.chunk_start_frame
                for track in frame_data.get('tracks', []):
                    track_id = track['id']
                    class_id = track.get('cls', 2)
                    bbox = track.get('bbox', [])
                    if len(bbox) >= 4:
                        cx = int((bbox[0] + bbox[2]) / 2)
                        cy = int(bbox[3])  # bottom-center (matches webapp)
                        if track_id not in trajectories:
                            trajectories[track_id] = []
                        trajectories[track_id].append((local_fn, cx, cy, class_id))
            return trajectories

        # Legacy list-index fallback
        frames = self.tracking_data.get('frames', [])
        for frame_num, frame_data in enumerate(frames):
            for track in frame_data.get('tracks', []):
                track_id = track['id']
                class_id = track.get('cls', 2)
                bbox = track.get('bbox', [])
                
                if len(bbox) >= 4:
                    cx = int((bbox[0] + bbox[2]) / 2)
                    cy = int(bbox[3])  # bottom-center (matches webapp)
                    
                    if track_id not in trajectories:
                        trajectories[track_id] = []
                    trajectories[track_id].append((frame_num, cx, cy, class_id))

        return trajectories
    
    def close(self):
        """Release video resources"""
        with self._lock:
            if self.video_cap:
                self.video_cap.release()
                self.video_cap = None
            self._frame_cache.clear()

    # -----------------------------------------------------------------------
    # Session support
    # -----------------------------------------------------------------------
    def activate_session(self, session: 'MultiVideoSession'):
        """Replace the active single-video data with a merged multi-video session.

        After this call, all frame / tracking lookups transparently work against
        the virtual timeline built by *session* without any other code changes.
        """
        self.deactivate_session()          # clean up a previous session first
        self._session = session
        # Expose session data through the loader's standard attributes so that
        # the renderer and app code need no special-casing.
        self._frame_index = session.merged_frame_index
        self.chunk_start_frame = 0
        self.total_frames = session.total_virtual_frames
        self.fps = session.fps
        self.width = session.width
        self.height = session.height
        self.embedded_lane_data = session.embedded_lane_data
        self.class_map = session.class_map
        self.video_path = f"[Session — {len(session._seg_ranges)} video(s)]"
        # Use sentinel so "if self.loader.video_cap:" guards pass in the app.
        self.video_cap = _SessionSentinel()
        # Keep tracking_data truthy so downstream guards (e.g. counting) pass,
        # but all real data is served via _frame_index.
        self.tracking_data = {'frames': [], '_is_session': True}
        self.trajectories = None
        self._frame_cache.clear()

    def deactivate_session(self):
        """Tear down an active multi-video session.  No-op if no session is active."""
        if self._session is None:
            return
        self._session.close()
        self._session = None
        # Revert the sentinel back to None so the normal close() / load_video()
        # flow is not confused.
        if isinstance(self.video_cap, _SessionSentinel):
            self.video_cap = None
        # Clear the session-only tracking sentinel and index.
        self.tracking_data = None
        self._frame_index = {}
        self.total_frames = 0


# ===========================================================================
# Session sentinel — stands in for video_cap when a session is active
# ===========================================================================
class _SessionSentinel:
    """Truthy placeholder for TrackingDataLoader.video_cap during a session.

    The app checks ``if self.loader.video_cap:`` in many places.  This object
    satisfies those checks without being a real OpenCV VideoCapture.
    """
    def isOpened(self):  return True   # noqa: E301
    def release(self):   pass          # noqa: E301
    def __bool__(self):  return True   # noqa: E301


# ===========================================================================
# MultiVideoSession
# ===========================================================================
class MultiVideoSession:
    """Stitches several (video, PKL) pairs into one virtual timeline.

    Only frames that actually appear in the PKL files are included in the
    virtual timeline, so the playback slider covers exactly the tracked data
    for each video, with nothing in between.

    Usage::

        session = MultiVideoSession()
        err = session.build_from_entries([
            {'path': 'vid1.mp4', 'tracking_files': ['chunk1.pkl'], 'date': '2026-02-10'},
            {'path': 'vid2.mp4', 'tracking_files': ['chunk2.pkl'], 'date': '2026-02-12'},
        ])
        if err:
            print("Error:", err)
        else:
            loader.activate_session(session)
    """

    def __init__(self):
        # {virtual_frame: frame_data_dict} — used by get_frame_tracking / renderer
        self.merged_frame_index: dict = {}
        # {virtual_frame: original_abs_frame_num} — for video seeking
        self._vframe_to_abs: dict = {}
        # [(vstart, vend, video_path, chunk_start_frame), ...] — ordered
        self._seg_ranges: list = []
        self.total_virtual_frames: int = 0
        self.fps: float = 30.0
        self.width: int = 0
        self.height: int = 0
        self.embedded_lane_data: dict = {}
        self.class_map: dict = {}
        # Kept open between consecutive get_frame() calls to avoid reopening
        self._cap = None
        self._cap_path: str = ''
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def build_from_entries(self, entries: list) -> 'str | None':
        """Build the virtual timeline from a list of entry dicts.

        *entries* is already sorted in the desired playback order.
        Each entry dict must have ``'path'`` (video file) and
        ``'tracking_files'`` (list of PKL paths).

        Returns an error string on failure, or ``None`` on success.
        """
        self.merged_frame_index.clear()
        self._vframe_to_abs.clear()
        self._seg_ranges.clear()
        self.total_virtual_frames = 0
        self.embedded_lane_data = {}
        self.class_map = {}

        vframe = 0
        first_meta_set = False

        for entry in entries:
            video_path = entry['path']

            # -- Video metadata (resolution / fps) -----------------------
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                cap.release()
                return f"Cannot open video:\n{video_path}"
            fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height= int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

            if not first_meta_set:
                self.fps, self.width, self.height = fps, width, height
                first_meta_set = True

            # -- Process each PKL for this video (chunk order) -----------
            for pkl_path in sorted(entry['tracking_files']):
                try:
                    with open(pkl_path, 'rb') as f:
                        td = pickle.load(f)
                except Exception as exc:
                    return f"Cannot load PKL:\n{pkl_path}\n{exc}"

                if not isinstance(td, dict):
                    continue

                meta = td.get('metadata', {})
                chunk_start = int(meta.get('process_start_frame', 0))

                frames_list = td.get('frames', [])
                if not frames_list:
                    continue

                # Build per-PKL abs-frame index
                if isinstance(frames_list[0], dict) and 'frame_num' in frames_list[0]:
                    fi = {f['frame_num']: f for f in frames_list}
                else:
                    # Legacy: index == local frame == abs frame (chunk_start=0)
                    fi = {i: f for i, f in enumerate(frames_list)}
                    chunk_start = 0

                if not fi:
                    continue

                seg_vstart = vframe
                for abs_fn in sorted(fi.keys()):
                    self.merged_frame_index[vframe] = fi[abs_fn]
                    self._vframe_to_abs[vframe] = abs_fn
                    vframe += 1
                seg_vend = vframe - 1

                self._seg_ranges.append(
                    (seg_vstart, seg_vend, video_path, chunk_start)
                )

                # Lane geometry — use first PKL that has it
                if not self.embedded_lane_data:
                    protos = td.get('lane_prototypes', [])
                    names  = td.get('lane_names', {})
                    if protos or names:
                        self.embedded_lane_data = {
                            'assignments': td.get('lane_assignments', {}),
                            'names':       names,
                            'prototypes':  protos,
                            'paths':       td.get('lane_paths', []),
                        }

                # Class map — use first PKL that has it
                if not self.class_map:
                    saved = meta.get('class_names', {})
                    if saved:
                        self.class_map = {int(k): v for k, v in saved.items()}

        self.total_virtual_frames = vframe
        return None  # success

    # ------------------------------------------------------------------
    def _resolve_seg(self, vframe: int):
        """Binary-search for the segment containing *vframe*.

        Returns ``(video_path, chunk_start_frame)`` or ``(None, None)``.
        """
        lo, hi = 0, len(self._seg_ranges) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._seg_ranges[mid][1] < vframe:   # seg_end
                lo = mid + 1
            else:
                hi = mid
        vstart, vend, video_path, chunk_start = self._seg_ranges[lo]
        if vstart <= vframe <= vend:
            return video_path, chunk_start
        return None, None

    # ------------------------------------------------------------------
    def get_frame(self, vframe: int) -> 'np.ndarray | None':
        """Return the decoded video frame for virtual frame *vframe*.

        *abs_frame* stored in _vframe_to_abs is the frame_num value from the PKL,
        which is the absolute seek position inside the original video file
        (identical to how the single-video loader uses it directly).
        We must NOT subtract chunk_start — that offset is already baked into
        the PKL frame numbers.
        """
        abs_frame = self._vframe_to_abs.get(vframe)
        if abs_frame is None:
            return None
        video_path, _ = self._resolve_seg(vframe)
        if video_path is None:
            return None

        with self._lock:
            if self._cap_path != video_path:
                if self._cap is not None:
                    self._cap.release()
                self._cap = cv2.VideoCapture(video_path)
                self._cap_path = video_path
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, abs_frame)
            ok, frame = self._cap.read()
        return frame if ok else None

    # ------------------------------------------------------------------
    def get_all_trajectories(self) -> dict:
        """Return ``{track_id: [(vframe, cx, cy, cls), ...]}`` for all segments."""
        trajectories: dict = {}
        for vframe, frame_data in self.merged_frame_index.items():
            for track in frame_data.get('tracks', []):
                tid  = track['id']
                cls  = track.get('cls', 2)
                bbox = track.get('bbox', [])
                if len(bbox) >= 4:
                    cx = int((bbox[0] + bbox[2]) / 2)
                    cy = int(bbox[3])  # bottom-center (matches webapp)
                    trajectories.setdefault(tid, []).append((vframe, cx, cy, cls))
        return trajectories

    # ------------------------------------------------------------------
    def segment_label(self, vframe: int) -> str:
        """Human-readable label for which source video is shown at *vframe*."""
        _, _, video_path, _ = self._resolve_seg(vframe) or (None, None, '', None)
        return os.path.basename(video_path) if video_path else ''

    # ------------------------------------------------------------------
    def close(self):
        """Release the shared VideoCapture."""
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._cap_path = ''
