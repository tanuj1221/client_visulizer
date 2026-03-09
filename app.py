"""
Application Module
==================
Main Application Window for Vehicle Tracking Visualizer.
"""

import os
import customtkinter as ctk
from tkinter import filedialog, colorchooser
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageTk
import tkinter as tk
from datetime import datetime
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
from collections import defaultdict, Counter
from scipy.ndimage import gaussian_filter

# ML imports for trajectory classification
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from data_loader import TrackingDataLoader, MultiVideoSession
from renderer import FrameRenderer
from lane_manager import LaneManager


# ============================================================================
# Main Application
# ============================================================================

class VehicleTrackingVisualizer(ctk.CTk):
    """Main Application Window"""
    
    def __init__(self):
        super().__init__()
        
        self.title("🚗 Vehicle Tracking Visualizer")
        self.geometry("1400x900")
        self.minsize(1000, 650)
        # Start maximised / fullscreen on Windows
        self.state("zoomed")
        
        # Data
        self.loader = TrackingDataLoader()
        self.renderer = FrameRenderer(self.loader)
        
        # Directory scanning state
        self.scan_dir = ctk.StringVar(value="")
        self.scanned_videos = []  # [{name, path, dir, tracking_files}, ...]
        self.selected_video_idx = None
        
        # Playback state
        self.is_playing = False
        self.playback_speed = 1.0
        self.current_photo = None  # Keep reference to prevent garbage collection
        
        # ===== Counting Feature State =====
        self.counting_lines = []  # List of lines: {'name': 'A', 'p1': (x,y), 'p2': (x,y), 'color': '#...'}
        self.line_drawing_mode = False
        self.temp_line_start = None
        self.track_positions = {}  # {track_id: [(frame, cx, cy), ...]} - last N positions
        self.line_crossings = {}  # {(entry_line, exit_line, class_id): count}
        self.crossed_tracks = set()  # track_ids that crossed lines properly
        self.tracks_by_direction = {}  # {direction: [(track_id, points, class_id), ...]}
        self.current_tab = "visualization"  # 'visualization' or 'counting'
        
        # ===== Enhancement Feature State =====
        self.valid_trajectories = {}  # {direction: [trajectory_points, ...]} - reference trajectories
        self.incomplete_trajectories = []  # [(track_id, points, class_id), ...] - didn't cross lines
        self.inferred_crossings = {}  # {(entry_line, exit_line, class_id): count} - inferred from similarity
        self.inferred_tracks = set()  # track_ids that were inferred
        self.inferred_tracks_by_direction = {}  # {direction: [(track_id, points, class_id), ...]}
        self.show_incomplete = False  # Toggle to show incomplete trajectories
        self.min_trajectory_length = 50  # Minimum points for trajectory to be considered
        self.similarity_threshold = 0.7  # Threshold for matching to reference trajectory
        
        # ===== Lane Manager State =====
        self.lane_manager = LaneManager()
        self.lane_colors = {}
        self.selected_lane_idx = None
        self.filter_by_lane_var = ctk.BooleanVar(value=False)
        self.lane_vars = {} # {lane_idx: BooleanVar} for visibility

        # ===== Class color defaults (hex, bgr) =====
        self._default_class_colors = {
            2:  ("#3498db", (219, 152,  52)),
            3:  ("#f1c40f", ( 15, 196, 241)),
            5:  ("#2ecc71", (113, 204,  46)),
            7:  ("#e74c3c", ( 60,  76, 231)),
        }
        
        # ===== Trajectory Filter State =====
        self.selected_direction = None  # e.g., "A→B" or None for all
        self.selected_is_enhanced = False  # True = show enhanced, False = show normal
        
        # ===== Analytics State =====
        self.heatmap_data = None
        self.speed_data = {}
        self.time_series_data = defaultdict(list)
        self.analytics_canvas = None
        self.heatmap_canvas = None
        self.stats_canvas = None
        self.current_pkl_path = None   # path to the active chunk/tracking PKL
        
        # Display tracking for accurate click coordinates
        self.display_scale = 1.0
        self.canvas_image_x = 0  # Top-left X of image on canvas
        self.canvas_image_y = 0  # Top-left Y of image on canvas
        self.displayed_width = 0
        self.displayed_height = 0
        
        # Zoom & pan state
        self.zoom_level = 1.0
        self.zoom_center_x = 0.5  # Normalized (0-1) center of zoom in image coords
        self.zoom_center_y = 0.5
        self._pan_start = None  # (canvas_x, canvas_y) when pan drag started
        
        # Thumbnail cache: {video_path: CTkImage}
        self._thumbnail_cache = {}

        # ===== Multi-video session state =====
        # List of video-entry dicts queued for the next session load.
        self._session_queue: list = []
        # Maps video 'path' → the "📌 Queued" button widget so we can toggle style.
        self._session_btn_map: dict = {}
        # Reference to the session-panel frame inside the popup (if open).
        self._session_panel: 'ctk.CTkFrame | None' = None

        # Build UI
        self._build_ui()
        
        # Keyboard shortcuts
        self.bind('<space>', lambda e: self._toggle_play())
        self.bind('m', lambda e: self._toggle_setting('masks'))
        self.bind('i', lambda e: self._toggle_setting('ids'))
        self.bind('c', lambda e: self._toggle_setting('classes'))
        self.bind('t', lambda e: self._toggle_setting('trajectories'))
        self.bind('b', lambda e: self._toggle_setting('bboxes'))
        self.bind('<Left>', lambda e: self._jump_frames(-1))
        self.bind('<Right>', lambda e: self._jump_frames(1))
        self.bind('<Escape>', lambda e: self._cancel_line_drawing())
    
    def _build_ui(self):
        """Build the main UI layout"""
        
        # Configure grid
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=0)
        
        # ==================== HEADER ====================
        header = ctk.CTkFrame(self, fg_color="#1a1a2e", corner_radius=0)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=0, pady=0)
        header.grid_columnconfigure(0, weight=1)  # Let header content stretch
        
        # --- Top row: Title + Open Video ---
        title_row = ctk.CTkFrame(header, fg_color="transparent")
        title_row.pack(fill="x", padx=10, pady=(8, 0))
        
        title_label = ctk.CTkLabel(
            title_row, 
            text="🚗 Vehicle Tracking Visualizer",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#ffffff"
        )
        title_label.pack(side="left", padx=10)
        
        # Open Video button (right side of title row)
        self._current_video_label = ctk.CTkLabel(
            title_row, text="No video loaded",
            font=ctk.CTkFont(size=11), text_color="#888888"
        )
        self._current_video_label.pack(side="right", padx=(0, 5))

        ctk.CTkButton(
            title_row, text="📂 Open Video", width=120, height=32,
            fg_color="#3b82f6", hover_color="#2563eb",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._show_video_popup
        ).pack(side="right", padx=5)
        
        # --- Bottom row: Nav tabs (scrollable) ---
        nav_row = ctk.CTkFrame(header, fg_color="transparent")
        nav_row.pack(fill="x", padx=10, pady=(4, 8))
        
        # Create a horizontal scrollable area for the tabs
        nav_inner = ctk.CTkFrame(nav_row, fg_color="transparent")
        nav_inner.pack(anchor="center")
        
        tab_btn_kwargs = dict(height=32, font=ctk.CTkFont(size=12, weight="bold"), corner_radius=8)
        
        self.viz_tab_btn = ctk.CTkButton(
            nav_inner, text="📊 Visualization", width=115,
            fg_color="#3b82f6", hover_color="#2563eb",
            command=lambda: self._switch_to_tab("visualization"), **tab_btn_kwargs
        )
        self.viz_tab_btn.pack(side="left", padx=2)
        
        self.count_tab_btn = ctk.CTkButton(
            nav_inner, text="🔢 Counting", width=100,
            fg_color="#374151", hover_color="#4b5563",
            command=lambda: self._switch_to_tab("counting"), **tab_btn_kwargs
        )
        self.count_tab_btn.pack(side="left", padx=2)
        
        self.lane_tab_btn = ctk.CTkButton(
            nav_inner, text="🛣 Lanes", width=85,
            fg_color="#374151", hover_color="#4b5563",
            command=lambda: self._switch_to_tab("lanes"), **tab_btn_kwargs
        )
        self.lane_tab_btn.pack(side="left", padx=2)
        
        self.analytics_tab_btn = ctk.CTkButton(
            nav_inner, text="📊 Analytics", width=100,
            fg_color="#374151", hover_color="#4b5563",
            command=lambda: self._switch_to_tab("analytics"), **tab_btn_kwargs
        )
        self.analytics_tab_btn.pack(side="left", padx=2)
        
        self.heatmap_tab_btn = ctk.CTkButton(
            nav_inner, text="🌡️ Heatmap", width=100,
            fg_color="#374151", hover_color="#4b5563",
            command=lambda: self._switch_to_tab("heatmap"), **tab_btn_kwargs
        )
        self.heatmap_tab_btn.pack(side="left", padx=2)
        
        self.stats_tab_btn = ctk.CTkButton(
            nav_inner, text="📈 Statistics", width=100,
            fg_color="#374151", hover_color="#4b5563",
            command=lambda: self._switch_to_tab("statistics"), **tab_btn_kwargs
        )
        self.stats_tab_btn.pack(side="left", padx=2)
        
        # ==================== VIDEO AREA ====================
        self.video_frame = ctk.CTkFrame(self, fg_color="#0f0f0f", corner_radius=10)
        self.video_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        self.video_frame.grid_columnconfigure(0, weight=1)
        self.video_frame.grid_rowconfigure(0, weight=1)
        
        # Video canvas (using tk.Canvas for precise click handling)
        import tkinter as tk
        self.video_canvas = tk.Canvas(
            self.video_frame._canvas_frame if hasattr(self.video_frame, '_canvas_frame') else self.video_frame,
            bg="#0f0f0f",
            highlightthickness=0,
            cursor="crosshair"
        )
        self.video_canvas.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        # Track canvas image for updates
        self.canvas_image_id = None
        self.canvas_image_x = 0  # Top-left X of image on canvas
        self.canvas_image_y = 0  # Top-left Y of image on canvas
        
        # Setup resize handling for responsive video display
        self._resize_after_id = None
        self.video_canvas.bind("<Configure>", self._on_canvas_resize)
        
        # Zoom & pan bindings
        self.video_canvas.bind("<MouseWheel>", self._on_zoom)           # Windows scroll
        self.video_canvas.bind("<Button-4>", self._on_zoom)             # Linux scroll up
        self.video_canvas.bind("<Button-5>", self._on_zoom)             # Linux scroll down
        self.video_canvas.bind("<ButtonPress-2>", self._on_pan_start)   # Middle-click pan
        self.video_canvas.bind("<B2-Motion>", self._on_pan_move)
        self.video_canvas.bind("<Double-Button-2>", self._on_zoom_reset)  # Double middle-click reset
        self.video_canvas.bind("<ButtonPress-3>", self._on_pan_start)   # Right-click pan alternative
        self.video_canvas.bind("<B3-Motion>", self._on_pan_move)
        
        # Draw initial placeholder text
        self.video_canvas.create_text(
            400, 300,
            text="📹 No video loaded\n\n1. Click 'Load Video' to select a video file\n2. Click 'Load Tracking Data' to load tracking PKL\n\n(Trajectories are drawn automatically from tracking data)",
            font=("Arial", 16),
            fill="#666666",
            tags="placeholder"
        )
        
        # Alias for compatibility
        self.video_label = self.video_canvas
        
        # ==================== CONTROLS PANEL ====================
        controls_container = ctk.CTkFrame(self, fg_color="#1e1e1e", corner_radius=10)
        controls_container.grid(row=1, column=1, sticky="ns", padx=(0, 10), pady=10)

        # Popup reference (for refreshing the list if it's open)
        self._video_popup = None
        self._popup_listbox_frame = None

        # ===== VISUALIZATION CONTROLS =====
        self.viz_controls = ctk.CTkScrollableFrame(
            controls_container, width=240, fg_color="transparent"
        )
        self.viz_controls.pack(fill="both", expand=True)
        
        # Display Options
        display_label = ctk.CTkLabel(
            self.viz_controls, 
            text="📊 Display Options",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        display_label.pack(pady=(10, 5), anchor="w", padx=15)
        
        # Toggles
        self.mask_var = ctk.BooleanVar(value=True)
        self.id_var = ctk.BooleanVar(value=True)
        self.class_var = ctk.BooleanVar(value=True)
        self.traj_var = ctk.BooleanVar(value=True)
        self.bbox_var = ctk.BooleanVar(value=True)
        
        toggles = [
            ("Masks", self.mask_var, "M"),
            ("Track IDs", self.id_var, "I"),
            ("Class Names", self.class_var, "C"),
            ("Trajectories", self.traj_var, "T"),
            ("Bounding Boxes", self.bbox_var, "B"),
        ]
        
        for label, var, hotkey in toggles:
            row = ctk.CTkFrame(self.viz_controls, fg_color="transparent")
            row.pack(fill="x", padx=15, pady=2)
            
            switch = ctk.CTkSwitch(
                row, text=label, variable=var,
                command=self._update_display, font=ctk.CTkFont(size=13)
            )
            switch.pack(side="left")
            
            ctk.CTkLabel(row, text=hotkey, font=ctk.CTkFont(size=11),
                        text_color="#666666", width=25).pack(side="right")
        
        # Visual Settings
        ctk.CTkLabel(self.viz_controls, text="🎨 Visual Settings",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(20, 5), anchor="w", padx=15)
        
        ctk.CTkLabel(self.viz_controls, text="Mask Opacity", font=ctk.CTkFont(size=12)).pack(anchor="w", padx=15, pady=(5, 0))
        self.opacity_slider = ctk.CTkSlider(self.viz_controls, from_=0, to=100, number_of_steps=100, command=self._on_opacity_change)
        self.opacity_slider.set(40)
        self.opacity_slider.pack(fill="x", padx=15, pady=(0, 10))
        
        ctk.CTkLabel(self.viz_controls, text="Trail Length", font=ctk.CTkFont(size=12)).pack(anchor="w", padx=15, pady=(5, 0))
        self.trail_slider = ctk.CTkSlider(self.viz_controls, from_=10, to=100, number_of_steps=90, command=self._on_trail_change)
        self.trail_slider.set(30)
        self.trail_slider.pack(fill="x", padx=15, pady=(0, 10))
        
        # Class Colors
        ctk.CTkLabel(self.viz_controls, text="🎨 Class Colors",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(20, 5), anchor="w", padx=15)
        
        self.color_buttons = {}
        self.color_buttons_frame = ctk.CTkFrame(self.viz_controls, fg_color="transparent")
        self.color_buttons_frame.pack(fill="x", padx=0)
        self._rebuild_class_colors_ui()  # Populate with defaults
        
        ctk.CTkButton(self.viz_controls, text="Reset Colors", command=self._reset_colors,
                     fg_color="transparent", border_width=1, text_color="#3b82f6").pack(pady=10, padx=15, fill="x")
        
        # Export
        ctk.CTkLabel(self.viz_controls, text="💾 Export",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(20, 5), anchor="w", padx=15)
        ctk.CTkButton(self.viz_controls, text="Save Current Frame", command=self._export_frame,
                     fg_color="#059669", hover_color="#047857").pack(pady=5, padx=15, fill="x")
        ctk.CTkButton(self.viz_controls, text="🎬 Export Video", command=self._export_video,
                     fg_color="#8b5cf6", hover_color="#7c3aed", 
                     font=ctk.CTkFont(size=13, weight="bold")).pack(pady=5, padx=15, fill="x")
        ctk.CTkButton(self.viz_controls, text="📦 Compress Video", command=self._compress_video,
                     fg_color="#f59e0b", hover_color="#d97706", 
                     font=ctk.CTkFont(size=13, weight="bold")).pack(pady=5, padx=15, fill="x")
        
        # Stats
        ctk.CTkLabel(self.viz_controls, text="📈 Statistics",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(20, 5), anchor="w", padx=15)
        self.stats_text = ctk.CTkLabel(self.viz_controls, text="No data loaded", font=ctk.CTkFont(size=12),
                                       text_color="#888888", justify="left")
        self.stats_text.pack(anchor="w", padx=15, pady=5)
        
        # ===== COUNTING CONTROLS (hidden by default) =====
        self.count_controls = ctk.CTkScrollableFrame(
            controls_container, width=270, fg_color="transparent"
        )
        # Don't pack yet - visualization is default
        
        # Draw Line section
        ctk.CTkLabel(self.count_controls, text="� Counting Lines",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10, 5), anchor="w", padx=15)
        
        ctk.CTkLabel(self.count_controls, text="Draw lines across roads to count\nvehicles crossing in each direction",
                    font=ctk.CTkFont(size=11), text_color="#888888").pack(anchor="w", padx=15)
        
        btn_row = ctk.CTkFrame(self.count_controls, fg_color="transparent")
        btn_row.pack(fill="x", padx=15, pady=10)
        
        self.draw_line_btn = ctk.CTkButton(
            btn_row, text="➕ Draw Line", width=120, height=35,
            fg_color="#3b82f6", hover_color="#2563eb",
            command=self._start_line_drawing
        )
        self.draw_line_btn.pack(side="left", padx=2)
        
        ctk.CTkButton(btn_row, text="🗑 Clear All", width=90, height=35,
                     fg_color="#dc2626", hover_color="#b91c1c",
                     command=self._clear_all_lines).pack(side="left", padx=2)
        
        # Lines list
        ctk.CTkLabel(self.count_controls, text="Lines:",
                    font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=15, pady=(10, 5))
        
        self.lines_list_frame = ctk.CTkFrame(self.count_controls, fg_color="#2a2a2a", corner_radius=8)
        self.lines_list_frame.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(self.lines_list_frame, text="No lines drawn", text_color="#666666").pack(pady=10)
        
        # Crossing counts
        ctk.CTkLabel(self.count_controls, text="� Crossing Counts",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(20, 5), anchor="w", padx=15)
        
        ctk.CTkButton(self.count_controls, text="🔄 Reset Counts", width=120,
                     fg_color="#f59e0b", hover_color="#d97706",
                     command=self._reset_counts).pack(anchor="w", padx=15, pady=5)
        
        self.counts_frame = ctk.CTkFrame(self.count_controls, fg_color="transparent")
        self.counts_frame.pack(fill="x", padx=5, pady=5)
        ctk.CTkLabel(self.counts_frame, text="No crossings detected yet\n\nDraw at least 2 lines",
                    text_color="#666666").pack(pady=20)
        
        # ===== Enhancement Section =====
        ctk.CTkLabel(self.count_controls, text="🔧 Enhancement",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(15, 5), anchor="w", padx=15)
        
        ctk.CTkLabel(self.count_controls, text="Recover incomplete trajectories\nusing similarity to valid paths",
                    font=ctk.CTkFont(size=11), text_color="#888888").pack(anchor="w", padx=15)
        
        # Show incomplete trajectories toggle
        toggle_row = ctk.CTkFrame(self.count_controls, fg_color="transparent")
        toggle_row.pack(fill="x", padx=15, pady=5)
        
        self.show_incomplete_var = ctk.BooleanVar(value=False)
        self.show_incomplete_switch = ctk.CTkSwitch(
            toggle_row, text="Show Incomplete", variable=self.show_incomplete_var,
            command=self._toggle_show_incomplete, font=ctk.CTkFont(size=12)
        )
        self.show_incomplete_switch.pack(side="left")
        
        # Min trajectory length slider
        slider_frame = ctk.CTkFrame(self.count_controls, fg_color="transparent")
        slider_frame.pack(fill="x", padx=15, pady=5)
        
        ctk.CTkLabel(slider_frame, text="Min Trajectory Length:", 
                    font=ctk.CTkFont(size=12)).pack(anchor="w")
        
        self.min_length_label = ctk.CTkLabel(slider_frame, text="50 pts",
                                             font=ctk.CTkFont(size=11), text_color="#888888")
        self.min_length_label.pack(anchor="e")
        
        self.min_length_slider = ctk.CTkSlider(
            slider_frame, from_=10, to=200, number_of_steps=19,
            command=self._on_min_length_change
        )
        self.min_length_slider.set(50)
        self.min_length_slider.pack(fill="x", pady=(0, 5))
        
        # Similarity threshold slider
        ctk.CTkLabel(slider_frame, text="Similarity Threshold:", 
                    font=ctk.CTkFont(size=12)).pack(anchor="w")
        
        self.similarity_label = ctk.CTkLabel(slider_frame, text="70%",
                                             font=ctk.CTkFont(size=11), text_color="#888888")
        self.similarity_label.pack(anchor="e")
        
        self.similarity_slider = ctk.CTkSlider(
            slider_frame, from_=0.3, to=0.95, number_of_steps=13,
            command=self._on_similarity_change
        )
        self.similarity_slider.set(0.7)
        self.similarity_slider.pack(fill="x", pady=(0, 10))
        
        # Enhance button
        self.enhance_btn = ctk.CTkButton(
            self.count_controls, text="✨ Enhance Counts", width=180, height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#8b5cf6", hover_color="#7c3aed",
            command=self._enhance_counts
        )
        self.enhance_btn.pack(padx=15, pady=5)
        
        # Enhanced counts display
        self.enhanced_counts_frame = ctk.CTkFrame(self.count_controls, fg_color="transparent")
        self.enhanced_counts_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Export Section
        ctk.CTkLabel(self.count_controls, text="📤 Export Results",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(15, 5), anchor="w", padx=15)
        
        self.export_counting_btn = ctk.CTkButton(
            self.count_controls, text="📊 Export to Excel", width=200, height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#059669", hover_color="#047857",
            command=self._export_counting_results
        )
        self.export_counting_btn.pack(padx=15, pady=5)
        
        # ===== LANE CONTROLS (hidden by default) =====
        self.lane_controls = ctk.CTkScrollableFrame(
            controls_container, width=270, fg_color="transparent"
        )
        
        ctk.CTkLabel(self.lane_controls, text="🛣 Lane Analysis",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10, 5), anchor="w", padx=15)
        
        # Filter Toggle
        self.filter_lane_switch = ctk.CTkSwitch(
            self.lane_controls, text="Show Only Selected Lane", 
            variable=self.filter_by_lane_var,
            command=self._render_frame
        )
        self.filter_lane_switch.pack(padx=15, pady=10, anchor="w")
        
        # Save Lanes Button
        self.save_lanes_btn = ctk.CTkButton(
            self.lane_controls, text="💾 Save Lanes", width=200, height=40,
            fg_color="#059669", hover_color="#047857",
            command=self._save_lanes
        )
        self.save_lanes_btn.pack(padx=15, pady=5)
        
        # Export Section
        ctk.CTkLabel(self.lane_controls, text="📤 Export Results",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(15, 5), anchor="w", padx=15)
        
        self.export_lane_btn = ctk.CTkButton(
            self.lane_controls, text="📊 Export to Excel", width=200, height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#059669", hover_color="#047857",
            command=self._export_lane_results
        )
        self.export_lane_btn.pack(padx=15, pady=5)
        
        # Lanes List
        ctk.CTkLabel(self.lane_controls, text="Defined Lanes:",
                    font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=15, pady=(10, 5))
                    
        self.lanes_list_frame = ctk.CTkFrame(self.lane_controls, fg_color="#2a2a2a", corner_radius=8)
        self.lanes_list_frame.pack(fill="x", padx=15, pady=5)
        self.lanes_list_content = ctk.CTkFrame(self.lanes_list_frame, fg_color="transparent")
        self.lanes_list_content.pack(fill="both", expand=True, padx=5, pady=5)
        
        ctk.CTkLabel(self.lanes_list_content, text="No lanes loaded", text_color="#666666").pack(pady=10)
        
        # ===== ANALYTICS CONTROLS =====
        self.analytics_controls = ctk.CTkScrollableFrame(
            controls_container, width=270, fg_color="transparent"
        )
        
        ctk.CTkLabel(self.analytics_controls, text="📊 Analytics Dashboard",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10, 5), anchor="w", padx=15)
        
        ctk.CTkLabel(self.analytics_controls, text="Visualize traffic patterns\nwith charts and graphs",
                    font=ctk.CTkFont(size=11), text_color="#888888").pack(anchor="w", padx=15)
        
        # Chart Selection
        ctk.CTkLabel(self.analytics_controls, text="Select Chart:",
                    font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=15, pady=(10, 5))
        
        self.chart_var = ctk.StringVar(value="time_series")
        
        chart_options = [
            ("⏱️ Time Series", "time_series"),
            ("🥧 Vehicle Distribution", "pie_chart"),
            ("📊 Direction Flow", "bar_chart"),
            ("🚗 Speed Distribution", "speed_hist"),
            ("📈 Cumulative Count", "cumulative"),
            ("🎯 Lane Comparison", "lane_comparison")
        ]
        
        for label, value in chart_options:
            ctk.CTkRadioButton(
                self.analytics_controls, text=label, variable=self.chart_var,
                value=value, command=self._update_analytics_chart
            ).pack(anchor="w", padx=20, pady=2)
        
        ctk.CTkButton(
            self.analytics_controls, text="🔄 Refresh Charts", width=200, height=35,
            fg_color="#3b82f6", hover_color="#2563eb",
            command=self._update_analytics_chart
        ).pack(padx=15, pady=10)
        
        # Export Chart
        ctk.CTkButton(
            self.analytics_controls, text="💾 Export Chart", width=200, height=35,
            fg_color="#059669", hover_color="#047857",
            command=self._export_analytics_chart
        ).pack(padx=15, pady=5)
        
        ctk.CTkButton(
            self.analytics_controls, text="📄 Export All to PDF", width=200, height=40,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#8b5cf6", hover_color="#7c3aed",
            command=self._export_comprehensive_pdf
        ).pack(padx=15, pady=10)
        
        # ===== HEATMAP CONTROLS =====
        self.heatmap_controls = ctk.CTkScrollableFrame(
            controls_container, width=270, fg_color="transparent"
        )
        
        ctk.CTkLabel(self.heatmap_controls, text="🌡️ Traffic Heatmap",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10, 5), anchor="w", padx=15)
        
        ctk.CTkLabel(self.heatmap_controls, text="Visualize traffic density\nand movement patterns",
                    font=ctk.CTkFont(size=11), text_color="#888888").pack(anchor="w", padx=15)
        
        # Heatmap Type
        ctk.CTkLabel(self.heatmap_controls, text="Heatmap Type:",
                    font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=15, pady=(10, 5))
        
        self.heatmap_type_var = ctk.StringVar(value="density")
        
        heatmap_types = [
            ("🎯 Density Heatmap", "density"),
            ("🚗 Speed Heatmap", "speed"),
            ("⏱️ Dwell Time", "dwell"),
            ("📍 Trajectory Coverage", "coverage")
        ]
        
        for label, value in heatmap_types:
            ctk.CTkRadioButton(
                self.heatmap_controls, text=label, variable=self.heatmap_type_var,
                value=value, command=self._update_heatmap
            ).pack(anchor="w", padx=20, pady=2)
        
        # Intensity slider
        ctk.CTkLabel(self.heatmap_controls, text="Intensity:",
                    font=ctk.CTkFont(size=12)).pack(anchor="w", padx=15, pady=(10, 0))
        
        self.heatmap_intensity = ctk.CTkSlider(
            self.heatmap_controls, from_=0.1, to=1.0, number_of_steps=9,
            command=lambda v: self._update_heatmap()
        )
        self.heatmap_intensity.set(0.6)
        self.heatmap_intensity.pack(fill="x", padx=15, pady=5)
        
        # Blur radius
        ctk.CTkLabel(self.heatmap_controls, text="Blur Radius:",
                    font=ctk.CTkFont(size=12)).pack(anchor="w", padx=15, pady=(5, 0))
        
        self.heatmap_blur = ctk.CTkSlider(
            self.heatmap_controls, from_=1, to=50, number_of_steps=49,
            command=lambda v: self._update_heatmap()
        )
        self.heatmap_blur.set(20)
        self.heatmap_blur.pack(fill="x", padx=15, pady=5)
        
        ctk.CTkButton(
            self.heatmap_controls, text="🔄 Generate Heatmap", width=200, height=40,
            fg_color="#8b5cf6", hover_color="#7c3aed",
            command=self._generate_heatmap
        ).pack(padx=15, pady=10)
        
        ctk.CTkButton(
            self.heatmap_controls, text="💾 Export Heatmap", width=200, height=35,
            fg_color="#059669", hover_color="#047857",
            command=self._export_heatmap
        ).pack(padx=15, pady=5)
        
        # ===== STATISTICS CONTROLS =====
        self.stats_controls = ctk.CTkScrollableFrame(
            controls_container, width=270, fg_color="transparent"
        )
        
        ctk.CTkLabel(self.stats_controls, text="📈 Detailed Statistics",
                    font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10, 5), anchor="w", padx=15)
        
        # Statistics Display Area
        self.stats_display = ctk.CTkTextbox(
            self.stats_controls, width=250, height=500,
            font=ctk.CTkFont(family="Consolas", size=11)
        )
        self.stats_display.pack(padx=15, pady=10, fill="both", expand=True)
        
        ctk.CTkButton(
            self.stats_controls, text="🔄 Calculate Statistics", width=200, height=35,
            fg_color="#3b82f6", hover_color="#2563eb",
            command=self._calculate_statistics
        ).pack(padx=15, pady=5)
        
        ctk.CTkButton(
            self.stats_controls, text="💾 Export Report", width=200, height=35,
            fg_color="#059669", hover_color="#047857",
            command=self._export_statistics_report
        ).pack(padx=15, pady=5)
        
        # Separator label
        ctk.CTkLabel(self.stats_controls, text="── Full Analysis ──",
                    font=ctk.CTkFont(size=11), text_color="#555555").pack(pady=(8, 2))

        ctk.CTkButton(
            self.stats_controls, text="📊 Generate Full Report", width=200, height=40,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#0891b2", hover_color="#0e7490",
            command=self._generate_full_report
        ).pack(padx=15, pady=5)

        ctk.CTkLabel(
            self.stats_controls,
            text="Exports Excel + PDF + Charts",
            font=ctk.CTkFont(size=10), text_color="#666666"
        ).pack(anchor="w", padx=20)

        ctk.CTkButton(
            self.stats_controls, text="📄 EXPORT ALL TO PDF", width=200, height=40,
            fg_color="#dc2626", hover_color="#b91c1c",
            command=self._export_complete_analysis_report
        ).pack(padx=15, pady=10)

        # Bind click event to video canvas for line drawing
        self.video_canvas.bind("<Button-1>", self._on_video_click)
        
        # ==================== TIMELINE ====================
        timeline_frame = ctk.CTkFrame(self, fg_color="#1e1e1e", corner_radius=10, height=110)
        timeline_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 5))
        timeline_frame.grid_propagate(False)  # Maintain fixed height
        
        # Frame slider
        self.frame_slider = ctk.CTkSlider(
            timeline_frame,
            from_=0, to=100,
            command=self._on_frame_slider_change,
            height=20
        )
        self.frame_slider.pack(fill="x", padx=15, pady=(10, 5))
        
        # Controls row
        controls_row = ctk.CTkFrame(timeline_frame, fg_color="transparent")
        controls_row.pack(fill="x", padx=10, pady=(2, 8))
        
        # Navigation buttons - LEFT SIDE
        nav_frame = ctk.CTkFrame(controls_row, fg_color="transparent")
        nav_frame.pack(side="left")
        
        # Back 10 frames
        ctk.CTkButton(
            nav_frame, text="⏮-10", width=50, height=30,
            fg_color="#374151", hover_color="#4b5563",
            font=ctk.CTkFont(size=11),
            command=lambda: self._jump_frames(-10)
        ).pack(side="left", padx=1)
        
        # Back 1 frame
        ctk.CTkButton(
            nav_frame, text="◀-1", width=42, height=30,
            fg_color="#374151", hover_color="#4b5563",
            font=ctk.CTkFont(size=11),
            command=lambda: self._jump_frames(-1)
        ).pack(side="left", padx=1)
        
        # PLAY/PAUSE BUTTON - Large and colorful
        self.play_btn = ctk.CTkButton(
            nav_frame, 
            text="▶ PLAY", 
            width=85, 
            height=38,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#10b981",
            hover_color="#059669",
            command=self._toggle_play
        )
        self.play_btn.pack(side="left", padx=6)
        
        # Forward 1 frame
        ctk.CTkButton(
            nav_frame, text="+1▶", width=42, height=30,
            fg_color="#374151", hover_color="#4b5563",
            font=ctk.CTkFont(size=11),
            command=lambda: self._jump_frames(1)
        ).pack(side="left", padx=1)
        
        # Forward 10 frames
        ctk.CTkButton(
            nav_frame, text="+10⏭", width=50, height=30,
            fg_color="#374151", hover_color="#4b5563",
            font=ctk.CTkFont(size=11),
            command=lambda: self._jump_frames(10)
        ).pack(side="left", padx=1)
        
        # Speed selector - CENTER
        speed_frame = ctk.CTkFrame(controls_row, fg_color="transparent")
        speed_frame.pack(side="left", padx=15)
        
        ctk.CTkLabel(speed_frame, text="Speed:", font=ctk.CTkFont(size=12)).pack(side="left")
        self.speed_var = ctk.StringVar(value="1x")
        speed_menu = ctk.CTkOptionMenu(
            speed_frame,
            values=["0.25x", "0.5x", "1x", "2x", "4x"],
            variable=self.speed_var,
            command=self._on_speed_change,
            width=70,
            height=30
        )
        speed_menu.pack(side="left", padx=3)
        
        # Time labels - RIGHT SIDE
        time_frame = ctk.CTkFrame(controls_row, fg_color="transparent")
        time_frame.pack(side="right")
        
        self.time_label = ctk.CTkLabel(
            time_frame, text="00:00 / 00:00", 
            font=ctk.CTkFont(size=13, weight="bold")
        )
        self.time_label.pack(side="left", padx=5)
        
        self.frame_label = ctk.CTkLabel(
            time_frame, text="Frame: 0 / 0", 
            font=ctk.CTkFont(size=12),
            text_color="#888888"
        )
        self.frame_label.pack(side="left")
    
    # ========== Event Handlers ==========
    
    def _browse_directory(self):
        """Open folder dialog to select a directory (used by popup)."""
        dir_path = filedialog.askdirectory(title="Select Directory")
        if dir_path:
            self.scan_dir.set(dir_path)
            self._scan_directory()
    
    def _scan_directory(self):
        """Scan the directory for videos that have tracking data.

        Strategy (per video file found):
        1. Look for sibling *_chunks directories (one entry per chunks dir, so
           a video with two time-range chunks gets two list entries).
        2. Fall back to companion PKLs next to the video (old behaviour).
        Entries from chunks dirs are preferred and labelled with the time range.
        """
        scan_path = self.scan_dir.get().strip()
        if not scan_path or not os.path.isdir(scan_path):
            self._show_message("Error", "Please enter a valid directory path.")
            return

        import os as _os
        import glob as _glob
        self.scanned_videos = []

        # Walk the directory tree looking for video files
        for root, dirs, files in _os.walk(scan_path):
            # Skip obviously irrelevant subdirectories to speed things up
            dirs[:] = [d for d in dirs if d not in ('comparison_output', 'done', '__pycache__')]

            for f in sorted(files):
                if not f.lower().endswith(('.mp4', '.avi', '.mkv', '.mov')):
                    continue
                full_video = _os.path.join(root, f)
                stem = _os.path.splitext(f)[0]
                size_mb = round(_os.path.getsize(full_video) / 1e6, 1)

                import re as _re
                _dm = _re.search(r'(\d{8})', stem)
                _raw = _dm.group(1) if _dm else ""
                _fdate = f"{_raw[:4]}-{_raw[4:6]}-{_raw[6:]}" if _raw else ""

                # ── 1. Prefer merged tracking data PKL next to the video ──
                # e.g. {stem}_all_merged_tracking_data.pkl or {stem}_merged_tracking_data.pkl
                merged_pkls = sorted(_glob.glob(_os.path.join(root, f"{stem}*_merged_tracking_data*.pkl")))
                merged_pkls = [p for p in merged_pkls if '_tracking_progress' not in p]
                if merged_pkls:
                    self.scanned_videos.append({
                        "name": f"{f}  [merged]",
                        "path": full_video,
                        "dir": root,
                        "size_mb": size_mb,
                        "date": _fdate,
                        "tracking_files": merged_pkls,
                    })
                    continue  # merged found — skip chunk / legacy scan

                # ── 2. Find all *_chunks sibling directories for this video ──
                chunks_dirs = []
                for item in sorted(_os.listdir(root)):
                    item_path = _os.path.join(root, item)
                    if (item.startswith(stem) and item.endswith('_chunks')
                            and _os.path.isdir(item_path)):
                        # Check for merged PKLs inside the chunks dir first
                        dir_merged = sorted(_glob.glob(_os.path.join(item_path, '*_merged_tracking_data*.pkl')))
                        dir_merged = [p for p in dir_merged if '_tracking_progress' not in p]
                        if dir_merged:
                            # Chunks dir has a merged file — add it directly
                            # (no need for individual chunk PKLs)
                            chunks_dirs.append((item, item_path, dir_merged))
                            continue
                        # Fall back: look for individual chunk PKLs
                        chunk_pkls = sorted(_glob.glob(_os.path.join(item_path, '*_chunk_*_*.pkl')))
                        chunk_pkls = [p for p in chunk_pkls
                                      if '_tracking_progress' not in p
                                      and '_region' not in p
                                      and '_user_lanes' not in p]
                        if chunk_pkls:
                            chunks_dirs.append((item, item_path, chunk_pkls))

                if chunks_dirs:
                    for chunks_name, chunks_path, tracking_files in chunks_dirs:
                        # Determine if these are merged or chunk files
                        is_merged = any('_merged_tracking_data' in os.path.basename(p)
                                        for p in tracking_files)
                        suffix = chunks_name[len(stem):]
                        suffix = suffix.lstrip('_').replace('_chunks', '')
                        parts = suffix.split('_to_')
                        video_date = _fdate
                        if len(parts) == 2:
                            def _hhmm(s):
                                tokens = s.split('_')
                                t = tokens[-1] if tokens else s
                                return f"{t[:2]}:{t[2:]}" if len(t) == 4 else t
                            def _date(s):
                                tokens = s.split('_')
                                d = tokens[0] if tokens else ""
                                if len(d) == 8 and d.isdigit():
                                    return f"{d[:4]}-{d[4:6]}-{d[6:]}"
                                return d
                            video_date = _date(parts[0])
                            label = f"{f}  [{_hhmm(parts[0])}–{_hhmm(parts[1])}]"
                            if is_merged:
                                label += " [merged]"
                        else:
                            if is_merged:
                                label = f"{f}  [{suffix}] [merged]" if suffix else f"{f}  [merged]"
                            else:
                                label = f"{f}  [{suffix}]" if suffix else f
                        self.scanned_videos.append({
                            "name": label,
                            "path": full_video,
                            "dir": root,
                            "size_mb": size_mb,
                            "date": video_date,
                            "tracking_files": tracking_files,
                        })
                else:
                    # ── 3. Fall back: companion PKLs next to the video ──
                    pkl_candidates = [
                        _os.path.join(root, f"{stem}_tracking_stitched.pkl"),
                        _os.path.join(root, f"{stem}_vanilla_botsort_tracking_data.pkl"),
                        _os.path.join(root, f"{stem}_tracking_data.pkl"),
                    ]
                    for pf in _os.listdir(root):
                        if pf.startswith(stem) and pf.endswith('.pkl'):
                            cand = _os.path.join(root, pf)
                            if cand not in pkl_candidates:
                                pkl_candidates.append(cand)
                    pkls = [p for p in pkl_candidates if _os.path.isfile(p)]
                    if pkls:
                        self.scanned_videos.append({
                            "name": f,
                            "path": full_video,
                            "dir": root,
                            "size_mb": size_mb,
                            "date": _fdate,
                            "tracking_files": pkls,
                        })

        self._rebuild_video_list()

        if not self.scanned_videos:
            self._show_message("Info", f"No videos with tracking data found in:\n{scan_path}")

    
    def _get_video_thumbnail(self, video_path: str, size=(160, 90)) -> 'ctk.CTkImage | None':
        """Extract a thumbnail frame from a video and return a CTkImage.
        Caches the result so repeated calls are instant."""
        if video_path in self._thumbnail_cache:
            return self._thumbnail_cache[video_path]
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                self._thumbnail_cache[video_path] = None
                return None
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            # Jump to ~3 s in, or 10% of video — whichever is smaller
            target = min(int(fps * 3), max(1, int(total * 0.10)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                self._thumbnail_cache[video_path] = None
                return None
            # Resize keeping aspect ratio, pad with black
            h, w = frame.shape[:2]
            tw, th = size
            scale = min(tw / w, th / h)
            nw, nh = int(w * scale), int(h * scale)
            resized = cv2.resize(frame, (nw, nh))
            canvas = np.zeros((th, tw, 3), dtype=np.uint8)
            y0 = (th - nh) // 2
            x0 = (tw - nw) // 2
            canvas[y0:y0+nh, x0:x0+nw] = resized
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            thumb = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=size)
            self._thumbnail_cache[video_path] = thumb
            return thumb
        except Exception:
            self._thumbnail_cache[video_path] = None
            return None

    def _rebuild_video_list(self):
        """Rebuild the video list inside the popup (if open)."""
        if self._popup_listbox_frame is None:
            return
        for widget in self._popup_listbox_frame.winfo_children():
            widget.destroy()

        if not self.scanned_videos:
            ctk.CTkLabel(
                self._popup_listbox_frame, text="No videos with tracking data found",
                text_color="#666666", font=ctk.CTkFont(size=12)
            ).pack(pady=20)
            return

        for i, v in enumerate(self.scanned_videos):
            is_selected = (i == self.selected_video_idx)
            row = ctk.CTkFrame(self._popup_listbox_frame,
                               fg_color="#1e3a5f" if is_selected else "#1a1a1a",
                               corner_radius=6)
            row.pack(fill="x", padx=4, pady=3)

            # ── Thumbnail on the left ──
            thumb = self._get_video_thumbnail(v['path'])
            if thumb:
                thumb_lbl = ctk.CTkLabel(row, image=thumb, text="")
                thumb_lbl.pack(side="left", padx=(6, 4), pady=4)
            else:
                # Placeholder if thumbnail couldn't be extracted
                placeholder = ctk.CTkFrame(row, width=160, height=90,
                                           fg_color="#2a2a2a", corner_radius=4)
                placeholder.pack(side="left", padx=(6, 4), pady=4)
                placeholder.pack_propagate(False)
                ctk.CTkLabel(placeholder, text="🎬", font=ctk.CTkFont(size=26),
                             text_color="#444444").place(relx=0.5, rely=0.5, anchor="center")

            # ── Info + load button on the right ──
            info_col = ctk.CTkFrame(row, fg_color="transparent")
            info_col.pack(side="left", fill="both", expand=True, padx=(4, 6), pady=4)

            ctk.CTkLabel(
                info_col, text=v['name'],
                anchor="w", justify="left",
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color="#ffffff" if is_selected else "#dddddd",
                wraplength=380
            ).pack(fill="x")

            n_pkls = len(v['tracking_files'])
            date_str = v.get('date', '')
            meta_parts = []
            if date_str:
                meta_parts.append(f"\U0001f4c5 {date_str}")
            meta_parts += [f"{v['size_mb']} MB", f"{n_pkls} PKL", v['dir']]
            ctk.CTkLabel(
                info_col,
                text="  \u2022  ".join(meta_parts),
                anchor="w", justify="left",
                font=ctk.CTkFont(size=11), text_color="#888888",
                wraplength=380
            ).pack(fill="x", pady=(2, 6))

            ctk.CTkButton(
                info_col,
                text="▶  Load",
                width=100, height=28,
                font=ctk.CTkFont(size=12),
                fg_color="#3b82f6" if is_selected else "#374151",
                hover_color="#2563eb",
                command=lambda idx=i: self._popup_load_video(idx)
            ).pack(side="left", anchor="w")

            # ── "📌 Queue" toggle for session mode ──
            in_queue = any(q['path'] == v['path'] and
                           q['tracking_files'] == v['tracking_files']
                           for q in self._session_queue)
            pin_btn = ctk.CTkButton(
                info_col,
                text="📌 Queued" if in_queue else "📌 Add to Session",
                width=140, height=28,
                font=ctk.CTkFont(size=11),
                fg_color="#7c3aed" if in_queue else "#1f2d3d",
                hover_color="#6d28d9",
                border_color="#7c3aed", border_width=1,
                command=lambda _v=v: self._toggle_session_entry(_v)
            )
            pin_btn.pack(side="left", anchor="w", padx=(8, 0))
            self._session_btn_map[v['path']] = pin_btn

    def _toggle_session_entry(self, v: dict):
        """Add or remove *v* from the session queue and refresh the panel."""
        existing_idx = next(
            (i for i, q in enumerate(self._session_queue)
             if q['path'] == v['path'] and q['tracking_files'] == v['tracking_files']),
            None
        )
        if existing_idx is not None:
            self._session_queue.pop(existing_idx)
        else:
            self._session_queue.append(v)
        # Update the toggle button appearance
        btn = self._session_btn_map.get(v['path'])
        if btn:
            in_queue = existing_idx is None  # just added
            btn.configure(
                text="📌 Queued" if in_queue else "📌 Add to Session",
                fg_color="#7c3aed" if in_queue else "#1f2d3d",
            )
        self._rebuild_session_panel()

    def _rebuild_session_panel(self):
        """Refresh the session queue panel inside the popup."""
        if self._session_panel is None:
            return
        for w in self._session_panel.winfo_children():
            w.destroy()

        header_row = ctk.CTkFrame(self._session_panel, fg_color="transparent")
        header_row.pack(fill="x", padx=10, pady=(6, 2))
        ctk.CTkLabel(
            header_row,
            text=f"📋 Session Queue  ({len(self._session_queue)} video(s))",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#93c5fd"
        ).pack(side="left")

        if self._session_queue:
            ctk.CTkButton(
                header_row, text="✕ Clear", width=70, height=22,
                font=ctk.CTkFont(size=11),
                fg_color="#374151", hover_color="#4b5563",
                command=self._clear_session_queue
            ).pack(side="right")

        if not self._session_queue:
            ctk.CTkLabel(
                self._session_panel,
                text="📌 Click 'Add to Session' on multiple videos to combine them.",
                font=ctk.CTkFont(size=11), text_color="#4b5563"
            ).pack(padx=10, pady=(0, 6))
            return

        # List queued items (sorted by date for display)
        sorted_q = sorted(self._session_queue,
                          key=lambda x: (x.get('date', ''), x.get('name', '')))
        for q in sorted_q:
            row = ctk.CTkFrame(self._session_panel, fg_color="#111d2b", corner_radius=4)
            row.pack(fill="x", padx=10, pady=1)
            date_tag = f"[{q.get('date', '?')}]  " if q.get('date') else ""
            ctk.CTkLabel(
                row,
                text=f"  {date_tag}{q['name']}",
                anchor="w", font=ctk.CTkFont(size=11), text_color="#cbd5e1"
            ).pack(side="left", padx=4)
            n = len(q['tracking_files'])
            ctk.CTkLabel(
                row, text=f"{n} PKL",
                font=ctk.CTkFont(size=10), text_color="#64748b"
            ).pack(side="right", padx=6)

        # Load Session button (enabled when ≥2 entries)
        load_btn = ctk.CTkButton(
            self._session_panel,
            text=f"▶  Load Session  ({len(self._session_queue)} videos)",
            height=34,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#7c3aed" if len(self._session_queue) >= 2 else "#374151",
            hover_color="#6d28d9",
            state="normal" if len(self._session_queue) >= 2 else "disabled",
            command=self._load_session
        )
        load_btn.pack(fill="x", padx=10, pady=(4, 8))

    def _clear_session_queue(self):
        """Remove all items from the session queue."""
        self._session_queue.clear()
        # Reset all pin buttons
        for btn in self._session_btn_map.values():
            try:
                btn.configure(text="📌 Add to Session", fg_color="#1f2d3d")
            except Exception:
                pass
        self._session_btn_map.clear()
        self._rebuild_session_panel()

    def _load_session(self):
        """Build and activate a MultiVideoSession from the current queue."""
        if len(self._session_queue) < 2:
            self._show_message("Session", "Add at least 2 videos to the queue first.")
            return

        # Sort by date then name for chronological playback
        entries = sorted(self._session_queue,
                         key=lambda x: (x.get('date', ''), x.get('name', '')))

        # Show a loading indicator
        if self._popup_status:
            self._popup_status.configure(text="Building session…")
        if self._video_popup:
            self._video_popup.update_idletasks()

        session = MultiVideoSession()
        err = session.build_from_entries(entries)
        if err:
            self._show_message("Session Error", err)
            if self._popup_status:
                self._popup_status.configure(text="Session failed")
            return

        # Deactivate any previous state and activate session
        self.loader.close()
        self.loader._frame_cache.clear()
        self.loader.trajectories = None
        self.loader.tracking_data = None
        self.loader.embedded_lane_data = {}
        self.loader._frame_index = {}
        self.lane_manager = LaneManager()
        self.lane_colors = {}
        self.selected_video_idx = None

        self.loader.activate_session(session)

        # ---- Lane data for session ----------------------------------------
        # Priority:
        #   1. Embedded prototypes/assignments inside the PKLs (session already parsed these)
        #   2. _user_lanes.pkl found next to any entry's video file
        if self.loader.embedded_lane_data:
            self._apply_embedded_lanes(self.loader.embedded_lane_data)
        else:
            # Search each entry's directory (and sibling *_chunks dirs) for user_lanes
            import glob as _glob
            _search_dirs = set()
            for _e in entries:
                _vdir = os.path.dirname(_e['path'])
                _search_dirs.add(_vdir)
                _vbase = os.path.splitext(os.path.basename(_e['path']))[0]
                for _item in os.listdir(_vdir):
                    if _item.startswith(_vbase) and _item.endswith('_chunks') \
                            and os.path.isdir(os.path.join(_vdir, _item)):
                        _search_dirs.add(os.path.join(_vdir, _item))
            _lane_candidates = []
            for _d in _search_dirs:
                _lane_candidates.extend(_glob.glob(os.path.join(_d, '*_user_lanes.pkl')))
            _lane_candidates = sorted(set(_lane_candidates))
            if _lane_candidates:
                if self.lane_manager.load_lanes(_lane_candidates[0]):
                    # Check if embedded data has saved lane assignments
                    _session_has_assigns = bool(self.loader.embedded_lane_data and
                                                 self.loader.embedded_lane_data.get('assignments'))
                    self._apply_legacy_lanes(skip_assign=_session_has_assigns)
                    if _session_has_assigns:
                        _embed_a = self.loader.embedded_lane_data.get('assignments', {})
                        self.lane_manager.assignments = {int(k): int(v) for k, v in _embed_a.items()}
                        self.lane_manager.lane_counts = {}
                        for _lid in self.lane_manager.assignments.values():
                            self.lane_manager.lane_counts[_lid] = self.lane_manager.lane_counts.get(_lid, 0) + 1
                        self._update_lane_list()
                        print(f"\u2705 Session: using {len(_embed_a)} saved lane assignments")
                    print(f"\u2705 Session: auto-loaded user lanes from {os.path.basename(_lane_candidates[0])}")

        # Rebuild class colours from session class map
        self._rebuild_class_colors_ui()

        # Update playback controls
        total = session.total_virtual_frames
        self.frame_slider.configure(to=max(1, total - 1))
        self.frame_slider.set(0)
        self.loader.current_frame = 0

        n = len(entries)
        dates = [e.get('date', '') for e in entries if e.get('date')]
        date_range = f"  [{dates[0]} → {dates[-1]}]" if len(dates) >= 2 else ""
        label = f"📌 Session: {n} videos{date_range}  ({total:,} frames)"
        if hasattr(self, '_current_video_label'):
            self._current_video_label.configure(text=label)

        self._update_stats()
        self._render_frame()

        # Close popup
        if self._video_popup is not None:
            self._video_popup.destroy()
            self._video_popup = None
            self._popup_listbox_frame = None
            self._session_panel = None

        self._show_message(
            "Session Loaded",
            f"{n} videos combined into a single timeline.\n"
            f"Total: {total:,} frames\n"
            f"{('Date range: ' + dates[0] + ' → ' + dates[-1]) if len(dates) >= 2 else ''}"
        )

    def _show_video_popup(self):
        """Open a popup window to browse/scan for videos and select one."""
        if self._video_popup is not None:
            try:
                self._video_popup.focus()
                return
            except Exception:
                self._video_popup = None

        popup = ctk.CTkToplevel(self)
        popup.title("Open Video")
        popup.geometry("860x600")
        popup.resizable(True, True)
        popup.grab_set()  # modal
        self._video_popup = popup

        def _on_close():
            self._video_popup = None
            self._popup_listbox_frame = None
            self._session_panel = None
            self._session_btn_map.clear()
            try:
                popup.grab_release()
                popup.withdraw()
                popup.after(200, popup.destroy)
            except Exception:
                pass

        popup.protocol("WM_DELETE_WINDOW", _on_close)

        # ---- Header row: dir entry + browse + scan ----
        top = ctk.CTkFrame(popup, fg_color="transparent")
        top.pack(fill="x", padx=14, pady=(14, 6))

        popup_scan_dir = ctk.StringVar(value=self.scan_dir.get())

        ctk.CTkButton(
            top, text="📂", width=36, height=36,
            fg_color="#374151", hover_color="#4b5563",
            command=lambda: self._popup_browse(popup_scan_dir, popup)
        ).pack(side="left", padx=(0, 4))

        entry = ctk.CTkEntry(
            top, textvariable=popup_scan_dir,
            placeholder_text="Enter directory path...",
            height=36, font=ctk.CTkFont(size=13)
        )
        entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        entry.bind("<Return>", lambda e: self._popup_scan(popup_scan_dir, popup))

        ctk.CTkButton(
            top, text="🔍 Scan", width=90, height=36,
            fg_color="#3b82f6", hover_color="#2563eb",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=lambda: self._popup_scan(popup_scan_dir, popup)
        ).pack(side="left")

        # ---- Status label ----
        self._popup_status = ctk.CTkLabel(popup, text="", font=ctk.CTkFont(size=12),
                                          text_color="#888888")
        self._popup_status.pack(anchor="w", padx=16, pady=(0, 4))

        # ---- Video list ----
        list_frame = ctk.CTkScrollableFrame(popup, fg_color="#111111", corner_radius=8)
        list_frame.pack(fill="both", expand=True, padx=14, pady=(0, 4))
        self._popup_listbox_frame = list_frame

        # Populate with existing scan results if any
        if self.scanned_videos:
            self._rebuild_video_list()
            self._popup_status.configure(
                text=f"{len(self.scanned_videos)} video(s) found"
            )
        else:
            ctk.CTkLabel(list_frame, text="Scan a directory to find videos",
                         text_color="#555555", font=ctk.CTkFont(size=13)).pack(pady=30)

        # ---- Session queue panel ----
        session_outer = ctk.CTkFrame(popup, fg_color="#0d1f2d", corner_radius=8,
                                     border_color="#1e4060", border_width=1)
        session_outer.pack(fill="x", padx=14, pady=(0, 4))
        self._session_panel = session_outer
        self._rebuild_session_panel()

        # ---- Bottom row: close ----
        ctk.CTkButton(
            popup, text="Close", width=100, height=34,
            fg_color="#374151", hover_color="#4b5563",
            command=_on_close
        ).pack(pady=(0, 8))

    def _popup_browse(self, scan_dir_var, popup):
        """Browse for directory inside the popup."""
        dir_path = filedialog.askdirectory(title="Select Directory", parent=popup)
        if dir_path:
            scan_dir_var.set(dir_path)
            self._popup_scan(scan_dir_var, popup)

    def _popup_scan(self, scan_dir_var, popup):
        """Scan a directory from within the popup."""
        scan_path = scan_dir_var.get().strip()
        self.scan_dir.set(scan_path)  # keep state in sync
        if self._popup_status:
            self._popup_status.configure(text="Scanning…")
        popup.update_idletasks()
        self._scan_directory()
        n = len(self.scanned_videos)
        if self._popup_status:
            self._popup_status.configure(
                text=f"{n} video(s) found" if n else "No videos with tracking data found"
            )

    def _popup_load_video(self, idx):
        """Load the selected video and close the popup."""
        self._select_video(idx)
        # Update header label
        if self.selected_video_idx is not None and self.scanned_videos:
            v = self.scanned_videos[self.selected_video_idx]
            self._current_video_label.configure(text=f"▶  {v['name']}")
        # Close popup
        if self._video_popup is not None:
            self._video_popup.destroy()
            self._video_popup = None
            self._popup_listbox_frame = None
    
    def _select_video(self, idx):
        """Select and auto-load a video + its best tracking data."""
        if idx < 0 or idx >= len(self.scanned_videos):
            return
        
        v = self.scanned_videos[idx]
        video_path = v["path"]
        pkl_path = v["tracking_files"][0]  # Best match (priority-ordered)
        
        # Tear down any active multi-video session first
        self.loader.deactivate_session()

        # Release previous resources for memory efficiency
        self.loader.close()
        self.loader._frame_cache.clear()
        self.loader.trajectories = None
        self.loader.tracking_data = None
        self.loader.embedded_lane_data = {}
        self.loader.chunk_start_frame = 0
        self.loader._frame_index = {}
        # Reset lane state
        self.lane_manager = LaneManager()
        self.lane_colors = {}
        
        # Load video
        if not self.loader.load_video(video_path):
            self._show_message("Error", f"Failed to load video:\n{Path(video_path).name}")
            return
        
        # Auto-load tracking data
        if not self.loader.load_tracking_data(pkl_path):
            self._show_message("Error", f"Failed to load tracking data:\n{Path(pkl_path).name}")
            return
        
        # Store active PKL path for report generation
        self.current_pkl_path = pkl_path
        
        # Update selection state
        self.selected_video_idx = idx
        self._rebuild_video_list()  # Refresh highlights in popup (if open)
        # Update header label
        if hasattr(self, '_current_video_label'):
            self._current_video_label.configure(text=f"▶  {v['name']}")
        
        # Update UI - clamp slider to tracked frame range for merged PKLs
        # so the video doesn't load millions of untracked frames.
        _is_merged = "_merged_tracking_data" in os.path.basename(pkl_path).lower()
        if _is_merged and self.loader._frame_index:
            _min_frame = min(self.loader._frame_index.keys())
            _max_frame = max(self.loader._frame_index.keys())
            # For merged data, chunk_start_frame is set from process_start_frame
            # which may equal _min_frame.  We want the slider to map directly to
            # absolute frame numbers that the video can seek to.
            self.loader.chunk_start_frame = 0  # frames are already absolute
            start_at = _min_frame
            end_at = _max_frame
            self.loader.total_frames = _max_frame + 1
            print(f"✅ Merged PKL: slider clamped to frames {_min_frame}–{_max_frame} "
                  f"({_max_frame - _min_frame + 1:,} tracked frames)")
        else:
            start_at = min(self.loader.chunk_start_frame, max(0, self.loader.total_frames - 1))
            end_at = max(1, self.loader.total_frames - 1)
        self.frame_slider.configure(from_=start_at, to=end_at)
        self.frame_slider.set(start_at)
        self.loader.current_frame = start_at
        self._update_stats()
        self._rebuild_class_colors_ui()  # Reflect classes discovered from PKL
        self._render_frame()
        
        # --- Auto-detect companion lane files in the same directory ---
        pkl_dir = os.path.dirname(pkl_path)
        pkl_base = os.path.splitext(os.path.basename(pkl_path))[0]

        # 1. Progress PKL: {chunk_base}_tracking_progress.pkl → has lane_assignments and sometimes lane paths
        progress_pkl_path = os.path.join(pkl_dir, f"{pkl_base}_tracking_progress.pkl")
        loaded_progress_assigns = {}
        progress_lane_data = None   # may contain lane_prototypes/lane_paths
        if os.path.isfile(progress_pkl_path):
            try:
                import pickle as _pickle
                with open(progress_pkl_path, 'rb') as _f:
                    _prog = _pickle.load(_f)
                _pmeta = _prog.get('metadata', {})
                # lane_assignments may be in metadata (analysis_engine) or at top-level (track_verification_ui)
                _raw_assigns = _pmeta.get('lane_assignments') or _prog.get('lane_assignments', {})
                # Normalise keys to int (pickle may store str or int keys)
                loaded_progress_assigns = {int(k): int(v) for k, v in _raw_assigns.items()}
                if loaded_progress_assigns:
                    print(f"✅ Progress PKL: loaded {len(loaded_progress_assigns)} lane assignments")
                # Also capture any lane path data from the old-format progress PKL
                if 'lane_paths' in _prog or 'lane_prototypes' in _prog:
                    progress_lane_data = _prog
                    print(f"✅ Progress PKL: also contains {len(_prog.get('lane_paths', []))} lane paths")
            except Exception as _e:
                print(f"Warning: could not read progress PKL: {_e}")

        # 2. _user_lanes.pkl: search pkl_dir, video dir, sibling _chunks dirs,
        #    and any _chunks dirs inferred from the merged PKL name.
        import glob as _glob
        _lane_search_dirs = set()
        _lane_search_dirs.add(pkl_dir)
        # Also search the video directory and its *_chunks siblings
        if self.loader.video_path:
            _vid_dir = os.path.dirname(self.loader.video_path)
            _vid_base = os.path.splitext(os.path.basename(self.loader.video_path))[0]
            _lane_search_dirs.add(_vid_dir)
            for _item in os.listdir(_vid_dir):
                if _item.startswith(_vid_base) and _item.endswith('_chunks') and os.path.isdir(os.path.join(_vid_dir, _item)):
                    _lane_search_dirs.add(os.path.join(_vid_dir, _item))
        # For merged PKLs, derive the video stem from the PKL filename
        # e.g. '..._all_merged_tracking_data_tracking_progress.pkl' → video stem
        _pkl_stem = os.path.splitext(pkl_base)[0]
        for _suffix in ('_tracking_progress', '_all_merged_tracking_data',
                        '_merged_tracking_data'):
            if _suffix in _pkl_stem:
                _pkl_stem = _pkl_stem[:_pkl_stem.index(_suffix)]
                break
        if _pkl_stem:
            for _item in os.listdir(pkl_dir):
                if _item.startswith(_pkl_stem) and _item.endswith('_chunks') and os.path.isdir(os.path.join(pkl_dir, _item)):
                    _lane_search_dirs.add(os.path.join(pkl_dir, _item))
        # Also check parent of pkl_dir (in case PKL is in chunks subdir but lanes are in parent)
        _lane_search_dirs.add(os.path.dirname(pkl_dir))
        print(f"[Lane search] dirs: {_lane_search_dirs}")

        user_lanes_candidates = []
        for _d in _lane_search_dirs:
            user_lanes_candidates.extend(_glob.glob(os.path.join(_d, "*_user_lanes.pkl")))
        user_lanes_candidates = sorted(set(user_lanes_candidates))
        print(f"[Lane search] candidates: {user_lanes_candidates}")

        user_lanes_loaded = False
        if user_lanes_candidates:
            if self.lane_manager.load_lanes(user_lanes_candidates[0]):
                user_lanes_loaded = True
                print(f"✅ Auto-loaded user lanes: {os.path.basename(user_lanes_candidates[0])}")

        # Handle lane loading — user_lanes.pkl takes priority over embedded data
        # because it has full geometry (prototypes + paths), while embedded data
        # from merged PKLs may only have assignments/names without prototypes.
        has_embedded_assigns = False
        if user_lanes_loaded:
            # If we have embedded lane_assignments (corrected), skip recomputation
            has_embedded_assigns = bool(self.loader.embedded_lane_data and 
                                        self.loader.embedded_lane_data.get('assignments'))
            self._apply_legacy_lanes(skip_assign=has_embedded_assigns)
            # If embedded data has lane_assignments, overlay them (these are the corrected ones)
            if has_embedded_assigns:
                embed_assigns = self.loader.embedded_lane_data.get('assignments', {})
                if self.lane_manager.prototypes:
                    self.lane_manager.assignments = {int(k): int(v) for k, v in embed_assigns.items()}
                    self.lane_manager.lane_counts = {}
                    for lid in self.lane_manager.assignments.values():
                        self.lane_manager.lane_counts[lid] = self.lane_manager.lane_counts.get(lid, 0) + 1
                    self._update_lane_list()
                    print(f"✅ Using {len(embed_assigns)} corrected embedded lane assignments")
        elif self.loader.embedded_lane_data:
            # Only use embedded lane data if it has actual prototypes
            edata = self.loader.embedded_lane_data
            if edata.get('prototypes'):
                self._apply_embedded_lanes(edata)
            else:
                # Embedded data has assignments/names but no geometry — skip
                print(f"  Embedded lane data has no prototypes, skipping")
        elif progress_lane_data is not None:
            # Old-format progress PKL has lane_paths / lane_prototypes at top level
            if self.lane_manager.load_from_data(progress_lane_data):
                self._apply_legacy_lanes()
        elif self.loader.tracking_data:
            if self.lane_manager.load_from_data(self.loader.tracking_data):
                self._apply_legacy_lanes()

        # Overlay progress lane assignments if found (they take priority — manual corrections)
        # Skip if embedded assignments were already applied (same source, avoids redundant overlay)
        if loaded_progress_assigns and self.lane_manager.prototypes and not has_embedded_assigns:
            self.lane_manager.assignments = loaded_progress_assigns
            self.lane_manager.lane_counts = {}
            for _lid in loaded_progress_assigns.values():
                self.lane_manager.lane_counts[_lid] = self.lane_manager.lane_counts.get(_lid, 0) + 1
            self._update_lane_list()
            print(f"✅ Overlaid {len(loaded_progress_assigns)} progress lane assignments")

        lane_note = ""
        if user_lanes_loaded:
            lane_note = f"\nLanes: {os.path.basename(user_lanes_candidates[0])}"
        self._show_message("Success",
            f"Loaded: {Path(video_path).name}\nTracking: {Path(pkl_path).name}{lane_note}")
    
    def _apply_embedded_lanes(self, data):
        """Apply embedded lane data from a tracking file."""
        if self.lane_manager.load_from_data(data):
            embed_assigns = data.get('assignments', {})
            if embed_assigns:
                self.lane_manager.assignments = embed_assigns
                self.lane_manager.lane_counts = {}
                for lid in embed_assigns.values():
                    self.lane_manager.lane_counts[lid] = self.lane_manager.lane_counts.get(lid, 0) + 1
            
            import colorsys
            n_lanes = len(self.lane_manager.prototypes)
            self.lane_colors = {}
            for i in range(n_lanes):
                hue = i / max(1, n_lanes)
                r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
                # Store as BGR for OpenCV
                self.lane_colors[i] = (int(b*255), int(g*255), int(r*255))
            
            self._update_lane_list()
            if hasattr(self, 'load_lanes_btn'):
                self.load_lanes_btn.configure(text=f"✓ Lanes Loaded")
    
    def _apply_legacy_lanes(self, skip_assign=False):
        """Apply lane data from legacy tracking format.
        If skip_assign is True, only set colors — don't recompute assignments."""
        import colorsys
        n_lanes = len(self.lane_manager.prototypes)
        print(f"[_apply_legacy_lanes] prototypes={n_lanes}, paths={len(self.lane_manager.prototype_paths)}, skip_assign={skip_assign}")
        self.lane_colors = {}
        for i in range(n_lanes):
            hue = i / max(1, n_lanes)
            r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
            # Store as BGR for OpenCV
            self.lane_colors[i] = (int(b*255), int(g*255), int(r*255))
        
        if not skip_assign and self.loader.tracking_data:
            traj_data = self.loader.get_all_trajectories()
            self.lane_manager.assign_lanes(traj_data)
        
        self._update_lane_list()
        if hasattr(self, 'load_lanes_btn'):
            self.load_lanes_btn.configure(text=f"✓ Lanes Loaded")
    
    def _load_trajectories(self):
        """Open file dialog to load trajectories PKL file"""
        filetypes = [
            ("PKL files", "*.pkl"),
            ("All files", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title="Select Trajectories PKL File",
            filetypes=filetypes
        )
        
        if not file_path:
            return
        
        # Load trajectories
        if not self.loader.load_trajectories(file_path):
            self._show_message("Error", "Failed to load trajectories file")
            return
        
        # Update button to show loaded file
        self.load_traj_btn.configure(text=f"✓ Trajectories")
        
        # Update stats
        self._update_stats()
        
        # Re-render if video is loaded
        if self.loader.video_cap:
            self._render_frame()
        
        self._show_message("Success", f"Trajectories loaded: {Path(file_path).name}")
    
    def _load_tracking_data(self):
        """Open file dialog to load tracking data PKL file"""
        filetypes = [
            ("PKL files", "*.pkl"),
            ("All files", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title="Select Tracking Data PKL File",
            filetypes=filetypes
        )
        
        if not file_path:
            return
        
        # Load tracking data
        if not self.loader.load_tracking_data(file_path):
            self._show_message("Error", "Failed to load tracking data file")
            return
        
        # Update button to show loaded file
        self.load_tracking_btn.configure(text=f"✓ Tracking Data")
        
        # Update stats
        self._update_stats()
        
        # Re-render if video is loaded
        if self.loader.video_cap:
            self._render_frame()
        
        self._show_message("Success", f"Tracking data loaded: {Path(file_path).name}")
        
        # Check for Embedded Lane Data (New Unified Format)
        if self.loader.embedded_lane_data:
             data = self.loader.embedded_lane_data
             print("Loading embedded lane data into manager...")
             
             # 1. Load Geometry & Names
             if self.lane_manager.load_from_data(data):
                 # 2. Load Assignments directly (Trust manual corrections!)
                 embed_assigns = data.get('assignments', {})
                 if embed_assigns:
                     self.lane_manager.assignments = embed_assigns
                     # Recalculate counts based on these assignments
                     self.lane_manager.lane_counts = {}
                     for lid in embed_assigns.values():
                         self.lane_manager.lane_counts[lid] = self.lane_manager.lane_counts.get(lid, 0) + 1
                     print(f"Loaded {len(embed_assigns)} corrected lane assignments.")
                 
                 # Generate Colors
                 import colorsys
                 n_lanes = len(self.lane_manager.prototypes)
                 self.lane_colors = {}
                 for i in range(n_lanes):
                    hue = i / max(1, n_lanes)
                    rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
                    self.lane_colors[i] = tuple(int(x*255) for x in rgb)
                 
                 self._update_lane_list()
                 # Update lane button if it exists
                 if hasattr(self, 'load_lanes_btn'):
                    self.load_lanes_btn.configure(text=f"✓ Lanes Loaded")
                 
                 print(f"Auto-loaded {n_lanes} lanes + assignments from file.")
                 self._show_message("Info", f"Found embedded lanes!\nLoaded {n_lanes} lanes and corrected assignments.")
                 return

        # Auto-load lanes if present (Legacy)
        if self.lane_manager.load_from_data(self.loader.tracking_data):
            # Generate Colors
            import colorsys
            n_lanes = len(self.lane_manager.prototypes)
            self.lane_colors = {}
            for i in range(n_lanes):
                hue = i / max(1, n_lanes)
                rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
                self.lane_colors[i] = tuple(int(x*255) for x in rgb)
                
            # Assign tracks
            if self.loader.tracking_data:
                traj_data = self.loader.get_all_trajectories()
                self.lane_manager.assign_lanes(traj_data)
                
            self._update_lane_list()
            # Update lane button if it exists
            if hasattr(self, 'load_lanes_btn'):
                self.load_lanes_btn.configure(text=f"✓ Lanes Loaded")
                
            print(f"Auto-loaded {n_lanes} lanes from tracking data file.")
            self._show_message("Info", f"Also found and loaded {n_lanes} lanes from this file.")
    
    def _update_stats(self):
        """Update statistics display"""
        stats_parts = []
        
        if self.loader.video_path:
            stats_parts.append(f"Video: {Path(self.loader.video_path).name}")
            stats_parts.append(f"Resolution: {self.loader.width}x{self.loader.height}")
            stats_parts.append(f"FPS: {self.loader.fps:.1f}")
            stats_parts.append(f"Frames: {self.loader.total_frames:,}")
        
        if self.loader.trajectories:
            stats_parts.append(f"Trajectories: {len(self.loader.trajectories)} tracks")
        
        # Session mode: count unique IDs from frame index
        if self.loader._session is not None:
            unique_ids = set()
            for fd in self.loader._frame_index.values():
                for t in fd.get('tracks', []):
                    unique_ids.add(t['id'])
            segs = len(self.loader._session._seg_ranges)
            stats_parts.append(f"Session: {segs} video segment(s)")
            stats_parts.append(f"Unique Track IDs: {len(unique_ids)}")
        elif self.loader.tracking_data:
            unique_ids = set()
            if self.loader._frame_index:
                for fd in self.loader._frame_index.values():
                    for t in fd.get('tracks', []):
                        unique_ids.add(t['id'])
            else:
                for frame in self.loader.tracking_data.get('frames', []):
                    for track in frame.get('tracks', []):
                        unique_ids.add(track['id'])
            stats_parts.append(f"Tracking: {len(unique_ids)} unique IDs")
        
        if stats_parts:
            self.stats_text.configure(text="\n".join(stats_parts))
        else:
            self.stats_text.configure(text="No data loaded")
    
    def _render_frame(self):
        """Render and display current frame"""
        if self.loader.video_cap is None:
            return
        
        frame_num = int(self.frame_slider.get())
        
        # Update renderer settings
        self.renderer.show_masks = self.mask_var.get()
        self.renderer.show_ids = self.id_var.get()
        self.renderer.show_classes = self.class_var.get()
        self.renderer.show_trajectories = self.traj_var.get()
        self.renderer.show_bboxes = self.bbox_var.get()
        self.renderer.mask_opacity = self.opacity_slider.get() / 100
        self.renderer.trail_length = int(self.trail_slider.get())
        
        # Render frame
        frame = self.renderer.render_frame(frame_num)
        if frame is not None:
            # In heatmap mode: overlay heatmap
            if self.current_tab == "heatmap" and self.heatmap_data is not None:
                # Apply colormap to heatmap
                heatmap_colored = cv2.applyColorMap(
                    (self.heatmap_data * 255).astype(np.uint8), 
                    cv2.COLORMAP_JET
                )
                
                # Blend with frame
                intensity = self.heatmap_intensity.get()
                frame = cv2.addWeighted(frame, 1 - intensity, heatmap_colored, intensity, 0)
            
            # In counting mode: handle trajectory drawing
            if self.current_tab == "counting" and self.loader.tracking_data:
                # Check if a direction filter is active
                if self.selected_direction:
                    if self.selected_is_enhanced:
                        # Show only enhanced/inferred trajectories for this direction
                        if self.selected_direction in self.inferred_tracks_by_direction:
                            track_list = self.inferred_tracks_by_direction[self.selected_direction]
                            self.renderer.draw_filtered_trajectories(frame, track_list, is_enhanced=True)
                    else:
                        # Show only normal trajectories for this direction
                        if self.selected_direction in self.tracks_by_direction:
                            track_list = self.tracks_by_direction[self.selected_direction]
                            self.renderer.draw_filtered_trajectories(frame, track_list, is_enhanced=False)
                if self.selected_direction:
                    # ... [existing direction logic] ...
                    pass 
                
            elif self.current_tab == "lanes":
                # Determine active lane for filtering
                active_idx = self.selected_lane_idx if self.filter_by_lane_var.get() else None
                
                # Draw Lanes on ground
                self.renderer.draw_lanes(frame, self.lane_manager, self.lane_colors, active_lane_idx=active_idx)
                
                # Draw Trajectories (color by lane)
                if self.filter_by_lane_var.get() and self.selected_lane_idx is not None:
                     target_tracks = [tid for tid, lid in self.lane_manager.assignments.items() 
                                    if lid == self.selected_lane_idx]
                     all_traj = self.loader.get_all_trajectories()
                     filtered_list = []
                     for tid in target_tracks:
                         if tid in all_traj:
                             pts = all_traj[tid]
                             if len(pts) < 5:
                                 continue  # skip short fragments (matches webapp)
                             pts_only = [(p[1], p[2]) for p in pts]
                             cls_id = pts[0][3]
                             filtered_list.append((tid, pts_only, cls_id))
                     self.renderer.draw_filtered_trajectories(frame, filtered_list, is_enhanced=False)
                else:
                    self.renderer.draw_trajectories_with_lanes(frame, self.lane_manager, self.lane_colors)

            else:
                # Default visualization tab logic
                
                # Draw incomplete trajectories if toggle is on
                if self.show_incomplete and self.incomplete_trajectories:
                    self.renderer.draw_incomplete_trajectories(
                        frame, 
                        self.incomplete_trajectories,
                        self.crossed_tracks,
                        self.inferred_tracks
                    )
            
            # Draw counting lines on frame
            if self.counting_lines:
                self._draw_counting_lines(frame)
            
            # Get canvas dimensions
            canvas_w = self.video_canvas.winfo_width()
            canvas_h = self.video_canvas.winfo_height()
            
            if canvas_w > 100 and canvas_h > 100:
                h, w = frame.shape[:2]
                
                # Fit-to-canvas scale (no zoom yet)
                base_scale = min(canvas_w / w, canvas_h / h, 1.0)
                
                # Apply zoom: crop a sub-region of the frame
                if self.zoom_level > 1.0:
                    crop_w = max(1, int(w / self.zoom_level))
                    crop_h = max(1, int(h / self.zoom_level))
                    cx = int(self.zoom_center_x * w)
                    cy = int(self.zoom_center_y * h)
                    x1 = max(0, min(cx - crop_w // 2, w - crop_w))
                    y1 = max(0, min(cy - crop_h // 2, h - crop_h))
                    frame = frame[y1:y1 + crop_h, x1:x1 + crop_w]
                    h, w = frame.shape[:2]
                
                # Scale cropped region to fill the canvas area
                scale = min(canvas_w / w, canvas_h / h)
                new_w = int(w * scale)
                new_h = int(h * scale)
                
                self.display_scale = base_scale
                self.displayed_width = new_w
                self.displayed_height = new_h
                
                self.canvas_image_x = (canvas_w - new_w) // 2
                self.canvas_image_y = (canvas_h - new_h) // 2
                
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            else:
                self.canvas_image_x = 0
                self.canvas_image_y = 0
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image and then to PhotoImage (use ImageTk for Canvas)
            pil_image = Image.fromarray(frame_rgb)
            self.current_photo = ImageTk.PhotoImage(pil_image)
            
            # Clear placeholder and update canvas
            self.video_canvas.delete("placeholder")
            
            # Update or create canvas image (centered)
            if self.canvas_image_id:
                self.video_canvas.itemconfig(self.canvas_image_id, image=self.current_photo)
                self.video_canvas.coords(self.canvas_image_id, self.canvas_image_x, self.canvas_image_y)
            else:
                self.canvas_image_id = self.video_canvas.create_image(
                    self.canvas_image_x, self.canvas_image_y,
                    anchor="nw",
                    image=self.current_photo
                )
            
            # Show zoom indicator overlay when zoomed in
            self.video_canvas.delete("zoom_indicator")
            if self.zoom_level > 1.05:
                zoom_text = f"  {self.zoom_level:.1f}x  |  scroll=zoom  right-drag=pan  dbl-middle=reset  "
                self.video_canvas.create_rectangle(
                    canvas_w // 2 - 230, 4, canvas_w // 2 + 230, 30,
                    fill="#1a1a2e", outline="#3b82f6",
                    tags="zoom_indicator"
                )
                self.video_canvas.create_text(
                    canvas_w // 2, 17,
                    text=zoom_text, font=("Consolas", 10),
                    fill="#93c5fd", tags="zoom_indicator"
                )
            
            # Update time labels
            seconds = frame_num / self.loader.fps
            total_seconds = self.loader.total_frames / self.loader.fps
            self.time_label.configure(
                text=f"{int(seconds//60):02d}:{int(seconds%60):02d} / {int(total_seconds//60):02d}:{int(total_seconds%60):02d}"
            )
            self.frame_label.configure(text=f"Frame: {frame_num} / {self.loader.total_frames}")
    
    def _on_frame_slider_change(self, value):
        """Handle frame slider change"""
        if not self.is_playing:
            self._render_frame()
    
    def _switch_to_tab(self, tab_name):
        self.current_tab = tab_name
        
        # Update buttons
        self.viz_tab_btn.configure(fg_color="#3b82f6" if tab_name == "visualization" else "#374151")
        self.count_tab_btn.configure(fg_color="#3b82f6" if tab_name == "counting" else "#374151")
        self.lane_tab_btn.configure(fg_color="#3b82f6" if tab_name == "lanes" else "#374151")
        self.analytics_tab_btn.configure(fg_color="#3b82f6" if tab_name == "analytics" else "#374151")
        self.heatmap_tab_btn.configure(fg_color="#3b82f6" if tab_name == "heatmap" else "#374151")
        self.stats_tab_btn.configure(fg_color="#3b82f6" if tab_name == "statistics" else "#374151")
        
        # Hide/destroy analytics canvas if switching away from analytics
        if self.analytics_canvas and tab_name != "analytics":
            try:
                self.analytics_canvas.get_tk_widget().grid_forget()
                self.analytics_canvas.get_tk_widget().destroy()
                self.analytics_canvas = None
            except:
                pass
        
        # Ensure video canvas is visible for video-based tabs
        if tab_name in ["visualization", "counting", "lanes", "heatmap"]:
            # Make sure video canvas is gridded properly
            try:
                self.video_canvas.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
            except:
                pass
        
        # Update visibility of control panels
        self.viz_controls.pack_forget()
        self.count_controls.pack_forget()
        self.lane_controls.pack_forget()
        self.analytics_controls.pack_forget()
        self.heatmap_controls.pack_forget()
        self.stats_controls.pack_forget()
        
        if tab_name == "visualization":
            self.viz_controls.pack(fill="both", expand=True)
            self._render_frame()
        elif tab_name == "counting":
            self.count_controls.pack(fill="both", expand=True)
            self._render_frame()
        elif tab_name == "lanes":
            self.lane_controls.pack(fill="both", expand=True)
            self._render_frame()
        elif tab_name == "analytics":
            self.analytics_controls.pack(fill="both", expand=True)
            # Clear video canvas and show placeholder
            self.video_canvas.delete("all")
            self.canvas_image_id = None
            self._update_analytics_chart()
        elif tab_name == "heatmap":
            self.heatmap_controls.pack(fill="both", expand=True)
            # Always render the frame first
            self._render_frame()
            # Then generate heatmap if not available
            if self.heatmap_data is None:
                # Show a message that heatmap will be generated
                pass  # Heatmap generation will be triggered by button
        elif tab_name == "statistics":
            self.stats_controls.pack(fill="both", expand=True)
            # Clear video canvas and show statistics text
            self.video_canvas.delete("all")
            self.canvas_image_id = None
            self.video_canvas.create_text(
                400, 300,
                text="📈 Detailed Statistics\n\nView report in the right panel",
                font=("Arial", 16),
                fill="#666666",
                tags="placeholder"
            )
            self._calculate_statistics()

    def _load_lanes(self):
        """Open file dialog to load lanes PKL file"""
        filetypes = [("PKL files", "*.pkl"), ("All files", "*.*")]
        file_path = filedialog.askopenfilename(title="Select Lane Prototypes File", filetypes=filetypes)
        
        if not file_path: return
        
        if self.lane_manager.load_lanes(file_path):
            self.load_lanes_btn.configure(text=f"✓ Lanes Loaded")
            
            # Generate Colors
            import colorsys
            n_lanes = len(self.lane_manager.prototypes)
            self.lane_colors = {}
            for i in range(n_lanes):
                hue = i / max(1, n_lanes)
                rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
                self.lane_colors[i] = tuple(int(x*255) for x in rgb)
                
            # Assign tracks (if data loaded)
            if self.loader.tracking_data:
                # Need to reconstruct trajectories format dict for assignment
                # {tid: [(frame, cx, cy, cls), ...]}
                traj_data = self.loader.get_all_trajectories()
                self.lane_manager.assign_lanes(traj_data)
                
            self._update_lane_list()
            self._render_frame()
            self._show_message("Success", f"Loaded {n_lanes} lanes.")
        else:
            self._show_message("Error", "Failed to load lanes.")

    def _update_lane_list(self):
        """Populate the lanes list UI"""
        for widget in self.lanes_list_content.winfo_children():
            widget.destroy()
            
        n_lanes = len(self.lane_manager.prototypes)
        if n_lanes == 0:
            ctk.CTkLabel(self.lanes_list_content, text="No lanes loaded",
                         text_color="#666666").pack(pady=10)
            return

        for i in range(n_lanes):
            count = self.lane_manager.get_lane_count(i)
            name = self.lane_manager.get_lane_name(i)
            bgr = self.lane_colors.get(i, (128, 128, 128))
            # Convert BGR → RGB for HTML hex
            hex_color = '#%02x%02x%02x' % (bgr[2], bgr[1], bgr[0])
            
            row = ctk.CTkFrame(self.lanes_list_content, fg_color="transparent")
            row.pack(fill="x", pady=2)
            
            # Color indicator / Button to select
            btn = ctk.CTkButton(
                row, text=name, width=120, fg_color=hex_color, hover_color=hex_color,
                command=lambda idx=i: self._select_lane(idx)
            )
            btn.pack(side="left", padx=2)
            
            # Info
            info_lbl = ctk.CTkLabel(row, text=f"{count} veh", width=60, anchor="w")
            info_lbl.pack(side="left", padx=5)
            
            # Rename button (Small)
            rename_btn = ctk.CTkButton(
                row, text="✎", width=30, fg_color="#4b5563",
                command=lambda idx=i: self._rename_lane(idx)
            )
            rename_btn.pack(side="right", padx=2)


    def _rename_lane(self, idx):
        """Rename a lane via dialog"""
        current_name = self.lane_manager.get_lane_name(idx)
        dialog = ctk.CTkInputDialog(text=f"Rename Lane {idx+1}:", title="Rename Lane")
        new_name = dialog.get_input()
        
        if new_name:
            self.lane_manager.rename_lane(idx, new_name)
            self._update_lane_list()
            self._render_frame()

    def _save_lanes(self):
        """Save lanes to file"""
        file_path = filedialog.asksaveasfilename(
            defaultextension=".pkl",
            filetypes=[("PKL files", "*.pkl")],
            title="Save Lanes"
        )
        if file_path:
            if self.lane_manager.save_lanes(file_path):
                self._show_message("Success", "Lanes saved successfully.")
            else:
                self._show_message("Error", "Failed to save lanes.")

    def _select_lane(self, idx):
        self.selected_lane_idx = idx
        self._render_frame()
        
    def _show_message(self, title, message):
        tk.messagebox.showinfo(title, message)
        
    def _update_display(self):
        """Update display when toggles change"""
        self._render_frame()

    def _on_opacity_change(self, value):
        """Handle opacity slider change"""
        self._render_frame()
    
    def _on_trail_change(self, value):
        """Handle trail length slider change"""
        self._render_frame()
    
    def _on_speed_change(self, value):
        """Handle speed change"""
        speed_map = {"0.25x": 0.25, "0.5x": 0.5, "1x": 1.0, "2x": 2.0, "4x": 4.0}
        self.playback_speed = speed_map.get(value, 1.0)
    
    def _toggle_play(self):
        """Toggle play/pause"""
        self.is_playing = not self.is_playing
        
        if self.is_playing:
            self.play_btn.configure(text="⏸ PAUSE", fg_color="#ef4444", hover_color="#dc2626")
            self._playback_step()
        else:
            self.play_btn.configure(text="▶ PLAY", fg_color="#10b981", hover_color="#059669")
    
    def _playback_step(self):
        """Single playback step using after() for smooth UI"""
        if not self.is_playing:
            return
        
        frame_num = int(self.frame_slider.get())
        _max_frame = int(self.frame_slider.cget("to")) if hasattr(self.frame_slider, 'cget') else self.loader.total_frames - 1
        
        if frame_num >= _max_frame:
            self.is_playing = False
            self.play_btn.configure(text="▶ PLAY", fg_color="#10b981", hover_color="#059669")
            return
        
        # Advance frame
        self.frame_slider.set(frame_num + 1)
        self._render_frame()
        
        # Calculate delay in milliseconds
        delay_ms = int((1000.0 / self.loader.fps) / self.playback_speed)
        delay_ms = max(10, delay_ms)  # Minimum 10ms delay
        
        # Schedule next frame
        self.after(delay_ms, self._playback_step)
    
    def _jump_frames(self, delta: int):
        """Jump forward/backward by frames"""
        if self.loader.video_cap is None:
            return
        
        new_val = int(self.frame_slider.get()) + delta
        _min_frame = int(self.frame_slider.cget("from_")) if hasattr(self.frame_slider, 'cget') else 0
        _max_frame = int(self.frame_slider.cget("to")) if hasattr(self.frame_slider, 'cget') else self.loader.total_frames - 1
        new_val = max(_min_frame, min(new_val, _max_frame))
        self.frame_slider.set(new_val)
        self._render_frame()
    
    def _toggle_setting(self, setting: str):
        """Toggle a display setting"""
        var_map = {
            'masks': self.mask_var,
            'ids': self.id_var,
            'classes': self.class_var,
            'trajectories': self.traj_var,
            'bboxes': self.bbox_var,
        }
        
        if setting in var_map:
            var = var_map[setting]
            var.set(not var.get())
            self._update_display()
    
    @property
    def class_names(self) -> dict:
        """Return {cls_id: name} from loaded PKL, falling back to defaults."""
        if self.loader.class_map:
            return self.loader.class_map
        return {2: 'Car', 3: 'Motorcycle', 5: 'Bus', 7: 'Truck'}

    def _rebuild_class_colors_ui(self):
        """Rebuild the class color buttons based on currently discovered class IDs."""
        import colorsys as _cs
        for w in self.color_buttons_frame.winfo_children():
            w.destroy()
        self.color_buttons = {}

        class_map = self.class_names  # live from loader or defaults
        for cls_id in sorted(class_map):
            name = class_map[cls_id]
            # Get current renderer color (BGR) → convert to hex
            bgr = self.renderer.class_colors.get(cls_id)
            if bgr:
                r, g, b = bgr[2], bgr[1], bgr[0]  # BGR → RGB
                hex_color = '#%02x%02x%02x' % (r, g, b)
            elif cls_id in self._default_class_colors:
                hex_color, bgr = self._default_class_colors[cls_id]
            else:
                h = (cls_id * 0.618033988749895) % 1.0
                r, g, b = _cs.hsv_to_rgb(h, 0.75, 0.95)
                hex_color = '#%02x%02x%02x' % (int(r*255), int(g*255), int(b*255))

            row = ctk.CTkFrame(self.color_buttons_frame, fg_color="transparent")
            row.pack(fill="x", padx=15, pady=3)
            btn = ctk.CTkButton(row, text="", width=30, height=30,
                                fg_color=hex_color, hover_color=hex_color,
                                corner_radius=5, command=lambda c=cls_id: self._pick_color(c))
            btn.pack(side="left")
            self.color_buttons[cls_id] = btn
            ctk.CTkLabel(row, text=name, font=ctk.CTkFont(size=13)).pack(side="left", padx=10)

    def _pick_color(self, class_id: int):
        """Open color picker for a class"""
        color = colorchooser.askcolor(title=f"Pick color for class {class_id}")
        if color[1]:
            hex_color = color[1]
            # Convert hex to BGR
            r, g, b = int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)
            self.renderer.class_colors[class_id] = (b, g, r)
            self.color_buttons[class_id].configure(fg_color=hex_color, hover_color=hex_color)
            self._render_frame()
    
    def _reset_colors(self):
        """Reset colors to defaults"""
        for cls_id, (hex_color, bgr) in self._default_class_colors.items():
            self.renderer.class_colors[cls_id] = bgr
            if cls_id in self.color_buttons:
                self.color_buttons[cls_id].configure(fg_color=hex_color, hover_color=hex_color)
        self._render_frame()
    
    def _export_frame(self):
        """Export current frame as image"""
        if self.loader.video_cap is None:
            self._show_message("Error", "No video loaded")
            return
        
        frame_num = int(self.frame_slider.get())
        frame = self.renderer.render_frame(frame_num)
        
        if frame is not None:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg")],
                initialfile=f"frame_{frame_num:06d}.png"
            )
            
            if file_path:
                cv2.imwrite(file_path, frame)
                self._show_message("Success", f"Frame saved to {file_path}")
    
    def _export_video(self):
        """Export video with current visualization settings"""
        if self.loader.video_cap is None:
            self._show_message("Error", "No video loaded")
            return
        
        # Create export configuration dialog
        export_dialog = ctk.CTkToplevel(self)
        export_dialog.title("Export Video")
        export_dialog.geometry("500x650")
        export_dialog.transient(self)
        export_dialog.grab_set()
        export_dialog.resizable(False, False)
        
        # Center the dialog
        export_dialog.update_idletasks()
        x = (export_dialog.winfo_screenwidth() // 2) - (500 // 2)
        y = (export_dialog.winfo_screenheight() // 2) - (650 // 2)
        export_dialog.geometry(f"500x650+{x}+{y}")
        
        # Header
        ctk.CTkLabel(
            export_dialog, 
            text="🎬 Export Video with Visualization",
            font=ctk.CTkFont(size=18, weight="bold")
        ).pack(pady=20)
        
        # Frame range section
        frame_section = ctk.CTkFrame(export_dialog, fg_color="#2a2a2a", corner_radius=10)
        frame_section.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(
            frame_section, 
            text="Frame Range:",
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(anchor="w", padx=15, pady=(10, 5))
        
        # Start frame
        start_frame = ctk.CTkFrame(frame_section, fg_color="transparent")
        start_frame.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(start_frame, text="Start Frame:", width=100, anchor="w").pack(side="left")
        start_entry = ctk.CTkEntry(start_frame, width=120)
        start_entry.insert(0, "0")
        start_entry.pack(side="left", padx=5)
        
        # End frame
        end_frame = ctk.CTkFrame(frame_section, fg_color="transparent")
        end_frame.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(end_frame, text="End Frame:", width=100, anchor="w").pack(side="left")
        end_entry = ctk.CTkEntry(end_frame, width=120)
        end_entry.insert(0, str(self.loader.total_frames - 1))
        end_entry.pack(side="left", padx=5)
        
        ctk.CTkLabel(
            frame_section, 
            text=f"Total frames: {self.loader.total_frames}",
            text_color="#888888",
            font=ctk.CTkFont(size=11)
        ).pack(anchor="w", padx=15, pady=(0, 10))
        
        # Video settings section
        settings_section = ctk.CTkFrame(export_dialog, fg_color="#2a2a2a", corner_radius=10)
        settings_section.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(
            settings_section, 
            text="Video Settings:",
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(anchor="w", padx=15, pady=(10, 5))
        
        # FPS setting
        fps_frame = ctk.CTkFrame(settings_section, fg_color="transparent")
        fps_frame.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(fps_frame, text="FPS:", width=100, anchor="w").pack(side="left")
        fps_entry = ctk.CTkEntry(fps_frame, width=120)
        fps_entry.insert(0, str(int(self.loader.fps)))
        fps_entry.pack(side="left", padx=5)
        
        # Codec setting
        codec_frame = ctk.CTkFrame(settings_section, fg_color="transparent")
        codec_frame.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(codec_frame, text="Codec:", width=100, anchor="w").pack(side="left")
        codec_var = ctk.StringVar(value="mp4v")
        codec_menu = ctk.CTkOptionMenu(
            codec_frame,
            values=["mp4v", "XVID", "H264", "MJPG"],
            variable=codec_var,
            width=120
        )
        codec_menu.pack(side="left", padx=5)
        
        ctk.CTkLabel(
            settings_section, 
            text="Note: H264 requires proper codec installation",
            text_color="#888888",
            font=ctk.CTkFont(size=10)
        ).pack(anchor="w", padx=15, pady=(0, 10))
        
        # Instructions
        info_frame = ctk.CTkFrame(export_dialog, fg_color="#1a4d2e", corner_radius=10)
        info_frame.pack(fill="x", padx=20, pady=(10, 15))
        
        ctk.CTkLabel(
            info_frame,
            text="ℹ️ Click 'Export' below to choose save location",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#90ee90"
        ).pack(pady=8)
        
        # Separator line for visual clarity
        separator = ctk.CTkFrame(export_dialog, height=2, fg_color="#444444")
        separator.pack(fill="x", padx=30, pady=(10, 5))
        
        # Buttons - BIG AND VISIBLE
        button_frame = ctk.CTkFrame(export_dialog, fg_color="transparent")
        button_frame.pack(pady=15)
        
        def do_export():
            try:
                # Get parameters
                start = int(start_entry.get())
                end = int(end_entry.get())
                fps = float(fps_entry.get())
                codec = codec_var.get()
                
                # Validate
                if start < 0 or end >= self.loader.total_frames or start >= end:
                    self._show_message("Error", "Invalid frame range")
                    return
                
                if fps <= 0:
                    self._show_message("Error", "Invalid FPS value")
                    return
                
                # Close dialog
                export_dialog.destroy()
                
                # Show info before file dialog
                print("Opening file save dialog...")
                
                # Ask for save location
                file_path = filedialog.asksaveasfilename(
                    defaultextension=".mp4",
                    filetypes=[("MP4 files", "*.mp4"), ("AVI files", "*.avi")],
                    initialfile=f"tracking_visualization_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                    title="Save Exported Video As..."
                )
                
                if file_path:
                    # Perform export
                    self._do_video_export(file_path, start, end, fps, codec)
                
            except ValueError as e:
                self._show_message("Error", f"Invalid input: {str(e)}")
        
        ctk.CTkButton(
            button_frame, 
            text="✅ EXPORT VIDEO NOW", 
            width=220, 
            height=55,
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color="#10b981",
            hover_color="#059669",
            command=do_export
        ).pack(side="left", padx=8)
        
        ctk.CTkButton(
            button_frame, 
            text="❌ CANCEL", 
            width=150, 
            height=55,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#6b7280",
            hover_color="#4b5563",
            command=export_dialog.destroy
        ).pack(side="left", padx=8)
    
    def _do_video_export(self, file_path: str, start_frame: int, end_frame: int, fps: float, codec: str):
        """Perform the actual video export with progress dialog"""
        print(f"\nStarting video export:")
        print(f"  Output: {file_path}")
        print(f"  Frames: {start_frame} to {end_frame}")
        print(f"  FPS: {fps}")
        print(f"  Codec: {codec}")
        
        # Create progress dialog
        progress_dialog = ctk.CTkToplevel(self)
        progress_dialog.title("Exporting Video")
        progress_dialog.geometry("450x250")
        progress_dialog.transient(self)
        progress_dialog.grab_set()
        progress_dialog.resizable(False, False)
        
        # Center the dialog
        progress_dialog.update_idletasks()
        x = (progress_dialog.winfo_screenwidth() // 2) - (450 // 2)
        y = (progress_dialog.winfo_screenheight() // 2) - (250 // 2)
        progress_dialog.geometry(f"450x250+{x}+{y}")
        
        ctk.CTkLabel(
            progress_dialog, 
            text="🎬 Exporting Video...",
            font=ctk.CTkFont(size=18, weight="bold")
        ).pack(pady=20)
        
        status_label = ctk.CTkLabel(
            progress_dialog,
            text="Initializing export...",
            font=ctk.CTkFont(size=11),
            text_color="#888888"
        )
        status_label.pack(pady=5)
        
        progress_label = ctk.CTkLabel(
            progress_dialog, 
            text="Frame 0 / 0",
            font=ctk.CTkFont(size=13, weight="bold")
        )
        progress_label.pack(pady=10)
        
        progress_bar = ctk.CTkProgressBar(progress_dialog, width=350)
        progress_bar.pack(pady=20)
        progress_bar.set(0)
        
        # Initialize video writer
        try:
            # Get frame dimensions from first rendered frame
            test_frame = self.renderer.render_frame(start_frame)
            if test_frame is None:
                progress_dialog.destroy()
                self._show_message("Error", "Could not render frame")
                return
            
            h, w = test_frame.shape[:2]
            
            # Prepare video writer
            fourcc = cv2.VideoWriter_fourcc(*codec)
            out = cv2.VideoWriter(file_path, fourcc, fps, (w, h))
            
            if not out.isOpened():
                progress_dialog.destroy()
                self._show_message("Error", f"Could not initialize video writer.\nTry a different codec.")
                return
            
            # Store current renderer settings
            original_show_masks = self.renderer.show_masks
            original_show_ids = self.renderer.show_ids
            original_show_classes = self.renderer.show_classes
            original_show_trajectories = self.renderer.show_trajectories
            original_show_bboxes = self.renderer.show_bboxes
            original_mask_opacity = self.renderer.mask_opacity
            original_trail_length = self.renderer.trail_length
            
            # Apply current UI settings
            self.renderer.show_masks = self.mask_var.get()
            self.renderer.show_ids = self.id_var.get()
            self.renderer.show_classes = self.class_var.get()
            self.renderer.show_trajectories = self.traj_var.get()
            self.renderer.show_bboxes = self.bbox_var.get()
            self.renderer.mask_opacity = self.opacity_slider.get() / 100
            self.renderer.trail_length = int(self.trail_slider.get())
            
            total_frames = end_frame - start_frame + 1
            cancel_export = [False]  # Use list to allow modification in nested function
            start_time = [None]  # Track start time for ETA
            
            # Update initial status
            status_label.configure(text=f"Rendering {total_frames} frames with visualization...")
            progress_dialog.update()
            
            def cancel_callback():
                cancel_export[0] = True
            
            cancel_btn = ctk.CTkButton(
                progress_dialog, 
                text="Cancel", 
                width=100,
                fg_color="#dc2626",
                hover_color="#b91c1c",
                command=cancel_callback
            )
            cancel_btn.pack(pady=10)
            
            # Export frames
            def export_frame(frame_idx):
                if cancel_export[0]:
                    status_label.configure(text="Export cancelled by user")
                    return False
                
                if frame_idx > end_frame:
                    return False
                
                # Track start time on first frame
                if start_time[0] is None:
                    import time
                    start_time[0] = time.time()
                
                # Render frame with current visualization
                frame = self.renderer.render_frame(frame_idx)
                
                if frame is not None:
                    # Apply counting lines if in counting mode
                    if self.current_tab == "counting" and self.counting_lines:
                        self._draw_counting_lines(frame)
                    
                    # Apply heatmap if in heatmap mode
                    if self.current_tab == "heatmap" and self.heatmap_data is not None:
                        heatmap_colored = cv2.applyColorMap(
                            (self.heatmap_data * 255).astype(np.uint8), 
                            cv2.COLORMAP_JET
                        )
                        intensity = self.heatmap_intensity.get()
                        frame = cv2.addWeighted(frame, 1 - intensity, heatmap_colored, intensity, 0)
                    
                    # Apply lane visualization if in lanes mode
                    if self.current_tab == "lanes":
                        active_idx = self.selected_lane_idx if self.filter_by_lane_var.get() else None
                        self.renderer.draw_lanes(frame, self.lane_manager, self.lane_colors, active_lane_idx=active_idx)
                        
                        if self.filter_by_lane_var.get() and self.selected_lane_idx is not None:
                            target_tracks = [tid for tid, lid in self.lane_manager.assignments.items() 
                                           if lid == self.selected_lane_idx]
                            all_traj = self.loader.get_all_trajectories()
                            filtered_list = []
                            for tid in target_tracks:
                                if tid in all_traj:
                                    pts = all_traj[tid]
                                    pts_only = [(p[1], p[2]) for p in pts]
                                    cls_id = pts[0][3]
                                    filtered_list.append((tid, pts_only, cls_id))
                            self.renderer.draw_filtered_trajectories(frame, filtered_list, is_enhanced=False)
                        else:
                            self.renderer.draw_trajectories_with_lanes(frame, self.lane_manager, self.lane_colors)
                    
                    # Write frame
                    out.write(frame)
                
                # Update progress
                current = frame_idx - start_frame + 1
                progress = current / total_frames
                progress_bar.set(progress)
                progress_label.configure(text=f"Frame {current} / {total_frames} ({progress*100:.1f}%)")
                
                # Calculate and show ETA
                if start_time[0] and current > 1:
                    import time
                    elapsed = time.time() - start_time[0]
                    fps_rate = current / elapsed
                    remaining_frames = total_frames - current
                    eta_seconds = remaining_frames / fps_rate if fps_rate > 0 else 0
                    eta_str = f"{int(eta_seconds//60)}m {int(eta_seconds%60)}s" if eta_seconds > 60 else f"{int(eta_seconds)}s"
                    status_label.configure(text=f"Processing at {fps_rate:.1f} fps • ETA: {eta_str}")
                
                progress_dialog.update()
                
                # Schedule next frame
                if frame_idx < end_frame:
                    progress_dialog.after(1, lambda: export_frame(frame_idx + 1))
                else:
                    # Export complete
                    status_label.configure(text="Finalizing video file...")
                    progress_dialog.update()
                    
                    out.release()
                    
                    # Restore original settings
                    self.renderer.show_masks = original_show_masks
                    self.renderer.show_ids = original_show_ids
                    self.renderer.show_classes = original_show_classes
                    self.renderer.show_trajectories = original_show_trajectories
                    self.renderer.show_bboxes = original_show_bboxes
                    self.renderer.mask_opacity = original_mask_opacity
                    self.renderer.trail_length = original_trail_length
                    
                    progress_dialog.destroy()
                    
                    # Calculate total time
                    if start_time[0]:
                        import time
                        total_time = time.time() - start_time[0]
                        time_str = f"{int(total_time//60)}m {int(total_time%60)}s"
                    else:
                        time_str = "unknown"
                    
                    self._show_message("Success", f"✅ Video exported successfully!\n\n📁 Location:\n{file_path}\n\n⏱️ Export time: {time_str}\n📊 {total_frames} frames processed")
                
                return True
            
            # Start export
            export_frame(start_frame)
            
        except Exception as e:
            progress_dialog.destroy()
            self._show_message("Error", f"Export failed:\n{str(e)}")
            import traceback
            print(traceback.format_exc())
    
    def _compress_video(self):
        """Compress a video file to reduce size"""
        # Select input video
        input_path = filedialog.askopenfilename(
            title="Select Video to Compress",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        
        if not input_path:
            return
        
        # Get input file size
        import os
        input_size_mb = os.path.getsize(input_path) / (1024 * 1024)
        
        # Create compression dialog
        compress_dialog = ctk.CTkToplevel(self)
        compress_dialog.title("Compress Video")
        compress_dialog.geometry("500x500")
        compress_dialog.transient(self)
        compress_dialog.grab_set()
        compress_dialog.resizable(False, False)
        
        # Center the dialog
        compress_dialog.update_idletasks()
        x = (compress_dialog.winfo_screenwidth() // 2) - (500 // 2)
        y = (compress_dialog.winfo_screenheight() // 2) - (500 // 2)
        compress_dialog.geometry(f"500x500+{x}+{y}")
        
        # Header
        ctk.CTkLabel(
            compress_dialog, 
            text="📦 Video Compression",
            font=ctk.CTkFont(size=18, weight="bold")
        ).pack(pady=20)
        
        # Info section
        info_frame = ctk.CTkFrame(compress_dialog, fg_color="#2a2a2a", corner_radius=10)
        info_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(
            info_frame,
            text=f"Input file: {Path(input_path).name}",
            font=ctk.CTkFont(size=11),
            anchor="w"
        ).pack(anchor="w", padx=15, pady=(10, 2))
        
        ctk.CTkLabel(
            info_frame,
            text=f"Current size: {input_size_mb:.2f} MB",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#3b82f6",
            anchor="w"
        ).pack(anchor="w", padx=15, pady=(2, 10))
        
        # Compression settings
        settings_frame = ctk.CTkFrame(compress_dialog, fg_color="#2a2a2a", corner_radius=10)
        settings_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(
            settings_frame,
            text="Compression Settings:",
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(anchor="w", padx=15, pady=(10, 5))
        
        # Target size
        target_row = ctk.CTkFrame(settings_frame, fg_color="transparent")
        target_row.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(target_row, text="Target Size (MB):", width=150, anchor="w").pack(side="left")
        target_entry = ctk.CTkEntry(target_row, width=100)
        target_entry.insert(0, "5")
        target_entry.pack(side="left", padx=5)
        
        # Quality preset
        preset_row = ctk.CTkFrame(settings_frame, fg_color="transparent")
        preset_row.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(preset_row, text="Quality Preset:", width=150, anchor="w").pack(side="left")
        preset_var = ctk.StringVar(value="medium")
        preset_menu = ctk.CTkOptionMenu(
            preset_row,
            values=["high", "medium", "low"],
            variable=preset_var,
            width=100
        )
        preset_menu.pack(side="left", padx=5)
        
        # Resolution scaling
        res_row = ctk.CTkFrame(settings_frame, fg_color="transparent")
        res_row.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(res_row, text="Resolution:", width=150, anchor="w").pack(side="left")
        res_var = ctk.StringVar(value="original")
        res_menu = ctk.CTkOptionMenu(
            res_row,
            values=["original", "720p", "480p"],
            variable=res_var,
            width=100
        )
        res_menu.pack(side="left", padx=5)
        
        # FPS
        fps_row = ctk.CTkFrame(settings_frame, fg_color="transparent")
        fps_row.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(fps_row, text="Frame Rate:", width=150, anchor="w").pack(side="left")
        fps_var = ctk.StringVar(value="original")
        fps_menu = ctk.CTkOptionMenu(
            fps_row,
            values=["original", "30", "24", "15"],
            variable=fps_var,
            width=100
        )
        fps_menu.pack(side="left", padx=5)
        
        ctk.CTkLabel(
            settings_frame,
            text="Note: Lower quality = smaller file size",
            text_color="#888888",
            font=ctk.CTkFont(size=10)
        ).pack(anchor="w", padx=15, pady=(5, 10))
        
        # Info box
        info_box = ctk.CTkFrame(compress_dialog, fg_color="#1a4d2e", corner_radius=10)
        info_box.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(
            info_box,
            text="ℹ️ Compression uses FFmpeg (will be downloaded if needed)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#90ee90"
        ).pack(pady=10)
        
        # Buttons
        separator = ctk.CTkFrame(compress_dialog, height=2, fg_color="#444444")
        separator.pack(fill="x", padx=30, pady=(10, 5))
        
        button_frame = ctk.CTkFrame(compress_dialog, fg_color="transparent")
        button_frame.pack(pady=15)
        
        def do_compress():
            try:
                target_mb = float(target_entry.get())
                if target_mb <= 0 or target_mb > input_size_mb:
                    self._show_message("Error", f"Target size must be between 0 and {input_size_mb:.1f} MB")
                    return
                
                compress_dialog.destroy()
                
                # Ask for output location
                output_path = filedialog.asksaveasfilename(
                    defaultextension=".mp4",
                    filetypes=[("MP4 files", "*.mp4")],
                    initialfile=f"{Path(input_path).stem}_compressed.mp4",
                    title="Save Compressed Video As..."
                )
                
                if output_path:
                    self._do_compression(input_path, output_path, target_mb, 
                                       preset_var.get(), res_var.get(), fps_var.get())
                
            except ValueError:
                self._show_message("Error", "Invalid target size value")
        
        ctk.CTkButton(
            button_frame,
            text="🚀 COMPRESS NOW",
            width=200,
            height=50,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#f59e0b",
            hover_color="#d97706",
            command=do_compress
        ).pack(side="left", padx=8)
        
        ctk.CTkButton(
            button_frame,
            text="❌ CANCEL",
            width=140,
            height=50,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#6b7280",
            hover_color="#4b5563",
            command=compress_dialog.destroy
        ).pack(side="left", padx=8)
    
    def _do_compression(self, input_path: str, output_path: str, target_mb: float, 
                       quality: str, resolution: str, fps_setting: str):
        """Perform video compression using FFmpeg"""
        import subprocess
        import os
        
        # Create progress dialog
        progress_dialog = ctk.CTkToplevel(self)
        progress_dialog.title("Compressing Video")
        progress_dialog.geometry("450x200")
        progress_dialog.transient(self)
        progress_dialog.grab_set()
        progress_dialog.resizable(False, False)
        
        # Center the dialog
        progress_dialog.update_idletasks()
        x = (progress_dialog.winfo_screenwidth() // 2) - (450 // 2)
        y = (progress_dialog.winfo_screenheight() // 2) - (200 // 2)
        progress_dialog.geometry(f"450x200+{x}+{y}")
        
        ctk.CTkLabel(
            progress_dialog,
            text="📦 Compressing Video...",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(pady=20)
        
        status_label = ctk.CTkLabel(
            progress_dialog,
            text="Calculating optimal bitrate...",
            font=ctk.CTkFont(size=12)
        )
        status_label.pack(pady=10)
        
        progress_bar = ctk.CTkProgressBar(progress_dialog, width=350)
        progress_bar.pack(pady=20)
        progress_bar.set(0)
        
        def run_compression():
            try:
                # Get video duration using ffprobe
                probe_cmd = [
                    'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                    '-of', 'default=noprint_wrappers=1:nokey=1', input_path
                ]
                
                result = subprocess.run(probe_cmd, capture_output=True, text=True)
                duration = float(result.stdout.strip())
                
                # Calculate target bitrate (in kbits/s)
                # target_mb * 8 * 1024 / duration = kbits/s
                # Reserve some space for audio
                target_bitrate = int((target_mb * 8 * 1024 / duration) * 0.9)  # 90% for video
                audio_bitrate = 64  # 64k for audio
                
                status_label.configure(text=f"Target bitrate: {target_bitrate}k")
                progress_dialog.update()
                
                # Build FFmpeg command
                ffmpeg_cmd = ['ffmpeg', '-i', input_path, '-y']
                
                # CRF quality mapping
                crf_map = {'high': 23, 'medium': 28, 'low': 32}
                crf = crf_map.get(quality, 28)
                
                # Resolution scaling
                if resolution == "720p":
                    ffmpeg_cmd.extend(['-vf', 'scale=-2:720'])
                elif resolution == "480p":
                    ffmpeg_cmd.extend(['-vf', 'scale=-2:480'])
                
                # FPS
                if fps_setting != "original":
                    ffmpeg_cmd.extend(['-r', fps_setting])
                
                # Video codec settings
                ffmpeg_cmd.extend([
                    '-c:v', 'libx264',
                    '-b:v', f'{target_bitrate}k',
                    '-maxrate', f'{int(target_bitrate * 1.5)}k',
                    '-bufsize', f'{int(target_bitrate * 2)}k',
                    '-crf', str(crf),
                    '-preset', 'medium',
                    '-c:a', 'aac',
                    '-b:a', f'{audio_bitrate}k',
                    '-movflags', '+faststart',
                    output_path
                ])
                
                status_label.configure(text="Compressing... This may take a while")
                progress_dialog.update()
                
                # Run FFmpeg
                process = subprocess.Popen(
                    ffmpeg_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True
                )
                
                # Wait for completion
                stderr_output = []
                for line in process.stderr:
                    stderr_output.append(line)
                    if 'time=' in line:
                        # Try to extract progress
                        try:
                            time_str = line.split('time=')[1].split()[0]
                            parts = time_str.split(':')
                            if len(parts) == 3:
                                current_sec = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                                progress = min(current_sec / duration, 0.99)
                                progress_bar.set(progress)
                                progress_dialog.update()
                        except:
                            pass
                
                process.wait()
                
                if process.returncode == 0:
                    # Success
                    output_size = os.path.getsize(output_path) / (1024 * 1024)
                    input_size = os.path.getsize(input_path) / (1024 * 1024)
                    reduction = ((input_size - output_size) / input_size) * 100
                    
                    progress_dialog.destroy()
                    self._show_message("Success", 
                        f"✅ Video compressed successfully!\n\n"
                        f"📁 Output: {Path(output_path).name}\n"
                        f"📊 Original: {input_size:.2f} MB\n"
                        f"📦 Compressed: {output_size:.2f} MB\n"
                        f"📉 Reduction: {reduction:.1f}%")
                else:
                    progress_dialog.destroy()
                    error_msg = '\n'.join(stderr_output[-10:])
                    self._show_message("Error", f"FFmpeg compression failed.\n\nInstall FFmpeg: https://ffmpeg.org/download.html\n\nError: {error_msg[:200]}")
                
            except FileNotFoundError:
                progress_dialog.destroy()
                self._show_message("Error", 
                    "FFmpeg not found!\n\n"
                    "Please install FFmpeg:\n"
                    "1. Download from https://ffmpeg.org/download.html\n"
                    "2. Add to system PATH\n"
                    "3. Restart the application")
            except Exception as e:
                progress_dialog.destroy()
                self._show_message("Error", f"Compression failed:\n{str(e)}")
                import traceback
                print(traceback.format_exc())
        
        # Run compression in background
        import threading
        thread = threading.Thread(target=run_compression, daemon=True)
        thread.start()
    
    def _show_message(self, title: str, message: str):
        """Show a message dialog"""
        dialog = ctk.CTkToplevel(self)
        dialog.title(title)
        dialog.geometry("300x150")
        dialog.transient(self)
        dialog.grab_set()
        
        ctk.CTkLabel(dialog, text=message, wraplength=250).pack(pady=30)
        ctk.CTkButton(dialog, text="OK", command=dialog.destroy).pack()
    
    # ========== Counting Feature Methods ==========
    

    
    def _start_line_drawing(self):
        """Enter line drawing mode"""
        if self.loader.video_cap is None:
            self._show_message("Error", "Load a video first!")
            return
        
        self.line_drawing_mode = True
        self.temp_line_start = None
        self.draw_line_btn.configure(text="📍 Click 1st point...", fg_color="#f59e0b")
        print("Line drawing mode activated - click on video")
    
    def _cancel_line_drawing(self):
        """Cancel line drawing mode"""
        if self.line_drawing_mode:
            self.line_drawing_mode = False
            self.temp_line_start = None
            self.draw_line_btn.configure(text="➕ Draw Line", fg_color="#3b82f6")
            self._render_frame()
    
    def _on_canvas_resize(self, event):
        """Handle canvas resize to maintain responsive video display"""
        # Cancel pending resize if any
        if self._resize_after_id:
            self.after_cancel(self._resize_after_id)
        
        # Debounce: only re-render after 100ms of no resize events
        # This prevents excessive renders during window dragging
        def do_resize():
            self._resize_after_id = None
            # Only re-render if video is loaded
            if self.loader.video_cap and not self.is_playing:
                self._render_frame()
        
        self._resize_after_id = self.after(100, do_resize)
    
    # ---- Zoom & Pan handlers ----
    def _on_zoom(self, event):
        """Mouse wheel zoom centered on cursor position."""
        if self.loader.video_cap is None:
            return
        # Determine scroll direction
        if event.num == 4 or (hasattr(event, 'delta') and event.delta > 0):
            factor = 1.15
        elif event.num == 5 or (hasattr(event, 'delta') and event.delta < 0):
            factor = 1 / 1.15
        else:
            return
        
        new_zoom = self.zoom_level * factor
        new_zoom = max(1.0, min(new_zoom, 8.0))  # Clamp 1x–8x
        
        if new_zoom == self.zoom_level:
            return
        
        # Convert cursor canvas coords to normalized image coords
        if self.displayed_width > 0 and self.displayed_height > 0:
            img_x = (event.x - self.canvas_image_x) / self.displayed_width
            img_y = (event.y - self.canvas_image_y) / self.displayed_height
            img_x = max(0.0, min(1.0, img_x))
            img_y = max(0.0, min(1.0, img_y))
            # Shift zoom center towards cursor
            self.zoom_center_x += (img_x - self.zoom_center_x) * 0.3
            self.zoom_center_y += (img_y - self.zoom_center_y) * 0.3
        
        self.zoom_level = new_zoom
        if self.zoom_level == 1.0:
            self.zoom_center_x = 0.5
            self.zoom_center_y = 0.5
        
        if not self.is_playing:
            self._render_frame()

    def _on_pan_start(self, event):
        """Start panning with middle or right mouse button."""
        if self.zoom_level > 1.0:
            self._pan_start = (event.x, event.y)

    def _on_pan_move(self, event):
        """Drag to pan when zoomed in."""
        if self._pan_start is None or self.zoom_level <= 1.0:
            return
        dx = event.x - self._pan_start[0]
        dy = event.y - self._pan_start[1]
        self._pan_start = (event.x, event.y)
        
        # Convert pixel delta to normalized shift
        if self.displayed_width > 0 and self.displayed_height > 0:
            self.zoom_center_x -= dx / self.displayed_width
            self.zoom_center_y -= dy / self.displayed_height
            self.zoom_center_x = max(0.0, min(1.0, self.zoom_center_x))
            self.zoom_center_y = max(0.0, min(1.0, self.zoom_center_y))
        
        if not self.is_playing:
            self._render_frame()

    def _on_zoom_reset(self, event=None):
        """Reset zoom to 1x."""
        self.zoom_level = 1.0
        self.zoom_center_x = 0.5
        self.zoom_center_y = 0.5
        self._pan_start = None
        if not self.is_playing and self.loader.video_cap:
            self._render_frame()
    
    def _on_video_click(self, event):
        """Handle click on video canvas for line drawing"""
        if not self.line_drawing_mode or self.loader.video_cap is None:
            return
        
        # Use stored display parameters from _render_frame
        if self.display_scale == 0 or self.displayed_width == 0:
            print("No display parameters - render a frame first")
            return
        
        # Get click position relative to image on canvas
        # event.x, event.y are canvas coordinates
        # canvas_image_x/y are the top-left corner of the image on canvas
        click_on_image_x = event.x - self.canvas_image_x
        click_on_image_y = event.y - self.canvas_image_y
        
        print(f"Click: canvas({event.x}, {event.y}) -> image_rel({click_on_image_x}, {click_on_image_y})")
        print(f"  Image at: ({self.canvas_image_x}, {self.canvas_image_y}), size: {self.displayed_width}x{self.displayed_height}")
        
        # Check if click is within the displayed image bounds
        if click_on_image_x < 0 or click_on_image_y < 0 or \
           click_on_image_x >= self.displayed_width or click_on_image_y >= self.displayed_height:
            print(f"  -> Outside image bounds!")
            return
        
        # Convert to original video frame coordinates
        img_x = int(click_on_image_x / self.display_scale)
        img_y = int(click_on_image_y / self.display_scale)
        
        # Clamp to valid range
        img_x = max(0, min(img_x, self.loader.width - 1))
        img_y = max(0, min(img_y, self.loader.height - 1))
        
        print(f"  -> Original video coords: ({img_x}, {img_y})")
        
        if self.temp_line_start is None:
            # First point
            self.temp_line_start = (img_x, img_y)
            self.draw_line_btn.configure(text="📍 Click 2nd point...")
            self._render_frame()
        else:
            # Second point - create line
            line_name = chr(ord('A') + len(self.counting_lines))
            colors = ["#ef4444", "#22c55e", "#3b82f6", "#f59e0b", "#8b5cf6", "#ec4899"]
            color = colors[len(self.counting_lines) % len(colors)]
            
            new_line = {
                'name': line_name,
                'p1': self.temp_line_start,
                'p2': (img_x, img_y),
                'color': color
            }
            self.counting_lines.append(new_line)
            print(f"✓ Line {line_name} created: {self.temp_line_start} -> ({img_x}, {img_y})")
            
            # Reset drawing mode
            self.line_drawing_mode = False
            self.temp_line_start = None
            self.draw_line_btn.configure(text="➕ Draw Line", fg_color="#3b82f6")
            
            self._update_lines_display()
            
            # INSTANT COUNTING: Calculate all crossings using complete trajectories
            self._calculate_all_crossings()
            
            self._render_frame()
    
    def _update_lines_display(self):
        """Update the lines list display"""
        # Clear existing line labels
        for widget in self.lines_list_frame.winfo_children():
            widget.destroy()
        
        if not self.counting_lines:
            ctk.CTkLabel(self.lines_list_frame, text="No lines drawn", 
                        text_color="#666666").pack(pady=10)
            return
        
        for i, line in enumerate(self.counting_lines):
            row = ctk.CTkFrame(self.lines_list_frame, fg_color="transparent")
            row.pack(fill="x", pady=2)
            
            # Color indicator
            ctk.CTkLabel(row, text="━━", text_color=line['color'],
                        font=ctk.CTkFont(size=16, weight="bold")).pack(side="left", padx=5)
            
            # Line name
            name_text = line['name'] if len(line['name']) > 5 else f"Line {line['name']}"
            ctk.CTkLabel(row, text=name_text, font=ctk.CTkFont(size=13)).pack(side="left", padx=5)
            
            # Delete button
            ctk.CTkButton(row, text="✕", width=25, height=25,
                         fg_color="#dc2626", hover_color="#b91c1c",
                         command=lambda idx=i: self._delete_line(idx)).pack(side="right", padx=2)
                         
            # Rename button
            ctk.CTkButton(row, text="✎", width=25, height=25,
                         fg_color="#4b5563", hover_color="#374151",
                         command=lambda idx=i: self._input_rename_line(idx)).pack(side="right", padx=2)
    
    def _delete_line(self, index: int):
        """Delete a counting line"""
        if 0 <= index < len(self.counting_lines):
            del self.counting_lines[index]
            # Removed auto-renaming to A,B,C to preserve custom names
            self._update_lines_display()
            self._render_frame()

    def _input_rename_line(self, idx):
        """Rename a counting line via dialog"""
        current_name = self.counting_lines[idx]['name']
        dialog = ctk.CTkInputDialog(text=f"Rename Line '{current_name}':", title="Rename Line")
        new_name = dialog.get_input()
        if new_name:
            self.counting_lines[idx]['name'] = new_name
            self._update_lines_display()
            # If used in calculating flows, we should re-calculate
            if len(self.counting_lines) >= 2:
                 self._calculate_all_crossings()
                 self._update_counts_display()
            self._render_frame()
    
    def _clear_all_lines(self):
        """Clear all counting lines and reset counts"""
        self.counting_lines.clear()
        self.line_crossings.clear()
        self.crossed_tracks.clear()
        self.track_positions.clear()
        self._update_lines_display()
        self._update_counts_display()
        self._render_frame()
    
    def _calculate_all_crossings(self):
        """Calculate directional flow between lines using complete trajectories.
        
        Logic:
        - For each trajectory, find which lines it crosses and in what order
        - Count the entry_line → exit_line combinations
        - Example: Track crosses Line A then Line B = count as A→B
        """
        if len(self.counting_lines) < 2 or self.loader.tracking_data is None:
            if len(self.counting_lines) == 1:
                print("Need at least 2 lines for directional counting")
            return
        
        # Reset counts - now keyed by (entry_line, exit_line, class_id)
        self.line_crossings.clear()
        self.crossed_tracks.clear()
        self.tracks_by_direction.clear()
        
        # Get all trajectories from tracking data
        trajectories = self.loader.get_all_trajectories()
        print(f"Calculating directional flow for {len(trajectories)} tracks across {len(self.counting_lines)} lines...")
        
        # For each trajectory, find which lines it crosses in order
        for track_id, points in trajectories.items():
            if len(points) < 2:
                continue
            
            # Get class_id from first point
            class_id = points[0][3]  # (frame, cx, cy, class_id)
            xy_points = [(p[1], p[2]) for p in points]  # Just (x, y) coords
            
            # Find all line crossings in order for this trajectory
            crossings = []  # List of (frame_index, line_name)
            
            for i in range(len(points) - 1):
                p1 = (points[i][1], points[i][2])  # (cx, cy)
                p2 = (points[i + 1][1], points[i + 1][2])
                frame_idx = points[i][0]
                
                for line in self.counting_lines:
                    if self._segments_intersect(p1, p2, line['p1'], line['p2']):
                        crossings.append((frame_idx, line['name']))
            
            # If trajectory crossed at least 2 different lines, count the flow
            if len(crossings) >= 2:
                # Get entry line (first crossing) and exit line (last crossing)
                entry_line = crossings[0][1]
                exit_line = crossings[-1][1]
                
                # Only count if entry and exit are different lines
                if entry_line != exit_line:
                    direction = f"{entry_line}→{exit_line}"
                    key = (entry_line, exit_line, class_id)
                    self.line_crossings[key] = self.line_crossings.get(key, 0) + 1
                    self.crossed_tracks.add(track_id)
                    
                    # Store track for filtering
                    if direction not in self.tracks_by_direction:
                        self.tracks_by_direction[direction] = []
                    self.tracks_by_direction[direction].append((track_id, xy_points, class_id))
                    
                    print(f"  ✓ Track {track_id} (cls {class_id}): {direction}")
        
        total = sum(self.line_crossings.values())
        print(f"Total directional flows detected: {total}")
        
        # Build valid_trajectories from tracks_by_direction (for similarity matching)
        self.valid_trajectories.clear()
        self.incomplete_trajectories.clear()
        
        # Valid trajectories are already stored in tracks_by_direction
        for direction, track_list in self.tracks_by_direction.items():
            if direction not in self.valid_trajectories:
                self.valid_trajectories[direction] = []
            for track_id, xy_points, class_id in track_list:
                self.valid_trajectories[direction].append(xy_points)
        
        # Find incomplete trajectories (long enough, but didn't cross 2 different lines)
        for track_id, points in trajectories.items():
            if len(points) < 2:
                continue
            
            if track_id not in self.crossed_tracks:
                # Check if trajectory is long enough to be considered incomplete
                if len(points) >= self.min_trajectory_length:
                    class_id = points[0][3]
                    xy_points = [(p[1], p[2]) for p in points]
                    self.incomplete_trajectories.append((track_id, xy_points, class_id))
        
        # Print debug info per direction
        print(f"Valid trajectories by direction:")
        for direction, traj_list in self.valid_trajectories.items():
            print(f"  {direction}: {len(traj_list)} trajectories")
        print(f"Incomplete trajectories found: {len(self.incomplete_trajectories)}")
        
        # Update the counts display
        self._update_counts_display()
    
    def _segments_intersect(self, p1, p2, p3, p4):
        """Check if line segment p1-p2 intersects with line segment p3-p4"""
        def ccw(A, B, C):
            return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])
        
        return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))
    
    def _reset_counts(self):
        """Reset crossing counts but keep lines"""
        self.line_crossings.clear()
        self.crossed_tracks.clear()
        self.track_positions.clear()
        self.inferred_crossings.clear()
        self.inferred_tracks.clear()
        self._update_counts_display()
        self._update_enhanced_counts_display()
    
    # ========== Direction Filter Methods ==========
    
    def _select_direction(self, direction: str, is_enhanced: bool = False):
        """Select a direction to filter trajectories on the video"""
        # Toggle off if clicking same direction
        if self.selected_direction == direction and self.selected_is_enhanced == is_enhanced:
            self._clear_direction_filter()
            return
        
        self.selected_direction = direction
        self.selected_is_enhanced = is_enhanced
        print(f"Filtering to: {direction} (enhanced={is_enhanced})")
        
        # Re-render displays to show selection
        self._update_counts_display()
        self._update_enhanced_counts_display()
        self._render_frame()
    
    def _clear_direction_filter(self):
        """Clear direction filter to show all trajectories"""
        self.selected_direction = None
        self.selected_is_enhanced = False
        print("Showing all trajectories")
        
        self._update_counts_display()
        self._update_enhanced_counts_display()
        self._render_frame()
    
    # ========== Enhancement Methods ==========
    
    def _toggle_show_incomplete(self):
        """Toggle showing incomplete trajectories on video"""
        self.show_incomplete = self.show_incomplete_var.get()
        self._render_frame()
    
    def _on_min_length_change(self, value):
        """Handle min trajectory length slider change"""
        self.min_trajectory_length = int(value)
        self.min_length_label.configure(text=f"{int(value)} pts")
    
    def _on_similarity_change(self, value):
        """Handle similarity threshold slider change"""
        self.similarity_threshold = value
        self.similarity_label.configure(text=f"{int(value * 100)}%")
    
    def _enhance_counts(self):
        """Run ML-based enhancement to classify incomplete trajectories using KNN"""
        if not self.valid_trajectories or not self.incomplete_trajectories:
            self._show_message("Info", "No incomplete trajectories to enhance.\nRun counting first with 2+ lines.")
            return
        
        print(f"\n🤖 ML-based trajectory classification...")
        print(f"  Valid reference trajectories: {sum(len(v) for v in self.valid_trajectories.values())}")
        print(f"  Incomplete trajectories to classify: {len(self.incomplete_trajectories)}")
        
        # Reset inferred counts
        self.inferred_crossings.clear()
        self.inferred_tracks.clear()
        self.inferred_tracks_by_direction.clear()
        
        # Build training data from valid trajectories
        X_train = []
        y_train = []
        direction_labels = []
        
        for direction, trajectories in self.valid_trajectories.items():
            if direction not in direction_labels:
                direction_labels.append(direction)
            label_idx = direction_labels.index(direction)
            
            for traj in trajectories:
                features = self._extract_trajectory_features(traj)
                if features is not None:
                    X_train.append(features)
                    y_train.append(label_idx)
        
        if len(X_train) < 3:
            self._show_message("Info", "Not enough valid trajectories for ML training.\nNeed at least 3 valid trajectories.")
            return
        
        # Ensure we have at least 2 classes
        unique_classes = set(y_train)
        if len(unique_classes) < 2:
            self._show_message("Info", "Need trajectories in at least 2 different directions for ML classification.")
            return
        
        print(f"  Training KNN with {len(X_train)} samples, {len(direction_labels)} classes")
        
        # Train KNN classifier
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        # Normalize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        # Use k = min(5, number of samples per class)
        min_samples = min([(y_train == i).sum() for i in unique_classes])
        k = min(5, max(1, min_samples))
        
        knn = KNeighborsClassifier(n_neighbors=k, weights='distance')
        knn.fit(X_train_scaled, y_train)
        
        # Classify incomplete trajectories
        for track_id, incomplete_points, class_id in self.incomplete_trajectories:
            features = self._extract_trajectory_features(incomplete_points)
            if features is None:
                continue
            
            features_scaled = scaler.transform([features])
            
            # Get prediction and probability
            prediction = knn.predict(features_scaled)[0]
            probabilities = knn.predict_proba(features_scaled)[0]
            confidence = probabilities[prediction]
            
            # Only accept if confidence is above threshold
            if confidence >= self.similarity_threshold:
                direction = direction_labels[prediction]
                entry_line, exit_line = direction.split("→")
                key = (entry_line, exit_line, class_id)
                self.inferred_crossings[key] = self.inferred_crossings.get(key, 0) + 1
                self.inferred_tracks.add(track_id)
                
                if direction not in self.inferred_tracks_by_direction:
                    self.inferred_tracks_by_direction[direction] = []
                self.inferred_tracks_by_direction[direction].append((track_id, incomplete_points, class_id))
                
                print(f"  ✓ Track {track_id} → {direction} (confidence: {confidence:.2f})")
        
        total_inferred = sum(self.inferred_crossings.values())
        print(f"Total inferred: {total_inferred}")
        
        # Update display
        self._update_enhanced_counts_display()
    
    def _extract_trajectory_features(self, trajectory):
        """Extract features from a trajectory for ML classification.
        
        Features:
        - Start position (normalized)
        - End position (normalized)
        - Overall displacement vector
        - Total path length
        - Path straightness (displacement / path length)
        - Mean direction angle
        - Direction variance
        - Mean velocity (proxy)
        """
        if len(trajectory) < 3:
            return None
        
        points = np.array(trajectory)
        
        # Get frame bounds for normalization (use image size approximation)
        # Normalize to 0-1 range based on actual trajectory bounds with padding
        all_x = points[:, 0]
        all_y = points[:, 1]
        
        # Use fixed normalization based on typical video resolution
        norm_x = all_x / 1920.0  # Assume 1920 width
        norm_y = all_y / 1080.0  # Assume 1080 height
        
        # Start and end positions
        start_x, start_y = norm_x[0], norm_y[0]
        end_x, end_y = norm_x[-1], norm_y[-1]
        
        # Displacement
        displacement_x = end_x - start_x
        displacement_y = end_y - start_y
        displacement_mag = np.sqrt(displacement_x**2 + displacement_y**2)
        
        # Path length
        diffs = np.diff(points, axis=0)
        segment_lengths = np.sqrt((diffs[:, 0]**2 + diffs[:, 1]**2))
        path_length = np.sum(segment_lengths) / 1920.0  # Normalize
        
        # Straightness ratio
        straightness = displacement_mag / (path_length + 1e-6)
        straightness = min(straightness, 1.0)  # Cap at 1
        
        # Direction angles
        angles = np.arctan2(diffs[:, 1], diffs[:, 0])
        mean_angle = np.mean(angles)
        angle_var = np.var(angles)
        
        # Curvature (change in angle)
        if len(angles) > 1:
            angle_changes = np.abs(np.diff(angles))
            # Handle wrap-around
            angle_changes = np.minimum(angle_changes, 2*np.pi - angle_changes)
            mean_curvature = np.mean(angle_changes)
        else:
            mean_curvature = 0
        
        # Overall direction (start to end angle)
        overall_angle = np.arctan2(displacement_y, displacement_x)
        
        # Quadrant encoding (which quarter of the frame)
        start_quadrant = int(start_x > 0.5) + 2 * int(start_y > 0.5)
        end_quadrant = int(end_x > 0.5) + 2 * int(end_y > 0.5)
        
        features = [
            start_x, start_y,
            end_x, end_y,
            displacement_x, displacement_y, displacement_mag,
            path_length,
            straightness,
            mean_angle, angle_var,
            mean_curvature,
            overall_angle,
            start_quadrant / 4.0,  # Normalize quadrant
            end_quadrant / 4.0
        ]
        
        return features
    
    def _update_enhanced_counts_display(self):
        """Update the enhanced counts display showing inferred trajectories"""
        # Clear existing
        for widget in self.enhanced_counts_frame.winfo_children():
            widget.destroy()
        
        if not self.inferred_crossings:
            return
        
        class_names = self.class_names
        
        # Header
        header = ctk.CTkLabel(
            self.enhanced_counts_frame, 
            text="✨ Enhanced Counts (Inferred)",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#8b5cf6"
        )
        header.pack(pady=(5, 5))
        
        # Get line colors
        line_colors = {line['name']: line['color'] for line in self.counting_lines}
        
        # Group by direction
        direction_data = {}
        for (entry_line, exit_line, class_id), count in self.inferred_crossings.items():
            direction = f"{entry_line}→{exit_line}"
            if direction not in direction_data:
                direction_data[direction] = {}
            direction_data[direction][class_id] = direction_data[direction].get(class_id, 0) + count
        
        # Display each direction as clickable frame
        for direction in sorted(direction_data.keys()):
            # Highlight if selected
            is_selected = self.selected_direction == direction and self.selected_is_enhanced
            bg_color = "#6b21a8" if is_selected else "#3d2a5c"
            
            # Use CTkFrame instead of CTkButton (CTkButton uses grid internally)
            dir_frame = ctk.CTkFrame(self.enhanced_counts_frame, fg_color=bg_color, corner_radius=8)
            dir_frame.pack(fill="x", pady=2, padx=5)
            dir_frame.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=True))
            
            content = ctk.CTkFrame(dir_frame, fg_color="transparent")
            content.pack(fill="x", padx=10, pady=5)
            content.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=True))
            
            entry_name, exit_name = direction.split("→")
            entry_color = line_colors.get(entry_name, "#ffffff")
            exit_color = line_colors.get(exit_name, "#ffffff")
            
            lbl1 = ctk.CTkLabel(content, text=entry_name, text_color=entry_color,
                        font=ctk.CTkFont(size=12, weight="bold"))
            lbl1.pack(side="left")
            lbl1.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=True))
            
            lbl2 = ctk.CTkLabel(content, text=" → ", font=ctk.CTkFont(size=12))
            lbl2.pack(side="left")
            lbl2.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=True))
            
            lbl3 = ctk.CTkLabel(content, text=exit_name, text_color=exit_color,
                        font=ctk.CTkFont(size=12, weight="bold"))
            lbl3.pack(side="left")
            lbl3.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=True))
            
            total = sum(direction_data[direction].values())
            total_lbl = ctk.CTkLabel(content, text=f"+{total}",
                        font=ctk.CTkFont(size=12, weight="bold"),
                        text_color="#8b5cf6")
            total_lbl.pack(side="right")
            total_lbl.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=True))
        
        # Total enhanced
        total_inferred = sum(self.inferred_crossings.values())
        total_original = sum(self.line_crossings.values())
        grand_total = total_original + total_inferred
        
        summary = ctk.CTkLabel(
            self.enhanced_counts_frame,
            text=f"Original: {total_original} + Inferred: {total_inferred} = {grand_total}",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#10b981"
        )
        summary.pack(pady=5)
    
    def _check_line_crossing(self, p1, p2, line):
        """Check if segment p1->p2 crosses the line, return direction or None"""
        # Line segment from line['p1'] to line['p2']
        x1, y1 = line['p1']
        x2, y2 = line['p2']
        # Track segment from p1 to p2
        x3, y3 = p1
        x4, y4 = p2
        
        # Calculate cross products
        def ccw(A, B, C):
            return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])
        
        # Check if segments intersect
        if ccw((x1,y1),(x3,y3),(x4,y4)) != ccw((x2,y2),(x3,y3),(x4,y4)) and \
           ccw((x1,y1),(x2,y2),(x3,y3)) != ccw((x1,y1),(x2,y2),(x4,y4)):
            # Determine direction using cross product
            # Vector from p1 to p2 of line
            line_vec = (x2 - x1, y2 - y1)
            # Vector from line p1 to track p1
            track_vec = (x3 - x1, y3 - y1)
            # Cross product determines which side
            cross = line_vec[0] * track_vec[1] - line_vec[1] * track_vec[0]
            
            if cross > 0:
                return "A→B"  # Crossed from A side to B side
            else:
                return "B→A"  # Crossed from B side to A side
        
        return None
    
    def _process_frame_for_counting(self, frame_num: int, tracks: list):
        """Process frame to detect line crossings"""
        if not self.counting_lines:
            return
        
        for track in tracks:
            track_id = track['id']
            class_id = track.get('cls', 2)
            bbox = track.get('bbox', [])
            
            if len(bbox) < 4:
                continue
            
            # Calculate centroid
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)
            
            # Store position history
            if track_id not in self.track_positions:
                self.track_positions[track_id] = []
            
            positions = self.track_positions[track_id]
            
            # Check for crossings with previous position
            if len(positions) > 0:
                prev_frame, prev_x, prev_y = positions[-1]
                
                for line in self.counting_lines:
                    # Skip if already counted for this line
                    if (track_id, line['name']) in self.crossed_tracks:
                        continue
                    
                    direction = self._check_line_crossing(
                        (prev_x, prev_y), (cx, cy), line
                    )
                    
                    if direction:
                        # Record crossing
                        key = (line['name'], direction, class_id)
                        self.line_crossings[key] = self.line_crossings.get(key, 0) + 1
                        self.crossed_tracks.add((track_id, line['name']))
                        
                        # Update display
                        self._update_counts_display()
            
            # Add current position
            positions.append((frame_num, cx, cy))
            
            # Keep only last 5 positions
            if len(positions) > 5:
                positions.pop(0)
    
    def _update_counts_display(self):
        """Update the crossing counts display for directional flow"""
        # Clear existing
        for widget in self.counts_frame.winfo_children():
            widget.destroy()
        
        if not self.line_crossings:
            msg = "No directional flows detected\n\nDraw at least 2 lines, then\ncounts appear automatically"
            ctk.CTkLabel(self.counts_frame, text=msg, text_color="#666666").pack(pady=20)
            return
        
        class_names = self.class_names
        
        # Group by direction (entry_line → exit_line)
        direction_data = {}  # {direction: {class_id: count}}
        for (entry_line, exit_line, class_id), count in self.line_crossings.items():
            direction = f"{entry_line}→{exit_line}"
            if direction not in direction_data:
                direction_data[direction] = {}
            direction_data[direction][class_id] = direction_data[direction].get(class_id, 0) + count
        
        # Header with Show All button
        header_row = ctk.CTkFrame(self.counts_frame, fg_color="transparent")
        header_row.pack(fill="x", padx=5, pady=(5, 5))
        
        ctk.CTkLabel(header_row, text="📊 Flow Counts",
                    font=ctk.CTkFont(size=15, weight="bold")).pack(side="left")
        
        ctk.CTkButton(header_row, text="Show All", width=70, height=25,
                     font=ctk.CTkFont(size=11),
                     fg_color="#374151", hover_color="#4b5563",
                     command=self._clear_direction_filter).pack(side="right")
        
        # Get line colors for display
        line_colors = {line['name']: line['color'] for line in self.counting_lines}
        
        # Display each direction as clickable frame
        for direction in sorted(direction_data.keys()):
            # Highlight if selected
            is_selected = self.selected_direction == direction and not self.selected_is_enhanced
            bg_color = "#3b5998" if is_selected else "#2a2a2a"
            
            # Use a frame with click binding instead of button
            dir_frame = ctk.CTkFrame(self.counts_frame, fg_color=bg_color, corner_radius=8)
            dir_frame.pack(fill="x", pady=2, padx=5)
            dir_frame.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=False))
            
            # Direction label row
            entry_name, exit_name = direction.split("→")
            entry_color = line_colors.get(entry_name, "#ffffff")
            exit_color = line_colors.get(exit_name, "#ffffff")
            
            label_row = ctk.CTkFrame(dir_frame, fg_color="transparent")
            label_row.pack(fill="x", padx=10, pady=5)
            label_row.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=False))
            
            lbl1 = ctk.CTkLabel(label_row, text=entry_name, text_color=entry_color,
                        font=ctk.CTkFont(size=14, weight="bold"))
            lbl1.pack(side="left")
            lbl1.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=False))
            
            lbl2 = ctk.CTkLabel(label_row, text=" → ", font=ctk.CTkFont(size=14))
            lbl2.pack(side="left")
            lbl2.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=False))
            
            lbl3 = ctk.CTkLabel(label_row, text=exit_name, text_color=exit_color,
                        font=ctk.CTkFont(size=14, weight="bold"))
            lbl3.pack(side="left")
            lbl3.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=False))
            
            # Total count
            total = sum(direction_data[direction].values())
            total_lbl = ctk.CTkLabel(label_row, text=f"{total}",
                        font=ctk.CTkFont(size=14, weight="bold"))
            total_lbl.pack(side="right")
            total_lbl.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=False))
            
            # Class breakdown
            class_text = " · ".join([f"{class_names.get(cid, '?')}:{cnt}" 
                                     for cid, cnt in direction_data[direction].items() if cnt > 0])
            if class_text:
                class_lbl = ctk.CTkLabel(dir_frame, text=class_text,
                            font=ctk.CTkFont(size=10), text_color="#888888")
                class_lbl.pack(anchor="w", padx=10, pady=(0, 5))
                class_lbl.bind("<Button-1>", lambda e, d=direction: self._select_direction(d, is_enhanced=False))
        
        # Grand total
        grand_total = sum(self.line_crossings.values())
        total_label = ctk.CTkLabel(
            self.counts_frame, 
            text=f"━━━ Grand Total: {grand_total} ━━━",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#10b981"
        )
        total_label.pack(pady=10)
    
    def _draw_counting_lines(self, frame: np.ndarray):
        """Draw counting lines on frame"""
        for line in self.counting_lines:
            color_hex = line['color'].lstrip('#')
            r, g, b = tuple(int(color_hex[i:i+2], 16) for i in (0, 2, 4))
            color_bgr = (b, g, r)
            
            p1 = line['p1']
            p2 = line['p2']
            
            # Draw thick line
            cv2.line(frame, p1, p2, color_bgr, 3, cv2.LINE_AA)
            
            # Draw endpoints
            cv2.circle(frame, p1, 8, color_bgr, -1, cv2.LINE_AA)
            cv2.circle(frame, p2, 8, color_bgr, -1, cv2.LINE_AA)
            
            # Draw line name at midpoint
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            
            cv2.putText(frame, f"Line {line['name']}", (mid_x - 30, mid_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_bgr, 2, cv2.LINE_AA)
        
        # Draw temp line if drawing
        if self.temp_line_start:
            cv2.circle(frame, self.temp_line_start, 10, (0, 255, 255), -1, cv2.LINE_AA)
    
    # ========== Analytics Methods ==========
    
    def _update_analytics_chart(self):
        """Update the analytics chart based on selected type"""
        if not self.loader.tracking_data:
            # Show message on video canvas
            self.video_canvas.delete("all")
            self.canvas_image_id = None
            self.video_canvas.create_text(
                400, 300,
                text="📊 Analytics Dashboard\n\nLoad tracking data to view charts",
                font=("Arial", 16),
                fill="#666666",
                tags="placeholder"
            )
            return
        
        chart_type = self.chart_var.get()
        
        # Clear video canvas first
        self.video_canvas.delete("all")
        self.canvas_image_id = None
        
        # Clear previous matplotlib canvas
        if self.analytics_canvas:
            self.analytics_canvas.get_tk_widget().destroy()
            self.analytics_canvas = None
        
        # Create matplotlib figure
        fig = Figure(figsize=(12, 7.5), dpi=100)
        fig.patch.set_facecolor('#1e1e1e')
        
        if chart_type == "time_series":
            self._plot_time_series(fig)
        elif chart_type == "pie_chart":
            self._plot_vehicle_distribution(fig)
        elif chart_type == "bar_chart":
            self._plot_direction_flow(fig)
        elif chart_type == "speed_hist":
            self._plot_speed_distribution(fig)
        elif chart_type == "cumulative":
            self._plot_cumulative_count(fig)
        elif chart_type == "lane_comparison":
            self._plot_lane_comparison(fig)
        
        # Embed in tkinter
        self.analytics_canvas = FigureCanvasTkAgg(fig, master=self.video_frame)
        self.analytics_canvas.draw()
        canvas_widget = self.analytics_canvas.get_tk_widget()
        canvas_widget.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
    
    def _plot_time_series(self, fig):
        """Plot vehicles detected over time"""
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0f0f0f')
        
        # Aggregate by time intervals (e.g., every 10 seconds)
        time_bins = defaultdict(int)
        class_time_bins = defaultdict(lambda: defaultdict(int))
        
        for frame_data in self.loader.tracking_data.get('frames', []):
            frame_num = frame_data.get('index', 0)
            time_sec = frame_num / self.loader.fps if self.loader.fps else 0
            time_bin = int(time_sec / 10) * 10  # 10-second bins
            
            for track in frame_data.get('tracks', []):
                track_id = track['id']
                class_id = track.get('cls', 2)
                time_bins[time_bin] += 1
                class_time_bins[time_bin][class_id] += 1
        
        if time_bins:
            times = sorted(time_bins.keys())
            counts = [time_bins[t] for t in times]
            
            ax.plot(times, counts, color='#3b82f6', linewidth=2, marker='o', markersize=4)
            ax.fill_between(times, counts, alpha=0.3, color='#3b82f6')
            
            ax.set_xlabel('Time (seconds)', color='white', fontsize=12)
            ax.set_ylabel('Vehicle Count', color='white', fontsize=12)
            ax.set_title('Traffic Volume Over Time', color='white', fontsize=14, fontweight='bold')
            ax.tick_params(colors='white')
            ax.grid(True, alpha=0.2, color='white')
            
            for spine in ax.spines.values():
                spine.set_color('white')
    
    def _plot_vehicle_distribution(self, fig):
        """Plot pie chart of vehicle types"""
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0f0f0f')
        
        class_names = self.class_names
        class_counts = Counter()
        
        trajectories = self.loader.get_all_trajectories()
        for track_id, points in trajectories.items():
            if points:
                class_id = points[0][3]
                class_counts[class_id] += 1
        
        if class_counts:
            labels = [class_names.get(cls, f'Class {cls}') for cls in class_counts.keys()]
            sizes = list(class_counts.values())
            colors = ['#3b82f6', '#f59e0b', '#10b981', '#ef4444']
            
            wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%',
                                               colors=colors, startangle=90,
                                               textprops={'color': 'white', 'fontsize': 11})
            
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
            
            ax.set_title('Vehicle Type Distribution', color='white', fontsize=14, fontweight='bold', pad=20)
    
    def _plot_direction_flow(self, fig):
        """Plot bar chart of directional flows with lane information"""
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0f0f0f')
        
        has_counting = bool(self.line_crossings)
        has_lanes = bool(self.lane_manager.prototypes)
        
        if not has_counting and not has_lanes:
            ax.text(0.5, 0.5, 'No counting or lane data available\nDraw lines in Counting tab or load lanes',
                   ha='center', va='center', color='#888888', fontsize=14,
                   transform=ax.transAxes)
            return
        
        if has_counting:
            # Group by direction
            direction_counts = defaultdict(int)
            for (entry, exit, cls), count in self.line_crossings.items():
                direction = f"{entry}→{exit}"
                direction_counts[direction] += count
            
            directions = list(direction_counts.keys())
            counts = list(direction_counts.values())
            
            # If we have lanes, show combined view
            if has_lanes:
                # Create grouped bar chart
                x = np.arange(len(directions))
                width = 0.35
                
                # Get lane counts per direction (approximate based on spatial distribution)
                lane_direction_counts = self._get_lane_direction_distribution()
                
                bars1 = ax.bar(x - width/2, counts, width, label='Line Crossings',
                             color='#3b82f6', alpha=0.8, edgecolor='white', linewidth=1.5)
                
                if lane_direction_counts:
                    lane_counts_ordered = [lane_direction_counts.get(d, 0) for d in directions]
                    bars2 = ax.bar(x + width/2, lane_counts_ordered, width, label='Lane-based',
                                 color='#f59e0b', alpha=0.8, edgecolor='white', linewidth=1.5)
                    
                    for bar in bars2:
                        height = bar.get_height()
                        if height > 0:
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{int(height)}', ha='center', va='bottom',
                                   color='white', fontsize=9, fontweight='bold')
                
                ax.set_xticks(x)
                ax.set_xticklabels(directions)
                ax.legend(facecolor='#1e1e1e', edgecolor='white', labelcolor='white')
            else:
                # Simple bar chart
                x = np.arange(len(directions))
                bars1 = ax.bar(x, counts, color='#3b82f6', alpha=0.8, edgecolor='white', linewidth=1.5)
                ax.set_xticks(x)
                ax.set_xticklabels(directions)
            
            # Add value labels on bars
            for bar in bars1:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}', ha='center', va='bottom',
                       color='white', fontweight='bold')
        
        elif has_lanes:
            # Show only lane distribution
            lane_names = [self.lane_manager.get_lane_name(i) for i in range(len(self.lane_manager.prototypes))]
            lane_counts = [self.lane_manager.get_lane_count(i) for i in range(len(self.lane_manager.prototypes))]
            
            bars = ax.bar(lane_names, lane_counts, color='#f59e0b', alpha=0.8, edgecolor='white', linewidth=1.5)
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}', ha='center', va='bottom',
                       color='white', fontweight='bold')
        
        ax.set_xlabel('Direction / Lane', color='white', fontsize=12)
        ax.set_ylabel('Vehicle Count', color='white', fontsize=12)
        ax.set_title('Directional Flow & Lane Analysis', color='white', fontsize=14, fontweight='bold')
        ax.tick_params(colors='white')
        ax.grid(True, alpha=0.2, axis='y', color='white')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        for spine in ax.spines.values():
            spine.set_color('white')
    
    def _plot_speed_distribution(self, fig):
        """Plot speed distribution histogram"""
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0f0f0f')
        
        # Calculate speeds from trajectories
        speeds = []
        trajectories = self.loader.get_all_trajectories()
        
        for track_id, points in trajectories.items():
            if len(points) > 1:
                for i in range(len(points) - 1):
                    p1 = points[i]
                    p2 = points[i + 1]
                    dx = p2[1] - p1[1]
                    dy = p2[2] - p1[2]
                    distance = np.sqrt(dx**2 + dy**2)
                    frame_diff = p2[0] - p1[0]
                    if frame_diff > 0:
                        speed = distance / frame_diff  # pixels per frame
                        speeds.append(speed)
        
        if speeds:
            ax.hist(speeds, bins=30, color='#10b981', alpha=0.7, edgecolor='white')
            ax.axvline(np.mean(speeds), color='#ef4444', linestyle='--', linewidth=2, label=f'Mean: {np.mean(speeds):.1f}')
            
            ax.set_xlabel('Speed (pixels/frame)', color='white', fontsize=12)
            ax.set_ylabel('Frequency', color='white', fontsize=12)
            ax.set_title('Vehicle Speed Distribution', color='white', fontsize=14, fontweight='bold')
            ax.tick_params(colors='white')
            ax.legend(facecolor='#1e1e1e', edgecolor='white', labelcolor='white')
            ax.grid(True, alpha=0.2, color='white')
            
            for spine in ax.spines.values():
                spine.set_color('white')
        else:
            ax.text(0.5, 0.5, 'No speed data available', ha='center', va='center',
                   color='#888888', fontsize=14, transform=ax.transAxes)
    
    def _plot_cumulative_count(self, fig):
        """Plot cumulative vehicle count over time"""
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0f0f0f')
        
        trajectories = self.loader.get_all_trajectories()
        all_start_times = []
        
        for track_id, points in trajectories.items():
            if points:
                start_frame = points[0][0]
                start_time = start_frame / self.loader.fps if self.loader.fps else start_frame
                all_start_times.append(start_time)
        
        if all_start_times:
            all_start_times.sort()
            cumulative = list(range(1, len(all_start_times) + 1))
            
            ax.plot(all_start_times, cumulative, color='#8b5cf6', linewidth=2)
            ax.fill_between(all_start_times, cumulative, alpha=0.3, color='#8b5cf6')
            
            ax.set_xlabel('Time (seconds)', color='white', fontsize=12)
            ax.set_ylabel('Cumulative Vehicle Count', color='white', fontsize=12)
            ax.set_title('Cumulative Traffic Count', color='white', fontsize=14, fontweight='bold')
            ax.tick_params(colors='white')
            ax.grid(True, alpha=0.2, color='white')
            
            for spine in ax.spines.values():
                spine.set_color('white')
    
    def _plot_lane_comparison(self, fig):
        """Plot lane comparison bar chart"""
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0f0f0f')
        
        if not self.lane_manager.prototypes:
            ax.text(0.5, 0.5, 'No lane data available\nLoad lanes first',
                   ha='center', va='center', color='#888888', fontsize=14,
                   transform=ax.transAxes)
            return
        
        lane_names = [self.lane_manager.get_lane_name(i) for i in range(len(self.lane_manager.prototypes))]
        lane_counts = [self.lane_manager.get_lane_count(i) for i in range(len(self.lane_manager.prototypes))]
        
        bars = ax.bar(lane_names, lane_counts, color='#f59e0b', alpha=0.8, edgecolor='white', linewidth=1.5)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', color='white', fontweight='bold')
        
        ax.set_xlabel('Lane', color='white', fontsize=12)
        ax.set_ylabel('Vehicle Count', color='white', fontsize=12)
        ax.set_title('Lane Traffic Comparison', color='white', fontsize=14, fontweight='bold')
        ax.tick_params(colors='white')
        ax.grid(True, alpha=0.2, axis='y', color='white')
        
        for spine in ax.spines.values():
            spine.set_color('white')
    
    def _export_analytics_chart(self):
        """Export current analytics chart as image"""
        if not self.analytics_canvas:
            self._show_message("Info", "Generate a chart first")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf")],
            initialfile=f"Analytics_{self.chart_var.get()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        )
        
        if file_path:
            self.analytics_canvas.figure.savefig(file_path, dpi=150, bbox_inches='tight', facecolor='#1e1e1e')
            self._show_message("Success", f"Chart exported to:\n{file_path}")
    
    # ========== Heatmap Methods ==========
    
    def _generate_heatmap(self):
        """Generate traffic heatmap"""
        if not self.loader.tracking_data or not self.loader.video_cap:
            self._show_message("Info", "Load video and tracking data first")
            return
        
        print(f"Generating heatmap...")
        heatmap_type = self.heatmap_type_var.get()
        
        # Create empty heatmap
        h, w = self.loader.height, self.loader.width
        print(f"Heatmap dimensions: {w}x{h}")
        self.heatmap_data = np.zeros((h, w), dtype=np.float32)
        
        trajectories = self.loader.get_all_trajectories()
        print(f"Processing {len(trajectories)} trajectories for heatmap type: {heatmap_type}")
        
        if heatmap_type == "density":
            # Density: count how many times each pixel was visited
            point_count = 0
            for track_id, points in trajectories.items():
                for point in points:
                    x, y = int(point[1]), int(point[2])
                    if 0 <= x < w and 0 <= y < h:
                        self.heatmap_data[y, x] += 1
                        point_count += 1
            print(f"Density heatmap: {point_count} points processed")
        
        elif heatmap_type == "speed":
            # Speed: average speed at each location
            speed_counts = np.zeros((h, w), dtype=np.float32)
            for track_id, points in trajectories.items():
                for i in range(len(points) - 1):
                    p1, p2 = points[i], points[i+1]
                    dx = p2[1] - p1[1]
                    dy = p2[2] - p1[2]
                    speed = np.sqrt(dx**2 + dy**2) / max(1, p2[0] - p1[0])
                    x, y = int(p1[1]), int(p1[2])
                    if 0 <= x < w and 0 <= y < h:
                        self.heatmap_data[y, x] += speed
                        speed_counts[y, x] += 1
            
            # Average
            mask = speed_counts > 0
            self.heatmap_data[mask] /= speed_counts[mask]
            print(f"Speed heatmap: {mask.sum()} pixels with speed data")
        
        elif heatmap_type == "dwell":
            # Dwell time: how long vehicles stay in each area
            for track_id, points in trajectories.items():
                for point in points:
                    x, y = int(point[1]), int(point[2])
                    if 0 <= x < w and 0 <= y < h:
                        self.heatmap_data[y, x] += 1  # Each frame adds to dwell time
            print(f"Dwell heatmap generated")
        
        elif heatmap_type == "coverage":
            # Coverage: binary mask of visited areas
            for track_id, points in trajectories.items():
                for point in points:
                    x, y = int(point[1]), int(point[2])
                    if 0 <= x < w and 0 <= y < h:
                        self.heatmap_data[y, x] = 1
            coverage_pct = (self.heatmap_data.sum() / (h * w)) * 100
            print(f"Coverage heatmap: {coverage_pct:.2f}% area covered")
        
        # Apply Gaussian blur
        blur_radius = int(self.heatmap_blur.get())
        if blur_radius > 0:
            self.heatmap_data = gaussian_filter(self.heatmap_data, sigma=blur_radius)
            print(f"Applied Gaussian blur with radius {blur_radius}")
        
        # Normalize
        max_val = self.heatmap_data.max()
        print(f"Heatmap max value before normalization: {max_val}")
        if max_val > 0:
            self.heatmap_data = self.heatmap_data / max_val
            print(f"Heatmap normalized successfully")
        else:
            print("WARNING: Heatmap has no data (all zeros)")
            self._show_message("Warning", "Heatmap generated but contains no data.\nCheck if trajectories cover the video area.")
        
        print(f"Heatmap generation complete. Rendering...")
        self._render_frame()
        self._show_message("Success", f"{heatmap_type.capitalize()} heatmap generated!")
    
    def _update_heatmap(self):
        """Update heatmap display on video"""
        if self.heatmap_data is None:
            print("No heatmap data to update")
            return
        
        print("Updating heatmap display...")
        self._render_frame()
    
    def _export_heatmap(self):
        """Export heatmap as image"""
        if self.heatmap_data is None:
            self._show_message("Info", "Generate a heatmap first")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg")],
            initialfile=f"Heatmap_{self.heatmap_type_var.get()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        )
        
        if file_path:
            # Create heatmap overlay on current frame
            frame_num = int(self.frame_slider.get())
            frame = self.renderer.render_frame(frame_num)
            
            if frame is not None:
                # Apply colormap
                heatmap_colored = cv2.applyColorMap(
                    (self.heatmap_data * 255).astype(np.uint8),
                    cv2.COLORMAP_JET
                )
                
                # Blend
                intensity = self.heatmap_intensity.get()
                result = cv2.addWeighted(frame, 1 - intensity, heatmap_colored, intensity, 0)
                
                cv2.imwrite(file_path, result)
                self._show_message("Success", f"Heatmap exported to:\n{file_path}")
    
    def _get_lane_direction_distribution(self):
        """Get approximate direction distribution based on lane assignments"""
        if not self.lane_manager.prototypes or not self.counting_lines:
            return {}
        
        # This is a simplified approach - count trajectories per lane
        # and map to directions based on spatial relationships
        direction_counts = defaultdict(int)
        
        # For each trajectory assigned to a lane, try to infer direction
        trajectories = self.loader.get_all_trajectories()
        
        for track_id, points in trajectories.items():
            if track_id in self.lane_manager.assignments and len(points) >= 2:
                # Get entry and exit regions
                start_point = (points[0][1], points[0][2])
                end_point = (points[-1][1], points[-1][2])
                
                # Find closest lines to start and end
                start_line = self._find_closest_line(start_point)
                end_line = self._find_closest_line(end_point)
                
                if start_line and end_line and start_line != end_line:
                    direction = f"{start_line}→{end_line}"
                    direction_counts[direction] += 1
        
        return direction_counts
    
    def _find_closest_line(self, point):
        """Find the closest counting line to a point"""
        if not self.counting_lines:
            return None
        
        min_dist = float('inf')
        closest_line = None
        
        for line in self.counting_lines:
            # Distance to line midpoint
            mid_x = (line['p1'][0] + line['p2'][0]) / 2
            mid_y = (line['p1'][1] + line['p2'][1]) / 2
            dist = np.sqrt((point[0] - mid_x)**2 + (point[1] - mid_y)**2)
            
            if dist < min_dist:
                min_dist = dist
                closest_line = line['name']
        
        return closest_line
    
    # ========== Statistics Methods ==========
    
    def _calculate_statistics(self):
        """Calculate and display detailed statistics"""
        if not self.loader.tracking_data:
            self.stats_display.delete('1.0', 'end')
            self.stats_display.insert('1.0', "No tracking data loaded.\nLoad tracking data first.")
            return
        
        stats_text = []
        stats_text.append("=" * 50)
        stats_text.append("DETAILED TRAFFIC STATISTICS REPORT")
        stats_text.append("=" * 50)
        stats_text.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        stats_text.append("")
        
        # Video Information
        stats_text.append("--- VIDEO INFORMATION ---")
        if self.loader.video_path:
            stats_text.append(f"File: {Path(self.loader.video_path).name}")
            stats_text.append(f"Resolution: {self.loader.width} x {self.loader.height}")
            stats_text.append(f"Frame Rate: {self.loader.fps:.2f} fps")
            stats_text.append(f"Total Frames: {self.loader.total_frames}")
            duration_sec = self.loader.total_frames / self.loader.fps
            stats_text.append(f"Duration: {int(duration_sec//60)}m {int(duration_sec%60)}s")
        stats_text.append("")
        
        # Trajectory Statistics
        trajectories = self.loader.get_all_trajectories()
        stats_text.append("--- TRAJECTORY STATISTICS ---")
        stats_text.append(f"Total Unique Vehicles: {len(trajectories)}")
        
        # Vehicle class distribution
        class_names = self.class_names
        class_counts = Counter()
        for track_id, points in trajectories.items():
            if points:
                class_counts[points[0][3]] += 1
        
        stats_text.append("\nVehicle Type Distribution:")
        for cls_id in sorted(class_counts.keys()):
            pct = (class_counts[cls_id] / len(trajectories) * 100) if trajectories else 0
            stats_text.append(f"  {class_names.get(cls_id, f'Class {cls_id}')}: {class_counts[cls_id]} ({pct:.1f}%)")
        
        # Trajectory length statistics
        lengths = [len(points) for points in trajectories.values()]
        if lengths:
            stats_text.append("\nTrajectory Length (frames):")
            stats_text.append(f"  Average: {np.mean(lengths):.1f}")
            stats_text.append(f"  Median: {np.median(lengths):.1f}")
            stats_text.append(f"  Min: {min(lengths)}")
            stats_text.append(f"  Max: {max(lengths)}")
            stats_text.append(f"  Std Dev: {np.std(lengths):.1f}")
        stats_text.append("")
        
        # Speed Statistics
        stats_text.append("--- SPEED ANALYSIS ---")
        all_speeds = []
        for track_id, points in trajectories.items():
            if len(points) > 1:
                for i in range(len(points) - 1):
                    p1, p2 = points[i], points[i+1]
                    dx = p2[1] - p1[1]
                    dy = p2[2] - p1[2]
                    distance = np.sqrt(dx**2 + dy**2)
                    frame_diff = p2[0] - p1[0]
                    if frame_diff > 0:
                        all_speeds.append(distance / frame_diff)
        
        if all_speeds:
            stats_text.append(f"Samples Analyzed: {len(all_speeds)}")
            stats_text.append(f"Average Speed: {np.mean(all_speeds):.2f} px/frame")
            stats_text.append(f"Median Speed: {np.median(all_speeds):.2f} px/frame")
            stats_text.append(f"Max Speed: {max(all_speeds):.2f} px/frame")
            stats_text.append(f"Min Speed: {min(all_speeds):.2f} px/frame")
            stats_text.append(f"Std Dev: {np.std(all_speeds):.2f} px/frame")
        stats_text.append("")
        
        # Counting Statistics
        if self.line_crossings:
            stats_text.append("--- COUNTING STATISTICS ---")
            total_crossings = sum(self.line_crossings.values())
            stats_text.append(f"Total Directional Crossings: {total_crossings}")
            stats_text.append(f"Unique Directions: {len(set((k[0], k[1]) for k in self.line_crossings.keys()))}")
            
            # Per direction
            direction_totals = defaultdict(int)
            for (entry, exit, cls), count in self.line_crossings.items():
                direction_totals[f"{entry}→{exit}"] += count
            
            stats_text.append("\nBy Direction:")
            for direction, count in sorted(direction_totals.items(), key=lambda x: x[1], reverse=True):
                pct = (count / total_crossings * 100) if total_crossings else 0
                stats_text.append(f"  {direction}: {count} ({pct:.1f}%)")
            
            # Enhanced counts
            if self.inferred_crossings:
                total_inferred = sum(self.inferred_crossings.values())
                stats_text.append(f"\nEnhanced (Inferred) Crossings: {total_inferred}")
                stats_text.append(f"Enhancement Rate: {(total_inferred/total_crossings*100):.1f}%")
                stats_text.append(f"Grand Total: {total_crossings + total_inferred}")
            stats_text.append("")
        
        # Lane Statistics
        if self.lane_manager.prototypes:
            stats_text.append("--- LANE STATISTICS ---")
            stats_text.append(f"Total Lanes Defined: {len(self.lane_manager.prototypes)}")
            stats_text.append(f"Total Assigned Vehicles: {sum(self.lane_manager.lane_counts.values())}")
            stats_text.append("\nBy Lane:")
            for i in range(len(self.lane_manager.prototypes)):
                name = self.lane_manager.get_lane_name(i)
                count = self.lane_manager.get_lane_count(i)
                pct = (count / sum(self.lane_manager.lane_counts.values()) * 100) if sum(self.lane_manager.lane_counts.values()) else 0
                stats_text.append(f"  {name}: {count} vehicles ({pct:.1f}%)")
            stats_text.append("")
        
        # Traffic Flow Metrics
        stats_text.append("--- TRAFFIC FLOW METRICS ---")
        if self.loader.fps and trajectories:
            duration_hours = (self.loader.total_frames / self.loader.fps) / 3600
            vph = len(trajectories) / duration_hours if duration_hours > 0 else 0
            stats_text.append(f"Vehicles per Hour: {vph:.1f}")
            stats_text.append(f"Average Occupancy: {len(trajectories) / self.loader.total_frames * 100:.2f}%")
        
        stats_text.append("")
        stats_text.append("=" * 50)
        stats_text.append("END OF REPORT")
        stats_text.append("=" * 50)
        
        # Display results
        self.stats_display.delete('1.0', 'end')
        self.stats_display.insert('1.0', '\n'.join(stats_text))
    
    def _export_statistics_report(self):
        """Export statistics as text file"""
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")],
            initialfile=f"Traffic_Statistics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )
        
        if file_path:
            content = self.stats_display.get('1.0', 'end')
            with open(file_path, 'w') as f:
                f.write(content)
            self._show_message("Success", f"Statistics exported to:\n{file_path}")

    # ------------------------------------------------------------------
    # Build prebuilt_data for count_analysis — mirrors webapp's
    # analysis_engine.export_for_count_analysis() so delivery numbers
    # are identical to what the webapp produces.
    # ------------------------------------------------------------------
    def _build_prebuilt_data(self):
        """Build a prebuilt_data dict from in-memory state.

        Format expected by count_analysis.run_analysis(prebuilt_data=...):
          trajectories: {tid: [(frame_num, ts_str, cx, cy, cls_id, conf), ...]}
          lane_map:     {tid: lane_name_str}
          lane_names:   {lane_idx: name_str}
          metadata:     dict with process_from, process_to, fps, width, height …
        """
        from datetime import datetime as _dt, timedelta as _td

        meta = self.loader.tracking_data.get('metadata', {}) if self.loader.tracking_data else {}
        fps = self.loader.fps or meta.get('fps', 10.0) or 10.0
        start_frame = meta.get('process_start_frame', 0) or 0
        pf_str = meta.get('process_from', '2026-02-07 00:00:00')
        try:
            base_dt = _dt.strptime(pf_str, "%Y-%m-%d %H:%M:%S")
        except Exception:
            base_dt = _dt(2026, 2, 7, 0, 0, 0)

        # Build frame_num → timestamp map from raw frame data (same as webapp)
        frame_ts = {}
        if isinstance(self.loader.tracking_data, dict):
            if self.loader._frame_index:
                for fn, fd in self.loader._frame_index.items():
                    ts = fd.get('timestamp', '')
                    if ts:
                        frame_ts[fn] = ts
            else:
                for fd in self.loader.tracking_data.get('frames', []):
                    fn = fd.get('frame_num')
                    ts = fd.get('timestamp', '')
                    if fn is not None and ts:
                        frame_ts[fn] = ts

        # ── Build trajectories from raw frame data ──
        # We re-read frames directly (not via get_all_trajectories) so we can
        # include per-detection class_id (for majority-vote), confidence, and
        # use center-of-bbox (matching webapp/count_analysis convention).
        trajectories = {}
        if self.loader._frame_index:
            frame_iter = self.loader._frame_index.items()
        else:
            frames_list = self.loader.tracking_data.get('frames', [])
            frame_iter = ((fd.get('frame_num', i), fd) for i, fd in enumerate(frames_list))

        for fn, frame_data in frame_iter:
            if isinstance(fn, int) and isinstance(frame_data, int):
                # Shouldn't happen, but guard
                continue
            # Accept both (fn, frame_data) tuples from frame_index and generated
            if not isinstance(frame_data, dict):
                continue
            for track in frame_data.get('tracks', []):
                tid = track['id']
                cls_id = track.get('cls', track.get('class_id', 2))
                conf = track.get('conf', 0.5)
                bbox = track.get('bbox', [])
                if len(bbox) < 4:
                    continue
                # Center of bbox — matches webapp / count_analysis convention
                cx = (bbox[0] + bbox[2]) / 2.0
                cy = (bbox[1] + bbox[3]) / 2.0
                # Timestamp from frame data or synthesise from fps
                ts = frame_ts.get(fn, '')
                if not ts:
                    elapsed = (fn - start_frame) / fps
                    synth = base_dt + _td(seconds=elapsed)
                    ts = synth.strftime("%H:%M:%S.") + f"{synth.microsecond // 1000:03d}"
                if tid not in trajectories:
                    trajectories[tid] = []
                trajectories[tid].append((fn, ts, cx, cy, cls_id, conf))

        # ── Lane map ──
        lane_names = dict(self.lane_manager.lane_names)
        lane_map = {}
        for tid, lane_idx in self.lane_manager.assignments.items():
            lane_name = lane_names.get(lane_idx, f"Lane {lane_idx}")
            lane_map[tid] = lane_name

        # ── Metadata ──
        out_meta = dict(meta)
        if 'fps' not in out_meta:
            out_meta['fps'] = fps
        if 'width' not in out_meta:
            out_meta['width'] = int(self.loader.video_cap.get(3)) if self.loader.video_cap else 640
        if 'height' not in out_meta:
            out_meta['height'] = int(self.loader.video_cap.get(4)) if self.loader.video_cap else 480

        print(f"[Visualizer] Built prebuilt_data: {len(trajectories)} trajectories, "
              f"{len(lane_map)} lane-assigned")

        return {
            'trajectories': trajectories,
            'lane_map': lane_map,
            'lane_names': lane_names,
            'metadata': out_meta,
        }

    def _generate_full_report(self):
        """Run count_analysis.run_analysis() using in-memory prebuilt data so output
        matches the webapp exactly (same lane assignments, majority-class vote,
        time binning, peak-hour/PHF calculation, Excel/PDF/PNG formats)."""
        if not self.loader.tracking_data:
            self._show_message("Info", "Load tracking data first.")
            return
        if not self.current_pkl_path:
            self._show_message("Info", "No PKL path recorded — reload the video.")
            return

        video_path = self.loader.video_path  # may be None

        # ── Build prebuilt_data from in-memory state (same as webapp) ──
        prebuilt_data = self._build_prebuilt_data()
        if not prebuilt_data or not prebuilt_data.get('trajectories'):
            self._show_message("Error", "No trajectory data available. Load tracking data first.")
            return

        # ── Resolve chunks_dir (still needed for user_lanes.pkl lookup) ──
        import glob as _glob

        def _is_chunks_dir(d):
            """Check if dir contains chunk PKLs or merged tracking data."""
            pkls = _glob.glob(os.path.join(d, "*_chunk_*_*.pkl"))
            pkls = [p for p in pkls if "_tracking_progress" not in p
                    and "_region" not in p and "_user_lanes" not in p]
            if pkls:
                return True
            merged = _glob.glob(os.path.join(d, "*_merged_tracking_data*.pkl"))
            merged = [p for p in merged if "_tracking_progress" not in p]
            return len(merged) > 0

        pkl_dir = os.path.dirname(self.current_pkl_path)
        chunks_dir = pkl_dir  # default fallback

        if _is_chunks_dir(pkl_dir):
            chunks_dir = pkl_dir
        else:
            for item in sorted(os.listdir(pkl_dir)):
                full = os.path.join(pkl_dir, item)
                if os.path.isdir(full) and item.endswith("_chunks") and _is_chunks_dir(full):
                    chunks_dir = full
                    break

        if chunks_dir == pkl_dir and video_path:
            try:
                import sys as _sys2
                _root2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                if _root2 not in _sys2.path:
                    _sys2.path.insert(0, _root2)
                import count_analysis as _ca_probe
                chunks_dir = _ca_probe.find_chunks_dir(video_path)
            except Exception:
                pass

        # Ask for output directory
        output_dir = filedialog.askdirectory(
            title="Select output folder for report",
            initialdir=chunks_dir
        )
        if not output_dir:
            return

        # Build progress popup
        prog_win = ctk.CTkToplevel(self)
        prog_win.title("Generating Report…")
        prog_win.geometry("420x160")
        prog_win.resizable(False, False)
        prog_win.grab_set()

        ctk.CTkLabel(prog_win, text="Generating full traffic report…",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(pady=(20, 8))
        status_lbl = ctk.CTkLabel(prog_win, text="Starting…",
                                  font=ctk.CTkFont(size=11), text_color="#aaaaaa")
        status_lbl.pack(pady=2)
        prog_bar = ctk.CTkProgressBar(prog_win, width=370)
        prog_bar.pack(padx=25, pady=12)
        prog_bar.set(0)
        prog_bar.start()  # indeterminate spin

        def _close_popup():
            """Withdraw first so CTK after-callbacks don't fire on a destroyed window."""
            try:
                prog_bar.stop()
                prog_win.grab_release()
                prog_win.withdraw()
                prog_win.after(400, prog_win.destroy)
            except Exception:
                pass

        def _update_status(msg):
            try:
                status_lbl.configure(text=msg)
                prog_win.update_idletasks()
            except Exception:
                pass

        def _run():
            try:
                import sys as _sys
                _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                if _root not in _sys.path:
                    _sys.path.insert(0, _root)
                import count_analysis as _ca

                _update_status("Building report from in-memory data…")
                # Pass custom class names if the loader resolved them
                _class_names = dict(self.loader.class_map) if self.loader.class_map else None
                result = _ca.run_analysis(
                    chunks_dir=chunks_dir,
                    video_path=video_path,
                    output_dir=output_dir,
                    generate_heatmaps=True,
                    classes=None,
                    formats=["excel", "pdf", "png"],
                    site_name=None,
                    class_names=_class_names,
                    prebuilt_data=prebuilt_data,
                )
                _update_status("Done!")
                self.after(0, lambda r=result: _on_done(r))
            except Exception as exc:
                import traceback
                err = traceback.format_exc()
                self.after(0, lambda e=str(exc), t=err: _on_error(e, t))

        def _on_done(result):
            _close_popup()
            od = result.get("output_dir", output_dir)
            msg = (
                f"Report complete!\n\n"
                f"Total vehicles: {result.get('total_vehicles', '?'):,}\n"
                f"Peak hour: {result.get('peak_hour', {}).get('Peak Start', '?')} – "
                f"{result.get('peak_hour', {}).get('Peak End', '?')}\n"
                f"Lanes: {result.get('lane_count', '?')}\n\n"
                f"Output saved to:\n{od}"
            )
            self._show_message("Report Complete", msg)
            try:
                os.startfile(od)
            except Exception:
                pass

        def _on_error(exc_str, tb):
            _close_popup()
            self._show_message("Error", f"Report generation failed:\n{exc_str}\n\nSee console for traceback.")
            print(tb)

        import threading as _threading
        _threading.Thread(target=_run, daemon=True).start()




    
    def _export_comprehensive_pdf(self):
        """Export all charts and statistics to a comprehensive PDF report"""
        if not self.loader.tracking_data:
            self._show_message("Info", "Load tracking data first to generate report")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")],
            initialfile=f"Traffic_Analysis_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        )
        
        if not file_path:
            return
        
        try:
            with PdfPages(file_path) as pdf:
                # Page 1: Cover page with statistics
                self._create_cover_page(pdf)
                
                # Page 2: Time Series
                self._create_chart_page(pdf, "time_series", "Traffic Volume Over Time")
                
                # Page 3: Vehicle Distribution
                self._create_chart_page(pdf, "pie_chart", "Vehicle Type Distribution")
                
                # Page 4: Direction Flow (with lanes)
                self._create_chart_page(pdf, "bar_chart", "Directional Flow & Lane Analysis")
                
                # Page 5: Speed Distribution
                self._create_chart_page(pdf, "speed_hist", "Vehicle Speed Distribution")
                
                # Page 6: Cumulative Count
                self._create_chart_page(pdf, "cumulative", "Cumulative Traffic Count")
                
                # Page 7: Lane Comparison (if available)
                if self.lane_manager.prototypes:
                    self._create_chart_page(pdf, "lane_comparison", "Lane Traffic Comparison")
                
                # Page 8: Heatmap (if available)
                if self.heatmap_data is not None:
                    self._create_heatmap_page(pdf)
                
                # Metadata
                d = pdf.infodict()
                d['Title'] = 'Traffic Analysis Report'
                d['Author'] = 'Vehicle Tracking Visualizer'
                d['Subject'] = 'Comprehensive Traffic Survey Analysis'
                d['Keywords'] = 'Traffic, Analysis, Vehicle Counting, Statistics'
                d['CreationDate'] = datetime.now()
            
            self._show_message("Success", f"Comprehensive PDF report exported to:\n{file_path}")
        except Exception as e:
            self._show_message("Error", f"Failed to create PDF:\n{str(e)}")
    
    def _create_cover_page(self, pdf):
        """Create cover page with summary statistics"""
        fig = Figure(figsize=(8.5, 11), dpi=200)
        fig.patch.set_facecolor('white')
        
        ax = fig.add_subplot(111)
        ax.axis('off')
        
        # Title
        ax.text(0.5, 0.95, 'TRAFFIC ANALYSIS REPORT', 
               ha='center', va='top', fontsize=24, fontweight='bold',
               transform=ax.transAxes)
        
        ax.text(0.5, 0.90, datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
               ha='center', va='top', fontsize=12, color='gray',
               transform=ax.transAxes)
        
        # Get statistics
        trajectories = self.loader.get_all_trajectories()
        class_counts = Counter()
        for track_id, points in trajectories.items():
            if points:
                class_counts[points[0][3]] += 1
        
        # Summary box
        summary_y = 0.80
        ax.text(0.5, summary_y, 'EXECUTIVE SUMMARY',
               ha='center', va='top', fontsize=16, fontweight='bold',
               transform=ax.transAxes,
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        summary_y -= 0.08
        summary_items = []
        
        if self.loader.video_path:
            summary_items.append(f"Video: {Path(self.loader.video_path).name}")
            duration_sec = self.loader.total_frames / self.loader.fps
            summary_items.append(f"Duration: {int(duration_sec//60)}m {int(duration_sec%60)}s")
        
        summary_items.append(f"Total Vehicles Tracked: {len(trajectories)}")
        
        class_names = self.class_names
        for cls_id in sorted(class_counts.keys()):
            summary_items.append(f"  {class_names.get(cls_id, f'Class {cls_id}')}: {class_counts[cls_id]}")
        
        if self.line_crossings:
            total_crossings = sum(self.line_crossings.values())
            summary_items.append(f"\nDirectional Crossings: {total_crossings}")
        
        if self.inferred_crossings:
            total_inferred = sum(self.inferred_crossings.values())
            summary_items.append(f"Enhanced (ML-Inferred): {total_inferred}")
        
        if self.lane_manager.prototypes:
            summary_items.append(f"\nLanes Analyzed: {len(self.lane_manager.prototypes)}")
        
        # Display summary items
        for i, item in enumerate(summary_items):
            ax.text(0.1, summary_y - i*0.04, item,
                   ha='left', va='top', fontsize=11,
                   transform=ax.transAxes,
                   family='monospace')
        
        # Footer
        ax.text(0.5, 0.05, 'Generated by Vehicle Tracking Visualizer',
               ha='center', va='bottom', fontsize=10, style='italic', color='gray',
               transform=ax.transAxes)
        
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    
    def _create_chart_page(self, pdf, chart_type, title):
        """Create a page with a specific chart"""
        fig = Figure(figsize=(14, 11), dpi=200)
        fig.patch.set_facecolor('white')
        
        # Temporarily store current chart type
        old_chart = self.chart_var.get()
        self.chart_var.set(chart_type)
        
        # Generate the chart with white background
        if chart_type == "time_series":
            self._plot_time_series_pdf(fig)
        elif chart_type == "pie_chart":
            self._plot_vehicle_distribution_pdf(fig)
        elif chart_type == "bar_chart":
            self._plot_direction_flow_pdf(fig)
        elif chart_type == "speed_hist":
            self._plot_speed_distribution_pdf(fig)
        elif chart_type == "cumulative":
            self._plot_cumulative_count_pdf(fig)
        elif chart_type == "lane_comparison":
            self._plot_lane_comparison_pdf(fig)
        
        # Restore
        self.chart_var.set(old_chart)
        
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    
    def _create_heatmap_page(self, pdf):
        """Create heatmap visualization page"""
        fig = Figure(figsize=(14, 11), dpi=200)
        fig.patch.set_facecolor('white')
        
        ax = fig.add_subplot(111)
        
        # Get current frame
        frame_num = int(self.frame_slider.get())
        frame = self.renderer.render_frame(frame_num)
        
        if frame is not None and self.heatmap_data is not None:
            # Apply colormap
            heatmap_colored = cv2.applyColorMap(
                (self.heatmap_data * 255).astype(np.uint8),
                cv2.COLORMAP_JET
            )
            
            # Blend
            intensity = 0.6
            result = cv2.addWeighted(frame, 1 - intensity, heatmap_colored, intensity, 0)
            result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            
            ax.imshow(result_rgb)
            ax.axis('off')
            ax.set_title(f'{self.heatmap_type_var.get().capitalize()} Heatmap',
                        fontsize=16, fontweight='bold', pad=20)
        
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    
    # PDF-specific plotting methods (with white backgrounds)
    def _plot_time_series_pdf(self, fig):
        ax = fig.add_subplot(111)
        time_bins = defaultdict(int)
        
        for frame_data in self.loader.tracking_data.get('frames', []):
            frame_num = frame_data.get('index', 0)
            time_sec = frame_num / self.loader.fps if self.loader.fps else 0
            time_bin = int(time_sec / 10) * 10
            for track in frame_data.get('tracks', []):
                time_bins[time_bin] += 1
        
        if time_bins:
            times = sorted(time_bins.keys())
            counts = [time_bins[t] for t in times]
            ax.plot(times, counts, color='#3b82f6', linewidth=2, marker='o', markersize=4)
            ax.fill_between(times, counts, alpha=0.3, color='#3b82f6')
            ax.set_xlabel('Time (seconds)', fontsize=12)
            ax.set_ylabel('Vehicle Count', fontsize=12)
            ax.set_title('Traffic Volume Over Time', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
    
    def _plot_vehicle_distribution_pdf(self, fig):
        ax = fig.add_subplot(111)
        class_names = self.class_names
        class_counts = Counter()
        trajectories = self.loader.get_all_trajectories()
        for track_id, points in trajectories.items():
            if points:
                class_counts[points[0][3]] += 1
        if class_counts:
            labels = [class_names.get(cls, f'Class {cls}') for cls in class_counts.keys()]
            sizes = list(class_counts.values())
            colors = ['#3b82f6', '#f59e0b', '#10b981', '#ef4444']
            ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
            ax.set_title('Vehicle Type Distribution', fontsize=14, fontweight='bold')
    
    def _plot_direction_flow_pdf(self, fig):
        ax = fig.add_subplot(111)
        self._plot_direction_flow(fig)  # Reuse main method
        # Override colors for print
        for spine in ax.spines.values():
            spine.set_color('black')
        ax.tick_params(colors='black')
        ax.xaxis.label.set_color('black')
        ax.yaxis.label.set_color('black')
        ax.title.set_color('black')
    
    def _plot_speed_distribution_pdf(self, fig):
        ax = fig.add_subplot(111)
        speeds = []
        trajectories = self.loader.get_all_trajectories()
        for track_id, points in trajectories.items():
            if len(points) > 1:
                for i in range(len(points) - 1):
                    p1, p2 = points[i], points[i + 1]
                    dx, dy = p2[1] - p1[1], p2[2] - p1[2]
                    distance = np.sqrt(dx**2 + dy**2)
                    frame_diff = p2[0] - p1[0]
                    if frame_diff > 0:
                        speeds.append(distance / frame_diff)
        if speeds:
            ax.hist(speeds, bins=30, color='#10b981', alpha=0.7, edgecolor='black')
            ax.axvline(np.mean(speeds), color='#ef4444', linestyle='--', linewidth=2,
                      label=f'Mean: {np.mean(speeds):.1f}')
            ax.set_xlabel('Speed (pixels/frame)', fontsize=12)
            ax.set_ylabel('Frequency', fontsize=12)
            ax.set_title('Vehicle Speed Distribution', fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    def _plot_cumulative_count_pdf(self, fig):
        ax = fig.add_subplot(111)
        trajectories = self.loader.get_all_trajectories()
        all_start_times = []
        for track_id, points in trajectories.items():
            if points:
                start_time = points[0][0] / self.loader.fps if self.loader.fps else points[0][0]
                all_start_times.append(start_time)
        if all_start_times:
            all_start_times.sort()
            cumulative = list(range(1, len(all_start_times) + 1))
            ax.plot(all_start_times, cumulative, color='#8b5cf6', linewidth=2)
            ax.fill_between(all_start_times, cumulative, alpha=0.3, color='#8b5cf6')
            ax.set_xlabel('Time (seconds)', fontsize=12)
            ax.set_ylabel('Cumulative Vehicle Count', fontsize=12)
            ax.set_title('Cumulative Traffic Count', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
    
    def _plot_lane_comparison_pdf(self, fig):
        ax = fig.add_subplot(111)
        if self.lane_manager.prototypes:
            lane_names = [self.lane_manager.get_lane_name(i) for i in range(len(self.lane_manager.prototypes))]
            lane_counts = [self.lane_manager.get_lane_count(i) for i in range(len(self.lane_manager.prototypes))]
            bars = ax.bar(lane_names, lane_counts, color='#f59e0b', alpha=0.8, edgecolor='black', linewidth=1.5)
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height, f'{int(height)}',
                       ha='center', va='bottom', fontweight='bold')
            ax.set_xlabel('Lane', fontsize=12)
            ax.set_ylabel('Vehicle Count', fontsize=12)
            ax.set_title('Lane Traffic Comparison', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    def _export_complete_analysis_report(self):
        """Export comprehensive analysis report with all visualizations, heatmaps, and statistics with explanations"""
        if not self.loader.tracking_data:
            self._show_message("Info", "Load tracking data first to generate comprehensive report")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")],
            initialfile=f"Complete_Traffic_Analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        )
        
        if not file_path:
            return
        
        try:
            with PdfPages(file_path) as pdf:
                # Page 1: Cover page
                self._create_detailed_cover_page(pdf)
                
                # Page 2-3: Detailed Statistics Text
                self._create_statistics_text_pages(pdf)
                
                # Page 4: Vehicle Distribution
                self._create_explained_chart_page(pdf, "pie_chart",
                    "Vehicle Type Distribution",
                    "This pie chart breaks down all detected vehicles by type.\n" +
                    "Vehicle types: Cars (passenger vehicles), Motorcycles (two-wheelers),\n" +
                    "Buses (large passenger vehicles), Trucks (heavy commercial vehicles).\n" +
                    "Use this to understand traffic composition and plan accordingly.")
                
                # Page 5: Direction Flow
                self._create_explained_chart_page(pdf, "bar_chart",
                    "Directional Flow & Lane Analysis",
                    "This chart shows vehicle movement between counting lines and/or lanes.\n" +
                    "Format: 'Line A → Line B' means vehicles traveled from Line A to Line B.\n" +
                    "Blue bars = Line-based counting, Orange bars = Lane-based distribution.\n" +
                    "Use this to understand: Traffic flow directions, Lane usage patterns, Movement preferences.")
                
                # Page 6: Speed Distribution
                self._create_explained_chart_page(pdf, "speed_hist",
                    "Vehicle Speed Distribution",
                    "This histogram shows the distribution of vehicle speeds across all tracked vehicles.\n" +
                    "Speed is measured in pixels per frame (relative to video resolution).\n" +
                    "Red dashed line = Average speed. Higher values = faster movement.\n" +
                    "Use this to: Identify speed patterns, Detect congestion (lower speeds), Find speed violations.")
                
                # Page 7: Cumulative Count
                self._create_explained_chart_page(pdf, "cumulative",
                    "Cumulative Traffic Count",
                    "This chart shows the total number of vehicles detected over time (cumulative sum).\n" +
                    "Steep slopes = High traffic volume periods. Flat sections = Low activity periods.\n" +
                    "The curve always increases as new vehicles are detected.\n" +
                    "Use this to: Calculate total traffic volume, Identify growth rates, Compare time periods.")
                
                # Page 8: Lane Comparison (if available)
                if self.lane_manager.prototypes:
                    self._create_explained_chart_page(pdf, "lane_comparison",
                        "Lane Traffic Comparison",
                        "This chart compares traffic volume across different lanes.\n" +
                        "Each bar represents one lane with its total vehicle count.\n" +
                        "Use this to: Identify heavily used lanes, Balance traffic distribution,\n" +
                        "Plan lane-specific improvements, Optimize traffic management.")
                
                # Pages 9-12: All Heatmap Types (if tracking data available)
                heatmap_types = [
                    ("density", "Density Heatmap", 
                     "Shows WHERE vehicles pass most frequently.\n" +
                     "Brighter colors = More vehicles passed through this area.\n" +
                     "Use this to: Identify high-traffic zones, Find bottlenecks, Plan infrastructure."),
                    
                    ("speed", "Speed Heatmap",
                     "Shows vehicle SPEED at different locations.\n" +
                     "Red = High speed areas, Blue = Low speed/stopped areas.\n" +
                     "Use this to: Identify congestion points, Find acceleration/deceleration zones,\n" +
                     "Detect problem areas where vehicles slow down."),
                    
                    ("dwell", "Dwell Time Heatmap",
                     "Shows HOW LONG vehicles stay in each area.\n" +
                     "Bright areas = Vehicles spend more time here (congestion/stops).\n" +
                     "Use this to: Find stopping points, Identify queue formations, Detect delays."),
                    
                    ("coverage", "Coverage Heatmap",
                     "Shows WHICH AREAS were visited by any vehicle.\n" +
                     "Binary visualization: Visited (bright) vs. Not visited (dark).\n" +
                     "Use this to: Understand road usage patterns, Identify unused areas,\n" +
                     "Validate lane definitions.")
                ]
                
                for hmap_type, title, description in heatmap_types:
                    self._create_heatmap_explained_page(pdf, hmap_type, title, description)
                
                # Metadata
                d = pdf.infodict()
                d['Title'] = 'Complete Traffic Analysis Report'
                d['Author'] = 'Vehicle Tracking Visualizer'
                d['Subject'] = 'Comprehensive Traffic Survey with Explanations'
                d['Keywords'] = 'Traffic, Analysis, Heatmap, Statistics, Vehicle Counting, Survey'
                d['CreationDate'] = datetime.now()
            
            self._show_message("Success", 
                f"Complete analysis report exported successfully!\n\n" +
                f"Report includes:\n" +
                f"• Executive Summary\n" +
                f"• Detailed Statistics\n" +
                f"• 5 Analysis Charts (with explanations)\n" +
                f"• 4 Heatmap Types (with explanations)\n\n" +
                f"File: {Path(file_path).name}")
        except Exception as e:
            import traceback
            self._show_message("Error", f"Failed to create comprehensive report:\n{str(e)}\n\n{traceback.format_exc()}")
    
    def _create_detailed_cover_page(self, pdf):
        """Create detailed cover page"""
        fig = Figure(figsize=(8.5, 11), dpi=200)
        fig.patch.set_facecolor('white')
        ax = fig.add_subplot(111)
        ax.axis('off')
        
        # Title
        ax.text(0.5, 0.95, 'COMPLETE TRAFFIC ANALYSIS REPORT',
               ha='center', va='top', fontsize=22, fontweight='bold',
               transform=ax.transAxes,
               bbox=dict(boxstyle='round,pad=0.8', facecolor='#1f4e78', edgecolor='black', linewidth=2))
        
        ax.text(0.5, 0.90, datetime.now().strftime('%B %d, %Y at %H:%M'),
               ha='center', va='top', fontsize=11, style='italic', color='gray',
               transform=ax.transAxes)
        
        # Summary
        trajectories = self.loader.get_all_trajectories()
        class_counts = Counter()
        for track_id, points in trajectories.items():
            if points:
                class_counts[points[0][3]] += 1
        
        y_pos = 0.80
        ax.text(0.5, y_pos, '═══ EXECUTIVE SUMMARY ═══',
               ha='center', va='top', fontsize=14, fontweight='bold',
               transform=ax.transAxes)
        
        y_pos -= 0.06
        summary_items = []
        if self.loader.video_path:
            summary_items.append(f"📹 Video: {Path(self.loader.video_path).name}")
            summary_items.append(f"⏱ Duration: {int(self.loader.total_frames / self.loader.fps // 60)}m {int(self.loader.total_frames / self.loader.fps % 60)}s")
            summary_items.append(f"🎬 Resolution: {self.loader.width} × {self.loader.height} @ {self.loader.fps:.1f} fps")
        
        summary_items.append(f"\n🚗 Total Vehicles Tracked: {len(trajectories)}")
        
        class_names = self.class_names
        for cls_id in sorted(class_counts.keys()):
            pct = (class_counts[cls_id] / len(trajectories) * 100) if trajectories else 0
            summary_items.append(f"   • {class_names.get(cls_id, f'Class {cls_id}')}: {class_counts[cls_id]} ({pct:.1f}%)")
        
        if self.line_crossings:
            summary_items.append(f"\n🔢 Line-Based Counting:")
            total = sum(self.line_crossings.values())
            summary_items.append(f"   • Total Crossings: {total}")
            summary_items.append(f"   • Unique Directions: {len(set((k[0], k[1]) for k in self.line_crossings.keys()))}")
        
        if self.inferred_crossings:
            total_inferred = sum(self.inferred_crossings.values())
            summary_items.append(f"   • ML-Enhanced Count: +{total_inferred}")
        
        if self.lane_manager.prototypes:
            summary_items.append(f"\n🛣 Lane Analysis:")
            summary_items.append(f"   • Lanes Defined: {len(self.lane_manager.prototypes)}")
            summary_items.append(f"   • Vehicles Assigned: {sum(self.lane_manager.lane_counts.values())}")
        
        for i, item in enumerate(summary_items):
            ax.text(0.08, y_pos - i*0.035, item,
                   ha='left', va='top', fontsize=10,
                   transform=ax.transAxes, family='monospace')
        
        # Report Contents
        y_pos = 0.30
        ax.text(0.5, y_pos, '═══ REPORT CONTENTS ═══',
               ha='center', va='top', fontsize=14, fontweight='bold',
               transform=ax.transAxes)
        
        y_pos -= 0.05
        contents = [
            "📊 Detailed Statistics with Field Explanations",
            "📈 6 Analysis Charts (Time Series, Distribution, Flow, Speed, etc.)",
            "🌡️ 4 Heatmap Visualizations (Density, Speed, Dwell, Coverage)",
            "📖 Metric Definitions and Interpretations",
            "💡 Usage Guide for Traffic Engineers"
        ]
        
        for i, item in enumerate(contents):
            ax.text(0.1, y_pos - i*0.04, item,
                   ha='left', va='top', fontsize=11,
                   transform=ax.transAxes)
        
        ax.text(0.5, 0.05, 'Generated by Vehicle Tracking Visualizer | Professional Traffic Analysis Tool',
               ha='center', va='bottom', fontsize=9, style='italic', color='gray',
               transform=ax.transAxes)
        
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    
    def _create_report_guide_page(self, pdf):
        """Create a page explaining what each metric means"""
        fig = Figure(figsize=(8.5, 11), dpi=200)
        fig.patch.set_facecolor('white')
        ax = fig.add_subplot(111)
        ax.axis('off')
        
        ax.text(0.5, 0.97, 'UNDERSTANDING THE METRICS',
               ha='center', va='top', fontsize=18, fontweight='bold',
               transform=ax.transAxes)
        
        metrics_guide = [
            ("📊 TRAFFIC VOLUME", [
                "• Total Vehicles: Count of unique vehicles tracked throughout the survey period",
                "• Vehicles per Hour (VPH): Average hourly traffic rate",
                "• Peak Hour: Time period with highest traffic volume",
                "• Use for: Capacity planning, Infrastructure sizing"
            ]),
            
            ("🚗 VEHICLE CLASSIFICATION", [
                "• Cars: Passenger vehicles (sedans, hatchbacks, SUVs)",
                "• Motorcycles: Two-wheelers (bikes, scooters)",
                "• Buses: Large passenger transport vehicles",
                "• Trucks: Heavy commercial vehicles",
                "• Use for: Lane allocation, Road design, Environmental impact"
            ]),
            
            ("📏 TRAJECTORY METRICS", [
                "• Trajectory Length: Number of frames a vehicle was tracked",
                "• Average/Median Length: Typical tracking duration",
                "• Longer trajectories = Vehicles stayed in view longer",
                "• Use for: Quality assessment, Coverage validation"
            ]),
            
            ("⚡ SPEED ANALYSIS", [
                "• Speed (px/frame): Pixels traveled per video frame",
                "• Higher values = Faster movement on screen",
                "• Note: Actual km/h depends on camera calibration",
                "• Use for: Congestion detection, Safety analysis"
            ]),
            
            ("↔️ DIRECTIONAL FLOW", [
                "• Format 'A→B': Vehicles moving from line/area A to B",
                "• Bidirectional flows shown separately",
                "• Use for: Intersection analysis, Turn movements, Origin-destination"
            ]),
            
            ("🛣 LANE DISTRIBUTION", [
                "• Vehicles per Lane: Count assigned to each defined lane",
                "• Percentages show relative usage",
                "• Use for: Lane utilization, Rebalancing, Optimization"
            ]),
            
            ("🌡️ HEATMAPS", [
                "• Density: Where vehicles go (frequency)",
                "• Speed: How fast at each location",
                "• Dwell: How long vehicles stay (congestion)",
                "• Coverage: Which areas are used vs. unused"
            ])
        ]
        
        y_pos = 0.92
        for section, items in metrics_guide:
            # Section header
            ax.text(0.05, y_pos, section,
                   ha='left', va='top', fontsize=11, fontweight='bold',
                   transform=ax.transAxes,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.3))
            y_pos -= 0.025
            
            # Items
            for item in items:
                ax.text(0.07, y_pos, item,
                       ha='left', va='top', fontsize=9,
                       transform=ax.transAxes)
                y_pos -= 0.020
            
            y_pos -= 0.015  # Extra space between sections
        
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    
    def _create_statistics_text_pages(self, pdf):
        """Create pages with detailed statistics text"""
        # Get the statistics text
        self._calculate_statistics()
        stats_text = self.stats_display.get('1.0', 'end')
        
        # Split into pages (about 50 lines per page)
        lines = stats_text.split('\n')
        lines_per_page = 55
        
        for page_num in range(0, len(lines), lines_per_page):
            fig = Figure(figsize=(8.5, 11), dpi=200)
            fig.patch.set_facecolor('white')
            ax = fig.add_subplot(111)
            ax.axis('off')
            
            page_lines = lines[page_num:page_num + lines_per_page]
            text_content = '\n'.join(page_lines)
            
            ax.text(0.05, 0.95, text_content,
                   ha='left', va='top', fontsize=8,
                   transform=ax.transAxes,
                   family='monospace',
                   verticalalignment='top')
            
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
    
    def _create_explained_chart_page(self, pdf, chart_type, title, explanation):
        """Create a chart page with explanation"""
        fig = Figure(figsize=(11, 14), dpi=200)
        fig.patch.set_facecolor('white')
        
        # Explanation at top (1/4 of page)
        ax_text = fig.add_subplot(411)
        ax_text.axis('off')
        ax_text.text(0.5, 0.85, title,
                    ha='center', va='top', fontsize=18, fontweight='bold',
                    transform=ax_text.transAxes)
        ax_text.text(0.5, 0.35, explanation,
                    ha='center', va='center', fontsize=11,
                    transform=ax_text.transAxes,
                    bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', alpha=0.5),
                    multialignment='left')
        
        # Chart at bottom (3/4 of page)
        ax_chart = fig.add_subplot(4, 1, (2, 4))
        
        # Generate chart (reuse existing methods)
        chart_fig = Figure(figsize=(12, 9), dpi=200)
        if chart_type == "time_series":
            self._plot_time_series_pdf(chart_fig)
        elif chart_type == "pie_chart":
            self._plot_vehicle_distribution_pdf(chart_fig)
        elif chart_type == "bar_chart":
            self._plot_direction_flow_pdf(chart_fig)
        elif chart_type == "speed_hist":
            self._plot_speed_distribution_pdf(chart_fig)
        elif chart_type == "cumulative":
            self._plot_cumulative_count_pdf(chart_fig)
        elif chart_type == "lane_comparison":
            self._plot_lane_comparison_pdf(chart_fig)
        
        # Embed the chart
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        canvas = FigureCanvasAgg(chart_fig)
        canvas.draw()
        img = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8)
        img = img.reshape(canvas.get_width_height()[::-1] + (4,))
        
        ax_chart.imshow(img)
        ax_chart.axis('off')
        
        plt.close(chart_fig)
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    
    def _create_heatmap_explained_page(self, pdf, heatmap_type, title, explanation):
        """Create a heatmap page with explanation"""
        fig = Figure(figsize=(11, 14), dpi=200)
        fig.patch.set_facecolor('white')
        
        # Title and explanation (1/4 of page)
        ax_text = fig.add_subplot(411)
        ax_text.axis('off')
        ax_text.text(0.5, 0.85, title,
                    ha='center', va='top', fontsize=18, fontweight='bold',
                    transform=ax_text.transAxes)
        ax_text.text(0.5, 0.35, explanation,
                    ha='center', va='center', fontsize=11,
                    transform=ax_text.transAxes,
                    bbox=dict(boxstyle='round,pad=0.8', facecolor='#ffe6e6', alpha=0.5),
                    multialignment='left')
        
        # Generate heatmap temporarily
        old_type = self.heatmap_type_var.get()
        self.heatmap_type_var.set(heatmap_type)
        
        # Save current heatmap data
        old_heatmap = self.heatmap_data
        
        # Generate this heatmap type
        self._generate_heatmap_silent()  # Silent version without messages
        
        # Heatmap visualization (3/4 of page)
        ax_hmap = fig.add_subplot(4, 1, (2, 4))
        
        if self.heatmap_data is not None:
            frame_num = int(self.frame_slider.get()) if self.loader.video_cap else 0
            frame = self.renderer.render_frame(frame_num)
            
            if frame is not None:
                heatmap_colored = cv2.applyColorMap(
                    (self.heatmap_data * 255).astype(np.uint8),
                    cv2.COLORMAP_JET
                )
                result = cv2.addWeighted(frame, 0.4, heatmap_colored, 0.6, 0)
                result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
                ax_hmap.imshow(result_rgb)
            ax_hmap.axis('off')
        
        # Restore
        self.heatmap_type_var.set(old_type)
        self.heatmap_data = old_heatmap
        
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    
    def _generate_heatmap_silent(self):
        """Generate heatmap without showing messages"""
        if not self.loader.tracking_data or not self.loader.video_cap:
            return
        
        heatmap_type = self.heatmap_type_var.get()
        h, w = self.loader.height, self.loader.width
        self.heatmap_data = np.zeros((h, w), dtype=np.float32)
        trajectories = self.loader.get_all_trajectories()
        
        if heatmap_type == "density":
            for track_id, points in trajectories.items():
                for point in points:
                    x, y = int(point[1]), int(point[2])
                    if 0 <= x < w and 0 <= y < h:
                        self.heatmap_data[y, x] += 1
        elif heatmap_type == "speed":
            speed_counts = np.zeros((h, w), dtype=np.float32)
            for track_id, points in trajectories.items():
                for i in range(len(points) - 1):
                    p1, p2 = points[i], points[i+1]
                    dx, dy = p2[1] - p1[1], p2[2] - p1[2]
                    speed = np.sqrt(dx**2 + dy**2) / max(1, p2[0] - p1[0])
                    x, y = int(p1[1]), int(p1[2])
                    if 0 <= x < w and 0 <= y < h:
                        self.heatmap_data[y, x] += speed
                        speed_counts[y, x] += 1
            mask = speed_counts > 0
            self.heatmap_data[mask] /= speed_counts[mask]
        elif heatmap_type == "dwell":
            for track_id, points in trajectories.items():
                for point in points:
                    x, y = int(point[1]), int(point[2])
                    if 0 <= x < w and 0 <= y < h:
                        self.heatmap_data[y, x] += 1
        elif heatmap_type == "coverage":
            for track_id, points in trajectories.items():
                for point in points:
                    x, y = int(point[1]), int(point[2])
                    if 0 <= x < w and 0 <= y < h:
                        self.heatmap_data[y, x] = 1
        
        blur_radius = 20
        if blur_radius > 0:
            self.heatmap_data = gaussian_filter(self.heatmap_data, sigma=blur_radius)
        
        if self.heatmap_data.max() > 0:
            self.heatmap_data = self.heatmap_data / self.heatmap_data.max()
    
    def _create_usage_guide_page(self, pdf):
        """Create final page with usage guide"""
        fig = Figure(figsize=(8.5, 11), dpi=200)
        fig.patch.set_facecolor('white')
        ax = fig.add_subplot(111)
        ax.axis('off')
        
        ax.text(0.5, 0.95, 'HOW TO USE THIS REPORT',
               ha='center', va='top', fontsize=18, fontweight='bold',
               transform=ax.transAxes)
        
        guide_sections = [
            ("🎯 FOR TRAFFIC ENGINEERS", [
                "• Use Time Series to identify peak demand periods",
                "• Use Heatmaps to find bottlenecks and problem areas",
                "• Use Directional Flow for intersection design",
                "• Use Speed Analysis to validate speed limits"
            ]),
            ("🏗️ FOR URBAN PLANNERS", [
                "• Vehicle Distribution shows road user mix",
                "• Coverage Heatmap reveals underutilized areas",
                "• Lane Analysis helps optimize road design",
                "• Cumulative Count tracks growth over time"
            ]),
            ("🚦 FOR TRAFFIC MANAGEMENT", [
                "• Density Heatmap shows where to focus signal timing",
                "• Dwell Time Heatmap identifies queue locations",
                "• Speed Heatmap reveals congestion zones",
                "• Directional Flow guides lane assignment"
            ]),
            ("📊 FOR DATA ANALYSTS", [
                "• All metrics include mean, median, std dev",
                "• Percentages help with normalization",
                "• Combine charts for comprehensive insights",
                "• Export data to Excel for further analysis"
            ]),
            ("💡 INTERPRETATION TIPS", [
                "• Compare different time periods for trends",
                "• Cross-reference charts for validation",
                "• Consider external factors (weather, events)",
                "• Use multiple survey days for reliability"
            ]),
            ("⚠️ LIMITATIONS", [
                "• Speed is in pixels/frame (needs calibration for km/h)",
                "• Occlusions may affect tracking accuracy",
                "• Classification accuracy depends on model quality",
                "• Results represent the specific survey period only"
            ])
        ]
        
        y_pos = 0.88
        for section, items in guide_sections:
            ax.text(0.05, y_pos, section,
                   ha='left', va='top', fontsize=11, fontweight='bold',
                   transform=ax.transAxes,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.3))
            y_pos -= 0.025
            
            for item in items:
                ax.text(0.07, y_pos, item,
                       ha='left', va='top', fontsize=9,
                       transform=ax.transAxes)
                y_pos -= 0.022
            
            y_pos -= 0.015
        
        ax.text(0.5, 0.05,
               'For questions or support, refer to the Vehicle Tracking Visualizer documentation',
               ha='center', va='bottom', fontsize=9, style='italic', color='gray',
               transform=ax.transAxes)
        
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
    
    # ========== Export Methods ==========
    
    def _export_counting_results(self):
        """Export counting results to Excel with professional traffic survey formatting"""
        if not self.line_crossings and not self.inferred_crossings:
            self._show_message("Info", "No counting data to export. Draw lines and count vehicles first.")
            return
        
        # Get save file path
        file_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx")],
            initialfile=f"Traffic_Count_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        )
        
        if not file_path:
            return
        
        try:
            # Create Excel writer
            with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
                # Sheet 1: Summary Report
                self._write_counting_summary(writer)
                
                # Sheet 2: Directional Flow
                self._write_directional_flow(writer)
                
                # Sheet 3: Vehicle Classification
                self._write_vehicle_classification(writer)
                
                # Sheet 4: Enhanced Results (if available)
                if self.inferred_crossings:
                    self._write_enhanced_results(writer)
            
            self._show_message("Success", f"Results exported successfully to:\n{file_path}")
        except Exception as e:
            self._show_message("Error", f"Failed to export results:\n{str(e)}")
    
    def _write_counting_summary(self, writer):
        """Write summary sheet with project info and totals"""
        rows = []
        
        # Header
        rows.append(["TRAFFIC COUNTING SURVEY REPORT"])
        rows.append([])
        
        # Project Information
        rows.append(["Project Information"])
        rows.append(["Report Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        rows.append(["Video File:", Path(self.loader.video_path).name if self.loader.video_path else "N/A"])
        rows.append(["Survey Duration:", f"{self.loader.total_frames / self.loader.fps / 60:.1f} minutes" if self.loader.video_cap else "N/A"])
        rows.append(["Total Frames:", self.loader.total_frames if self.loader.video_cap else 0])
        rows.append(["Frame Rate:", f"{self.loader.fps:.1f} fps" if self.loader.video_cap else "N/A"])
        rows.append([])
        
        # Counting Lines Information
        rows.append(["Counting Lines"])
        for i, line in enumerate(self.counting_lines, 1):
            rows.append([f"Line {line['name']}:", f"({line['p1'][0]}, {line['p1'][1]}) to ({line['p2'][0]}, {line['p2'][1]})"])
        rows.append([])
        
        # Summary Statistics
        rows.append(["Summary Statistics"])
        total_vehicles = sum(self.line_crossings.values())
        total_enhanced = sum(self.inferred_crossings.values())
        rows.append(["Total Vehicles (Original):", total_vehicles])
        if total_enhanced > 0:
            rows.append(["Total Vehicles (Enhanced):", total_enhanced])
            rows.append(["Grand Total:", total_vehicles + total_enhanced])
        rows.append(["Number of Directions:", len(set((k[0], k[1]) for k in self.line_crossings.keys()))])
        rows.append([])
        
        # Class Distribution
        class_names = self.class_names
        rows.append(["Vehicle Classification Summary"])
        class_totals = {}
        for (entry, exit, cls), count in self.line_crossings.items():
            class_totals[cls] = class_totals.get(cls, 0) + count
        
        for cls_id in sorted(class_totals.keys()):
            rows.append([class_names.get(cls_id, f"Class {cls_id}"), class_totals[cls_id]])
        
        # Write to Excel
        df = pd.DataFrame(rows)
        df.to_excel(writer, sheet_name='Summary', index=False, header=False)
        
        # Format the sheet
        workbook = writer.book
        worksheet = writer.sheets['Summary']
        
        # Title formatting
        worksheet['A1'].font = Font(size=16, bold=True, color="FFFFFF")
        worksheet['A1'].fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        worksheet['A1'].alignment = Alignment(horizontal='center')
        worksheet.merge_cells('A1:B1')
        
        # Section headers
        for row in [3, 3 + len(self.counting_lines) + 2, 3 + len(self.counting_lines) + 6]:
            if row <= worksheet.max_row:
                cell = worksheet.cell(row=row, column=1)
                cell.font = Font(size=12, bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        
        # Column widths
        worksheet.column_dimensions['A'].width = 30
        worksheet.column_dimensions['B'].width = 40
    
    def _write_directional_flow(self, writer):
        """Write directional flow analysis"""
        class_names = self.class_names
        
        # Organize data by direction
        direction_data = {}
        for (entry, exit, cls), count in self.line_crossings.items():
            direction = f"{entry}→{exit}"
            if direction not in direction_data:
                direction_data[direction] = {}
            direction_data[direction][cls] = count
        
        # Create table
        rows = []
        rows.append(["DIRECTIONAL FLOW ANALYSIS"])
        rows.append([])
        
        # Header row
        header = ["Direction", "Car", "Motorcycle", "Bus", "Truck", "Total"]
        rows.append(header)
        
        # Data rows
        grand_total = 0
        for direction in sorted(direction_data.keys()):
            row_data = [direction]
            direction_total = 0
            for cls_id in [2, 3, 5, 7]:
                count = direction_data[direction].get(cls_id, 0)
                row_data.append(count)
                direction_total += count
            row_data.append(direction_total)
            rows.append(row_data)
            grand_total += direction_total
        
        # Total row
        total_row = ["TOTAL"]
        for cls_id in [2, 3, 5, 7]:
            cls_total = sum(direction_data[d].get(cls_id, 0) for d in direction_data)
            total_row.append(cls_total)
        total_row.append(grand_total)
        rows.append(total_row)
        
        # Write to Excel
        df = pd.DataFrame(rows)
        df.to_excel(writer, sheet_name='Directional Flow', index=False, header=False)
        
        # Format the sheet
        worksheet = writer.sheets['Directional Flow']
        
        # Title
        worksheet['A1'].font = Font(size=14, bold=True, color="FFFFFF")
        worksheet['A1'].fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        worksheet['A1'].alignment = Alignment(horizontal='center')
        worksheet.merge_cells(f'A1:{get_column_letter(len(header))}1')
        
        # Header row
        for col_idx, col_name in enumerate(header, 1):
            cell = worksheet.cell(row=3, column=col_idx)
            cell.value = col_name
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
            cell.alignment = Alignment(horizontal='center')
        
        # Total row formatting
        total_row_idx = len(rows)
        for col_idx in range(1, len(header) + 1):
            cell = worksheet.cell(row=total_row_idx, column=col_idx)
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
        
        # Column widths
        worksheet.column_dimensions['A'].width = 20
        for col in ['B', 'C', 'D', 'E', 'F']:
            worksheet.column_dimensions[col].width = 12
        
        # Add borders
        thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        for row in worksheet.iter_rows(min_row=3, max_row=total_row_idx, min_col=1, max_col=len(header)):
            for cell in row:
                cell.border = thin_border
                if cell.column > 1:
                    cell.alignment = Alignment(horizontal='center')
    
    def _write_vehicle_classification(self, writer):
        """Write detailed vehicle classification breakdown"""
        class_names = self.class_names
        
        rows = []
        rows.append(["VEHICLE CLASSIFICATION REPORT"])
        rows.append([])
        rows.append(["Vehicle Type", "Count", "Percentage"])
        
        # Calculate totals per class
        class_totals = {}
        for (entry, exit, cls), count in self.line_crossings.items():
            class_totals[cls] = class_totals.get(cls, 0) + count
        
        total = sum(class_totals.values())
        
        # Add data rows
        for cls_id in sorted(class_totals.keys()):
            count = class_totals[cls_id]
            percentage = (count / total * 100) if total > 0 else 0
            rows.append([class_names.get(cls_id, f"Class {cls_id}"), count, f"{percentage:.1f}%"])
        
        rows.append(["TOTAL", total, "100.0%"])
        
        # Write to Excel
        df = pd.DataFrame(rows)
        df.to_excel(writer, sheet_name='Vehicle Classification', index=False, header=False)
        
        # Format the sheet
        worksheet = writer.sheets['Vehicle Classification']
        
        # Title
        worksheet['A1'].font = Font(size=14, bold=True, color="FFFFFF")
        worksheet['A1'].fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        worksheet['A1'].alignment = Alignment(horizontal='center')
        worksheet.merge_cells('A1:C1')
        
        # Header row
        for col_idx in range(1, 4):
            cell = worksheet.cell(row=3, column=col_idx)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
            cell.alignment = Alignment(horizontal='center')
        
        # Total row
        total_row_idx = len(rows)
        for col_idx in range(1, 4):
            cell = worksheet.cell(row=total_row_idx, column=col_idx)
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
        
        # Column widths
        worksheet.column_dimensions['A'].width = 20
        worksheet.column_dimensions['B'].width = 12
        worksheet.column_dimensions['C'].width = 12
    
    def _write_enhanced_results(self, writer):
        """Write enhanced (ML-inferred) results"""
        class_names = self.class_names
        
        rows = []
        rows.append(["ENHANCED COUNTING RESULTS (ML-Inferred)"])
        rows.append([])
        rows.append(["This sheet shows vehicles detected using ML-based trajectory classification"])
        rows.append([])
        
        # Direction breakdown
        direction_data = {}
        for (entry, exit, cls), count in self.inferred_crossings.items():
            direction = f"{entry}→{exit}"
            if direction not in direction_data:
                direction_data[direction] = {}
            direction_data[direction][cls] = count
        
        header = ["Direction", "Car", "Motorcycle", "Bus", "Truck", "Total"]
        rows.append(header)
        
        # Data rows
        grand_total = 0
        for direction in sorted(direction_data.keys()):
            row_data = [direction]
            direction_total = 0
            for cls_id in [2, 3, 5, 7]:
                count = direction_data[direction].get(cls_id, 0)
                row_data.append(count)
                direction_total += count
            row_data.append(direction_total)
            rows.append(row_data)
            grand_total += direction_total
        
        # Total row
        total_row = ["ENHANCED TOTAL"]
        for cls_id in [2, 3, 5, 7]:
            cls_total = sum(direction_data[d].get(cls_id, 0) for d in direction_data)
            total_row.append(cls_total)
        total_row.append(grand_total)
        rows.append(total_row)
        
        rows.append([])
        rows.append(["Combined Summary"])
        original_total = sum(self.line_crossings.values())
        rows.append(["Original Count:", original_total])
        rows.append(["Enhanced Count:", grand_total])
        rows.append(["Grand Total:", original_total + grand_total])
        rows.append(["Enhancement Rate:", f"{(grand_total / original_total * 100) if original_total > 0 else 0:.1f}%"])
        
        # Write to Excel
        df = pd.DataFrame(rows)
        df.to_excel(writer, sheet_name='Enhanced Results', index=False, header=False)
        
        # Format the sheet
        worksheet = writer.sheets['Enhanced Results']
        
        # Title
        worksheet['A1'].font = Font(size=14, bold=True, color="FFFFFF")
        worksheet['A1'].fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
        worksheet['A1'].alignment = Alignment(horizontal='center')
        worksheet.merge_cells(f'A1:{get_column_letter(len(header))}1')
        
        # Header row
        for col_idx, col_name in enumerate(header, 1):
            cell = worksheet.cell(row=5, column=col_idx)
            cell.value = col_name
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
            cell.alignment = Alignment(horizontal='center')
        
        worksheet.column_dimensions['A'].width = 20
        for col in ['B', 'C', 'D', 'E', 'F']:
            worksheet.column_dimensions[col].width = 12
    
    def _export_lane_results(self):
        """Export lane analysis via count_analysis pipeline — matches webapp output exactly.

        Generates the full Excel (hourly, 15-min, 5-min, peak hour, per-lane
        sheets) using the same code path as the webapp delivery.
        """
        if not self.lane_manager.prototypes:
            self._show_message("Info", "No lane data to export. Load lanes first.")
            return
        if not self.loader.tracking_data:
            self._show_message("Info", "Load tracking data first.")
            return

        # Get save directory (count_analysis writes multiple files)
        output_dir = filedialog.askdirectory(
            title="Select output folder for lane analysis report"
        )
        if not output_dir:
            return

        try:
            import sys as _sys
            _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if _root not in _sys.path:
                _sys.path.insert(0, _root)
            import count_analysis as _ca

            prebuilt_data = self._build_prebuilt_data()
            if not prebuilt_data or not prebuilt_data.get('trajectories'):
                self._show_message("Error", "No trajectory data available.")
                return

            pkl_dir = os.path.dirname(self.current_pkl_path) if self.current_pkl_path else output_dir
            _class_names = dict(self.loader.class_map) if self.loader.class_map else None

            result = _ca.run_analysis(
                chunks_dir=pkl_dir,
                video_path=self.loader.video_path,
                output_dir=output_dir,
                generate_heatmaps=False,
                classes=None,
                formats=["excel"],
                site_name=None,
                class_names=_class_names,
                prebuilt_data=prebuilt_data,
            )

            self._show_message(
                "Success",
                f"Lane analysis exported!\n\n"
                f"Total vehicles: {result.get('total_vehicles', '?'):,}\n"
                f"Lanes: {result.get('lane_count', '?')}\n"
                f"Peak hour: {result.get('peak_hour', {}).get('Peak Start', '?')} – "
                f"{result.get('peak_hour', {}).get('Peak End', '?')}\n\n"
                f"Output: {output_dir}"
            )
            try:
                os.startfile(output_dir)
            except Exception:
                pass

        except Exception as e:
            import traceback
            traceback.print_exc()
            self._show_message("Error", f"Failed to export results:\n{str(e)}")


