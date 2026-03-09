"""
Vehicle Tracking Visualizer - CustomTkinter Edition
====================================================
A modern desktop application for visualizing vehicle tracking data.

Features:
- Load video and PKL tracking data files
- Customize colors for each vehicle class
- Toggle masks, IDs, trajectories, bounding boxes
- Export frames with custom visualization
- Line-based vehicle counting with instant results

Usage:
    python main.py

Structure:
    - main.py: Entry point
    - data_loader.py: TrackingDataLoader class
    - renderer.py: FrameRenderer class  
    - app.py: VehicleTrackingVisualizer main application
"""

import customtkinter as ctk

# Set appearance mode and theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

from app import VehicleTrackingVisualizer


if __name__ == "__main__":
    app = VehicleTrackingVisualizer()
    app.mainloop()
