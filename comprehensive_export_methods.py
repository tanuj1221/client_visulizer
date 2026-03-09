# This file contains the comprehensive export methods to be added to app.py
# Insert after _plot_lane_comparison_pdf method

def _export_complete_analysis_report(self):
    """Export comprehensive analysis report with all visualizations, heatmaps, and statistics with explanations"""
    if not self.loader.tracking_data:
        self._show_message("Info", "Load tracking data first to generate comprehensive report"

)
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
            
            # Page 2: Report Guide - What each metric means
            self._create_report_guide_page(pdf)
            
            # Page 3-4: Detailed Statistics Text
            self._create_statistics_text_pages(pdf)
            
            # Page 5: Time Series Chart
            self._create_explained_chart_page(pdf, "time_series", 
                "Traffic Volume Over Time",
                "This chart shows the number of vehicles detected in each time interval (10-second bins).\n" +
                "Use this to identify: Peak traffic periods, Traffic flow patterns, Time-based trends.\n" +
                "Higher peaks indicate busier periods, while valleys show lighter traffic.")
            
            # Page 6: Vehicle Distribution
            self._create_explained_chart_page(pdf, "pie_chart",
                "Vehicle Type Distribution",
                "This pie chart breaks down all detected vehicles by type.\n" +
                "Vehicle types: Cars (passenger vehicles), Motorcycles (two-wheelers),\n" +
                "Buses (large passenger vehicles), Trucks (heavy commercial vehicles).\n" +
                "Use this to understand traffic composition and plan accordingly.")
            
            # Page 7: Direction Flow
            self._create_explained_chart_page(pdf, "bar_chart",
                "Directional Flow & Lane Analysis",
                "This chart shows vehicle movement between counting lines and/or lanes.\n" +
                "Format: 'Line A → Line B' means vehicles traveled from Line A to Line B.\n" +
                "Blue bars = Line-based counting, Orange bars = Lane-based distribution.\n" +
                "Use this to understand: Traffic flow directions, Lane usage patterns, Movement preferences.")
            
            # Page 8: Speed Distribution
            self._create_explained_chart_page(pdf, "speed_hist",
                "Vehicle Speed Distribution",
                "This histogram shows the distribution of vehicle speeds across all tracked vehicles.\n" +
                "Speed is measured in pixels per frame (relative to video resolution).\n" +
                "Red dashed line = Average speed. Higher values = faster movement.\n" +
                "Use this to: Identify speed patterns, Detect congestion (lower speeds), Find speed violations.")
            
            # Page 9: Cumulative Count
            self._create_explained_chart_page(pdf, "cumulative",
                "Cumulative Traffic Count",
                "This chart shows the total number of vehicles detected over time (cumulative sum).\n" +
                "Steep slopes = High traffic volume periods. Flat sections = Low activity periods.\n" +
                "The curve always increases as new vehicles are detected.\n" +
                "Use this to: Calculate total traffic volume, Identify growth rates, Compare time periods.")
            
            # Page 10: Lane Comparison (if available)
            if self.lane_manager.prototypes:
                self._create_explained_chart_page(pdf, "lane_comparison",
                    "Lane Traffic Comparison",
                    "This chart compares traffic volume across different lanes.\n" +
                    "Each bar represents one lane with its total vehicle count.\n" +
                    "Use this to: Identify heavily used lanes, Balance traffic distribution,\n" +
                    "Plan lane-specific improvements, Optimize traffic management.")
            
            # Pages 11-14: All Heatmap Types (if tracking data available)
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
            
            # Final Page: How to Use This Report
            self._create_usage_guide_page(pdf)
            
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
            f"• 6 Analysis Charts\n" +
            f"• 4 Heatmap Types\n" +
            f"• Field Explanations\n" +
            f"• Usage Guide\n\n" +
            f"File: {Path(file_path).name}")
    except Exception as e:
        import traceback
        self._show_message("Error", f"Failed to create comprehensive report:\n{str(e)}\n\n{traceback.format_exc()}")
