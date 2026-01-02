"""Stream Layout Analyzer - Detect facecam and gameplay regions using CV."""
import cv2
import mediapipe as mp
import numpy as np
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Dict
import logging

logger = logging.getLogger(__name__)


class LayoutDetectionError(Exception):
    """Layout detection failed."""
    pass


class StreamLayoutAnalyzer:
    """Analyze stream layout to detect facecam and gameplay regions."""
    
    def __init__(self):
        """Initialize MediaPipe face detection."""
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detector = self.mp_face_detection.FaceDetection(
            model_selection=1,  # 1 for full-range detection (better for small faces)
            min_detection_confidence=0.3  # Lower threshold for small/partially occluded faces
        )
    
    def analyze_vod_layout(self, vod_path: str, sample_frames: int = 30, debug_output_dir: Optional[str] = None) -> Dict:
        """Analyze VOD to detect stream layout.
        
        Args:
            vod_path: Path to VOD file
            sample_frames: Number of frames to sample for detection
            debug_output_dir: If provided, save annotated frames here for debugging
            
        Returns:
            dict with layout info:
            {
                "has_facecam": bool,
                "facecam_region": {"x": int, "y": int, "w": int, "h": int} or None,
                "gameplay_region": {"x": int, "y": int, "w": int, "h": int},
                "video_width": int,
                "video_height": int,
                "confidence": float
            }
            
        Raises:
            LayoutDetectionError: If analysis fails
        """
        # Create debug output directory if requested
        if debug_output_dir:
            debug_path = Path(debug_output_dir)
            debug_path.mkdir(parents=True, exist_ok=True)
        
        # Get video properties using ffprobe
        try:
            probe_cmd = [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height,nb_frames,duration",
                "-of", "csv=p=0",
                vod_path
            ]
            result = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                raise LayoutDetectionError(f"ffprobe failed: {result.stderr}")
            
            parts = result.stdout.strip().split(',')
            width = int(parts[0])
            height = int(parts[1])
            
            # Get duration for frame sampling
            duration_cmd = [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                vod_path
            ]
            duration_result = subprocess.run(duration_cmd, capture_output=True, text=True, timeout=10)
            duration = float(duration_result.stdout.strip())
            
            logger.info(f"Analyzing {width}x{height} video, duration {duration:.1f}s")
            
        except Exception as e:
            raise LayoutDetectionError(f"Failed to get video properties: {e}")
        
        # Extract sample frames using FFmpeg
        face_detections = []
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Calculate timestamps to sample
            timestamps = np.linspace(1, duration - 1, sample_frames)
            
            for i, timestamp in enumerate(timestamps):
                # Extract frame at this timestamp
                frame_file = temp_path / f"frame_{i:03d}.jpg"
                extract_cmd = [
                    "ffmpeg", "-ss", str(timestamp),
                    "-i", vod_path,
                    "-frames:v", "1",
                    "-q:v", "2",
                    str(frame_file),
                    "-y"
                ]
                
                result = subprocess.run(extract_cmd, capture_output=True, timeout=30)
                if result.returncode != 0:
                    logger.warning(f"Failed to extract frame at {timestamp:.1f}s")
                    continue
                
                # Read frame with OpenCV
                frame = cv2.imread(str(frame_file))
                if frame is None:
                    logger.warning(f"Failed to read extracted frame {frame_file}")
                    continue
                
                # Convert BGR to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect faces
                results = self.face_detector.process(rgb_frame)
                
                if results.detections:
                    for detection in results.detections:
                        bbox = detection.location_data.relative_bounding_box
                        face_box = {
                            "x": int(bbox.xmin * width),
                            "y": int(bbox.ymin * height),
                            "w": int(bbox.width * width),
                            "h": int(bbox.height * height),
                            "confidence": detection.score[0]
                        }
                        
                        # Filter out tiny faces (minimap icons, character portraits)
                        # Real streamer facecam is typically >80px
                        if face_box['w'] < 80 or face_box['h'] < 80:
                            logger.info(f"Frame {i} ({timestamp:.1f}s): Skipping small face {face_box['w']}x{face_box['h']} "
                                       f"at ({face_box['x']}, {face_box['y']}) - likely minimap/UI")
                            continue
                        
                        face_detections.append(face_box)
                        
                        logger.info(f"Frame {i} ({timestamp:.1f}s): Face detected at ({face_box['x']}, {face_box['y']}) "
                                   f"{face_box['w']}x{face_box['h']} confidence={face_box['confidence']:.2f}")
                        
                        # Draw debug visualization
                        if debug_output_dir:
                            cv2.rectangle(
                                frame,
                                (face_box['x'], face_box['y']),
                                (face_box['x'] + face_box['w'], face_box['y'] + face_box['h']),
                                (0, 255, 0), 3
                            )
                            cv2.putText(
                                frame,
                                f"Face {face_box['confidence']:.2f}",
                                (face_box['x'], face_box['y'] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (0, 255, 0), 2
                            )
                else:
                    logger.info(f"Frame {i} ({timestamp:.1f}s): No face detected")
                
                # Save debug frame
                if debug_output_dir:
                    debug_file = debug_path / f"frame_{i:03d}_{timestamp:.1f}s.jpg"
                    cv2.imwrite(str(debug_file), frame)
        
        if not face_detections:
            logger.warning("No facecam detected in any frames, using full frame as gameplay")
            return {
                "has_facecam": False,
                "facecam_region": None,
                "gameplay_region": {"x": 0, "y": 0, "w": width, "h": height},
                "video_width": width,
                "video_height": height,
                "confidence": 1.0
            }
        
        # Cluster face detections to find consistent facecam position
        facecam_region = self._cluster_face_detections(face_detections)
        
        # Determine gameplay region (everything except facecam)
        gameplay_region = self._determine_gameplay_region(
            width, height, facecam_region
        )
        
        avg_confidence = np.mean([d["confidence"] for d in face_detections])
        
        logger.info(f"Detected facecam at ({facecam_region['x']}, {facecam_region['y']}) "
                   f"{facecam_region['w']}x{facecam_region['h']} with confidence {avg_confidence:.2f}")
        
        return {
            "has_facecam": True,
            "facecam_region": facecam_region,
            "gameplay_region": gameplay_region,
            "video_width": width,
            "video_height": height,
            "confidence": float(avg_confidence)
        }
    
    def _cluster_face_detections(self, detections: list[Dict]) -> Dict:
        """Cluster face detections to find the persistent facecam (not game characters).
        
        Groups nearby faces into clusters, then picks the best cluster based on:
        1. Largest average face size (streamer vs minimap)
        2. Bottom-right quadrant preference (typical facecam location)
        3. Most consistent detections
        
        Args:
            detections: List of face detection dicts with x, y, w, h, confidence
            
        Returns:
            dict with x, y, w, h of facecam region
        """
        # Group detections by spatial proximity
        # Faces within 200px of each other are considered the same face
        clusters = []
        cluster_threshold = 200
        
        for detection in detections:
            det_center_x = detection['x'] + detection['w'] / 2
            det_center_y = detection['y'] + detection['h'] / 2
            
            # Find existing cluster within threshold
            found_cluster = False
            for cluster in clusters:
                cluster_center_x = np.mean([d['x'] + d['w']/2 for d in cluster])
                cluster_center_y = np.mean([d['y'] + d['h']/2 for d in cluster])
                
                distance = np.sqrt(
                    (det_center_x - cluster_center_x)**2 + 
                    (det_center_y - cluster_center_y)**2
                )
                
                if distance < cluster_threshold:
                    cluster.append(detection)
                    found_cluster = True
                    break
            
            if not found_cluster:
                clusters.append([detection])
        
        # Score clusters by: size (primary), count (secondary), bottom-right preference
        def score_cluster(cluster):
            avg_size = np.mean([d['w'] * d['h'] for d in cluster])
            count = len(cluster)
            
            # Prefer bottom-right quadrant (typical streamer facecam location)
            avg_x = np.mean([d['x'] for d in cluster])
            avg_y = np.mean([d['y'] for d in cluster])
            
            # Assume 1920x1080 typical stream resolution
            # Bottom-right = x > 960, y > 540
            bottom_right_bonus = 1.5 if avg_x > 960 and avg_y > 540 else 1.0
            
            # Size is most important (avoid minimap), then consistency
            return (avg_size * bottom_right_bonus) + (count * 100)
        
        best_cluster = max(clusters, key=score_cluster)
        
        avg_size = np.mean([d['w'] * d['h'] for d in best_cluster])
        logger.info(f"Found {len(clusters)} face clusters, using best: {len(best_cluster)} detections, "
                   f"avg size {avg_size:.0f}px²")
        
        # Use median of best cluster
        x_vals = [d["x"] for d in best_cluster]
        y_vals = [d["y"] for d in best_cluster]
        w_vals = [d["w"] for d in best_cluster]
        h_vals = [d["h"] for d in best_cluster]
        
        median_x = int(np.median(x_vals))
        median_y = int(np.median(y_vals))
        median_w = int(np.median(w_vals))
        median_h = int(np.median(h_vals))
        
        # Add padding to capture full facecam overlay (borders, branding, etc)
        padding_factor = 3.5
        padded_w = int(median_w * padding_factor)
        padded_h = int(median_h * padding_factor)
        
        # Keep square aspect ratio
        final_size = max(padded_w, padded_h)
        
        # Center the padded box around the median face center
        center_x = median_x + median_w // 2
        center_y = median_y + median_h // 2
        
        final_x = max(0, center_x - final_size // 2)
        final_y = max(0, center_y - final_size // 2)
        
        return {
            "x": final_x,
            "y": final_y,
            "w": final_size,
            "h": final_size
        }
    
    def _determine_gameplay_region(
        self,
        video_width: int,
        video_height: int,
        facecam_region: Dict
    ) -> Dict:
        """Determine gameplay region with generous capture area.
        
        Captures a WIDER region than strict 9:16 aspect ratio to give room for
        zoom effects in post-processing. Uses full height to capture game UI
        (ability bar, items, etc.) at the bottom.
        
        The final 9:16 crop will be positioned during FFmpeg assembly to avoid
        overlapping with the facecam.
        
        Args:
            video_width: Video width
            video_height: Video height
            facecam_region: Facecam bounding box
            
        Returns:
            dict with x, y, w, h of gameplay region
        """
        # Use full height to capture UI elements at bottom
        crop_height = video_height
        
        # Capture 1.5x wider than strict 9:16 aspect ratio
        # Standard 9:16 of 1080p = 607px, we'll use ~910px instead
        base_width = int(crop_height * (9 / 16))
        crop_width = int(base_width * 1.5)
        crop_width = min(crop_width, video_width)
        
        # Position to avoid facecam
        # If facecam is on right (x > 50%), shift gameplay left
        facecam_center_x = facecam_region['x'] + facecam_region['w'] / 2
        
        if facecam_center_x > video_width * 0.5:
            # Facecam on right - position gameplay toward left
            crop_x = int(video_width * 0.2)
        else:
            # Facecam on left - position gameplay toward right
            crop_x = video_width - crop_width - int(video_width * 0.2)
        
        # Clamp to bounds
        crop_x = max(0, min(crop_x, video_width - crop_width))
        
        return {
            "x": crop_x,
            "y": 0,
            "w": crop_width,
            "h": crop_height
        }
    
    def generate_ffmpeg_crop(
        self,
        layout: Dict,
        target_width: int = 1080,
        target_height: int = 1920,
        creator_name: str = None
    ) -> str:
        """Generate FFmpeg filter string with polished facecam and creator overlay.
        
        Creates a blurred background for facecam with sharp center crop overlay,
        adds creator name text at the gameplay/facecam boundary.
        
        Args:
            layout: Layout detection result
            target_width: Output width (default 1080 for 9:16)
            target_height: Output height (default 1920 for 9:16)
            creator_name: Creator/streamer name for overlay
            
        Returns:
            FFmpeg filter_complex string
        """
        if not layout["has_facecam"]:
            # Simple center crop
            gameplay = layout["gameplay_region"]
            return f"crop={gameplay['w']}:{gameplay['h']}:{gameplay['x']}:{gameplay['y']},scale={target_width}:{target_height}"
        
        facecam = layout["facecam_region"]
        gameplay = layout["gameplay_region"]
        
        # Facecam takes top 30%, gameplay bottom 70%
        facecam_height = int(target_height * 0.3)
        gameplay_height = target_height - facecam_height
        
        # === FACECAM PROCESSING ===
        # Create blurred background (full facecam region)
        # and sharp center crop (tighter, just the face/overlay)
        
        # Tighter crop for sharp overlay: 70% of detected region (removes background)
        tight_size = int(facecam['h'] * 0.7)
        tight_x = facecam['x'] + (facecam['w'] - tight_size) // 2
        tight_y = facecam['y'] + (facecam['h'] - tight_size) // 2
        
        # Blur background: use full detected region, blur heavily, scale to fill
        # Sharp overlay: use tight crop, scale proportionally, center on background
        sharp_size = int(facecam_height * 0.85)  # 85% of facecam section height
        
        # === GAMEPLAY PROCESSING ===
        gameplay_aspect = target_width / gameplay_height
        gameplay_crop_w = int(gameplay['h'] * gameplay_aspect)
        gameplay_crop_x = gameplay['x'] + (gameplay['w'] - gameplay_crop_w) // 2
        gameplay_crop_y = gameplay['y']
        gameplay_crop_h = gameplay['h']
        gameplay_crop_x = max(0, min(gameplay_crop_x, layout['video_width'] - gameplay_crop_w))
        
        # Build filter chain
        filter_parts = [
            # [bg] Blurred background for facecam (reduced from 20 to 5 for 4x speedup)
            f"[0:v]crop={facecam['w']}:{facecam['h']}:{facecam['x']}:{facecam['y']},"
            f"boxblur=5:2,scale={target_width}:{facecam_height}[bg]",
            
            # [sharp] Sharp center crop
            f"[0:v]crop={tight_size}:{tight_size}:{tight_x}:{tight_y},"
            f"scale={sharp_size}:{sharp_size}[sharp]",
            
            # Overlay sharp on blurred background
            f"[bg][sharp]overlay=(W-w)/2:(H-h)/2[facecam]",
            
            # Gameplay
            f"[0:v]crop={gameplay_crop_w}:{gameplay_crop_h}:{gameplay_crop_x}:{gameplay_crop_y},"
            f"scale={target_width}:{gameplay_height}[gameplay]",
            
            # Stack vertically
            "[facecam][gameplay]vstack[stacked]"
        ]
        
        # Add creator name text overlay if provided
        if creator_name:
            # Position at the seam between facecam and gameplay
            text_y = facecam_height - 30  # 30px above the seam
            filter_parts.append(
                f"[stacked]drawtext=text='{creator_name}':"
                f"fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
                f"fontsize=32:fontcolor=white:borderw=3:bordercolor=black:"
                f"x=(w-text_w)/2:y={text_y}[v]"
            )
        else:
            filter_parts.append("[stacked]copy[v]")
        
        return ";".join(filter_parts)


def analyze_stream_layout(vod_path: str) -> Dict:
    """Convenience function to analyze stream layout.
    
    Args:
        vod_path: Path to VOD file
        
    Returns:
        Layout dict
    """
    analyzer = StreamLayoutAnalyzer()
    return analyzer.analyze_vod_layout(vod_path)
