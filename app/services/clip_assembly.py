"""M9: Clip Assembly Service

Extract clips from VOD based on story timestamps and concatenate into raw short.
"""
import subprocess
import os
import json
from pathlib import Path
from uuid import UUID
from typing import Optional, TYPE_CHECKING
from sqlalchemy.orm import Session
import logging

from datetime import datetime

from app.db.models import Story, AssembledClip, SessionVOD
from app.config import settings

# Lazy import to avoid MediaPipe GPU initialization in Docker
if TYPE_CHECKING:
    from app.services.stream_layout_analyzer import StreamLayoutAnalyzer


logger = logging.getLogger(__name__)


class ClipAssemblyError(Exception):
    """Clip assembly failed."""
    pass


CLIP_EXTRACT_CMD_SIMPLE = [
    "ffmpeg", "-i", "{input}",
    "-ss", "{start}",
    "-t", "{duration}",
    "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920",
    "-c:v", "libx264",
    "-preset", "fast",
    "-crf", "23",
    "-c:a", "aac",
    "-b:a", "128k",
    "{output}",
    "-y"
]

CLIP_EXTRACT_CMD_FACECAM_SPLIT = [
    "ffmpeg", "-i", "{input}",
    "-ss", "{start}",
    "-t", "{duration}",
    "-filter_complex",
    "[0:v]crop=320:240:1600:880,scale=1080:576[facecam];"  # Extract facecam from bottom-right, scale to top 30%
    "[0:v]crop=1600:900:0:0,scale=1080:1344[gameplay];"   # Extract gameplay area, scale to bottom 70%
    "[facecam][gameplay]vstack[v]",                        # Stack vertically
    "-map", "[v]",
    "-map", "0:a",
    "-c:v", "libx264",
    "-preset", "ultrafast",  # Much faster encoding for intermediate files
    "-crf", "23",
    "-c:a", "copy",  # Just copy audio, no re-encode
    "{output}",
    "-y"
]

CONCAT_CMD = [
    "ffmpeg",
    "-f", "concat",
    "-safe", "0",
    "-i", "{concat_file}",
    "-c", "copy",
    "{output}",
    "-y"
]


class ClipAssemblyService:
    """Service for assembling video clips from VOD."""
    
    def __init__(self, output_dir: str = None):
        """Initialize clip assembly service.
        
        Args:
            output_dir: Directory for output files (defaults to settings.OUTPUT_DIR)
        """
        self.output_dir = Path(output_dir or settings.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._layout_analyzer = None  # Lazy init to avoid MediaPipe loading on import
    
    @property
    def layout_analyzer(self):
        """Lazy-load layout analyzer to avoid MediaPipe issues in Docker."""
        if self._layout_analyzer is None:
            from app.services.stream_layout_analyzer import StreamLayoutAnalyzer
            self._layout_analyzer = StreamLayoutAnalyzer()
        return self._layout_analyzer
    
    def assemble_clips(self, story_id: UUID, db: Session, execution_id: UUID = None) -> dict:
        """Extract clips from VOD and concatenate into raw short.
        
        Args:
            story_id: Story UUID
            db: Database session
            execution_id: Optional execution ID for progress tracking
            
        Returns:
            dict with output_path, duration_sec, clip_count
            
        Raises:
            ClipAssemblyError: If assembly fails
        """
        # Initialize progress at 0% - no work done yet
        if execution_id:
            from app.db.helpers import update_operation_progress
            update_operation_progress(db, execution_id, {
                "stage": "initializing",
                "progress_percent": 0.0
            })
        
        # Get story
        story = db.query(Story).filter(Story.story_id == story_id).first()
        if not story:
            raise ClipAssemblyError(f"Story not found: {story_id}")
        
        # Get VOD from parent session
        vod = db.query(SessionVOD).filter(
            SessionVOD.session_id == story.parent_session_id
        ).first()
        if not vod:
            raise ClipAssemblyError(f"VOD not found for parent session: {story.parent_session_id}")
        
        # Update progress: fetching VOD
        if execution_id:
            update_operation_progress(db, execution_id, {
                "stage": "fetching_vod",
                "progress_percent": 5.0
            })
        
        # Download VOD if needed
        vod_path = self._get_or_download_vod(vod.vod_url, story.parent_session_id)
        
        # Detect or retrieve layout metadata (facecam/gameplay regions)
        layout_metadata = self._get_layout_metadata(vod, vod_path, db)
        
        # Validate story timestamps
        if story.start_sec < 0 or story.end_sec <= story.start_sec:
            raise ClipAssemblyError(
                f"Invalid story timestamps: start={story.start_sec}, end={story.end_sec}"
            )
        
        # Output path for assembled clip
        output_path = str(self.output_dir / f"raw_{story_id}.mp4")
        
        # Clean up existing output file from previous run to prevent locks
        if os.path.exists(output_path):
            logger.warning(f"Output file already exists, removing: {output_path}")
            os.remove(output_path)
        
        # Create temp directory for clips
        temp_dir = self.output_dir / f"temp_{story_id}"
        
        # Clean up any existing temp directory from previous failed runs
        if temp_dir.exists():
            import shutil
            logger.warning(f"Temp directory already exists, cleaning up: {temp_dir}")
            shutil.rmtree(temp_dir)
        
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Update progress: about to start FFmpeg extraction
        if execution_id:
            update_operation_progress(db, execution_id, {
                "stage": "starting_extraction",
                "progress_percent": 10.0,
                "message": "Starting FFmpeg clip extraction"
            })
        
        try:
            # For now, extract single clip from start_sec to end_sec
            # TODO: Support multiple moments when story schema includes source_moments array
            clip_path = temp_dir / "clip_0.mp4"
            self._extract_clip(
                vod_path=vod_path,
                start_sec=story.start_sec,
                duration_sec=story.duration_sec,
                output_path=str(clip_path),
                layout_metadata=layout_metadata,
                db=db,
                execution_id=execution_id
            )
            
            # Update progress: clip extracted, finalizing
            if execution_id:
                from app.db.helpers import update_operation_progress
                update_operation_progress(db, execution_id, {
                    "stage": "finalizing",
                    "progress_percent": 90.0
                })
            
            # For single clip, just copy it
            # TODO: Implement concat when we have multiple moments
            import shutil
            shutil.copy(str(clip_path), output_path)
            
            # Validate output
            if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
                raise ClipAssemblyError(f"Output file invalid: {output_path}")
            
            # Save to database (atomic upsert for reruns - avoids race conditions)
            from sqlalchemy.dialects.postgresql import insert as pg_insert
            stmt = pg_insert(AssembledClip).values(
                story_id=story_id,
                video_path=output_path,
                duration_sec=story.duration_sec,
                assembled_at=datetime.utcnow()
            ).on_conflict_do_update(
                index_elements=['story_id'],
                set_={
                    'video_path': output_path,
                    'duration_sec': story.duration_sec,
                    'assembled_at': datetime.utcnow()
                }
            )
            db.execute(stmt)
            db.commit()
            
            logger.info(f"Assembled clip for story {story_id}: {output_path}")
            
            return {
                "video_path": output_path,
                "duration_sec": float(story.duration_sec)
            }
            
        finally:
            # Cleanup temp directory
            import shutil
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
    
    def _extract_clip(
        self,
        vod_path: str,
        start_sec: float,
        duration_sec: float,
        output_path: str,
        layout_metadata: Optional[dict] = None,
        db: Session = None,
        execution_id: UUID = None
    ) -> None:
        """Extract single clip from VOD using two-step process.
        
        Step 1: Fast extraction of raw segment with -c copy (5-10s)
        Step 2: Apply complex filters to small temp file (2-3min vs 10+ min)
        
        This approach is ~3-5x faster than applying filters during extraction
        because FFmpeg doesn't need to decode from start to seek point.
        
        Args:
            vod_path: Path to source VOD
            start_sec: Start timestamp in seconds
            duration_sec: Duration in seconds (actual clip length, not fixed)
            output_path: Output file path
            layout_metadata: Layout detection results with facecam/gameplay regions
            db: Database session for progress tracking
            execution_id: Execution ID for progress tracking
            
        Raises:
            ClipAssemblyError: If extraction fails
        """
        if not os.path.exists(vod_path):
            raise ClipAssemblyError(f"VOD not found: {vod_path}")
        
        if start_sec < 0 or duration_sec <= 0:
            raise ClipAssemblyError(
                f"Invalid timing: start={start_sec}, duration={duration_sec}"
            )
        
        # === STEP 1: Fast extract raw segment (no filters, just copy) ===
        temp_dir = os.path.dirname(output_path)
        temp_raw_clip = os.path.join(temp_dir, f"raw_{os.path.basename(output_path)}")
        
        logger.info(f"Step 1/2: Fast-extracting {duration_sec}s segment at {start_sec}s (no filters)")
        
        # Use -ss BEFORE -i for input seeking (much faster)
        extract_cmd = [
            "ffmpeg",
            "-ss", str(start_sec),  # Seek before input (fast)
            "-i", vod_path,
            "-t", str(duration_sec),
            "-c", "copy",  # Bitstream copy, no re-encoding
            temp_raw_clip,
            "-y"
        ]
        
        try:
            extract_result = subprocess.run(
                extract_cmd,
                capture_output=True,
                timeout=60,  # Should be very fast with -c copy
                text=True
            )
            
            if extract_result.returncode != 0:
                raise ClipAssemblyError(
                    f"Fast extraction failed: {extract_result.stderr}"
                )
            
            if not os.path.exists(temp_raw_clip) or os.path.getsize(temp_raw_clip) == 0:
                raise ClipAssemblyError(f"Fast extraction produced invalid file: {temp_raw_clip}")
            
            raw_size_mb = os.path.getsize(temp_raw_clip) / 1024 / 1024
            logger.info(f"Step 1/2: Extracted raw segment ({raw_size_mb:.1f}MB)")
            
        except subprocess.TimeoutExpired:
            raise ClipAssemblyError("Fast extraction timed out (should take <60s)")
        
        # === STEP 2: Apply filters to small temp file ===
        logger.info(f"Step 2/2: Applying filters to {duration_sec}s segment")
        
        try:
            # Build FFmpeg command based on layout detection
            if layout_metadata and layout_metadata.get('has_facecam'):
                # Use CV-detected regions for facecam/gameplay split with creator overlay
                creator_name = "MINISHCAP1"
                filter_str = self.layout_analyzer.generate_ffmpeg_crop(
                    layout_metadata,
                    creator_name=creator_name
                )
                
                cmd = [
                    "ffmpeg", "-i", temp_raw_clip,
                    "-filter_complex", filter_str,
                    "-map", "[v]",
                    "-map", "0:a",
                    "-c:v", "libx264",
                    "-preset", "ultrafast",
                    "-crf", "23",
                    "-c:a", "copy",
                    output_path,
                    "-y"
                ]
                logger.info(f"Applying CV-detected facecam/gameplay split to temp file")
            else:
                # Fallback to simple center crop
                cmd = [
                    arg.format(
                        input=temp_raw_clip,
                        start=0,  # Already extracted, start at beginning
                        duration=duration_sec,
                        output=output_path
                    ) for arg in CLIP_EXTRACT_CMD_SIMPLE
                ]
                logger.info(f"Applying simple 9:16 center crop to temp file")
            
            # Execute with progress tracking if execution_id provided
            if execution_id and db:
                from app.services.ffmpeg_utils import run_ffmpeg_with_progress
                result = run_ffmpeg_with_progress(
                    cmd,
                    db,
                    execution_id,
                    duration_sec,
                    timeout=600  # Should be much faster on small file
                )
            else:
                # Fallback to simple execution (for testing/scripts)
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    timeout=600,
                    text=True
                )
                
                if result.returncode != 0:
                    raise ClipAssemblyError(
                        f"Filter application failed (code {result.returncode}): {result.stderr}"
                    )
            
        finally:
            # Clean up temp raw clip
            if os.path.exists(temp_raw_clip):
                try:
                    os.remove(temp_raw_clip)
                    logger.debug(f"Cleaned up temp raw clip: {temp_raw_clip}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temp file {temp_raw_clip}: {e}")
        
        # Validate output
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise ClipAssemblyError(f"Output clip invalid: {output_path}")
        
        mode = "CV-detected facecam/gameplay" if layout_metadata and layout_metadata.get('has_facecam') else "simple 9:16 crop"
        logger.info(f"Extracted clip ({mode}): {output_path} ({duration_sec}s from {start_sec}s)")
    
    def _get_layout_metadata(self, vod: SessionVOD, vod_path: str, db: Session) -> Optional[dict]:
        """Get or detect stream layout metadata.
        
        Checks if layout metadata is already cached in DB. If not, runs CV detection
        and saves result for future clips. Falls back to standard streamer layout
        if detection is unavailable.
        
        Args:
            vod: SessionVOD database object
            vod_path: Path to local VOD file
            db: Database session
            
        Returns:
            Layout metadata dict or None if detection fails
        """
        # Check cache
        if vod.layout_metadata:
            logger.info("Using cached layout metadata from database")
            return vod.layout_metadata
        
        # Skip CV detection in Docker/headless environments (MediaPipe GPU hangs)
        import os
        skip_cv = (
            os.environ.get('SKIP_LAYOUT_DETECTION', '').lower() in ('1', 'true', 'yes') or
            os.path.exists('/.dockerenv') or 
            os.environ.get('DOCKER_CONTAINER')
        )
        
        if skip_cv:
            logger.info("CV detection unavailable in Docker, using default streamer layout")
            # Default layout for typical 1920x1080 streams with facecam in bottom-right
            # This works for most League of Legends streamers
            default_layout = {
                "has_facecam": True,
                "facecam_region": {
                    "x": 1540,  # Bottom-right corner
                    "y": 750,
                    "w": 350,
                    "h": 300
                },
                "gameplay_region": {
                    "x": 200,
                    "y": 0,
                    "w": 1520,
                    "h": 1080
                },
                "video_width": 1920,
                "video_height": 1080,
                "confidence": 0.8,
                "source": "default_streamer_layout"
            }
            
            # Cache it
            vod.layout_metadata = default_layout
            db.commit()
            
            logger.info("Using default facecam layout for 1920x1080 stream")
            return default_layout
        
        # Run detection (imports lazy-loaded here)
        try:
            from app.services.stream_layout_analyzer import LayoutDetectionError
            logger.info(f"Running CV layout detection on {vod_path}...")
            layout_data = self.layout_analyzer.analyze_vod_layout(vod_path)
            
            # Save to database
            vod.layout_metadata = layout_data
            db.commit()
            
            logger.info(f"Layout detected and cached: facecam={layout_data.get('has_facecam')}, "
                       f"confidence={layout_data.get('confidence', 0):.2f}")
            
            return layout_data
            
        except Exception as e:
            # Catch all exceptions since LayoutDetectionError may not be imported if skipped
            logger.warning(f"Layout detection failed: {e}. Falling back to simple crop.")
            return None
        except Exception as e:
            logger.warning(f"Unexpected layout detection error: {e}. Falling back to simple crop.")
            return None
    
    def _concatenate_clips(self, clip_paths: list[str], output_path: str) -> None:
        """Concatenate multiple clips into single video.
        
        Args:
            clip_paths: List of clip file paths
            output_path: Output file path
            
        Raises:
            ClipAssemblyError: If concatenation fails
        """
        if not clip_paths:
            raise ClipAssemblyError("No clips to concatenate")
        
        # Create concat list file
        concat_list_path = str(Path(output_path).parent / "concat_list.txt")
        try:
            with open(concat_list_path, 'w') as f:
                for clip_path in clip_paths:
                    if not os.path.exists(clip_path):
                        raise ClipAssemblyError(f"Clip not found: {clip_path}")
                    f.write(f"file '{clip_path}'\n")
            
            # Build command
            cmd = [
                arg.format(
                    concat_file=concat_list_path,
                    output=output_path
                ) for arg in CONCAT_CMD
            ]
            
            # Execute
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    timeout=180,
                    text=True
                )
            except subprocess.TimeoutExpired:
                raise ClipAssemblyError(f"Concatenation timed out after 180s")
            
            if result.returncode != 0:
                raise ClipAssemblyError(
                    f"FFmpeg concat failed (code {result.returncode}): {result.stderr}"
                )
            
            logger.info(f"Concatenated {len(clip_paths)} clips into {output_path}")
            
        finally:
            # Cleanup concat list
            if os.path.exists(concat_list_path):
                os.remove(concat_list_path)
    
    def _get_or_download_vod(self, vod_url: str, session_id: UUID) -> str:
        """Get cached VOD or download from URL.
        
        Args:
            vod_url: VOD URL (YouTube, Twitch, etc.)
            session_id: Session UUID for organizing downloads
            
        Returns:
            Path to local VOD file
            
        Raises:
            ClipAssemblyError: If download fails
        """
        # Check if already downloaded
        vod_dir = self.output_dir.parent / "uploads" / str(session_id)
        vod_dir.mkdir(parents=True, exist_ok=True)
        
        # Look for existing video file
        for ext in ['.mp4', '.mkv', '.webm']:
            vod_path = vod_dir / f"vod{ext}"
            if vod_path.exists():
                logger.info(f"Using cached VOD: {vod_path}")
                return str(vod_path)
        
        # Download using yt-dlp
        output_template = str(vod_dir / "vod.%(ext)s")
        
        cmd = [
            "yt-dlp",
            "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "--merge-output-format", "mp4",
            "-o", output_template,
            vod_url
        ]
        
        logger.info(f"Downloading VOD from {vod_url}...")
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=6000,  # 10 minutes max
                text=True
            )
        except subprocess.TimeoutExpired:
            raise ClipAssemblyError(f"VOD download timed out after 600s")
        
        if result.returncode != 0:
            raise ClipAssemblyError(
                f"yt-dlp download failed (code {result.returncode}): {result.stderr}"
            )
        
        # Find downloaded file
        for ext in ['.mp4', '.mkv', '.webm']:
            vod_path = vod_dir / f"vod{ext}"
            if vod_path.exists():
                logger.info(f"Downloaded VOD: {vod_path}")
                return str(vod_path)
        
        raise ClipAssemblyError(f"VOD file not found after download: {vod_dir}")


def create_clip_assembly_service() -> ClipAssemblyService:
    """Factory function for clip assembly service."""
    return ClipAssemblyService()
