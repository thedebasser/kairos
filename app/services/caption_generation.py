"""M10: Caption Generation Service

Generate caption text for key moments using LLM and burn into video using FFmpeg.
"""
import subprocess
import os
import json
from pathlib import Path
from uuid import UUID
from typing import Optional
from sqlalchemy.orm import Session
from pydantic import BaseModel
import logging

from app.db.models import Story, CaptionedShort, AssembledClip, Caption
from app.config import settings
from litellm import completion


logger = logging.getLogger(__name__)


class CaptionGenerationError(Exception):
    """Caption generation failed."""
    pass


class CaptionText(BaseModel):
    """Caption text with timing."""
    text: str
    start_sec: float
    duration_sec: float = 2.0


class CaptionGenerationResult(BaseModel):
    """LLM caption generation result."""
    captions: list[CaptionText]


# Default font paths with fallback
CUSTOM_FONT_PATH = "/app/assets/fonts/Impact.ttf"
FALLBACK_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _get_font_path() -> str:
    """Get available font path with fallback."""
    if Path(CUSTOM_FONT_PATH).exists():
        return CUSTOM_FONT_PATH
    logger.warning(f"Custom font not found at {CUSTOM_FONT_PATH}, using system fallback")
    return FALLBACK_FONT_PATH


CAPTION_STYLE = {
    "fontfile": _get_font_path(),
    "fontsize": 48,
    "fontcolor": "white",
    "borderw": 3,
    "bordercolor": "black",
    "x": "(w-text_w)/2",  # Center horizontally
    "y": "h-th-50"  # Bottom of screen
}


class CaptionGenerationService:
    """Service for generating and burning captions into video."""
    
    def __init__(self, output_dir: str = None, font_path: str = None):
        """Initialize caption generation service.
        
        Args:
            output_dir: Directory for output files (defaults to settings.OUTPUT_DIR)
            font_path: Custom font path (defaults to CUSTOM_FONT_PATH with fallback)
        """
        self.output_dir = Path(output_dir or settings.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set font path with validation
        if font_path and Path(font_path).exists():
            self.font_path = font_path
        else:
            self.font_path = _get_font_path()
        
        logger.info(f"CaptionGenerationService initialized with font: {self.font_path}")
    
    def add_captions(self, story_id: UUID, db: Session, execution_id: UUID = None) -> dict:
        """Generate caption text via LLM and burn into video.
        
        Args:
            story_id: Story UUID
            db: Database session
            execution_id: Optional execution ID for progress tracking
            
        Returns:
            dict with output_path, caption_count
            
        Raises:
            CaptionGenerationError: If generation fails
        """
        # Get story
        story = db.query(Story).filter(Story.story_id == story_id).first()
        if not story:
            raise CaptionGenerationError(f"Story not found: {story_id}")
        
        # Get assembled clip
        assembled = db.query(AssembledClip).filter(
            AssembledClip.story_id == story_id
        ).first()
        if not assembled:
            raise CaptionGenerationError(f"Assembled clip not found for story: {story_id}")
        
        raw_short_path = assembled.video_path
        if not os.path.exists(raw_short_path):
            raise CaptionGenerationError(f"Raw short not found: {raw_short_path}")
        
        # Get captions from parent session
        captions_obj = db.query(Caption).filter(
            Caption.session_id == story.parent_session_id
        ).first()
        if not captions_obj:
            raise CaptionGenerationError(
                f"Captions not found for parent session: {story.parent_session_id}"
            )
        
        # Update progress: generating captions with LLM
        if execution_id:
            from app.db.helpers import update_operation_progress
            update_operation_progress(db, execution_id, {
                "stage": "generating_text",
                "progress_percent": 20.0
            })
        
        # Generate caption text via LLM
        caption_result = self._generate_caption_text(story, captions_obj)
        
        # Update progress: burning captions into video
        if execution_id:
            from app.db.helpers import update_operation_progress
            update_operation_progress(db, execution_id, {
                "stage": "burning_captions",
                "progress_percent": 60.0
            })
        
        # Burn captions into video
        output_path = str(self.output_dir / f"captioned_{story_id}.mp4")
        
        # Clean up existing output file to prevent locks
        if os.path.exists(output_path):
            logger.warning(f"Output file already exists, removing: {output_path}")
            os.remove(output_path)
        self._burn_captions(raw_short_path, caption_result.captions, output_path)
        
        # Save to database (atomic upsert for reruns)
        caption_data = {
            "captions": [
                {"text": c.text, "start_sec": c.start_sec, "duration_sec": c.duration_sec}
                for c in caption_result.captions
            ]
        }
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        from datetime import datetime
        stmt = pg_insert(CaptionedShort).values(
            story_id=story_id,
            video_path=output_path,
            caption_data=caption_data,
            generated_at=datetime.utcnow()
        ).on_conflict_do_update(
            index_elements=['story_id'],
            set_={
                'video_path': output_path,
                'caption_data': caption_data,
                'generated_at': datetime.utcnow()
            }
        )
        db.execute(stmt)
        db.commit()
        
        logger.info(f"Generated {len(caption_result.captions)} captions for story {story_id}")
        
        return {
            "video_path": output_path,
            "caption_count": len(caption_result.captions)
        }
    
    def _generate_caption_text(self, story: Story, captions: Caption) -> CaptionGenerationResult:
        """Generate caption text using LLM.
        
        Args:
            story: Story object
            captions: Caption object with segments
            
        Returns:
            CaptionGenerationResult with caption texts and timings
            
        Raises:
            CaptionGenerationError: If LLM call fails
        """
        # Get relevant transcript snippet from segments
        transcript_snippet = self._extract_transcript_snippet(
            captions.segments,
            float(story.start_sec),
            float(story.end_sec)
        )
        
        prompt = f"""Generate 3-5 caption phrases for this short video clip.

STORY: {story.title}
BRIEF: {story.brief}
DURATION: {float(story.duration_sec)}s
HOOK: {story.hook}
PAYOFF: {story.payoff}

TRANSCRIPT CONTEXT:
{transcript_snippet}

RULES:
- 2-6 words per caption
- High-energy, attention-grabbing
- Match story beats (hook → payoff)
- Time captions to key moments
- Start first caption at 0s
- Space captions evenly across duration
- Each caption shows for 2 seconds

OUTPUT: JSON with captions array, each with text, start_sec, duration_sec=2.0
Example: {{"captions": [{{"text": "NO WAY", "start_sec": 0.5, "duration_sec": 2.0}}]}}
"""
        
        try:
            response = completion(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.7,
                timeout=30
            )
            
            content = response.choices[0].message.content
            data = json.loads(content)
            
            # Validate response
            result = CaptionGenerationResult(**data)
            
            if not result.captions:
                raise CaptionGenerationError("LLM returned no captions")
            
            logger.info(f"Generated {len(result.captions)} caption texts via LLM")
            return result
            
        except json.JSONDecodeError as e:
            raise CaptionGenerationError(f"LLM response invalid JSON: {e}")
        except Exception as e:
            raise CaptionGenerationError(f"LLM caption generation failed: {e}")
    
    def _extract_transcript_snippet(
        self,
        segments: dict,
        start_sec: float,
        end_sec: float,
        context_sec: float = 5.0
    ) -> str:
        """Extract relevant portion of transcript for story timeframe.
        
        Args:
            segments: Segments dict/list from captions
            start_sec: Story start time
            end_sec: Story end time
            context_sec: Extra context before/after
            
        Returns:
            Formatted transcript snippet
        """
        # Handle segments as dict or list
        if isinstance(segments, dict):
            segment_list = segments.get("segments", [])
        else:
            segment_list = segments if isinstance(segments, list) else []
        
        if not segment_list:
            return "(No transcript available)"
        
        # Filter segments within timeframe (with context)
        relevant = []
        for seg in segment_list:
            seg_start = seg.get("start", 0)
            seg_end = seg.get("end", 0)
            
            # Check if segment overlaps with story timeframe (with context)
            if seg_end >= (start_sec - context_sec) and seg_start <= (end_sec + context_sec):
                relevant.append(seg)
        
        if not relevant:
            return "(No transcript in timeframe)"
        
        # Format transcript
        lines = []
        for seg in relevant[:10]:  # Limit to 10 segments
            text = seg.get("text", "").strip()
            timestamp = seg.get("start", 0)
            lines.append(f"[{timestamp:.1f}s] {text}")
        
        return "\n".join(lines)
    
    def _burn_captions(
        self,
        input_path: str,
        captions: list[CaptionText],
        output_path: str
    ) -> None:
        """Burn captions into video using FFmpeg drawtext.
        
        Args:
            input_path: Input video path
            captions: List of caption texts with timings
            output_path: Output video path
            
        Raises:
            CaptionGenerationError: If burning fails
        """
        if not captions:
            raise CaptionGenerationError("No captions to burn")
        
        # Build drawtext filter for each caption
        drawtext_filters = []
        for cap in captions:
            # Escape special characters for FFmpeg drawtext
            # Need to escape: single quotes, colons, backslashes
            safe_text = cap.text.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
            
            filter_str = (
                f"drawtext="
                f"text='{safe_text}':"
                f"fontfile={CAPTION_STYLE['fontfile']}:"
                f"fontsize={CAPTION_STYLE['fontsize']}:"
                f"fontcolor={CAPTION_STYLE['fontcolor']}:"
                f"borderw={CAPTION_STYLE['borderw']}:"
                f"bordercolor={CAPTION_STYLE['bordercolor']}:"
                f"x={CAPTION_STYLE['x']}:"
                f"y={CAPTION_STYLE['y']}:"
                f"enable='between(t,{cap.start_sec},{cap.start_sec + cap.duration_sec})'"
            )
            drawtext_filters.append(filter_str)
        
        # Chain multiple drawtext filters using comma (each is a separate filter in the chain)
        vf_filter = ",".join(drawtext_filters)
        
        # Build FFmpeg command with faster encoding
        cmd = [
            "ffmpeg",
            "-i", input_path,
            "-vf", vf_filter,
            "-c:v", "libx264",  # Use H.264 encoder
            "-preset", "fast",  # Faster encoding preset
            "-crf", "23",  # Constant quality
            "-c:a", "copy",  # Copy audio without re-encoding
            "-y",
            output_path
        ]
        
        # Execute
        try:
            logger.info(f"Running FFmpeg caption burn with {len(captions)} captions...")
            logger.debug(f"FFmpeg command: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=6000,  # 10 minutes for 3 min video
                text=True
            )
            
            # Log FFmpeg output for debugging
            if result.stderr:
                logger.debug(f"FFmpeg stderr: {result.stderr[:500]}")
                
        except subprocess.TimeoutExpired:
            raise CaptionGenerationError(f"Caption burning timed out after 600s")
        
        if result.returncode != 0:
            logger.error(f"FFmpeg stderr: {result.stderr}")
            raise CaptionGenerationError(
                f"FFmpeg caption burning failed (code {result.returncode}): {result.stderr[:200]}"
            )
        
        # Validate output
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise CaptionGenerationError(f"Output video invalid: {output_path}")
        
        logger.info(f"Burned {len(captions)} captions into {output_path}")


def create_caption_generation_service() -> CaptionGenerationService:
    """Factory function for caption generation service."""
    return CaptionGenerationService()
