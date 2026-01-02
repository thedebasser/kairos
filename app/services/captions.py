"""M0: Caption Retrieval Service

Extracts word-timestamped captions from YouTube/Twitch VODs using yt-dlp.
"""
import subprocess
import json
import tempfile
from pathlib import Path
from uuid import UUID
from sqlalchemy.orm import Session
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.db.models import Caption
from app.models.schemas import CaptionResult, CaptionSegment
from app.config import settings


class CaptionRetrievalError(Exception):
    """Caption retrieval failed."""
    pass


class CaptionService:
    """Service for retrieving captions from VODs."""
    
    def retrieve(self, vod_url: str, session_id: UUID, db: Session) -> CaptionResult:
        """
        Extract captions from VOD using yt-dlp.
        
        Args:
            vod_url: YouTube or Twitch URL
            session_id: Session UUID
            db: Database session
            
        Returns:
            CaptionResult with segments, duration, word count
            
        Raises:
            CaptionRetrievalError: If captions unavailable or extraction fails
        """
        # Validate URL
        if not self._is_valid_url(vod_url):
            raise ValueError(f"Invalid VOD URL: {vod_url}")
        
        # Download captions
        caption_file = self._download_captions(vod_url)
        
        try:
            # Parse and normalize
            segments = self._parse_json3(caption_file)
            
            # Validate output
            self._validate_segments(segments)
            
            # Calculate stats
            duration_sec = segments[-1].end_sec if segments else 0
            word_count = len(segments)
            
            # Save to database
            self._save_to_db(db, session_id, segments, duration_sec, word_count)
            
            return CaptionResult(
                session_id=session_id,
                segments=segments,
                duration_sec=duration_sec,
                word_count=word_count
            )
            
        finally:
            # Cleanup temp file
            Path(caption_file).unlink(missing_ok=True)
    
    def _is_valid_url(self, url: str) -> bool:
        """
        Check if URL is valid YouTube or Twitch format.
        
        Args:
            url: URL to validate
            
        Returns:
            True if valid
        """
        return (
            url.startswith("https://www.youtube.com/") or
            url.startswith("https://youtu.be/") or
            url.startswith("https://www.twitch.tv/") or
            url.startswith("https://twitch.tv/")
        )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(subprocess.TimeoutExpired)
    )
    def _download_captions(self, vod_url: str) -> str:
        """
        Download captions using yt-dlp.
        
        Args:
            vod_url: VOD URL
            
        Returns:
            Path to downloaded caption file
            
        Raises:
            CaptionRetrievalError: If download fails
        """
        # Create temp file for captions
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            output_path = f.name
        
        # Build yt-dlp command
        cmd = [
            "yt-dlp",
            "--skip-download",
            "--write-auto-sub",
            "--sub-format", "json3",
            "--sub-lang", "en",
            "--output", output_path.replace('.json', ''),
            vod_url
        ]
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=settings.caption_download_timeout_sec * 2,  # Allow extra time for slow downloads
                text=True
            )
            
            if result.returncode != 0:
                raise CaptionRetrievalError(
                    f"yt-dlp failed: {result.stderr}"
                )
            
            # Find the caption file (yt-dlp adds language suffix)
            caption_file = output_path.replace('.json', '.en.json3')
            
            if not Path(caption_file).exists():
                # Try without language suffix
                caption_file = output_path.replace('.json', '.json3')
                
                if not Path(caption_file).exists():
                    raise CaptionRetrievalError(
                        "No auto-captions available for this VOD"
                    )
            
            return caption_file
            
        except subprocess.TimeoutExpired:
            raise CaptionRetrievalError(
                f"Caption download timed out after 120s"
            )
        except Exception as e:
            raise CaptionRetrievalError(
                f"Caption download failed: {str(e)}"
            ) from e
    
    def _parse_json3(self, caption_file: str) -> list[CaptionSegment]:
        """
        Parse yt-dlp JSON3 format to normalized segments.
        
        Args:
            caption_file: Path to caption file
            
        Returns:
            List of CaptionSegment objects
            
        Raises:
            CaptionRetrievalError: If parsing fails
        """
        try:
            with open(caption_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            segments = []
            
            for event in data.get('events', []):
                # Skip events without segments
                if 'segs' not in event:
                    continue
                
                # Extract timing
                start_ms = event.get('tStartMs', 0)
                duration_ms = event.get('dDurationMs', 0)
                
                # Extract text from segments
                text_parts = []
                for seg in event['segs']:
                    if 'utf8' in seg:
                        text_parts.append(seg['utf8'])
                
                if not text_parts:
                    continue
                
                text = ''.join(text_parts).strip()
                
                if text:
                    segments.append(CaptionSegment(
                        text=text,
                        start_sec=start_ms / 1000.0,
                        end_sec=(start_ms + duration_ms) / 1000.0,
                        duration_sec=duration_ms / 1000.0
                    ))
            
            return segments
            
        except json.JSONDecodeError as e:
            raise CaptionRetrievalError(
                f"Caption file malformed: {str(e)}"
            ) from e
        except Exception as e:
            raise CaptionRetrievalError(
                f"Caption parsing failed: {str(e)}"
            ) from e
    
    def _validate_segments(self, segments: list[CaptionSegment]) -> None:
        """
        Validate caption segments.
        
        Args:
            segments: List of segments to validate
            
        Raises:
            CaptionRetrievalError: If validation fails
        """
        if len(segments) < 100:
            raise CaptionRetrievalError(
                f"Too few words extracted: {len(segments)} < 100 minimum"
            )
        
        if not segments:
            raise CaptionRetrievalError("No caption segments extracted")
        
        # Check duration
        duration_sec = segments[-1].end_sec
        if duration_sec < 60:
            raise CaptionRetrievalError(
                f"VOD too short: {duration_sec}s < 60s minimum"
            )
        
        # Validate timing
        for seg in segments:
            if seg.start_sec >= seg.end_sec:
                raise CaptionRetrievalError(
                    f"Invalid segment timing: {seg.start_sec} >= {seg.end_sec}"
                )
    
    def _save_to_db(
        self,
        db: Session,
        session_id: UUID,
        segments: list[CaptionSegment],
        duration_sec: float,
        word_count: int
    ) -> None:
        """
        Save captions to database.
        
        Args:
            db: Database session
            session_id: Session UUID
            segments: Caption segments
            duration_sec: Total duration
            word_count: Number of words
        """
        transcript = {
            "segments": [seg.model_dump() for seg in segments]
        }
        
        caption = Caption(
            session_id=session_id,
            segments={"segments": [seg.model_dump() for seg in segments]},
            word_count=word_count,
            duration_sec=duration_sec
        )
        
        db.merge(caption)
        db.commit()


# Factory function
def create_caption_service() -> CaptionService:
    """Create caption service instance."""
    return CaptionService()
