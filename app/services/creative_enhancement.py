"""M8: Creative Enhancement Service

Apply creative effects (sounds, slow-mo, zoom, meme overlays) using LLM decisions + FFmpeg.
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

from app.db.models import Story, FinalShort, CaptionedShort
from app.config import settings
from litellm import completion


logger = logging.getLogger(__name__)


class EffectApplicationError(Exception):
    """Effect application failed."""
    pass


class Effect(BaseModel):
    """Creative effect to apply."""
    type: str  # 'sound', 'slowmo', 'zoom', 'meme'
    timestamp_sec: float
    duration_sec: float = 1.0
    asset_path: Optional[str] = None  # For sound/meme
    intensity: Optional[float] = 0.5  # For slowmo/zoom (0.5 = half speed, 2.0 = 2x zoom)
    reason: str


class EffectDecisionResult(BaseModel):
    """LLM effect decision result."""
    effects: list[Effect]


class CreativeEnhancementService:
    """Service for applying creative effects to videos."""
    
    def __init__(
        self,
        output_dir: str = None,
        assets_dir: str = None
    ):
        """Initialize creative enhancement service.
        
        Args:
            output_dir: Directory for output files (defaults to settings.OUTPUT_DIR)
            assets_dir: Directory for assets (sounds, memes)
        """
        self.output_dir = Path(output_dir or settings.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.assets_dir = Path(assets_dir or "assets")
        self.sounds_dir = self.assets_dir / "sounds"
        self.memes_dir = self.assets_dir / "memes"
    
    def apply_effects(self, story_id: UUID, db: Session, execution_id: UUID = None) -> dict:
        """Apply creative effects to captioned short.
        
        Args:
            story_id: Story UUID
            db: Database session
            execution_id: Optional execution ID for progress tracking
            
        Returns:
            dict with output_path, effects_applied
            
        Raises:
            EffectApplicationError: If enhancement fails
        """
        # Get story
        story = db.query(Story).filter(Story.story_id == story_id).first()
        if not story:
            raise EffectApplicationError(f"Story not found: {story_id}")
        
        # Get captioned short
        captioned = db.query(CaptionedShort).filter(
            CaptionedShort.story_id == story_id
        ).first()
        if not captioned:
            raise EffectApplicationError(f"Captioned short not found for story: {story_id}")
        
        captioned_path = captioned.video_path
        if not os.path.exists(captioned_path):
            raise EffectApplicationError(f"Captioned short not found: {captioned_path}")
        
        # Get creator profile (default preferences for now)
        creator_profile = {
            "effect_intensity": "medium",
            "humor_tolerance": "high",
            "sound_effects": True,
            "visual_effects": True
        }
        
        # Get effect decisions from LLM
        effect_result = self._decide_effects(story, creator_profile)
        
        # Apply effects
        output_path = str(self.output_dir / f"final_{story_id}.mp4")
        
        # Clean up existing output file to prevent locks
        if os.path.exists(output_path):
            logger.warning(f"Output file already exists, removing: {output_path}")
            os.remove(output_path)
        self._apply_effects_ffmpeg(
            captioned_path,
            effect_result.effects,
            output_path,
            story.duration_sec,
            db,
            execution_id
        )
        
        # Get video duration
        import subprocess
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", output_path],
            capture_output=True,
            text=True
        )
        duration_sec = float(result.stdout.strip()) if result.returncode == 0 else story.duration_sec
        
        # Save to database (atomic upsert for reruns)
        video_metadata = {
            "effects": [
                {"type": e.type, "timestamp_sec": e.timestamp_sec, "reason": e.reason}
                for e in effect_result.effects
            ]
        }
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        from datetime import datetime
        stmt = pg_insert(FinalShort).values(
            story_id=story_id,
            video_path=output_path,
            duration_sec=duration_sec,
            video_metadata=video_metadata,
            completed_at=datetime.utcnow()
        ).on_conflict_do_update(
            index_elements=['story_id'],
            set_={
                'video_path': output_path,
                'duration_sec': duration_sec,
                'video_metadata': video_metadata,
                'completed_at': datetime.utcnow()
            }
        )
        db.execute(stmt)
        db.commit()
        
        logger.info(f"Applied {len(effect_result.effects)} effects to story {story_id}")
        
        return {
            "video_path": output_path,
            "effects_applied": len(effect_result.effects)
        }
    
    def _decide_effects(self, story: Story, creator_profile: dict) -> EffectDecisionResult:
        """Use LLM to decide creative effects.
        
        Args:
            story: Story object
            creator_profile: Creator preferences
            
        Returns:
            EffectDecisionResult with effects list
            
        Raises:
            EffectApplicationError: If LLM call fails
        """
        # List available assets
        available_sounds = []
        if self.sounds_dir.exists():
            available_sounds = [f.name for f in self.sounds_dir.glob("*.mp3")]
        
        available_memes = []
        if self.memes_dir.exists():
            available_memes = [f.name for f in self.memes_dir.glob("*.png")]
        
        prompt = f"""Decide creative effects for this short video clip.

STORY: {story.title} ({story.duration_sec}s)
BRIEF: {story.brief}
HOOK: {story.hook}
PAYOFF: {story.payoff}
VIRALITY SCORE: {story.virality_score}/10

CREATOR PROFILE:
- Effect intensity: {creator_profile['effect_intensity']}
- Humor tolerance: {creator_profile['humor_tolerance']}
- Sound effects enabled: {creator_profile['sound_effects']}
- Visual effects enabled: {creator_profile['visual_effects']}

AVAILABLE ASSETS:
Sounds: {', '.join(available_sounds) if available_sounds else 'none'}
Memes: {', '.join(available_memes) if available_memes else 'none'}

RULES:
1. Use slow-mo ONCE max (save for biggest moment)
2. Space out sound effects (not every moment)
3. Meme overlays brief (1-2s)
4. Match effect intensity to creator preference
5. Every effect needs a reason
6. Less is more - quality over quantity

EFFECT TYPES:
- sound: Play sound effect at timestamp (requires asset_path from available sounds)
- slowmo: Slow motion effect (intensity 0.5 = half speed)
- zoom: Zoom in effect (intensity 1.5-2.0 = zoom level)
- meme: Overlay meme image (requires asset_path from available memes)

OUTPUT: JSON with effects array
Example: {{"effects": [{{"type": "sound", "timestamp_sec": 2.5, "duration_sec": 1.0, "asset_path": "impact.mp3", "reason": "Emphasize big play"}}]}}
"""
        
        try:
            response = completion(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.6,
                timeout=30
            )
            
            content = response.choices[0].message.content
            data = json.loads(content)
            
            # Validate response
            result = EffectDecisionResult(**data)
            
            logger.info(f"LLM decided {len(result.effects)} effects")
            return result
            
        except json.JSONDecodeError as e:
            raise EffectApplicationError(f"LLM response invalid JSON: {e}")
        except Exception as e:
            raise EffectApplicationError(f"LLM effect decision failed: {e}")
    
    def _apply_effects_ffmpeg(
        self,
        input_path: str,
        effects: list[Effect],
        output_path: str,
        total_duration_sec: float,
        db: Session,
        execution_id: UUID = None
    ) -> None:
        """Apply effects using FFmpeg.
        
        Args:
            input_path: Input video path
            effects: List of effects to apply
            output_path: Output video path
            total_duration_sec: Total video duration in seconds
            db: Database session
            execution_id: Optional execution ID for progress tracking
            
        Raises:
            EffectApplicationError: If FFmpeg fails
        """
        if not effects:
            logger.info("No effects to apply, copying video")
            import shutil
            shutil.copy(input_path, output_path)
            return
        
        # Separate effects by type - only include effects with valid assets
        sound_effects = [
            e for e in effects 
            if e.type == 'sound' and e.asset_path and (self.sounds_dir / e.asset_path).exists()
        ]
        visual_effects = [e for e in effects if e.type in ('slowmo', 'zoom')]
        meme_effects = []  # Disabled until proper timing implementation
        
        # Log what assets are actually available vs requested
        requested_sounds = [e for e in effects if e.type == 'sound']
        if requested_sounds and not sound_effects:
            logger.warning(f"LLM requested {len(requested_sounds)} sound effects but no sound assets found in {self.sounds_dir}")
        
        # If no valid effects remain, just copy the video
        if not sound_effects and not visual_effects and not meme_effects:
            logger.info("No valid effects with assets available, copying video unchanged")
            import shutil
            shutil.copy(input_path, output_path)
            return
        
        # Build FFmpeg command
        cmd = ["ffmpeg", "-i", input_path]
        
        # Add sound effect inputs
        for effect in sound_effects:
            if effect.asset_path and (self.sounds_dir / effect.asset_path).exists():
                cmd.extend(["-i", str(self.sounds_dir / effect.asset_path)])
        
        # Add meme inputs
        for effect in meme_effects:
            if effect.asset_path and (self.memes_dir / effect.asset_path).exists():
                cmd.extend(["-i", str(self.memes_dir / effect.asset_path)])
        
        # Build filter_complex chain
        filter_complex_parts = []
        
        # Video filters
        if visual_effects or meme_effects:
            video_filter = "[0:v]"
            
            # Apply visual effects
            if visual_effects:
                effect = visual_effects[0]
                if effect.type == 'zoom':
                    intensity = effect.intensity or 1.5
                    # Preserve 9:16 dimensions (1080x1920) - zoompan defaults to 1280x720 otherwise
                    video_filter += f"zoompan=z={intensity}:d=1:s=1080x1920[v]"
                elif effect.type == 'slowmo':
                    # Apply slow motion with setpts filter
                    slowmo_factor = effect.intensity or 0.5
                    video_filter += f"setpts={1/slowmo_factor}*PTS[v]"
            else:
                video_filter += "null[v]"
            
            # Apply meme overlays
            if meme_effects:
                input_idx = 1 + len(sound_effects)
                for i, effect in enumerate(meme_effects):
                    if effect.asset_path and (self.memes_dir / effect.asset_path).exists():
                        filter_complex_parts.append(f"[{input_idx + i}:v]scale=300:300[meme{i}]")
                        video_filter = video_filter.replace("[v]", f"[vtmp{i}]")
                        start_time = effect.timestamp_sec
                        end_time = effect.timestamp_sec + effect.duration_sec
                        # Simplified: show meme for entire video (time-based enable is complex)
                        video_filter += f";[vtmp{i}][meme{i}]overlay=x=W-w-20:y=20[v]"
            
            filter_complex_parts.append(video_filter)
        
        # Check if slowmo effect is applied (need to adjust audio tempo)
        slowmo_effect = next((e for e in visual_effects if e.type == 'slowmo'), None)
        if slowmo_effect:
            slowmo_factor = slowmo_effect.intensity or 0.5
            # atempo only accepts 0.5-2.0, chain multiple for extreme values
            filter_complex_parts.append(f"[0:a]atempo={slowmo_factor}[abase]")
            audio_base_label = "[abase]"
        else:
            audio_base_label = "[0:a]"
        
        # Audio filters
        if sound_effects:
            valid_sound_effects = sound_effects  # Already filtered above
            if valid_sound_effects:
                # Apply delay to each sound effect
                audio_parts = []
                for i, effect in enumerate(valid_sound_effects):
                    delay_ms = int(effect.timestamp_sec * 1000)
                    audio_parts.append(f"[{i+1}:a]adelay={delay_ms}|{delay_ms}[s{i}]")
                
                # Mix all audio streams (base + delayed sounds)
                mix_inputs = audio_base_label + "".join([f"[s{i}]" for i in range(len(valid_sound_effects))])
                audio_parts.append(f"{mix_inputs}amix=inputs={1 + len(valid_sound_effects)}:duration=first[a]")
                
                filter_complex_parts.extend(audio_parts)
        
        # Apply filters if any exist
        if filter_complex_parts:
            filter_complex = ";".join(filter_complex_parts)
            cmd.extend(["-filter_complex", filter_complex])
            
            # Map outputs
            if visual_effects or meme_effects:
                cmd.extend(["-map", "[v]"])
            else:
                cmd.extend(["-map", "0:v"])
            
            if sound_effects and any(e.asset_path and (self.sounds_dir / e.asset_path).exists() for e in sound_effects):
                cmd.extend(["-map", "[a]"])
            else:
                cmd.extend(["-map", "0:a", "-c:a", "copy"])
        else:
            # No effects, just copy
            cmd.extend(["-c:v", "copy", "-c:a", "copy"])
        
        # Output settings
        cmd.extend([
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            output_path,
            "-y"
        ])
        
        logger.info(f"Applying {len(effects)} effects with FFmpeg...")
        logger.debug(f"FFmpeg command: {' '.join(cmd)}")
        
        # Execute with progress tracking if execution_id provided
        try:
            if execution_id:
                from app.services.ffmpeg_utils import run_ffmpeg_with_progress
                result = run_ffmpeg_with_progress(
                    cmd,
                    db,
                    execution_id,
                    total_duration_sec,
                    timeout=600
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
                    raise EffectApplicationError(
                        f"FFmpeg effect application failed (code {result.returncode}): {result.stderr}"
                    )
        except subprocess.TimeoutExpired:
            raise EffectApplicationError(f"Effect application timed out after 600s")
        
        # Validate output
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise EffectApplicationError(f"Output video invalid: {output_path}")
        
        logger.info(f"Applied {len(effects)} effects to {output_path}")


def create_creative_enhancement_service() -> CreativeEnhancementService:
    """Factory function for creative enhancement service."""
    return CreativeEnhancementService()
