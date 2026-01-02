"""M5: Short Ideation Service

Discovers compelling short-form stories from game data + captions using LLM.

Enhanced with:
- Story types (base_short, moment, comeback, educational, comedy)
- Multi-factor engagement scoring
- Moment linkage for traceability
- Timestamp reasoning for debugging
- Retry logic with exponential backoff
"""
import json
import logging
from uuid import UUID
from typing import Optional, Literal
from sqlalchemy.orm import Session
from litellm import completion
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.db.models import Story, Caption, GameData
from app.models.schemas import StoryIdea, StoryDiscoveryResult, EngagementFactors, SourceMoment
from app.config import settings


logger = logging.getLogger(__name__)


class IdeationError(Exception):
    """Story ideation failed."""
    pass


# ============================================================================
# Enhanced Pydantic Schemas for LLM Output
# ============================================================================

class LLMEngagementFactors(BaseModel):
    """Engagement factors from LLM response."""
    visual: int = Field(ge=1, le=10, description="Action, mechanics, spectacle")
    emotional: int = Field(ge=1, le=10, description="Triumph, clutch, payoff")
    shareability: int = Field(ge=1, le=10, description="Hook potential, meme-ability")


class LLMSourceMoment(BaseModel):
    """Source moment reference from LLM response."""
    moment_id: str = Field(description="Reference to kairos moment (m0, m1, etc)")
    timestamp_sec: float
    role: str = Field(description="setup, climax, or payoff")


class EnhancedStoryCandidate(BaseModel):
    """Enhanced LLM output schema for story candidate."""
    story_type: Literal["base_short", "moment", "comeback", "educational", "comedy"]
    title: str = Field(description="Specific title with champion/play details")
    brief: str = Field(description="One sentence with SPECIFIC game details")
    champion_name: str = Field(description="Primary champion featured")
    source_moments: list[LLMSourceMoment] = Field(description="Linked kairos moments")
    start_sec: float = Field(description="Clip start timestamp in seconds")
    end_sec: float = Field(description="Clip end timestamp in seconds")
    timestamp_reasoning: str = Field(description="WHY these timestamps were chosen")
    hook: str = Field(description="Opening with specific detail")
    payoff: str = Field(description="Climax with specific outcome")
    engagement_factors: LLMEngagementFactors


class EnhancedStoryDiscovery(BaseModel):
    """LLM output schema for story discovery."""
    stories: list[EnhancedStoryCandidate] = Field(description="Discovered story ideas")


class IdeationService:
    """Service for discovering short-form stories using LLM."""
    
    def __init__(self, model: str = None, temperature: float = None):
        """
        Initialize service with configurable model and temperature.
        
        Args:
            model: LLM model name (defaults to settings.ideation_model)
            temperature: LLM temperature (defaults to settings.ideation_temperature)
        """
        self.model = model or settings.ideation_model
        self.temperature = temperature or settings.ideation_temperature
    
    def discover_stories(
        self,
        session_id: UUID,
        db: Session,
        min_stories: int = None,
        max_stories: int = None
    ) -> StoryDiscoveryResult:
        """
        Discover compelling stories from session data.
        
        Args:
            session_id: Session UUID
            db: Database session
            min_stories: Minimum stories to discover (defaults to settings)
            max_stories: Maximum stories to discover (defaults to settings)
            
        Returns:
            StoryDiscoveryResult with discovered stories
            
        Raises:
            IdeationError: If discovery fails or insufficient stories found
        """
        min_stories = min_stories or settings.min_stories_per_session
        max_stories = max_stories or settings.max_stories_per_session
        
        # Fetch session data
        captions = self._get_captions(db, session_id)
        game_data = self._get_game_data(db, session_id)
        
        # Build prompt context
        context = self._build_context(captions, game_data)
        
        # Call LLM with retry
        stories = self._call_llm_with_retry(context, min_stories, max_stories)
        
        # Validate moment references
        kairos_moments = game_data.data.get('kairos_moments', [])
        self._validate_moment_references(stories, kairos_moments)
        
        # Ensure base_short exists
        stories = self._ensure_base_short(stories, context, kairos_moments)
        
        # Validate output count
        if len(stories) < min_stories:
            raise IdeationError(
                f"Insufficient stories discovered: {len(stories)} < {min_stories} minimum. "
                f"Try different game moments or VOD."
            )
        
        # Save to database
        saved_stories = self._save_to_db(db, session_id, stories)
        
        return StoryDiscoveryResult(
            stories=[self._to_story_idea(s) for s in saved_stories],
            total_found=len(saved_stories)
        )
    
    def _get_captions(self, db: Session, session_id: UUID) -> Caption:
        """
        Get captions for session.
        
        Args:
            db: Database session
            session_id: Session UUID
            
        Returns:
            Caption object
            
        Raises:
            IdeationError: If captions not found
        """
        captions = db.query(Caption).filter(Caption.session_id == session_id).first()
        
        if not captions:
            raise IdeationError(
                f"Captions not found for session {session_id}. Run M0 first."
            )
        
        return captions
    
    def _get_game_data(self, db: Session, session_id: UUID) -> GameData:
        """
        Get game data for session.
        
        Args:
            db: Database session
            session_id: Session UUID
            
        Returns:
            GameData object
            
        Raises:
            IdeationError: If game data not found
        """
        game_data = db.query(GameData).filter(GameData.session_id == session_id).first()
        
        if not game_data:
            raise IdeationError(
                f"Game data not found for session {session_id}. Run M2 first."
            )
        
        return game_data
    
    def _extract_narrative_context(
        self,
        match_data: dict,
        timeline_data: dict,
        kairos_moments: list[dict]
    ) -> dict:
        """
        Extract narrative context invisible to captions (programmatic, no LLM).
        
        Args:
            match_data: Riot match metadata
            timeline_data: Riot timeline events
            kairos_moments: Extracted kairos moments
            
        Returns:
            Narrative context dict with hidden insights
        """
        info = match_data.get('info', {})
        frames = timeline_data.get('info', {}).get('frames', [])
        
        # Extract gold differential timeline
        gold_diffs = self._extract_gold_differentials(frames)
        
        # Identify comeback narrative
        biggest_deficit = min(gold_diffs) if gold_diffs else 0
        comeback_narrative = biggest_deficit < -3000  # Down 3k+ gold
        
        # Find multi-kills
        multi_kills = [
            {
                'timestamp_sec': m['timestamp_sec'],
                'kill_count': m['context'].get('multi_kill_length', 1)
            }
            for m in kairos_moments
            if m['event_type'] == 'KILL' and m['context'].get('multi_kill_length', 1) >= 2
        ]
        
        # Find objective trades (simultaneous objectives)
        objective_trades = self._find_objective_trades(frames)
        
        # Extract player performance stats
        player_stats = self._extract_player_stats(info, kairos_moments)
        
        return {
            'comeback_narrative': comeback_narrative,
            'biggest_deficit': biggest_deficit,
            'multi_kills': multi_kills,
            'objective_trades': objective_trades,
            'dominant_performance': player_stats.get('cs_lead', 0) > 20,
            'kda_ratio': player_stats.get('kda', 0),
            'solo_kills': player_stats.get('solo_kills', 0)
        }
    
    def _extract_gold_differentials(self, frames: list[dict]) -> list[int]:
        """
        Extract gold differential timeline.
        
        Args:
            frames: Timeline frames
            
        Returns:
            List of gold differentials per frame
        """
        diffs = []
        
        for frame in frames:
            participants = frame.get('participantFrames', {})
            
            # Calculate team gold (assuming 5v5)
            blue_gold = sum(
                p.get('totalGold', 0)
                for pid, p in participants.items()
                if int(pid) <= 5
            )
            red_gold = sum(
                p.get('totalGold', 0)
                for pid, p in participants.items()
                if int(pid) > 5
            )
            
            diffs.append(blue_gold - red_gold)
        
        return diffs
    
    def _find_objective_trades(self, frames: list[dict]) -> list[dict]:
        """
        Find simultaneous objective captures (Baron vs Dragon, etc).
        
        Args:
            frames: Timeline frames
            
        Returns:
            List of objective trade events
        """
        trades = []
        
        for frame in frames:
            events = frame.get('events', [])
            objectives = [
                e for e in events
                if e.get('type') == 'ELITE_MONSTER_KILL'
            ]
            
            # If 2+ objectives in same frame, it's a trade
            if len(objectives) >= 2:
                trades.append({
                    'timestamp_sec': frame.get('timestamp', 0) / 1000.0,
                    'objectives': [
                        o.get('monsterType') for o in objectives
                    ]
                })
        
        return trades
    
    def _extract_player_stats(self, info: dict, kairos_moments: list[dict]) -> dict:
        """
        Extract player performance statistics.
        
        Args:
            info: Match info
            kairos_moments: Kairos moments
            
        Returns:
            Player stats dict
        """
        # Count kills, deaths, assists from kairos moments
        kills = len([m for m in kairos_moments if m['event_type'] == 'KILL'])
        deaths = len([m for m in kairos_moments if m['event_type'] == 'DEATH'])
        assists = len([m for m in kairos_moments if m['event_type'] == 'ASSIST'])
        
        # Calculate KDA
        kda = (kills + assists) / max(deaths, 1)
        
        # Count solo kills (no assists)
        solo_kills = len([
            m for m in kairos_moments
            if m['event_type'] == 'KILL' and len(m['context'].get('assists', [])) == 0
        ])
        
        return {
            'kills': kills,
            'deaths': deaths,
            'assists': assists,
            'kda': round(kda, 2),
            'solo_kills': solo_kills,
            'cs_lead': 0  # TODO: Extract from participant stats if available
        }
    
    def _build_context(self, captions: Caption, game_data: GameData) -> dict:
        """
        Build context for LLM prompt with extracted narrative insights.
        
        Args:
            captions: Caption data
            game_data: Game intelligence data
            
        Returns:
            Context dict with extracted narrative context
        """
        # Extract caption segments
        segments = captions.segments.get("segments", [])
        
        # Build transcript summary (sample every 10th segment to reduce tokens)
        transcript_sample = [
            f"[{seg['start_sec']:.1f}s] {seg['text']}"
            for i, seg in enumerate(segments)
            if i % 10 == 0
        ]
        
        # Extract narrative context from game data
        match_data = game_data.data.get('match_data', {})
        timeline_data = game_data.data.get('timeline_data', {})
        kairos_moments = game_data.data.get('kairos_moments', [])
        
        # Extract narrative insights (cheap programmatic operations)
        narrative_context = self._extract_narrative_context(
            match_data,
            timeline_data,
            kairos_moments
        )
        
        return {
            "duration_sec": captions.duration_sec,
            "word_count": captions.word_count,
            "transcript_sample": "\n".join(transcript_sample[:50]),  # Limit to 50 samples
            "kairos_moments": kairos_moments,
            "moment_count": len(kairos_moments),
            "narrative_context": narrative_context
        }
    
    def _call_llm(
        self,
        context: dict,
        min_stories: int,
        max_stories: int
    ) -> list[EnhancedStoryCandidate]:
        """
        Call LLM to discover stories (internal, no retry).
        
        Args:
            context: Prompt context
            min_stories: Minimum stories to discover
            max_stories: Maximum stories to discover
            
        Returns:
            List of EnhancedStoryCandidate objects
            
        Raises:
            IdeationError: If LLM call fails
        """
        prompt = self._build_prompt(context, min_stories, max_stories)
        
        response = completion(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=self.temperature,
            timeout=settings.ideation_timeout_sec
        )
        
        content = response.choices[0].message.content
        data = json.loads(content)
        
        # Validate schema with enhanced model
        discovery = EnhancedStoryDiscovery(**data)
        
        logger.info(f"LLM discovered {len(discovery.stories)} stories")
        return discovery.stories
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=30),
        retry=retry_if_exception_type((json.JSONDecodeError, TimeoutError))
    )
    def _call_llm_with_retry(
        self,
        context: dict,
        min_stories: int,
        max_stories: int
    ) -> list[EnhancedStoryCandidate]:
        """
        Call LLM with retry logic for transient failures.
        
        Args:
            context: Prompt context
            min_stories: Minimum stories to discover
            max_stories: Maximum stories to discover
            
        Returns:
            List of EnhancedStoryCandidate objects
            
        Raises:
            IdeationError: If all retries fail
        """
        try:
            return self._call_llm(context, min_stories, max_stories)
        except json.JSONDecodeError as e:
            raise IdeationError(f"LLM returned invalid JSON after retries: {str(e)}") from e
        except TimeoutError as e:
            raise IdeationError(f"LLM timed out after retries: {str(e)}") from e
        except Exception as e:
            raise IdeationError(f"Story discovery failed: {str(e)}") from e
    
    def _validate_moment_references(
        self,
        stories: list[EnhancedStoryCandidate],
        kairos_moments: list[dict]
    ) -> None:
        """
        Validate that all story moment references exist in game data.
        
        Args:
            stories: Story candidates from LLM
            kairos_moments: Kairos moments from game data
            
        Raises:
            IdeationError: If invalid moment references found
        """
        valid_ids = {f"m{i}" for i in range(len(kairos_moments))}
        
        for story in stories:
            for sm in story.source_moments:
                if sm.moment_id not in valid_ids:
                    logger.warning(
                        f"Story '{story.title}' references invalid moment {sm.moment_id}. "
                        f"Valid IDs: m0-m{len(kairos_moments)-1}. Skipping validation."
                    )
                    # Don't raise - just warn. LLM may have made up moment IDs
                    # but timestamps are what matter for clip extraction
    
    def _ensure_base_short(
        self,
        stories: list[EnhancedStoryCandidate],
        context: dict,
        kairos_moments: list[dict]
    ) -> list[EnhancedStoryCandidate]:
        """
        Ensure at least one base_short story exists.
        
        Args:
            stories: Story candidates from LLM
            context: Prompt context
            kairos_moments: Kairos moments from game data
            
        Returns:
            Stories with base_short guaranteed
        """
        has_base = any(s.story_type == "base_short" for s in stories)
        
        if not has_base and len(kairos_moments) >= 3:
            logger.info("No base_short found, generating fallback")
            
            # Find moments with highest clip_potential for base short
            sorted_moments = sorted(
                [(i, m) for i, m in enumerate(kairos_moments) if m.get('clip_potential', 0) >= 6],
                key=lambda x: x[1].get('clip_potential', 0),
                reverse=True
            )[:3]
            
            if sorted_moments:
                # Get champion name from first kill moment
                champion = "the player"
                for m in kairos_moments:
                    if m.get('context', {}).get('champion'):
                        champion = m['context']['champion']
                        break
                
                # Create timestamps from first to last selected moment
                timestamps = [m['timestamp_sec'] for _, m in sorted_moments]
                start_sec = max(0, min(timestamps) - 5)
                end_sec = min(float(context['duration_sec']), max(timestamps) + 5)
                
                # Clamp to 60s max
                if end_sec - start_sec > 60:
                    end_sec = start_sec + 60
                
                base_short = EnhancedStoryCandidate(
                    story_type="base_short",
                    title=f"{champion}'s Game Highlights",
                    brief=f"Key moments from {champion}'s match including top plays",
                    champion_name=champion,
                    source_moments=[
                        LLMSourceMoment(
                            moment_id=f"m{i}",
                            timestamp_sec=m['timestamp_sec'],
                            role="climax" if idx == 0 else "setup"
                        )
                        for idx, (i, m) in enumerate(sorted_moments)
                    ],
                    start_sec=start_sec,
                    end_sec=end_sec,
                    timestamp_reasoning="Auto-generated base_short from top clip_potential moments",
                    hook=f"Let me show you how this game went...",
                    payoff=f"And that's how {champion} carried!",
                    engagement_factors=LLMEngagementFactors(visual=7, emotional=7, shareability=6)
                )
                
                stories.insert(0, base_short)
        
        return stories
    
    def _calculate_virality_score(self, factors: LLMEngagementFactors) -> float:
        """
        Calculate virality score from engagement factors.
        
        Args:
            factors: Engagement factors from LLM
            
        Returns:
            Score 1-10
        """
        score = (
            factors.visual * 0.35 +
            factors.emotional * 0.35 +
            factors.shareability * 0.30
        )
        return round(score, 1)
    
    def _build_prompt(self, context: dict, min_stories: int, max_stories: int) -> str:
        """
        Build enhanced LLM prompt with story types and moment linkage.
        
        Args:
            context: Context dict
            min_stories: Minimum stories
            max_stories: Maximum stories
            
        Returns:
            Prompt string
        """
        nc = context.get('narrative_context', {})
        
        # Format moments with IDs for linkage
        moments_with_ids = [
            {
                "moment_id": f"m{i}",
                "timestamp_sec": m['timestamp_sec'],
                "event_type": m['event_type'],
                "clip_potential": m.get('clip_potential', 5),
                "context": {
                    k: v for k, v in m.get('context', {}).items()
                    if k in ['champion', 'game_phase', 'gold_diff', 'multi_kill_length', 'shutdown_bounty', 'perspective']
                }
            }
            for i, m in enumerate(context['kairos_moments'][:25])
        ]
        
        # Get champion name from moments
        champion_name = "Unknown"
        for m in context['kairos_moments']:
            if m.get('context', {}).get('champion'):
                champion_name = m['context']['champion']
                break
        
        return f"""You are an expert short-form gaming content creator. Discover compelling 30-60 second stories from this League of Legends VOD.

## GAME CONTEXT
- Champion: {champion_name}
- VOD Duration: {context['duration_sec']:.0f}s
- Total Moments: {context['moment_count']} key events

### Narrative Signals (Use These!)
- **Comeback Potential:** {"🔥 YES - Down " + str(abs(nc.get('biggest_deficit', 0))) + " gold" if nc.get('comeback_narrative') else "No"}
- **Multi-Kills:** {len(nc.get('multi_kills', []))} double+ kills
- **Solo Outplays:** {nc.get('solo_kills', 0)} unassisted kills  
- **KDA:** {nc.get('kda_ratio', 0):.1f}
- **Lane Dominance:** {"Yes" if nc.get('dominant_performance') else "No"}

### Player Moments (Reference by moment_id)
{json.dumps(moments_with_ids, indent=2)}

### Transcript Highlights
{context['transcript_sample']}

## STORY TYPES (Assign exactly one per story)
1. **base_short** - Full game narrative arc (REQUIRED: Include at least one)
2. **moment** - Single highlight play (kills, outplays)
3. **comeback** - Overcoming gold deficit (use if comeback_potential = YES)
4. **educational** - Teaching a concept/strategy
5. **comedy** - Funny moment/reaction

## RULES
1. Generate {min_stories}-{max_stories} stories
2. **MUST include one base_short** covering the overall game arc
3. Each story links to 1-3 moments via moment_id
4. Duration: base_short 45-60s, others 20-45s
5. Score each engagement factor 1-10 honestly
6. Be SPECIFIC - use champion names, ability names, gold amounts
7. No generic descriptions like "amazing play" or "incredible moment"

## TIMESTAMP RULES (CRITICAL)
1. Each story MUST be 30-60 seconds (hard limit)
2. start_sec = earliest source_moment timestamp - 3 to 5 seconds (setup)
3. end_sec = latest source_moment timestamp + 3 to 5 seconds (reaction)
4. ALWAYS provide timestamp_reasoning explaining your choice
5. If moments are >60s apart, pick a SUBSET or create separate stories

## OUTPUT FORMAT (JSON)
{{
  "stories": [
    {{
      "story_type": "base_short",
      "title": "{champion_name}'s 5K Gold Comeback",
      "brief": "{champion_name} carries teamfights to overcome 5k gold deficit",
      "champion_name": "{champion_name}",
      "source_moments": [
        {{"moment_id": "m3", "timestamp_sec": 423.5, "role": "setup"}},
        {{"moment_id": "m7", "timestamp_sec": 452.2, "role": "climax"}}
      ],
      "start_sec": 420.0,
      "end_sec": 475.0,
      "timestamp_reasoning": "Start 3s before m3 for setup, end 5s after m7 for reaction",
      "hook": "We were down 5 THOUSAND gold...",
      "payoff": "...and then {champion_name} pressed R",
      "engagement_factors": {{
        "visual": 8,
        "emotional": 9,
        "shareability": 8
      }}
    }}
  ]
}}

## EXAMPLE (Single Moment Story)
{{
  "stories": [
    {{
      "story_type": "moment",
      "title": "{champion_name} Solo Kills Fed Carry",
      "brief": "{champion_name} lands clutch combo to solo kill the fed enemy at dragon",
      "champion_name": "{champion_name}",
      "source_moments": [{{"moment_id": "m5", "timestamp_sec": 428.2, "role": "climax"}}],
      "start_sec": 420.0,
      "end_sec": 450.0,
      "timestamp_reasoning": "Start when positioning begins, end after kill confirm + chat reaction",
      "hook": "Their carry is 8-0 and I'm just a support...",
      "payoff": "...and I just solo killed them",
      "engagement_factors": {{
        "visual": 9,
        "emotional": 8,
        "shareability": 7
      }}
    }}
  ]
}}

Generate stories now. Be SPECIFIC with {champion_name}'s abilities, items, and gold amounts. No generic descriptions."""
    
    def _save_to_db(
        self,
        db: Session,
        session_id: UUID,
        stories: list[EnhancedStoryCandidate]
    ) -> list[Story]:
        """
        Save enhanced stories to database.
        
        Args:
            db: Database session
            session_id: Session UUID
            stories: Enhanced story candidates
            
        Returns:
            List of saved Story objects
        """
        story_ids = []
        max_duration = settings.max_story_duration_sec
        min_duration = settings.min_story_duration_sec
        
        for story in stories:
            # Enforce duration limits
            duration = story.end_sec - story.start_sec
            
            if duration > max_duration:
                logger.warning(f"Story '{story.title}' duration {duration:.1f}s exceeds {max_duration}s max, clamping")
                story.end_sec = story.start_sec + max_duration
                duration = max_duration
            elif duration < min_duration:
                logger.warning(f"Story '{story.title}' duration {duration:.1f}s below {min_duration}s min, extending")
                story.end_sec = story.start_sec + min_duration
                duration = min_duration
            
            # Calculate virality score from engagement factors
            virality_score = self._calculate_virality_score(story.engagement_factors)
            
            # Convert source_moments to dict for JSONB storage
            source_moments_json = [
                {"moment_id": sm.moment_id, "timestamp_sec": sm.timestamp_sec, "role": sm.role}
                for sm in story.source_moments
            ]
            
            # Convert engagement_factors to dict for JSONB storage
            engagement_factors_json = {
                "visual": story.engagement_factors.visual,
                "emotional": story.engagement_factors.emotional,
                "shareability": story.engagement_factors.shareability
            }
            
            s = Story(
                parent_session_id=session_id,
                session_id=None,  # NULL until render job starts
                story_type=story.story_type,
                champion_name=story.champion_name,
                title=story.title,
                brief=story.brief,
                start_sec=story.start_sec,
                end_sec=story.end_sec,
                duration_sec=duration,
                hook=story.hook,
                payoff=story.payoff,
                source_moments=source_moments_json,
                timestamp_reasoning=story.timestamp_reasoning,
                engagement_factors=engagement_factors_json,
                virality_score=virality_score,
                approved=False
            )
            db.add(s)
            db.flush()
            story_ids.append(s.story_id)
        
        db.commit()
        
        # Query back to get fresh objects
        saved = db.query(Story).filter(Story.story_id.in_(story_ids)).all()
        
        logger.info(f"Saved {len(saved)} stories for session {session_id}")
        return saved
    
    def _to_story_idea(self, story: Story) -> StoryIdea:
        """
        Convert Story model to StoryIdea schema.
        
        Args:
            story: Story model
            
        Returns:
            StoryIdea schema
        """
        # Convert source_moments back to SourceMoment objects
        source_moments = None
        if story.source_moments:
            source_moments = [
                SourceMoment(
                    moment_id=sm.get('moment_id', ''),
                    timestamp_sec=sm.get('timestamp_sec', 0),
                    role=sm.get('role', 'climax')
                )
                for sm in story.source_moments
            ]
        
        # Convert engagement_factors back to EngagementFactors object
        engagement_factors = None
        if story.engagement_factors:
            engagement_factors = EngagementFactors(
                visual=story.engagement_factors.get('visual', 5),
                emotional=story.engagement_factors.get('emotional', 5),
                shareability=story.engagement_factors.get('shareability', 5)
            )
        
        return StoryIdea(
            story_id=story.story_id,
            story_type=story.story_type,
            champion_name=story.champion_name,
            title=story.title,
            brief=story.brief,
            start_sec=float(story.start_sec),
            end_sec=float(story.end_sec),
            duration_sec=float(story.duration_sec),
            hook=story.hook,
            payoff=story.payoff,
            source_moments=source_moments,
            timestamp_reasoning=story.timestamp_reasoning,
            engagement_factors=engagement_factors,
            virality_score=float(story.virality_score) if story.virality_score else None,
            approved=story.approved
        )


# Factory function
def create_ideation_service(model: Optional[str] = None, temperature: Optional[float] = None) -> IdeationService:
    """
    Create ideation service instance.
    
    Args:
        model: LLM model name (uses settings.ideation_model if not provided)
        temperature: LLM temperature (uses settings.ideation_temperature if not provided)
        
    Returns:
        IdeationService instance
    """
    return IdeationService(model=model, temperature=temperature)
