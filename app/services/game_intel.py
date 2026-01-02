"""M2: Game Intelligence Service

Fetches League of Legends match data from Riot API and extracts kairos moments.
"""
import httpx
from uuid import UUID
from typing import Optional
from datetime import datetime
from sqlalchemy.orm import Session
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.db.models import GameData
from app.models.schemas import GameDataResult, KairosMoment
from app.config import settings


class GameIntelError(Exception):
    """Game intelligence fetch failed."""
    pass


class GameIntelService:
    """Service for fetching game intelligence from Riot API."""
    
    def __init__(self, api_key: str, region: str = "americas"):
        """
        Initialize service.
        
        Args:
            api_key: Riot API key
            region: Riot routing region (americas, asia, europe, sea)
        """
        if not api_key:
            raise ValueError("Riot API key required for game intelligence")
        
        self.api_key = api_key
        self.region = region
        self.base_url = f"https://{region}.api.riotgames.com"
        self.headers = {"X-Riot-Token": api_key}
    
    def fetch_match_data(
        self,
        match_id: str,
        player_puuid: str,
        session_id: UUID,
        db: Session
    ) -> GameDataResult:
        """
        Fetch match data and extract kairos moments.
        
        Args:
            match_id: Riot match ID (e.g., "NA1_1234567890")
            player_puuid: Player PUUID to focus analysis on
            session_id: Session UUID
            db: Database session
            
        Returns:
            GameDataResult with kairos moments
            
        Raises:
            GameIntelError: If match fetch fails or data invalid
        """
        # Validate inputs
        if not match_id:
            raise ValueError("Match ID required")
        if not player_puuid:
            raise ValueError("Player PUUID required")
        
        # Fetch match data
        match_data = self._fetch_match(match_id)
        timeline_data = self._fetch_timeline(match_id)
        
        # Extract player participant ID
        participant_id = self._get_participant_id(match_data, player_puuid)
        
        # Extract kairos moments
        moments = self._extract_moments(
            match_data,
            timeline_data,
            participant_id
        )
        
        # Validate output
        if not moments:
            raise GameIntelError("No kairos moments found in match")
        
        # Save to database
        self._save_to_db(db, session_id, match_id, match_data, timeline_data, moments)
        
        return GameDataResult(
            session_id=session_id,
            match_id=match_id,
            kairos_moments=moments,
            moment_count=len(moments)
        )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(httpx.HTTPStatusError)
    )
    def _fetch_match(self, match_id: str) -> dict:
        """
        Fetch match metadata from Riot API.
        
        Args:
            match_id: Match ID
            
        Returns:
            Match data dict
            
        Raises:
            GameIntelError: If fetch fails
        """
        url = f"{self.base_url}/lol/match/v5/matches/{match_id}"
        
        try:
            with httpx.Client(timeout=float(settings.riot_api_timeout_sec)) as client:
                response = client.get(url, headers=self.headers)
                response.raise_for_status()
                return response.json()
                
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise GameIntelError(
                    f"Match not found: {match_id}. Verify match ID format."
                )
            elif e.response.status_code == 403:
                raise GameIntelError(
                    "Riot API key invalid or expired. Check RIOT_API_KEY."
                )
            else:
                raise GameIntelError(
                    f"Riot API error {e.response.status_code}: {e.response.text}"
                ) from e
                
        except httpx.TimeoutException:
            raise GameIntelError(f"Riot API request timed out after {settings.riot_api_timeout_sec}s")
            
        except Exception as e:
            raise GameIntelError(f"Match fetch failed: {str(e)}") from e
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(httpx.HTTPStatusError)
    )
    def _fetch_timeline(self, match_id: str) -> dict:
        """
        Fetch match timeline from Riot API.
        
        Args:
            match_id: Match ID
            
        Returns:
            Timeline data dict
            
        Raises:
            GameIntelError: If fetch fails
        """
        url = f"{self.base_url}/lol/match/v5/matches/{match_id}/timeline"
        
        try:
            with httpx.Client(timeout=float(settings.riot_api_timeout_sec)) as client:
                response = client.get(url, headers=self.headers)
                response.raise_for_status()
                return response.json()
                
        except httpx.HTTPStatusError as e:
            raise GameIntelError(
                f"Timeline fetch failed: HTTP {e.response.status_code}"
            ) from e
            
        except Exception as e:
            raise GameIntelError(f"Timeline fetch failed: {str(e)}") from e
    
    def _get_participant_id(self, match_data: dict, player_puuid: str) -> int:
        """
        Get participant ID for player.
        
        Args:
            match_data: Match metadata
            player_puuid: Player PUUID
            
        Returns:
            Participant ID (1-10)
            
        Raises:
            GameIntelError: If player not in match
        """
        participants = match_data.get("info", {}).get("participants", [])
        
        for p in participants:
            if p.get("puuid") == player_puuid:
                return p.get("participantId")
        
        raise GameIntelError(
            f"Player {player_puuid} not found in match. Verify PUUID."
        )
    
    def _extract_moments(
        self,
        match_data: dict,
        timeline_data: dict,
        participant_id: int
    ) -> list[KairosMoment]:
        """
        Extract kairos moments from match data with clip potential scoring.
        
        Args:
            match_data: Match metadata
            timeline_data: Timeline events
            participant_id: Player participant ID
            
        Returns:
            List of KairosMoment objects with clip_potential scores
        """
        moments = []
        info = match_data.get("info", {})
        match_duration_ms = info.get("gameDuration", 0) * 1000
        frames = timeline_data.get("info", {}).get("frames", [])
        
        # Extract player's champion name
        player_champion = None
        for p in info.get("participants", []):
            if p.get("participantId") == participant_id:
                player_champion = p.get("championName")
                break
        
        # Extract kills/deaths/assists
        for frame in frames:
            timestamp_ms = frame.get("timestamp", 0)
            game_phase = self._classify_game_phase(timestamp_ms, match_duration_ms)
            gold_diff = self._get_gold_diff(frame, participant_id)
            
            for event in frame.get("events", []):
                event_type = event.get("type")
                
                # Kills
                if event_type == "CHAMPION_KILL":
                    killer_id = event.get("killerId")
                    victim_id = event.get("victimId")
                    
                    # Player killed someone
                    if killer_id == participant_id:
                        context = self._build_kill_context(event, "KILL", game_phase, gold_diff, player_champion)
                        clip_potential = self._calculate_clip_potential(event, "KILL", game_phase)
                        
                        moments.append(KairosMoment(
                            event_type="KILL",
                            timestamp_sec=timestamp_ms / 1000.0,
                            context=context,
                            clip_potential=clip_potential
                        ))
                    
                    # Player died
                    elif victim_id == participant_id:
                        context = self._build_kill_context(event, "DEATH", game_phase, gold_diff, player_champion)
                        clip_potential = self._calculate_clip_potential(event, "DEATH", game_phase)
                        
                        moments.append(KairosMoment(
                            event_type="DEATH",
                            timestamp_sec=timestamp_ms / 1000.0,
                            context=context,
                            clip_potential=clip_potential
                        ))
                    
                    # Player assisted
                    elif participant_id in event.get("assistingParticipantIds", []):
                        context = self._build_kill_context(event, "ASSIST", game_phase, gold_diff, player_champion)
                        clip_potential = self._calculate_clip_potential(event, "ASSIST", game_phase)
                        
                        moments.append(KairosMoment(
                            event_type="ASSIST",
                            timestamp_sec=timestamp_ms / 1000.0,
                            context=context,
                            clip_potential=clip_potential
                        ))
                
                # Objectives
                elif event_type in ["ELITE_MONSTER_KILL", "BUILDING_KILL"]:
                    killer_id = event.get("killerId")
                    
                    if killer_id == participant_id or participant_id in event.get("assistingParticipantIds", []):
                        monster_type = event.get("monsterType", "")
                        building_type = event.get("buildingType", "")
                        objective_name = monster_type or building_type
                        clip_potential = self._calculate_objective_clip_potential(objective_name, game_phase)
                        
                        moments.append(KairosMoment(
                            event_type="OBJECTIVE",
                            timestamp_sec=timestamp_ms / 1000.0,
                            context={
                                "objective": objective_name,
                                "monster_subtype": event.get("monsterSubType", ""),
                                "team": event.get("teamId"),
                                "game_phase": game_phase,
                                "gold_diff": gold_diff,
                                "champion": player_champion
                            },
                            clip_potential=clip_potential
                        ))
        
        # Sort by timestamp
        moments.sort(key=lambda m: m.timestamp_sec)
        
        return moments
    
    def _classify_game_phase(self, timestamp_ms: int, match_duration_ms: int) -> str:
        """Classify game phase as early/mid/late."""
        minutes = timestamp_ms / 60000
        
        if minutes < 10:
            return "early"
        elif minutes < 25:
            return "mid"
        else:
            return "late"
    
    def _get_gold_diff(self, frame: dict, participant_id: int) -> int:
        """Calculate gold differential for participant's team."""
        participants = frame.get("participantFrames", {})
        
        # Determine team (1-5 = blue, 6-10 = red)
        player_team = "blue" if participant_id <= 5 else "red"
        
        blue_gold = sum(
            p.get("totalGold", 0)
            for pid, p in participants.items()
            if int(pid) <= 5
        )
        red_gold = sum(
            p.get("totalGold", 0)
            for pid, p in participants.items()
            if int(pid) > 5
        )
        
        if player_team == "blue":
            return blue_gold - red_gold
        else:
            return red_gold - blue_gold
    
    def _calculate_clip_potential(self, event: dict, perspective: str, game_phase: str) -> int:
        """
        Calculate clip potential score (1-10) for kill events.
        
        Higher scores for:
        - Multikills (double/triple/quadra/penta)
        - Shutdowns (high bounty kills)
        - Solo kills (no assists)
        - First blood
        - Late game decisive kills
        """
        base_scores = {
            "KILL": 5,
            "DEATH": 3,
            "ASSIST": 3
        }
        
        score = base_scores.get(perspective, 4)
        
        if perspective == "KILL":
            # Multikill bonus (Riot provides multiKillLength in kill events)
            multi_kill = event.get("multiKillLength", 1)
            if multi_kill >= 5:  # Pentakill
                score = 10
            elif multi_kill == 4:  # Quadra
                score = 9
            elif multi_kill == 3:  # Triple
                score = 8
            elif multi_kill == 2:  # Double
                score = 7
            
            # Shutdown bonus
            shutdown_bounty = event.get("shutdownBounty", 0)
            if shutdown_bounty >= 700:
                score = min(10, score + 2)
            elif shutdown_bounty >= 400:
                score = min(10, score + 1)
            
            # Solo kill bonus (no assists)
            assists = event.get("assistingParticipantIds", [])
            if len(assists) == 0:
                score = min(10, score + 1)
            
            # First blood bonus
            if event.get("victimDamageReceived"):
                # Check if this might be first blood by checking kill type
                kill_type = event.get("killType", "")
                if kill_type == "KILL_FIRST_BLOOD":
                    score = min(10, score + 1)
            
            # Late game bonus (higher stakes)
            if game_phase == "late":
                score = min(10, score + 1)
        
        return score
    
    def _calculate_objective_clip_potential(self, objective: str, game_phase: str) -> int:
        """Calculate clip potential for objective takes."""
        base_scores = {
            "BARON_NASHOR": 8,
            "ELDER_DRAGON": 9,
            "DRAGON": 6,
            "RIFTHERALD": 5,
            "TOWER": 4,
            "INHIBITOR": 7
        }
        
        score = base_scores.get(objective, 5)
        
        # Late game objectives are more dramatic
        if game_phase == "late" and objective in ["BARON_NASHOR", "ELDER_DRAGON"]:
            score = min(10, score + 1)
        
        return score
    
    def _build_kill_context(self, event: dict, perspective: str, game_phase: str, gold_diff: int, champion: str) -> dict:
        """
        Build enhanced context for kill event.
        
        Args:
            event: Kill event data
            perspective: "KILL", "DEATH", or "ASSIST"
            game_phase: "early", "mid", or "late"
            gold_diff: Team gold differential
            champion: Player's champion name
            
        Returns:
            Context dict with enhanced metadata
        """
        return {
            "killer": event.get("killerId"),
            "victim": event.get("victimId"),
            "assists": event.get("assistingParticipantIds", []),
            "position": event.get("position"),
            "perspective": perspective,
            "multi_kill_length": event.get("multiKillLength", 1),
            "shutdown_bounty": event.get("shutdownBounty", 0),
            "game_phase": game_phase,
            "gold_diff": gold_diff,
            "champion": champion
        }
    
    def _save_to_db(
        self,
        db: Session,
        session_id: UUID,
        match_id: str,
        match_data: dict,
        timeline_data: dict,
        moments: list[KairosMoment]
    ) -> None:
        """
        Save game data to database.
        
        Args:
            db: Database session
            session_id: Session UUID
            match_id: Match ID
            match_data: Match metadata
            timeline_data: Timeline events
            moments: Kairos moments
        """
        game_data = GameData(
            session_id=session_id,
            match_id=match_id,
            data={
                "match_data": match_data,
                "timeline_data": timeline_data,
                "kairos_moments": [m.model_dump() for m in moments],
                "moment_count": len(moments)
            }
        )
        
        db.merge(game_data)
        db.commit()


# Factory function
def create_game_intel_service(api_key: Optional[str] = None) -> GameIntelService:
    """
    Create game intelligence service instance.
    
    Args:
        api_key: Riot API key (uses settings.RIOT_API_KEY if not provided)
        
    Returns:
        GameIntelService instance
    """
    key = api_key or settings.RIOT_API_KEY
    return GameIntelService(api_key=key, region=settings.RIOT_REGION)
