"""Pydantic schemas and domain models for Kairos."""
from pydantic import BaseModel, Field
from uuid import UUID
from datetime import datetime
from typing import Optional
from sqlalchemy.orm import Session


# ============================================================================
# Session Creation Schemas
# ============================================================================

class SessionCreateShortStories(BaseModel):
    """Request to create short_stories session."""
    type: str = Field(default="short_stories", pattern="^short_stories$")
    vod_url: str
    match_id: str
    player_puuid: str


class SessionCreateShortCreator(BaseModel):
    """Request to create short_creator session."""
    type: str = Field(default="short_creator", pattern="^short_creator$")
    parent_session_id: UUID
    story_id: UUID


# ============================================================================
# Caption Schemas (for M0)
# ============================================================================

class CaptionSegment(BaseModel):
    """Caption segment with timing."""
    start_sec: float
    end_sec: float
    duration_sec: float
    text: str


class CaptionResult(BaseModel):
    """Caption retrieval result."""
    segments: list[CaptionSegment]
    duration_sec: float
    word_count: int


# ============================================================================
# Game Intel Schemas (for M2)
# ============================================================================

class KairosMoment(BaseModel):
    """Kairos moment from game data."""
    timestamp_sec: float
    event_type: str
    context: dict
    clip_potential: Optional[int] = None  # 1-10 score for clip worthiness


class GameDataResult(BaseModel):
    """Game data retrieval result."""
    session_id: UUID
    match_id: str
    kairos_moments: list[KairosMoment]
    moment_count: int


# ============================================================================
# Ideation Schemas (for M5)
# ============================================================================

class EngagementFactors(BaseModel):
    """Multi-factor engagement scoring."""
    visual: int = Field(ge=1, le=10, description="Action, mechanics, spectacle")
    emotional: int = Field(ge=1, le=10, description="Triumph, clutch, payoff")
    shareability: int = Field(ge=1, le=10, description="Hook potential, meme-ability")


class SourceMoment(BaseModel):
    """Reference to a kairos moment for story traceability."""
    moment_id: str = Field(description="Reference to kairos moment (m0, m1, etc)")
    timestamp_sec: float
    role: str = Field(description="setup, climax, or payoff")


class StoryIdea(BaseModel):
    """Story idea for API response."""
    story_id: UUID
    story_type: Optional[str] = "moment"  # base_short, moment, comeback, educational, comedy
    champion_name: Optional[str] = None
    title: str
    brief: str
    start_sec: float
    end_sec: float
    duration_sec: float
    hook: str
    payoff: str
    source_moments: Optional[list[SourceMoment]] = None
    timestamp_reasoning: Optional[str] = None
    engagement_factors: Optional[EngagementFactors] = None
    virality_score: Optional[float] = None
    approved: bool = False


class StoryDiscoveryResult(BaseModel):
    """Story discovery result."""
    stories: list[StoryIdea]
    total_found: int


# ============================================================================
# Domain Models with Business Logic (C#-style)
# ============================================================================

class Module(BaseModel):
    """Module domain model."""
    module_id: UUID
    module_code: str
    module_name: str
    handler_method: str
    description: Optional[str] = None
    
    class Config:
        from_attributes = True


class PipelineStep(BaseModel):
    """Pipeline step domain model with hierarchical children."""
    step_id: UUID
    pipeline_id: UUID
    module: Module
    step_order: int
    parent_step_id: Optional[UUID] = None
    children: list['PipelineStep'] = []
    
    class Config:
        from_attributes = True
    
    def is_session_level(self) -> bool:
        """Check if step is session-level (no parent)."""
        return self.parent_step_id is None
    
    def is_story_level(self) -> bool:
        """Check if step is story-level (has parent)."""
        return self.parent_step_id is not None


class Pipeline(BaseModel):
    """Pipeline domain model with orchestration logic."""
    pipeline_id: UUID
    pipeline_name: str
    description: Optional[str] = None
    is_default: bool = False
    steps: list[PipelineStep] = []
    
    class Config:
        from_attributes = True
    
    def get_next_step(self, tracker_id: UUID, tracker_type: str, db: Session) -> Optional[PipelineStep]:
        """
        Get next pending step for a tracker (session or story).
        
        Args:
            tracker_id: Session ID or Story ID
            tracker_type: 'session' or 'story'
            db: Database session
            
        Returns:
            Next PipelineStep to execute, or None if all complete
        """
        from app.db import models
        
        # Get relevant steps for this tracker type
        if tracker_type == 'session':
            relevant_steps = [s for s in self.steps if s.is_session_level()]
        else:  # story
            relevant_steps = [s for s in self.steps if s.is_story_level()]
        
        # Sort by step_order
        relevant_steps.sort(key=lambda s: s.step_order)
        
        # Find first step that's not completed
        for step in relevant_steps:
            # Check if this step has a completed execution
            execution = db.query(models.OperationExecution).filter(
                models.OperationExecution.tracker_id == tracker_id,
                models.OperationExecution.tracker_type == tracker_type,
                models.OperationExecution.step_id == step.step_id,
                models.OperationExecution.state == 'completed',
                models.OperationExecution.active == True
            ).first()
            
            if not execution:
                return step
        
        return None
    
    def get_all_steps_ordered(self, tracker_type: str) -> list[PipelineStep]:
        """
        Get all steps for a tracker type in execution order.
        
        Args:
            tracker_type: 'session' or 'story'
            
        Returns:
            Ordered list of PipelineSteps
        """
        if tracker_type == 'session':
            steps = [s for s in self.steps if s.is_session_level()]
        else:
            steps = [s for s in self.steps if s.is_story_level()]
        
        return sorted(steps, key=lambda s: s.step_order)
    
    def get_step_order(self, module_code: str, tracker_type: str) -> int:
        """
        Get execution order for a module code.
        
        Args:
            module_code: Module code (e.g., 'M0')
            tracker_type: 'session' or 'story'
            
        Returns:
            Step order (0-indexed), or 999 if not found
        """
        steps = self.get_all_steps_ordered(tracker_type)
        for step in steps:
            if step.module.module_code == module_code:
                return step.step_order
        return 999


# ============================================================================
# API Request/Response Schemas
# ============================================================================

class CreateSessionRequest(BaseModel):
    """Request to create a new session."""
    vod_url: str = Field(..., description="YouTube or Twitch VOD URL")
    match_id: str = Field(..., description="Riot match ID (e.g., NA1_5427524386)")
    player_puuid: str = Field(..., description="Player PUUID from Riot API")


class SessionResponse(BaseModel):
    """Session information."""
    session_id: UUID
    created_at: datetime
    
    class Config:
        from_attributes = True


class OperationExecutionResponse(BaseModel):
    """Operation execution details."""
    execution_id: UUID
    module_code: str
    module_name: str
    state: str
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_ms: Optional[int] = None
    error_message: Optional[str] = None
    output_data: Optional[dict] = None
    
    class Config:
        from_attributes = True


class SessionOperationsResponse(BaseModel):
    """All operations for a session."""
    session_id: UUID
    operations: list[OperationExecutionResponse]


class CurrentOperationResponse(BaseModel):
    """Current running operation for a session."""
    session_id: UUID
    current_operation: Optional[OperationExecutionResponse] = None


class SessionStatusResponse(BaseModel):
    """Session status derived from operations."""
    session_id: UUID
    status: str  # created, processing, awaiting_review, generating, completed, failed
    current_step: Optional[str] = None
    stories_found: Optional[int] = None
    approved_count: Optional[int] = None
    completed_count: Optional[int] = None
    error: Optional[str] = None


# ============================================================================
# Story Schemas
# ============================================================================

class SourceMoment(BaseModel):
    """Story source moment."""
    moment_id: str
    timestamp_sec: float
    duration_sec: float
    role: str  # setup, climax, payoff


class StoryData(BaseModel):
    """Story content."""
    title: str
    brief: str
    start_sec: float
    end_sec: float
    duration_sec: float
    hook: str
    payoff: str
    virality_score: Optional[float] = None


class StoryResponse(BaseModel):
    """Story response."""
    story_id: UUID
    parent_session_id: UUID  # Discovery session
    session_id: Optional[UUID] = None  # Render session (NULL = unrendered)
    title: str
    brief: str
    start_sec: float
    end_sec: float
    duration_sec: float
    hook: str
    payoff: str
    virality_score: Optional[float] = None
    approved: bool
    created_at: datetime
    
    class Config:
        from_attributes = True


class ApproveStoriesRequest(BaseModel):
    """Request to approve stories."""
    story_ids: list[UUID]


class CreateShortRequest(BaseModel):
    """Request to create a short from a story."""
    story_id: UUID


class ShortResponse(BaseModel):
    """Short response."""
    story_id: UUID
    video_path: str
    thumbnail_path: Optional[str] = None
    duration_sec: float
    completed_at: datetime
    
    class Config:
        from_attributes = True
