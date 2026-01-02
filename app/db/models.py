"""
Database models for Kairos.
"""
from sqlalchemy import Column, String, Boolean, Integer, ForeignKey, CheckConstraint, DECIMAL, Text, TIMESTAMP
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from .database import Base
import enum
import uuid


class OperationState(enum.Enum):
    """State of an operation execution."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# ============================================================================
# MODULE REGISTRY
# ============================================================================

class Module(Base):
    __tablename__ = "modules"
    
    module_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    module_code = Column(String(10), unique=True, nullable=False)
    module_name = Column(Text, nullable=False)
    description = Column(Text)
    handler_method = Column(String(50), nullable=False)
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    steps = relationship("PipelineStep", back_populates="module")


# ============================================================================
# PIPELINE CONFIGURATION
# ============================================================================

class Pipeline(Base):
    __tablename__ = "pipelines"
    
    pipeline_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    pipeline_name = Column(String(100), unique=True, nullable=False)
    description = Column(Text)
    is_default = Column(Boolean, default=False)
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    steps = relationship("PipelineStep", back_populates="pipeline")
    sessions = relationship("Session", back_populates="pipeline")


class PipelineStep(Base):
    __tablename__ = "pipeline_steps"
    
    step_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    pipeline_id = Column(UUID(as_uuid=True), ForeignKey("pipelines.pipeline_id", ondelete="CASCADE"), nullable=False)
    module_id = Column(UUID(as_uuid=True), ForeignKey("modules.module_id"), nullable=False)
    step_order = Column(Integer, nullable=False)
    parent_step_id = Column(UUID(as_uuid=True), ForeignKey("pipeline_steps.step_id", ondelete="CASCADE"))
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    pipeline = relationship("Pipeline", back_populates="steps")
    module = relationship("Module", back_populates="steps")
    parent = relationship("PipelineStep", remote_side=[step_id], foreign_keys=[parent_step_id], backref="children")
    executions = relationship("OperationExecution", back_populates="step")


# ============================================================================
# SESSION MANAGEMENT
# ============================================================================

class Session(Base):
    __tablename__ = "sessions"
    __table_args__ = (
        CheckConstraint("session_type IN ('short_stories', 'short_creator')", name="check_session_type"),
    )
    
    session_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    pipeline_id = Column(UUID(as_uuid=True), ForeignKey("pipelines.pipeline_id"), nullable=False)
    parent_session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.session_id", ondelete="CASCADE"))
    session_type = Column(String(20), nullable=False)
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    pipeline = relationship("Pipeline", back_populates="sessions")
    vod = relationship("SessionVOD", back_populates="session", uselist=False)
    parent_session = relationship("Session", remote_side=[session_id], foreign_keys=[parent_session_id], backref="child_sessions")
    operations = relationship(
        "OperationExecution",
        primaryjoin="and_(Session.session_id == foreign(OperationExecution.tracker_id), OperationExecution.tracker_type == 'session')",
        viewonly=True
    )


class SessionVOD(Base):
    __tablename__ = "session_vods"
    
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.session_id", ondelete="CASCADE"), primary_key=True)
    vod_url = Column(Text, nullable=False)
    match_id = Column(Text, nullable=False)
    player_puuid = Column(Text, nullable=False)
    layout_metadata = Column(JSONB, nullable=True)  # Stores CV-detected layout (facecam/gameplay regions)
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    session = relationship("Session", back_populates="vod")


# ============================================================================
# OPERATION EXECUTION TRACKING
# ============================================================================

class OperationExecution(Base):
    __tablename__ = "operation_executions"
    __table_args__ = (
        CheckConstraint("tracker_type IN ('session', 'story')", name="check_tracker_type"),
        CheckConstraint("state IN ('pending', 'running', 'completed', 'failed')", name="check_state"),
    )
    
    execution_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tracker_id = Column(UUID(as_uuid=True), nullable=False)
    tracker_type = Column(String(20), nullable=False)  # 'session' or 'story'
    step_id = Column(UUID(as_uuid=True), ForeignKey("pipeline_steps.step_id"), nullable=False)
    state = Column(String(20), nullable=False, default="pending")
    
    input_params = Column(JSONB)
    output_data = Column(JSONB)
    
    error_message = Column(Text)
    error_traceback = Column(Text)
    
    retry_count = Column(Integer, default=0)
    parent_execution_id = Column(UUID(as_uuid=True), ForeignKey("operation_executions.execution_id"))
    
    started_at = Column(TIMESTAMP)
    completed_at = Column(TIMESTAMP)
    duration_ms = Column(Integer)
    
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    session = relationship(
        "Session",
        primaryjoin="and_(OperationExecution.tracker_id == foreign(Session.session_id), OperationExecution.tracker_type == 'session')",
        viewonly=True
    )
    step = relationship("PipelineStep", back_populates="executions")


# ============================================================================
# MODULE OUTPUT DATA
# ============================================================================

class Caption(Base):
    __tablename__ = "captions"
    
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.session_id", ondelete="CASCADE"), primary_key=True)
    segments = Column(JSONB, nullable=False)
    word_count = Column(Integer, nullable=False)
    duration_sec = Column(DECIMAL(10, 2), nullable=False)
    fetched_at = Column(TIMESTAMP, server_default=func.now())


class GameData(Base):
    __tablename__ = "game_data"
    
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.session_id", ondelete="CASCADE"), primary_key=True)
    match_id = Column(Text, nullable=False)
    data = Column(JSONB, nullable=False)
    fetched_at = Column(TIMESTAMP, server_default=func.now())


class Story(Base):
    __tablename__ = "stories"
    __table_args__ = (
        CheckConstraint(
            "story_type IN ('base_short', 'moment', 'comeback', 'educational', 'comedy')",
            name="check_story_type"
        ),
    )
    
    story_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    parent_session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False)
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.session_id", ondelete="SET NULL"))
    
    # Story metadata
    story_type = Column(String(20), default="moment")  # base_short, moment, comeback, educational, comedy
    champion_name = Column(Text)  # Primary champion featured
    title = Column(Text, nullable=False)
    brief = Column(Text, nullable=False)
    
    # Timestamps
    start_sec = Column(DECIMAL(10, 2), nullable=False)
    end_sec = Column(DECIMAL(10, 2), nullable=False)
    duration_sec = Column(DECIMAL(10, 2), nullable=False)
    
    # Content
    hook = Column(Text, nullable=False)
    payoff = Column(Text, nullable=False)
    
    # Traceability (NEW)
    source_moments = Column(JSONB)  # [{"moment_id": "m1", "timestamp_sec": 423.5, "role": "setup"}]
    timestamp_reasoning = Column(Text)  # Why these timestamps were chosen
    
    # Scoring (NEW)
    engagement_factors = Column(JSONB)  # {"visual": 8, "emotional": 9, "shareability": 7}
    virality_score = Column(DECIMAL(3, 1))  # Calculated from engagement_factors
    
    # Approval
    approved = Column(Boolean, default=False)
    approved_at = Column(TIMESTAMP)
    created_at = Column(TIMESTAMP, server_default=func.now())
    
    # Relationships
    parent_session = relationship("Session", foreign_keys=[parent_session_id])
    render_session = relationship("Session", foreign_keys=[session_id])


class AssembledClip(Base):
    __tablename__ = "assembled_clips"
    
    story_id = Column(UUID(as_uuid=True), ForeignKey("stories.story_id", ondelete="CASCADE"), primary_key=True)
    video_path = Column(Text, nullable=False)
    duration_sec = Column(DECIMAL(10, 2), nullable=False)
    assembled_at = Column(TIMESTAMP, server_default=func.now())


class CaptionedShort(Base):
    __tablename__ = "captioned_shorts"
    
    story_id = Column(UUID(as_uuid=True), ForeignKey("stories.story_id", ondelete="CASCADE"), primary_key=True)
    video_path = Column(Text, nullable=False)
    caption_data = Column(JSONB, nullable=False)
    generated_at = Column(TIMESTAMP, server_default=func.now())


class FinalShort(Base):
    __tablename__ = "final_shorts"
    
    story_id = Column(UUID(as_uuid=True), ForeignKey("stories.story_id", ondelete="CASCADE"), primary_key=True)
    video_path = Column(Text, nullable=False)
    thumbnail_path = Column(Text)
    video_metadata = Column(JSONB)
    duration_sec = Column(DECIMAL(10, 2), nullable=False)
    completed_at = Column(TIMESTAMP, server_default=func.now())
