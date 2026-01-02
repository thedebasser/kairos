"""Database helper functions for operation execution tracking."""
from datetime import datetime
from uuid import UUID
from typing import Optional, Dict, Any
from decimal import Decimal
import json
import traceback
import time
from sqlalchemy.orm import Session, joinedload
from app.db.models import OperationExecution, Session as SessionModel, Story, Pipeline, PipelineStep, Module


def _normalize_jsonable(data: Any) -> Any:
    """Return a JSON-serializable representation of the provided data."""

    def _default(value: Any) -> Any:
        if isinstance(value, Decimal):
            return float(value)
        if isinstance(value, set):
            return list(value)
        raise TypeError(f"Unsupported type for JSON serialization: {type(value)!r}")

    return json.loads(json.dumps(data, default=_default)) if data is not None else None


def load_pipeline_with_steps(db: Session, pipeline_id: UUID) -> Optional[Pipeline]:
    """
    Load pipeline with all steps, modules, and children.
    
    Args:
        db: Database session
        pipeline_id: Pipeline UUID
        
    Returns:
        Pipeline ORM model with eager-loaded relationships
    """
    from sqlalchemy.orm import selectinload
    
    return db.query(Pipeline).options(
        selectinload(Pipeline.steps).selectinload(PipelineStep.module),
        selectinload(Pipeline.steps).selectinload(PipelineStep.children).selectinload(PipelineStep.module)
    ).filter(Pipeline.pipeline_id == pipeline_id).first()


def get_default_pipeline(db: Session) -> Optional[Pipeline]:
    """
    Get the default pipeline with eager-loaded relationships.
    
    Args:
        db: Database session
        
    Returns:
        Default Pipeline ORM model
    """
    from sqlalchemy.orm import selectinload
    
    return db.query(Pipeline).options(
        selectinload(Pipeline.steps).selectinload(PipelineStep.module),
        selectinload(Pipeline.steps).selectinload(PipelineStep.children).selectinload(PipelineStep.module)
    ).filter(Pipeline.is_default == True).first()


def get_pipeline_by_name(db: Session, pipeline_name: str) -> Optional[Pipeline]:
    """
    Get pipeline by name with eager-loaded relationships.
    
    Args:
        db: Database session
        pipeline_name: Pipeline name ('short_stories' or 'short_creator')
        
    Returns:
        Pipeline ORM model or None
    """
    from sqlalchemy.orm import selectinload
    
    return db.query(Pipeline).options(
        selectinload(Pipeline.steps).selectinload(PipelineStep.module),
        selectinload(Pipeline.steps).selectinload(PipelineStep.children).selectinload(PipelineStep.module)
    ).filter(Pipeline.pipeline_name == pipeline_name).first()


def get_session_or_404(db: Session, session_id: UUID) -> SessionModel:
    """
    Get session by ID or raise HTTPException 404.
    
    Args:
        db: Database session
        session_id: Session UUID
        
    Returns:
        Session ORM model
        
    Raises:
        HTTPException: If session not found
    """
    from fastapi import HTTPException
    
    session = db.query(SessionModel).filter(SessionModel.session_id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


def create_session_operations(db: Session, session_id: UUID, pipeline_id: UUID) -> None:
    """
    Create pending operations for all steps in a pipeline.
    
    Args:
        db: Database session
        session_id: Session UUID
        pipeline_id: Pipeline UUID
    """
    # Get all steps in pipeline
    steps = db.query(PipelineStep).filter(
        PipelineStep.pipeline_id == pipeline_id
    ).all()
    
    for step in steps:
        op = OperationExecution(
            tracker_id=session_id,
            tracker_type='session',
            step_id=step.step_id,
            state='pending'
        )
        db.add(op)
    
    db.commit()


def create_story_operations(db: Session, story_id: UUID, pipeline_id: UUID) -> None:
    """
    Create pending operations for all story-level steps in a pipeline.
    
    Args:
        db: Database session
        story_id: Story UUID
        pipeline_id: Pipeline UUID
    """
    # Get all story-level steps (parent_step_id is NOT NULL)
    steps = db.query(PipelineStep).filter(
        PipelineStep.pipeline_id == pipeline_id,
        PipelineStep.parent_step_id.isnot(None)
    ).all()
    
    for step in steps:
        op = OperationExecution(
            tracker_id=story_id,
            tracker_type='story',
            step_id=step.step_id,
            state='pending'
        )
        db.add(op)
    
    db.commit()


def get_next_pending_operation(
    db: Session,
    tracker_id: UUID,
    tracker_type: str
) -> Optional[OperationExecution]:
    """
    Get the next pending operation for a tracker (latest operation per step).
    
    Args:
        db: Database session
        tracker_id: Session or story UUID
        tracker_type: 'session' or 'story'
        
    Returns:
        Next pending operation with joined step and module, or None
    """
    from sqlalchemy import func
    from sqlalchemy.orm import selectinload
    
    # Get latest execution per step
    latest_subq = db.query(
        OperationExecution.step_id,
        func.max(OperationExecution.created_at).label('max_created')
    ).filter(
        OperationExecution.tracker_id == tracker_id,
        OperationExecution.tracker_type == tracker_type
    ).group_by(OperationExecution.step_id).subquery()
    
    # Get pending operations from latest executions, ordered by step_order
    return db.query(OperationExecution).join(
        latest_subq,
        (OperationExecution.step_id == latest_subq.c.step_id) &
        (OperationExecution.created_at == latest_subq.c.max_created)
    ).join(
        PipelineStep, OperationExecution.step_id == PipelineStep.step_id
    ).options(
        selectinload(OperationExecution.step).selectinload(PipelineStep.module)
    ).filter(
        OperationExecution.state == 'pending'
    ).order_by(PipelineStep.step_order).first()


def get_failed_operations(
    db: Session,
    tracker_id: UUID,
    tracker_type: str
) -> list[OperationExecution]:
    """
    Get all failed operations for a tracker (latest per step), ordered by step_order.
    
    Args:
        db: Database session
        tracker_id: Session or story UUID
        tracker_type: 'session' or 'story'
        
    Returns:
        List of failed operations with joined step and module
    """
    from sqlalchemy import func
    from sqlalchemy.orm import selectinload
    
    # Get latest execution per step
    latest_subq = db.query(
        OperationExecution.step_id,
        func.max(OperationExecution.created_at).label('max_created')
    ).filter(
        OperationExecution.tracker_id == tracker_id,
        OperationExecution.tracker_type == tracker_type
    ).group_by(OperationExecution.step_id).subquery()
    
    # Get failed operations from latest executions
    return db.query(OperationExecution).join(
        latest_subq,
        (OperationExecution.step_id == latest_subq.c.step_id) &
        (OperationExecution.created_at == latest_subq.c.max_created)
    ).join(
        PipelineStep, OperationExecution.step_id == PipelineStep.step_id
    ).options(
        selectinload(OperationExecution.step).selectinload(PipelineStep.module)
    ).filter(
        OperationExecution.state == 'failed'
    ).order_by(PipelineStep.step_order).all()


def get_all_operations(
    db: Session,
    tracker_id: UUID,
    tracker_type: str,
    state_filter: Optional[str] = None
) -> list[OperationExecution]:
    """
    Get all operations for a tracker.
    
    Uses expire_all() to bypass SQLAlchemy's identity map cache,
    ensuring fresh data is fetched from the database.
    
    Args:
        db: Database session
        tracker_id: Session or story UUID
        tracker_type: 'session' or 'story'
        state_filter: Optional state filter ('pending', 'running', 'completed', 'failed')
        
    Returns:
        List of all operations with joined step and module
    """
    # Expire all cached objects to force fresh DB read
    db.expire_all()
    
    query = db.query(OperationExecution).join(
        PipelineStep, OperationExecution.step_id == PipelineStep.step_id
    ).join(
        Module, PipelineStep.module_id == Module.module_id
    ).options(
        joinedload(OperationExecution.step).joinedload(PipelineStep.module)
    ).filter(
        OperationExecution.tracker_id == tracker_id,
        OperationExecution.tracker_type == tracker_type
    )
    
    if state_filter:
        query = query.filter(OperationExecution.state == state_filter)
    
    return query.order_by(PipelineStep.step_order, OperationExecution.created_at).all()


def get_current_operation(
    db: Session,
    tracker_id: UUID,
    tracker_type: str
) -> Optional[OperationExecution]:
    """
    Get the currently running operation for a tracker.
    
    Uses expire_all() to bypass SQLAlchemy's identity map cache,
    ensuring fresh data is fetched from the database.
    This is critical for progress polling where another process
    (FFmpeg background task) is updating the same rows.
    
    Args:
        db: Database session
        tracker_id: Session or story UUID
        tracker_type: 'session' or 'story'
        
    Returns:
        Currently running operation or None
    """
    from sqlalchemy.orm import selectinload
    
    # Expire all cached objects to force fresh DB read
    # This is necessary because progress updates come from a different session
    db.expire_all()
    
    return db.query(OperationExecution).join(
        PipelineStep, OperationExecution.step_id == PipelineStep.step_id
    ).options(
        selectinload(OperationExecution.step).selectinload(PipelineStep.module)
    ).filter(
        OperationExecution.tracker_id == tracker_id,
        OperationExecution.tracker_type == tracker_type,
        OperationExecution.state == 'running'
    ).order_by(PipelineStep.step_order, OperationExecution.created_at.desc()).first()


def start_operation(db: Session, execution: OperationExecution) -> None:
    """
    Mark operation as running.
    
    Args:
        db: Database session
        execution: Operation execution record
    """
    execution.state = 'running'
    execution.started_at = datetime.now()
    db.commit()


def complete_operation(
    db: Session,
    execution: OperationExecution,
    output_data: Dict[str, Any],
    duration_ms: int
) -> None:
    """
    Mark operation as completed.
    
    Args:
        db: Database session
        execution: Operation execution record
        output_data: Output data from operation
        duration_ms: Duration in milliseconds
    """
    execution.state = 'completed'
    execution.completed_at = datetime.now()
    execution.duration_ms = duration_ms
    execution.output_data = _normalize_jsonable(output_data)
    db.commit()


def fail_operation(
    db: Session,
    execution: OperationExecution,
    error_message: str,
    duration_ms: int
) -> None:
    """
    Mark operation as failed.
    
    Args:
        db: Database session
        execution: Operation execution record
        error_message: Error message
        duration_ms: Duration in milliseconds
    """
    execution.state = 'failed'
    execution.completed_at = datetime.now()
    execution.duration_ms = duration_ms
    execution.error_message = error_message
    execution.error_traceback = traceback.format_exc()
    db.commit()


def update_operation_progress(
    db: Session,
    execution_id: UUID,
    progress_data: Dict[str, Any]
) -> None:
    """
    Update operation output_data with progress information.
    
    Uses a fresh DB session to avoid transaction lock issues.
    
    Args:
        db: Database session (ignored, kept for API compatibility)
        execution_id: Operation execution UUID
        progress_data: Progress data to merge into output_data
    """
    from app.db.database import SessionLocal

    # Use fresh session to avoid holding locks
    fresh_db = SessionLocal()
    try:
        execution = fresh_db.query(OperationExecution).filter(
            OperationExecution.execution_id == execution_id
        ).first()
        
        if execution:
            # Merge progress data into existing output_data
            current_output = execution.output_data or {}
            merged = {**current_output, **progress_data}
            execution.output_data = _normalize_jsonable(merged)
            fresh_db.commit()
    finally:
        fresh_db.close()


def create_retry_operation(db: Session, failed_execution: OperationExecution) -> OperationExecution:
    """
    Create a new operation execution for retry (event sourcing pattern).
    
    Args:
        db: Database session
        failed_execution: Previous failed execution
        
    Returns:
        New operation execution record
    """
    new_op = OperationExecution(
        tracker_id=failed_execution.tracker_id,
        tracker_type=failed_execution.tracker_type,
        step_id=failed_execution.step_id,
        state='pending',
        retry_count=failed_execution.retry_count + 1,
        parent_execution_id=failed_execution.execution_id
    )
    db.add(new_op)
    db.commit()
    db.refresh(new_op)
    return new_op


def get_session_by_id(db: Session, session_id: UUID) -> Optional[SessionModel]:
    """
    Get session by ID.
    
    Args:
        db: Database session
        session_id: Session UUID
        
    Returns:
        Session model or None
    """
    return db.query(SessionModel).filter(SessionModel.session_id == session_id).first()


def get_story_by_id(db: Session, story_id: UUID) -> Optional[Story]:
    """
    Get story by ID.
    
    Args:
        db: Database session
        story_id: Story UUID
        
    Returns:
        Story model or None
    """
    return db.query(Story).filter(Story.story_id == story_id).first()


def get_stories_by_session(db: Session, session_id: UUID) -> list[Story]:
    """
    Get all stories for a parent session (short_stories session).
    
    Args:
        db: Database session
        session_id: Parent session UUID
        
    Returns:
        List of stories ordered by virality score
    """
    return db.query(Story).filter(Story.parent_session_id == session_id).order_by(Story.virality_score.desc()).all()


def get_unrendered_stories(db: Session, parent_session_id: UUID) -> list[Story]:
    """
    Get stories that haven't been rendered yet (session_id IS NULL).
    
    Args:
        db: Database session
        parent_session_id: Parent session UUID
        
    Returns:
        List of unrendered stories ordered by virality score
    """
    return db.query(Story).filter(
        Story.parent_session_id == parent_session_id,
        Story.session_id.is_(None)
    ).order_by(Story.virality_score.desc()).all()


def get_approved_stories(db: Session, session_id: UUID) -> list[Story]:
    """
    Get approved stories for a parent session.
    
    Args:
        db: Database session
        session_id: Parent session UUID
        
    Returns:
        List of approved stories
    """
    return db.query(Story).filter(
        Story.parent_session_id == session_id,
        Story.approved == True
    ).all()
