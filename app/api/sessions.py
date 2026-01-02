"""API routes for session management."""
from uuid import uuid4, UUID
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Query, Response
from fastapi import status
from sqlalchemy.orm import Session
import traceback
import logging

from app.db.database import get_db
from app.db.models import Session as SessionModel, OperationExecution, Pipeline
from app.orchestrator import PipelineOrchestrator, OrchestratorError
from app.models.schemas import (
    CreateSessionRequest,
    SessionCreateShortStories,
    SessionCreateShortCreator,
    SessionResponse,
    SessionStatusResponse,
    SessionOperationsResponse,
    CurrentOperationResponse,
    OperationExecutionResponse,
    StoryResponse
)
from app.db.helpers import (
    get_default_pipeline,
    get_all_operations,
    get_current_operation,
    get_pipeline_by_name,
    get_stories_by_session,
    get_session_or_404,
)


router = APIRouter(prefix="/sessions", tags=["sessions"])
logger = logging.getLogger(__name__)


@router.post("/", response_model=SessionResponse)
def create_session(request: SessionCreateShortStories | SessionCreateShortCreator, db: Session = Depends(get_db)):
    """
    Create new session - supports both short_stories (discovery) and short_creator (rendering) types.
    
    Args:
        request: Session creation request with type-specific fields
        db: Database session
        
    Returns:
        SessionResponse with session metadata
        
    Raises:
        HTTPException: If creation fails
    """
    try:
        session_id = uuid4()
        
        if request.type == "short_stories":
            # Short stories pipeline: M0 → M2 → M5 (discover stories)
            pipeline = get_pipeline_by_name(db, "short_stories")
            if not pipeline:
                raise HTTPException(status_code=500, detail="short_stories pipeline not found")
            
            # Create session record
            session = SessionModel(
                session_id=session_id,
                pipeline_id=pipeline.pipeline_id,
                parent_session_id=None,
                session_type="short_stories"
            )
            db.add(session)
            db.commit()
            
            # Start discovery pipeline
            orchestrator = PipelineOrchestrator(db, pipeline_name="short_stories")
            orchestrator.start_session(
                session_id=session_id,
                vod_url=request.vod_url,
                match_id=request.match_id,
                player_puuid=request.player_puuid,
                db=db
            )
            
        elif request.type == "short_creator":
            # Short creator pipeline: M9 → M10 → M8 (render single story)
            pipeline = get_pipeline_by_name(db, "short_creator")
            if not pipeline:
                raise HTTPException(status_code=500, detail="short_creator pipeline not found")
            
            # Create session record
            session = SessionModel(
                session_id=session_id,
                pipeline_id=pipeline.pipeline_id,
                parent_session_id=request.parent_session_id,
                session_type="short_creator"
            )
            db.add(session)
            db.commit()
            
            # Start render pipeline for specific story
            orchestrator = PipelineOrchestrator(db, pipeline_name="short_creator")
            orchestrator.start_short_creator_session(
                session_id=session_id,
                parent_session_id=request.parent_session_id,
                story_id=request.story_id,
                db=db
            )
            
        else:
            raise HTTPException(status_code=400, detail=f"Unknown session type: {request.type}")
        
        return SessionResponse(
            session_id=session_id,
            created_at=session.created_at
        )
        
    except OrchestratorError as e:
        raise HTTPException(status_code=500, detail=f"{str(e)}\n\n{traceback.format_exc()}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Session creation failed: {str(e)}\n\n{traceback.format_exc()}")


@router.get("/{session_id}/status")
def get_status(session_id: str, db: Session = Depends(get_db)):
    """
    Get session status.
    
    Args:
        session_id: Session UUID
        db: Database session
        
    Returns:
        SessionStatusResponse
        
    Raises:
        HTTPException: If session not found
    """
    try:
        # Validate session exists
        session = db.query(SessionModel).filter(
            SessionModel.session_id == session_id
        ).first()
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Get operations
        ops = get_all_operations(db, session_id, 'session')
        
        # Determine status
        if not ops:
            status = 'created'
        elif any(op.state == 'failed' for op in ops):
            status = 'failed'
        elif any(op.state == 'running' for op in ops):
            status = 'processing'
        elif all(op.state == 'completed' for op in ops):
            status = 'completed'
        else:
            status = 'processing'
        
        # Get current step
        current_step = None
        for op in ops:
            if op.state in ('running', 'pending'):
                current_step = op.step.module.module_code
                break
        
        return SessionStatusResponse(
            session_id=session_id,
            status=status,
            current_step=current_step
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Get status failed")
        raise HTTPException(status_code=500, detail=f"{str(e)}\n\n{traceback.format_exc()}")


@router.get("/{session_id}/operations", response_model=SessionOperationsResponse)
def get_operations(
    session_id: str,
    state: str = None,
    db: Session = Depends(get_db)
):
    """
    Get all operations for a session.
    
    Args:
        session_id: Session UUID
        state: Optional state filter (pending, running, completed, failed)
        db: Database session
        
    Returns:
        SessionOperationsResponse with all operation details
        
    Raises:
        HTTPException: If session not found
    """
    try:
        # Validate session exists
        session = db.query(SessionModel).filter(
            SessionModel.session_id == session_id
        ).first()
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Validate state filter if provided
        if state and state not in ('pending', 'running', 'completed', 'failed'):
            raise HTTPException(status_code=400, detail="Invalid state filter. Must be: pending, running, completed, or failed")
        
        # Get all operations for this session
        ops = get_all_operations(db, session_id, 'session', state_filter=state)
        
        # Format response
        operations_list = [
            OperationExecutionResponse(
                execution_id=op.execution_id,
                module_code=op.step.module.module_code,
                module_name=op.step.module.module_name,
                state=op.state,
                started_at=op.started_at,
                completed_at=op.completed_at,
                duration_ms=op.duration_ms,
                error_message=op.error_message,
                output_data=op.output_data
            )
            for op in ops
        ]
        
        return SessionOperationsResponse(
            session_id=session_id,
            operations=operations_list
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Get operations failed")
        raise HTTPException(status_code=500, detail=f"{str(e)}\n\n{traceback.format_exc()}")


@router.get("/{session_id}/current", response_model=CurrentOperationResponse)
def get_current(session_id: str, db: Session = Depends(get_db)):
    """
    Get currently running operation for a session.
    
    Args:
        session_id: Session UUID
        db: Database session
        
    Returns:
        CurrentOperationResponse with current operation or null
        
    Raises:
        HTTPException: If session not found
    """
    try:
        # Validate session exists
        session = db.query(SessionModel).filter(
            SessionModel.session_id == session_id
        ).first()
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Get current running operation
        op = get_current_operation(db, session_id, 'session')
        
        # Format response
        current_op = None
        if op:
            current_op = OperationExecutionResponse(
                execution_id=op.execution_id,
                module_code=op.step.module.module_code,
                module_name=op.step.module.module_name,
                state=op.state,
                started_at=op.started_at,
                completed_at=op.completed_at,
                duration_ms=op.duration_ms,
                error_message=op.error_message,
                output_data=op.output_data
            )
        
        return CurrentOperationResponse(
            session_id=session_id,
            current_operation=current_op
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Get current operation failed")
        raise HTTPException(status_code=500, detail=f"{str(e)}\n\n{traceback.format_exc()}")


def _background_execute(session_id: str, execution_id: str) -> None:
    """Background task that executes a specific operation in a separate DB session."""
    logger.debug("Starting background task for execution %s", execution_id)
    
    from app.orchestrator import PipelineOrchestrator
    from app.db.database import SessionLocal
    from app.db.models import OperationExecution
    from uuid import UUID
    
    db = SessionLocal()
    try:
        execution_uuid = UUID(execution_id)
        logger.debug("Fetching execution %s", execution_uuid)
        execution = db.query(OperationExecution).filter(
            OperationExecution.execution_id == execution_uuid
        ).first()
        
        if not execution:
            logger.error("Execution %s not found", execution_uuid)
            raise ValueError(f"Execution {execution_uuid} not found")
        
        module_code = execution.step.module.module_code if execution.step and execution.step.module else "unknown"
        module_name = execution.step.module.module_name if execution.step and execution.step.module else "unknown"
        logger.info("Executing %s (%s)", module_code, module_name)
        orchestrator = PipelineOrchestrator(db)
        orchestrator._execute_operation(execution, UUID(session_id), db)
        logger.info("Execution %s completed successfully", execution_uuid)
    except Exception as e:
        logger.exception("Background execution failed: %s", e)
        raise
    finally:
        db.close()
        logger.debug("DB session closed")


def _perform_session_reset(session_uuid: UUID, db: Session) -> dict:
    """Reset operations for a session to pending state.
    
    Forcefully marks ALL running/pending operations as failed, then creates
    fresh pending operations for each pipeline step. This ensures a clean slate.
    """
    logger.info("Reset session %s: start", session_uuid)
    db.rollback()

    session = db.query(SessionModel).filter(SessionModel.session_id == session_uuid).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    from sqlalchemy import text, func

    # Step 1: Force-fail ALL running and pending operations (no SKIP LOCKED - we want everything)
    result = db.execute(
        text(
            """
            UPDATE operation_executions
            SET state = 'failed',
                completed_at = COALESCE(completed_at, NOW()),
                error_message = COALESCE(error_message, 'Forcefully reset by user')
            WHERE tracker_id = :session_id
              AND tracker_type = 'session'
              AND state IN ('running', 'pending')
            RETURNING execution_id
            """
        ),
        {"session_id": str(session_uuid)}
    )
    failed_count = len(result.fetchall())
    db.commit()
    
    if failed_count > 0:
        logger.info("Reset session %s: marked %d operations as failed", session_uuid, failed_count)

    # Step 2: Get unique step_ids for this session (we need one pending op per step)
    step_ids = db.execute(
        text(
            """
            SELECT DISTINCT step_id FROM operation_executions
            WHERE tracker_id = :session_id
              AND tracker_type = 'session'
            """
        ),
        {"session_id": str(session_uuid)}
    ).fetchall()

    # Step 3: Create fresh pending operation for each step
    new_pending = 0
    for (step_id,) in step_ids:
        # Get latest execution for this step to link as parent
        latest = db.execute(
            text(
                """
                SELECT execution_id, retry_count FROM operation_executions
                WHERE tracker_id = :session_id
                  AND tracker_type = 'session'
                  AND step_id = :step_id
                ORDER BY created_at DESC
                LIMIT 1
                """
            ),
            {"session_id": str(session_uuid), "step_id": step_id}
        ).fetchone()
        
        parent_id = latest[0] if latest else None
        retry_count = (latest[1] or 0) + 1 if latest else 0
        
        new_execution = OperationExecution(
            tracker_id=session_uuid,
            tracker_type="session",
            step_id=step_id,
            state="pending",
            retry_count=retry_count,
            parent_execution_id=parent_id
        )
        db.add(new_execution)
        new_pending += 1

    db.commit()
    logger.info("Reset session %s: created %d fresh pending executions", session_uuid, new_pending)

    return {
        "session_id": str(session_uuid),
        "failed_count": failed_count,
        "created_pending": new_pending,
        "message": f"Reset complete: failed {failed_count} stale ops, created {new_pending} fresh pending ops"
    }


def _background_reset(session_uuid: UUID) -> None:
    """Run session reset in background."""
    from app.db.database import SessionLocal

    db = SessionLocal()
    try:
        try:
            result = _perform_session_reset(session_uuid, db)
            logger.info("Background reset complete for %s: %s", session_uuid, result)
        except HTTPException as exc:
            logger.warning("Background reset failed for %s: %s", session_uuid, exc.detail)
        except Exception:  # pragma: no cover - safety net
            logger.exception("Background reset crashed for %s", session_uuid)
    finally:
        db.close()


@router.post("/{session_id}/execute", status_code=202)
def execute_next_operation(session_id: str, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """
    Start executing next pending operation in background (non-blocking).
    
    Returns immediately after starting the operation.
    Poll GET /current to track progress.
    
    Args:
        session_id: Session UUID
        background_tasks: FastAPI background task manager
        db: Database session
        
    Returns:
        Dict with execution_id and status=started
        
    Raises:
        HTTPException: If no pending operations or session not found
    """
    try:
        logger.debug("Starting execution for session %s", session_id)
        
        # Validate session exists
        session = db.query(SessionModel).filter(
            SessionModel.session_id == session_id
        ).first()
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        logger.debug("Session found, checking for operations to execute")
        
        # Get all operations for this session
        from app.db.helpers import get_all_operations, get_failed_operations, create_retry_operation
        all_ops = get_all_operations(db, session_id, 'session')
        
        # First check for failed operations and create retry
        failed_ops = get_failed_operations(db, UUID(session_id), 'session')
        if failed_ops:
            failed_op = failed_ops[0]
            logger.info(
                "Creating retry for failed operation: %s (attempt %d)",
                failed_op.step.module.module_code,
                failed_op.retry_count + 1
            )
            next_op = create_retry_operation(db, failed_op)
            execution_id = next_op.execution_id
            module_code = next_op.step.module.module_code
            module_name = next_op.step.module.module_name
        else:
            # No failed operations, look for pending
            pending_ops = [op for op in all_ops if op.state == 'pending']
            
            logger.debug("Found %d pending operations", len(pending_ops))
            
            if not pending_ops:
                raise HTTPException(status_code=400, detail="No pending operations")
            
            # Get the first pending operation
            next_op = pending_ops[0]
            next_step_order = next_op.step.step_order
            
            # Check if MOST RECENT execution of earlier steps succeeded
            # Group operations by step_id and get the latest execution for each
            from collections import defaultdict
            latest_by_step = defaultdict(lambda: None)
            
            for op in all_ops:
                if op.step.step_order < next_step_order:
                    step_id = op.step_id
                    # Keep the most recently started execution
                    if latest_by_step[step_id] is None or (
                        op.started_at and latest_by_step[step_id].started_at and 
                        op.started_at > latest_by_step[step_id].started_at
                    ):
                        latest_by_step[step_id] = op
            
            # Check if any prerequisite's latest execution failed
            failed_prerequisites = [
                op for op in latest_by_step.values() 
                if op and op.state == 'failed'
            ]
            
            if failed_prerequisites:
                failed_modules = ', '.join([
                    f"{op.step.module.module_code} ({op.step.module.module_name})"
                    for op in failed_prerequisites
                ])
                raise HTTPException(
                    status_code=400, 
                    detail=f"Cannot execute {next_op.step.module.module_code}: prerequisite modules failed: {failed_modules}"
                )
            
            execution_id = next_op.execution_id
            module_code = next_op.step.module.module_code
            module_name = next_op.step.module.module_name
            execution_id = next_op.execution_id
            module_code = next_op.step.module.module_code
            module_name = next_op.step.module.module_name
        
        logger.info("Launching background task for %s (%s)", module_code, module_name)
        
        # Launch background task with execution ID
        background_tasks.add_task(_background_execute, session_id, str(execution_id))
        
        logger.debug("Background task launched successfully")
        
        return {
            "status": "started",
            "execution_id": str(execution_id),
            "module_code": module_code,
            "module_name": module_name,
            "message": "Operation started in background. Poll GET /current to track progress."
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Execute operation failed")
        raise HTTPException(status_code=500, detail=f"Execution failed: {str(e)}\n\n{traceback.format_exc()}")


@router.post("/{session_id}/execute-all")
def execute_all_operations(session_id: str, db: Session = Depends(get_db)):
    """
    Execute all pending operations sequentially.
    
    Args:
        session_id: Session UUID
        db: Database session
        
    Returns:
        Execution summary
        
    Raises:
        HTTPException: If execution fails
    """
    try:
        # Validate session exists
        session = db.query(SessionModel).filter(
            SessionModel.session_id == session_id
        ).first()
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Create orchestrator
        orchestrator = PipelineOrchestrator(db)
        
        # Execute all operations
        result = orchestrator.execute_all_operations(session_id, db)
        
        return result
        
    except HTTPException:
        raise
    except OrchestratorError as e:
        logger.exception("Orchestrator error in execute_all")
        raise HTTPException(status_code=500, detail=f"{str(e)}\\n\\n{traceback.format_exc()}")
    except Exception as e:
        logger.exception("Execute all operations failed")
        raise HTTPException(status_code=500, detail=f"Execution failed: {str(e)}\n\n{traceback.format_exc()}")


@router.post("/{session_id}/fail-operation")
def fail_stuck_operation(
    session_id: str,
    module_code: str,
    db: Session = Depends(get_db)
):
    """
    Manually fail a stuck operation (creates new failed execution record).
    
    Args:
        session_id: Session UUID
        module_code: Module code (e.g., 'M0', 'M2')
        db: Database session
        
    Returns:
        New failed execution details
        
    Raises:
        HTTPException: If operation not found or already completed
    """
    try:
        from app.db.models import Module, PipelineStep
        from app.db.helpers import get_all_operations
        from datetime import datetime
        
        # Validate session exists
        session = db.query(SessionModel).filter(
            SessionModel.session_id == session_id
        ).first()
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Get latest operation for this module
        ops = get_all_operations(db, session_id, 'session')
        target_ops = [op for op in ops if op.step.module.module_code == module_code]
        
        if not target_ops:
            raise HTTPException(
                status_code=404,
                detail=f"No operations found for module {module_code}"
            )
        
        # Get latest operation for this module
        latest_op = max(target_ops, key=lambda op: op.created_at)
        
        if latest_op.state == 'failed':
            raise HTTPException(
                status_code=400,
                detail=f"Latest operation for {module_code} already in failed state"
            )
        
        if latest_op.state == 'completed':
            raise HTTPException(
                status_code=400,
                detail="Cannot fail a completed operation"
            )
        
        # Create new failed execution record (event sourcing pattern)
        failed_op = OperationExecution(
            tracker_id=session_id,
            tracker_type='session',
            step_id=latest_op.step_id,
            state='failed',
            started_at=datetime.now(),
            completed_at=datetime.now(),
            duration_ms=0,
            parent_execution_id=latest_op.execution_id,
            retry_count=latest_op.retry_count,
            error_message="Manually failed by user via API"
        )
        db.add(failed_op)
        db.commit()
        db.refresh(failed_op)
        
        return {
            "execution_id": str(failed_op.execution_id),
            "module_code": module_code,
            "state": failed_op.state,
            "message": f"Created new failed execution for {module_code} - will retry on next execution"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Fail operation endpoint failed")
        raise HTTPException(status_code=500, detail=f"Failed to create failed operation: {str(e)}\n\n{traceback.format_exc()}")


@router.post("/{session_id}/reset")
def reset_session(
    session_id: str,
    background_tasks: BackgroundTasks,
    response: Response,
    mode: str = Query("background", regex="^(background|sync)$"),
    db: Session = Depends(get_db)
):
    """Reset session operations, optionally running in the background."""
    try:
        try:
            session_uuid = UUID(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid session_id") from exc

        if mode == "sync":
            result = _perform_session_reset(session_uuid, db)
            return result

        background_tasks.add_task(_background_reset, session_uuid)
        response.status_code = status.HTTP_202_ACCEPTED
        return {
            "session_id": session_id,
            "status": "queued",
            "message": "Session reset scheduled. Poll /sessions/{session_id}/operations for progress."
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Reset session failed")
        raise HTTPException(status_code=500, detail=f"Reset failed: {str(e)}\n\n{traceback.format_exc()}")


@router.get("/{session_id}/stories", response_model=list[StoryResponse])
def get_session_stories(session_id: str, db: Session = Depends(get_db)):
    """
    Get all stories discovered by a short_stories session.
    
    Args:
        session_id: Parent session UUID (short_stories type)
        db: Database session
        
    Returns:
        List of StoryResponse objects ordered by virality_score DESC
        
    Raises:
        HTTPException: If session not found or wrong type
    """
    try:
        # Validate session exists and is short_stories type
        session = db.query(SessionModel).filter(
            SessionModel.session_id == session_id
        ).first()
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        if session.session_type != "short_stories":
            raise HTTPException(
                status_code=400,
                detail=f"Session type '{session.session_type}' does not produce stories. Only short_stories sessions can be queried."
            )
        
        # Get stories for this parent session
        stories = get_stories_by_session(db, session_id)
        
        return [
            StoryResponse(
                story_id=s.story_id,
                parent_session_id=s.parent_session_id,
                session_id=s.session_id,
                title=s.title,
                brief=s.brief,
                start_sec=s.start_sec,
                end_sec=s.end_sec,
                duration_sec=s.duration_sec,
                hook=s.hook,
                payoff=s.payoff,
                virality_score=s.virality_score,
                approved=s.approved,
                created_at=s.created_at
            )
            for s in stories
        ]
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve stories: {str(e)}\n\n{traceback.format_exc()}")
