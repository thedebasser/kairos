"""API routes for story management."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
import traceback

from app.db.database import get_db
from app.db.models import Session as SessionModel, Story
from app.orchestrator import PipelineOrchestrator, OrchestratorError
from app.models.schemas import (
    StoryResponse,
    ApproveStoriesRequest
)
from app.db.helpers import get_stories_by_session, get_story_by_id


router = APIRouter(prefix="/stories", tags=["stories"])


@router.get("/{session_id}", response_model=list[StoryResponse])
def get_session_stories(session_id: str, db: Session = Depends(get_db)):
    """
    Get all stories for session.
    
    Args:
        session_id: Session UUID
        db: Database session
        
    Returns:
        List of StoryResponse objects
        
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
        
        # Get stories
        stories = get_stories_by_session(db, session_id)
        
        return [StoryResponse.model_validate(s) for s in stories]
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{str(e)}\n\n{traceback.format_exc()}")


@router.post("/{session_id}/approve")
def approve_stories(
    session_id: str,
    request: ApproveStoriesRequest,
    db: Session = Depends(get_db)
):
    """
    Approve stories for short operations.
    
    Args:
        session_id: Session UUID
        request: Approval request with story IDs
        db: Database session
        
    Returns:
        ApprovalResponse with approval count
        
    Raises:
        HTTPException: If approval fails
    """
    try:
        # Validate session exists
        session = db.query(SessionModel).filter(
            SessionModel.session_id == session_id
        ).first()
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Mark stories as approved
        from datetime import datetime
        for story_id in request.story_ids:
            story = get_story_by_id(db, story_id)
            if not story:
                raise HTTPException(status_code=404, detail=f"Story {story_id} not found")
            if story.session_id != session_id:
                raise HTTPException(status_code=400, detail=f"Story {story_id} does not belong to session {session_id}")
            
            story.approved = True
            story.approved_at = datetime.now()
        
        db.commit()
        
        return {
            "session_id": session_id,
            "approved_count": len(request.story_ids),
            "story_ids": [str(sid) for sid in request.story_ids]
        }
        
    except HTTPException:
        raise
    except OrchestratorError as e:
        raise HTTPException(status_code=500, detail=f"{str(e)}\n\n{traceback.format_exc()}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Approval failed: {str(e)}\n\n{traceback.format_exc()}")
