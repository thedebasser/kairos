"""M4: Pipeline Orchestrator

Coordinates execution of all pipeline modules using domain-driven design.
"""
from uuid import UUID
from datetime import datetime
from sqlalchemy.orm import Session
from typing import Optional
import time
import logging

from app.db.helpers import (
    get_default_pipeline,
    get_pipeline_by_name,
    load_pipeline_with_steps,
    create_session_operations,
    create_story_operations,
    get_next_pending_operation,
    get_failed_operations,
    start_operation,
    complete_operation,
    fail_operation,
    create_retry_operation,
    get_session_by_id,
    get_stories_by_session
)
from app.db.models import SessionVOD, Story, OperationExecution
from app.models.schemas import Pipeline as PipelineDomain, PipelineStep as PipelineStepDomain, Module as ModuleDomain
from app.services.captions import create_caption_service, CaptionRetrievalError
from app.services.game_intel import create_game_intel_service, GameIntelError
from app.services.ideation import create_ideation_service, IdeationError
from app.services.clip_assembly import create_clip_assembly_service, ClipAssemblyError
from app.services.caption_generation import create_caption_generation_service, CaptionGenerationError
from app.services.creative_enhancement import create_creative_enhancement_service, EffectApplicationError


class OrchestratorError(Exception):
    """Orchestrator execution failed."""
    pass


logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """Orchestrates pipeline execution using domain model."""
    
    def __init__(self, db: Session, pipeline_name: str = 'short_stories'):
        """Initialize orchestrator with services and load pipeline.
        
        Args:
            db: Database session for loading pipeline
            pipeline_name: Name of pipeline to load ('short_stories' or 'short_creator')
        """
        self.caption_service = create_caption_service()
        self.game_intel_service = create_game_intel_service()
        self.ideation_service = create_ideation_service()
        self.clip_assembly_service = create_clip_assembly_service()
        self.caption_generation_service = create_caption_generation_service()
        self.creative_enhancement_service = create_creative_enhancement_service()
        self.pipeline = self._load_pipeline_domain(db, pipeline_name)
    
    def _load_pipeline_domain(self, db: Session, pipeline_name: str) -> PipelineDomain:
        """Load pipeline by name as domain model.
        
        Args:
            db: Database session
            pipeline_name: Name of pipeline to load
            
        Returns:
            Pipeline domain model with steps and modules
            
        Raises:
            OrchestratorError: If pipeline not found
        """
        # Get ORM pipeline with eager-loaded relationships
        pipeline_orm = get_pipeline_by_name(db, pipeline_name)
        if not pipeline_orm:
            raise OrchestratorError(f"Pipeline '{pipeline_name}' not found in database")
        
        # Convert ORM to domain model
        pipeline_dict = {
            'pipeline_id': pipeline_orm.pipeline_id,
            'pipeline_name': pipeline_orm.pipeline_name,
            'description': pipeline_orm.description,
            'is_default': pipeline_orm.is_default,
            'steps': []
        }
        
        # Build hierarchical steps
        for step_orm in pipeline_orm.steps:
            module_dict = {
                'module_id': step_orm.module.module_id,
                'module_code': step_orm.module.module_code,
                'module_name': step_orm.module.module_name,
                'handler_method': step_orm.module.handler_method,
                'description': step_orm.module.description
            }
            
            step_dict = {
                'step_id': step_orm.step_id,
                'pipeline_id': step_orm.pipeline_id,
                'module': ModuleDomain(**module_dict),
                'step_order': step_orm.step_order,
                'parent_step_id': step_orm.parent_step_id,
                'children': []
            }
            
            # Add children if any
            for child_orm in (step_orm.children or []):
                child_module_dict = {
                    'module_id': child_orm.module.module_id,
                    'module_code': child_orm.module.module_code,
                    'module_name': child_orm.module.module_name,
                    'handler_method': child_orm.module.handler_method,
                    'description': child_orm.module.description
                }
                
                child_dict = {
                    'step_id': child_orm.step_id,
                    'pipeline_id': child_orm.pipeline_id,
                    'module': ModuleDomain(**child_module_dict),
                    'step_order': child_orm.step_order,
                    'parent_step_id': child_orm.parent_step_id,
                    'children': []
                }
                
                step_dict['children'].append(PipelineStepDomain(**child_dict))
            
            pipeline_dict['steps'].append(PipelineStepDomain(**step_dict))
        
        return PipelineDomain(**pipeline_dict)
    
    def start_session(
        self,
        session_id: UUID,
        vod_url: str,
        match_id: str,
        player_puuid: str,
        db: Session
    ) -> dict:
        """
        Start new session and initialize operations.
        
        Args:
            session_id: Session UUID
            vod_url: YouTube/Twitch URL
            match_id: Riot match ID
            player_puuid: Player PUUID
            db: Database session
            
        Returns:
            Session creation result
            
        Raises:
            OrchestratorError: If initialization fails
        """
        # Store VOD metadata
        vod = SessionVOD(
            session_id=session_id,
            vod_url=vod_url,
            match_id=match_id,
            player_puuid=player_puuid
        )
        db.add(vod)
        db.commit()
        
        # Create session-level operations
        create_session_operations(db, session_id, self.pipeline.pipeline_id)
        
        return {
            'session_id': session_id,
            'status': 'created',
            'operations_created': len(self.pipeline.get_all_steps_ordered('session'))
        }
    
    def start_short_creator_session(
        self,
        session_id: UUID,
        parent_session_id: UUID,
        story_id: UUID,
        db: Session
    ) -> dict:
        """
        Start short creator session for rendering a single story.
        
        Args:
            session_id: New session UUID
            parent_session_id: Parent short_stories session UUID
            story_id: Story UUID to render
            db: Database session
            
        Returns:
            Session creation result
            
        Raises:
            OrchestratorError: If story not found or already being rendered
        """
        # Validate story exists and belongs to parent session
        story = db.query(Story).filter(
            Story.story_id == story_id,
            Story.parent_session_id == parent_session_id
        ).first()
        
        if not story:
            raise OrchestratorError(
                f"Story {story_id} not found for parent session {parent_session_id}"
            )
        
        if story.session_id is not None:
            raise OrchestratorError(
                f"Story {story_id} already being rendered by session {story.session_id}"
            )
        
        # Link story to render session
        story.session_id = session_id
        db.commit()
        
        # Create session-level operations (M9→M10→M8)
        create_session_operations(db, session_id, self.pipeline.pipeline_id)
        
        return {
            'session_id': session_id,
            'parent_session_id': parent_session_id,
            'story_id': story_id,
            'status': 'created',
            'operations_created': len(self.pipeline.get_all_steps_ordered('session'))
        }
    
    def execute_next_operation(
        self,
        session_id: UUID,
        db: Session
    ) -> dict:
        """
        Execute next pending operation for a session.
        
        Args:
            session_id: Session UUID
            db: Database session
            
        Returns:
            Execution result
        """
        # Check for failed operations first and retry them
        failed_ops = get_failed_operations(db, session_id, 'session')
        if failed_ops:
            # Create new operation for retry (event sourcing pattern)
            failed_op = failed_ops[0]
            logger.info(
                f"Retrying failed operation: {failed_op.step.module.module_code} "
                f"(attempt {failed_op.retry_count + 1})"
            )
            op = create_retry_operation(db, failed_op)
            db.commit()
        else:
            # Check for pending operation
            op = get_next_pending_operation(db, session_id, 'session')
            if not op:
                return {'status': 'complete', 'message': 'No pending operations'}
        
        # Execute operation
        return self._execute_operation(op, session_id, db)
    
    def execute_all_operations(
        self,
        session_id: UUID,
        db: Session
    ) -> dict:
        """
        Execute all pending operations for a session.
        
        Args:
            session_id: Session UUID
            db: Database session
            
        Returns:
            Execution summary
        """
        results = []
        
        while True:
            result = self.execute_next_operation(session_id, db)
            results.append(result)
            
            if result.get('status') == 'complete':
                break
        
        return {
            'session_id': session_id,
            'status': 'all_complete',
            'results': results
        }
    
    def _execute_operation(
        self,
        execution: OperationExecution,
        session_id: UUID,
        db: Session
    ) -> dict:
        """
        Execute a single operation.
        
        Args:
            execution: Operation execution record
            session_id: Session UUID
            db: Database session
            
        Returns:
            Execution result
        """
        module_code = execution.step.module.module_code
        handler_method = execution.step.module.handler_method
        
        start_operation(db, execution)
        start_time = time.time()
        
        try:
            # Route to handler method
            handler = getattr(self, handler_method, None)
            if not handler:
                raise OrchestratorError(f"Handler method not found: {handler_method}")
            
            # For short_creator pipeline (M9/M10/M8), pass story_id instead of session_id
            if module_code in ('M9', 'M10', 'M8'):
                # Get story linked to this session
                session = get_session_by_id(db, session_id)
                if not session:
                    raise OrchestratorError(f"Session not found: {session_id}")
                
                story = db.query(Story).filter(Story.session_id == session_id).first()
                if not story:
                    raise OrchestratorError(
                        f"No story linked to short_creator session: {session_id}"
                    )
                
                # All short_creator modules need execution_id for progress tracking
                output_data = handler(story.story_id, db, execution.execution_id)
            else:
                output_data = handler(session_id, db)
            
            duration_ms = int((time.time() - start_time) * 1000)
            
            complete_operation(db, execution, output_data, duration_ms)
            
            return {
                'status': 'success',
                'module': module_code,
                'execution_id': execution.execution_id,
                'duration_ms': duration_ms
            }
        
        except Exception as e:
            duration_ms = int((time.time() - start_time) * 1000)
            
            db.rollback()
            
            fail_operation(db, execution, str(e), duration_ms)
            
            # Re-raise to let it bubble up and crash visibly
            raise
    
    # ========================================================================
    # Module Handlers
    # ========================================================================
    
    def _execute_m0(self, session_id: UUID, db: Session) -> dict:
        """M0: Caption Retrieval"""
        session = get_session_by_id(db, session_id)
        if not session or not session.vod:
            raise OrchestratorError("Session VOD not found")
        
        result = self.caption_service.retrieve(session.vod.vod_url, session_id, db)
        
        return {
            'caption_id': str(session_id),
            'word_count': result.word_count,
            'duration_sec': result.duration_sec
        }
    
    def _execute_m2(self, session_id: UUID, db: Session) -> dict:
        """M2: Game Intelligence"""
        session = get_session_by_id(db, session_id)
        if not session or not session.vod:
            raise OrchestratorError("Session VOD not found")
        
        result = self.game_intel_service.fetch_match_data(
            session.vod.match_id,
            session.vod.player_puuid,
            session_id,
            db
        )
        
        return {
            'game_data_id': str(session_id),
            'kairos_moments': len(result.kairos_moments)
        }
    
    def _execute_m5(self, session_id: UUID, db: Session) -> dict:
        """M5: Short Ideation - creates unrendered stories with parent_session_id"""
        result = self.ideation_service.discover_stories(session_id, db)
        
        return {
            'stories_discovered': result.total_found,
            'story_ids': [str(s.story_id) for s in result.stories]
        }
    
    def _execute_m9(self, story_id: UUID, db: Session, execution_id: UUID) -> dict:
        """M9: Clip Assembly"""
        result = self.clip_assembly_service.assemble_clips(story_id, db, execution_id)
        
        return {
            'video_path': result['video_path'],
            'duration_sec': result['duration_sec']
        }
    
    def _execute_m10(self, story_id: UUID, db: Session, execution_id: UUID) -> dict:
        """M10: Caption Generation"""
        result = self.caption_generation_service.add_captions(story_id, db, execution_id)
        
        return {
            'video_path': result['video_path'],
            'caption_count': result['caption_count']
        }
    
    def _execute_m8(self, story_id: UUID, db: Session, execution_id: UUID) -> dict:
        """M8: Creative Enhancement"""
        result = self.creative_enhancement_service.apply_effects(story_id, db, execution_id)
        
        return {
            'video_path': result['video_path'],
            'effects_applied': result['effects_applied']
        }
