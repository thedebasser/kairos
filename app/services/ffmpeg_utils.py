"""FFmpeg utility functions with progress tracking."""
import subprocess
import re
import logging
from typing import Optional, Callable
from uuid import UUID
from sqlalchemy.orm import Session

from app.db.helpers import update_operation_progress


logger = logging.getLogger(__name__)


class FFmpegProgressTracker:
    """Track FFmpeg encoding progress and update database."""
    
    def __init__(
        self,
        db: Session,
        execution_id: UUID,
        total_duration_sec: float
    ):
        """Initialize progress tracker.
        
        Args:
            db: Database session
            execution_id: Operation execution UUID
            total_duration_sec: Total video duration in seconds
        """
        self.db = db
        self.execution_id = execution_id
        try:
            self.total_duration_sec = float(total_duration_sec)
        except (TypeError, ValueError):
            self.total_duration_sec = 0.0
        self.last_update_time = 0
        self._progress_state = {}  # Track progress state for -progress format
        
    def parse_progress(self, line: str) -> Optional[dict]:
        """Parse FFmpeg progress from stderr line.
        
        Handles both traditional stderr format and -progress pipe format.
        
        Args:
            line: FFmpeg stderr output line
            
        Returns:
            Progress dict or None if not a progress line
        """
        # Handle -progress pipe format (key=value)
        if '=' in line and not line.startswith('Stream') and not line.startswith('Input'):
            key_value = line.split('=', 1)
            if len(key_value) == 2:
                key, value = key_value
                key = key.strip()
                value = value.strip()
                
                # Store in state
                self._progress_state[key] = value
                
                # When we get "progress=" line, emit the accumulated progress
                if key == 'progress':
                    progress = self._build_progress_from_state()
                    self._progress_state = {}  # Reset for next batch
                    return progress
                
                return None
        
        # Traditional stderr format: "frame=  150 fps= 30 q=28.0 size=1024kB time=00:00:05.00"
        if "time=" not in line:
            return None
        
        progress = {}
        
        # Extract frame number
        frame_match = re.search(r'frame=\s*(\d+)', line)
        if frame_match:
            progress['current_frame'] = int(frame_match.group(1))
        
        # Extract fps
        fps_match = re.search(r'fps=\s*([\d.]+)', line)
        if fps_match:
            progress['fps'] = float(fps_match.group(1))
        
        # Extract current time (format: 00:00:05.00)
        time_match = re.search(r'time=(\d{2}):(\d{2}):([\d.]+)', line)
        if time_match:
            hours = int(time_match.group(1))
            minutes = int(time_match.group(2))
            seconds = float(time_match.group(3))
            current_time_sec = hours * 3600 + minutes * 60 + seconds
            progress['current_time_sec'] = current_time_sec
            
            # Calculate progress percentage
            if self.total_duration_sec > 0:
                progress['progress_percent'] = min(
                    (current_time_sec / self.total_duration_sec) * 100,
                    100.0
                )
                
                # Calculate ETA
                if progress.get('fps') and progress['fps'] > 0:
                    remaining_sec = self.total_duration_sec - current_time_sec
                    remaining_frames = remaining_sec * progress['fps']
                    eta_seconds = int(remaining_frames / progress['fps'])
                    progress['eta_seconds'] = max(eta_seconds, 0)
        
        # Extract encoding speed
        speed_match = re.search(r'speed=\s*([\d.]+)x', line)
        if speed_match:
            progress['encoding_speed'] = f"{speed_match.group(1)}x"
        
        return progress if progress else None
    
    def _build_progress_from_state(self) -> Optional[dict]:
        """Build progress dict from accumulated -progress state."""
        progress = {}
        
        # Frame count
        if 'frame' in self._progress_state:
            try:
                progress['current_frame'] = int(self._progress_state['frame'])
            except ValueError:
                pass
        
        # FPS
        if 'fps' in self._progress_state:
            try:
                progress['fps'] = float(self._progress_state['fps'])
            except ValueError:
                pass
        
        # Time - can be out_time or out_time_us
        if 'out_time' in self._progress_state:
            # Format: HH:MM:SS.microseconds
            time_str = self._progress_state['out_time']
            time_match = re.match(r'(\d{2}):(\d{2}):([\d.]+)', time_str)
            if time_match:
                hours = int(time_match.group(1))
                minutes = int(time_match.group(2))
                seconds = float(time_match.group(3))
                current_time_sec = hours * 3600 + minutes * 60 + seconds
                progress['current_time_sec'] = current_time_sec
                
                if self.total_duration_sec > 0:
                    progress['progress_percent'] = min(
                        (current_time_sec / self.total_duration_sec) * 100,
                        100.0
                    )
        elif 'out_time_us' in self._progress_state:
            try:
                us = int(self._progress_state['out_time_us'])
                current_time_sec = us / 1_000_000.0
                progress['current_time_sec'] = current_time_sec
                
                if self.total_duration_sec > 0:
                    progress['progress_percent'] = min(
                        (current_time_sec / self.total_duration_sec) * 100,
                        100.0
                    )
            except ValueError:
                pass
        
        # Speed
        if 'speed' in self._progress_state:
            progress['encoding_speed'] = self._progress_state['speed']
        
        return progress if progress else None
    
    def update_progress(self, line: str) -> None:
        """Parse line and update database if progress found.
        
        Args:
            line: FFmpeg stderr output line
        """
        import time
        
        progress = self.parse_progress(line)
        if not progress:
            return
        
        # Throttle updates to every 1 second
        current_time = time.time()
        if current_time - self.last_update_time < 1.0:
            return
        
        self.last_update_time = current_time
        
        # Add metadata
        progress['stage'] = 'encoding'
        progress['total_duration_sec'] = self.total_duration_sec
        
        # Update database
        update_operation_progress(self.db, self.execution_id, progress)
        
        # Log progress
        pct = progress.get('progress_percent', 0)
        speed = progress.get('encoding_speed', 'N/A')
        logger.info(f"FFmpeg progress: {pct:.1f}% @ {speed}")


def run_ffmpeg_with_progress(
    cmd: list[str],
    db: Session,
    execution_id: UUID,
    total_duration_sec: float,
    timeout: int = 1800
) -> subprocess.CompletedProcess:
    """Run FFmpeg command with progress tracking.
    
    Args:
        cmd: FFmpeg command as list
        db: Database session
        execution_id: Operation execution UUID
        total_duration_sec: Total video duration in seconds
        timeout: Timeout in seconds (default 30 min for complex filters)
        
    Returns:
        Completed process
        
    Raises:
        subprocess.TimeoutExpired: If timeout exceeded
        subprocess.CalledProcessError: If FFmpeg fails
    """
    import threading
    import queue
    import time
    import os
    
    tracker = FFmpegProgressTracker(db, execution_id, total_duration_sec)
    
    # Fail-fast validation
    input_file = None
    for i, arg in enumerate(cmd):
        if arg == "-i" and i + 1 < len(cmd):
            input_file = cmd[i + 1]
            break
    
    if input_file and not os.path.exists(input_file):
        raise FileNotFoundError(f"FFmpeg input file not found: {input_file}")
    
    logger.info(f"Starting FFmpeg (duration: {total_duration_sec}s, timeout: {timeout}s)")
    if input_file:
        size_mb = os.path.getsize(input_file) / 1024 / 1024
        logger.info(f"Input file: {input_file} ({size_mb:.1f}MB)")
    logger.info(f"FFmpeg command: {' '.join(cmd)}")
    
    # Add -progress flag to output structured progress to stdout
    # Also add -nostats to suppress the traditional progress on stderr
    # Insert before output file (last argument)
    cmd_with_progress = cmd[:-2] + ["-progress", "pipe:1", "-nostats"] + cmd[-2:]
    
    # Run with progress tracking using threads to avoid blocking
    process = subprocess.Popen(
        cmd_with_progress,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0
    )
    
    output_lines: list[str] = []
    error_lines: list[str] = []
    
    def read_pipe_to_queue(pipe, lines_list, q, label):
        """Read from pipe in a thread, output lines to queue."""
        logger.debug("Starting %s reader thread", label)
        import io
        
        try:
            # Wrap the binary pipe in a text stream with line buffering
            text_stream = io.TextIOWrapper(pipe, encoding='utf-8', errors='replace', newline='')
            read_count = 0
            
            for line in text_stream:
                read_count += 1
                stripped = line.rstrip('\r\n')
                
                if stripped:
                    lines_list.append(stripped)
                    q.put(stripped)
                    if "progress=" in stripped:
                        logger.debug("%s got progress line: %s", label, stripped)
            
            logger.debug("%s reader got EOF after %d lines", label, read_count)
        except Exception as e:
            logger.warning("Error reading %s: %s", label, e)
        finally:
            logger.debug("%s reader ending, signaling queue", label)
            q.put(None)  # Signal end
    
    progress_queue: queue.Queue = queue.Queue()
    
    # Read stdout (where -progress pipe:1 outputs)
    stdout_thread = threading.Thread(
        target=read_pipe_to_queue,
        args=(process.stdout, output_lines, progress_queue, "stdout"),
        daemon=True
    )
    stdout_thread.start()
    
    # Read stderr (for error messages)
    stderr_queue: queue.Queue = queue.Queue()
    stderr_thread = threading.Thread(
        target=read_pipe_to_queue,
        args=(process.stderr, error_lines, stderr_queue, "stderr"),
        daemon=True
    )
    stderr_thread.start()
    
    try:
        
        # Process progress from queue
        start_time = time.time()
        last_progress_time = start_time
        progress_timeout = 300  # 5 minutes without progress = fail
        
        while True:
            try:
                line = progress_queue.get(timeout=1.0)
                if line is None:
                    break
                tracker.update_progress(line)
                last_progress_time = time.time()  # Reset progress watchdog
            except queue.Empty:
                elapsed = time.time() - start_time
                since_progress = time.time() - last_progress_time
                
                # Fail fast: no progress updates for 5 minutes
                if since_progress > progress_timeout:
                    logger.error(f"FFmpeg stuck: No progress for {since_progress:.0f}s (total: {elapsed:.0f}s)")
                    process.kill()
                    raise RuntimeError(
                        f"FFmpeg processing stalled: no progress updates for {since_progress:.0f}s. "
                        f"Complex filter may be too slow. Check boxblur/overlay performance."
                    )
                
                # Check timeout
                if elapsed > timeout:
                    logger.error(f"FFmpeg timeout after {elapsed:.0f}s")
                    process.kill()
                    raise subprocess.TimeoutExpired(cmd, timeout)
                
                # Check if process is done
                if process.poll() is not None:
                    break
                
                # Log periodic status
                if int(elapsed) % 60 == 0 and elapsed > 0:
                    logger.info(f"FFmpeg still running: {elapsed:.0f}s elapsed, {since_progress:.0f}s since last progress")
        
        # Wait for threads and process
        stderr_thread.join(timeout=5)
        stdout_thread.join(timeout=5)
        process.wait(timeout=10)
        
        if process.returncode != 0:
            error_output = '\n'.join(error_lines[-50:])
            raise subprocess.CalledProcessError(
                process.returncode,
                cmd,
                output=error_output
            )
        
        # Set final progress to 100%
        update_operation_progress(db, execution_id, {
            'stage': 'complete',
            'progress_percent': 100.0
        })
        
        return subprocess.CompletedProcess(
            cmd,
            process.returncode,
            stdout='\n'.join(output_lines)
        )
        
    except subprocess.TimeoutExpired:
        process.kill()
        raise
    
    finally:
        if process.stdout:
            process.stdout.close()
        if process.stderr:
            process.stderr.close()
