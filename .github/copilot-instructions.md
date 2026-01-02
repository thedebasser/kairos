# Kairos Development Conventions

## Code Quality Principles

### 1. SOLID + Clean Code
- Single Responsibility: One module, one purpose
- Open/Closed: Extend via composition, not modification
- Dependencies flow inward (business logic has no external dependencies)
- Small functions: <50 lines, single level of abstraction

### 2. Fail Fast
- Validate inputs immediately at function entry
- Raise exceptions on invalid state, don't return None/empty
- No silent failures or default fallbacks
- Crash loudly rather than limp along

### 3. Minimal Comments
- Function/variable names should be self-documenting
- Only comment: why (not what), complex algorithms, non-obvious constraints
- No redundant docstrings: `def get_user(): # Gets user` ❌

### 4. Centralized Cross-Cutting Concerns
- Logging: Centralized logger, not per-file imports
- Error handling: Service boundaries only, not inline
- Validation: Shared validators, not duplicated logic
- Configuration: Single config module

### 5. No Defensive Over-Engineering
- Build for current requirements only (YAGNI)
- No abstraction layers until second use case
- No "just in case" features
- Avoid premature optimization

### 6. Explicit > Implicit
- Type hints required on all functions
- Return types explicit
- No `Any` types unless unavoidable
- Constants/enums for magic values
- No default mutable arguments

### 7. Actionable Error Messages
Format: `{what_failed}: {why}. {what_to_do}`

**Bad:** `"Error processing video"`  
**Good:** `"FFmpeg clip extraction failed: timestamp 180s exceeds VOD duration 150s. Verify match data."`

### 8. No Try-Catch Soup
- Let exceptions bubble to service boundaries
- Use specific exception types, never bare `except:`
- Retry logic only at HTTP/external service calls
- One try-catch per service method max

### 9. Database: Explicit Over ORM Magic
- Prefer raw SQL for complex queries
- No N+1 queries (use joins/eager loading)
- Always use transactions for multi-step writes
- Index all columns in WHERE/JOIN clauses

### 10. LLM Calls: Structured Outputs Only
- Always use JSON mode or function calling
- Validate output schema immediately after call
- No parsing unstructured text responses
- Include 1-2 shot examples in prompts

### 11. FFmpeg: Template-Based Commands
- Predefine command templates as constants
- Validate file paths/timestamps before execution
- Use array args, never string concatenation (injection risk)
- Verify output: file exists + size > 0

### 12. No Hidden Dependencies
- Explicit dependency injection (constructor args)
- No global state except config
- No singletons hiding shared state
- Services declare dependencies in `__init__`

### 13. Tests Are Documentation
- Test names describe behavior: `test_rejects_vod_under_5min_duration()`
- Structure: Arrange → Act → Assert
- One logical assertion per test
- No conditional logic in tests

### 14. Fast Feedback Loops
- Functions return/raise within seconds
- Set explicit timeouts (no infinite waits)
- Log progress at key checkpoints
- Early validation before expensive operations

### 15. Idempotency (Non-AI Operations Only)
- Programmatic operations: Same input → same output
- Database writes: Use upserts, check existence first
- File operations: Overwrite-safe or skip-if-exists
- **Exception:** LLM calls are non-deterministic by nature

---

## Anti-Patterns to Avoid

### ❌ "Just In Case" Validation
```python
# BAD
if data is None or not data or len(data) == 0:
    return None

# GOOD
if not data:
    raise ValueError("Data required for processing")
```

### ❌ Nested Error Handling
```python
# BAD
try:
    try:
        result = operation()
    except SpecificError:
        handle()
except Exception:
    log()

# GOOD - Handle at boundary
result = operation()  # Let it raise
```

### ❌ Generic Naming
```python
# BAD
def process_data(data): ...
def handle_thing(item): ...

# GOOD
def extract_clips_from_vod(vod_path: str) -> list[Clip]: ...
def fetch_match_timeline(match_id: str, region: str) -> Timeline: ...
```

### ❌ Silent Failures
```python
# BAD
try:
    result = risky_operation()
except:
    result = None  # Silent failure
return result

# GOOD
result = risky_operation()  # Raises on failure
return result
```

### ❌ Overuse of Abstraction
```python
# BAD (only one implementation)
class VideoProcessorInterface(ABC): ...
class FFmpegVideoProcessor(VideoProcessorInterface): ...

# GOOD (concrete until needed)
class VideoProcessor: ...
```

---

## Module Structure Pattern

```python
# services/example.py

from typing import Protocol
from app.models import Thing
from app.config import settings

# 1. Type definitions
class ThingResult(Protocol):
    id: str
    status: str

# 2. Service class
class ThingService:
    def __init__(self, dependency: Dependency):
        self.dependency = dependency
    
    def process(self, input: Input) -> ThingResult:
        # Validate
        if not input.valid():
            raise ValueError(f"Invalid input: {input.reason}")
        
        # Business logic
        result = self._do_work(input)
        
        # Return
        return result
    
    def _do_work(self, input: Input) -> ThingResult:
        # Implementation
        pass

# 3. Factory/initialization
def create_thing_service() -> ThingService:
    return ThingService(dependency=get_dependency())
```

---

## Naming Conventions

**Functions:** `verb_noun` → `extract_clips`, `fetch_match_data`  
**Classes:** `NounService` → `ClipAssemblyService`, `CaptionGenerator`  
**Constants:** `SCREAMING_SNAKE` → `MAX_CLIP_DURATION_SEC`  
**Private:** `_prefix` → `_validate_input`, `_build_ffmpeg_cmd`  
**Files:** `snake_case.py` → `clip_assembly.py`, `game_intel.py`

---

## Error Handling Pattern

```python
# Service boundary - catch and contextualize
class VideoService:
    def process_vod(self, vod_path: str) -> Video:
        try:
            return self._process(vod_path)
        except FFmpegError as e:
            raise ProcessingError(
                f"Video processing failed for {vod_path}: {e}. "
                f"Check FFmpeg installation and file format."
            ) from e

    def _process(self, vod_path: str) -> Video:
        # Let errors bubble
        validate_file_exists(vod_path)
        clips = extract_clips(vod_path)
        return assemble(clips)
```

---

## LLM Call Pattern

```python
from litellm import completion
from pydantic import BaseModel

class StoryIdea(BaseModel):
    title: str
    brief: str
    score: float

def generate_stories(context: dict) -> list[StoryIdea]:
    response = completion(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": f"Generate stories from: {context}"
        }],
        response_format={"type": "json_object"},
        temperature=0.7
    )
    
    data = response.choices[0].message.content
    parsed = json.loads(data)
    
    # Validate immediately
    stories = [StoryIdea(**s) for s in parsed["stories"]]
    
    if not stories:
        raise ValueError("LLM returned no stories")
    
    return stories
```

---

## FFmpeg Command Pattern

```python
CLIP_EXTRACT_CMD = [
    "ffmpeg", "-i", "{input}",
    "-ss", "{start}",
    "-t", "{duration}",
    "-c", "copy",
    "{output}"
]

def extract_clip(vod_path: str, start_sec: float, duration_sec: float, output_path: str):
    # Validate inputs
    if not os.path.exists(vod_path):
        raise FileNotFoundError(f"VOD not found: {vod_path}")
    if start_sec < 0 or duration_sec <= 0:
        raise ValueError(f"Invalid timing: start={start_sec}, dur={duration_sec}")
    
    # Build command
    cmd = [arg.format(
        input=vod_path,
        start=start_sec,
        duration=duration_sec,
        output=output_path
    ) for arg in CLIP_EXTRACT_CMD]
    
    # Execute
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    
    if result.returncode != 0:
        raise FFmpegError(f"Extraction failed: {result.stderr.decode()}")
    
    # Validate output
    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise FFmpegError(f"Output file invalid: {output_path}")
    
    return output_path
```

---

## When to Use These Patterns

**Service class:** Multi-step operations with shared state  
**Factory function:** Simple stateless operations  
**Pydantic models:** External data (API requests/responses, LLM outputs)  
**Dataclasses:** Internal data structures  
**Type hints:** Always, everywhere  
**Docstrings:** Public APIs only, skip obvious internal functions
