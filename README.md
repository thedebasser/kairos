# Kairos

AI-powered League of Legends VOD to TikTok/Shorts pipeline. Discovers highlight moments, assembles clips, and generates publishable short-form content automatically.

---

## Quick Start

1. **Setup:**
   ```bash
   cp .env.example .env
   # Add OPENAI_API_KEY and RIOT_API_KEY to .env
   docker-compose up -d
   ```

2. **Access API:**
   - Swagger docs: http://localhost:8000/docs
   - Health check: http://localhost:8000/health

---

## Pipeline

```
Create Session → Job Processing → Review Stories → Generate Shorts
                 (M0→M2→M5)      (User Approves)  (M9→M10→M8)
```

**Modules:**
- **M0:** Extract captions from VOD
- **M2:** Fetch match data from Riot API  
- **M5:** Discover stories using GPT-4o
- **M9:** Assemble video clips
- **M10:** Generate and burn captions
- **M8:** Apply creative effects

---

## Key Endpoints

```http
POST   /sessions                    # Create new session
POST   /sessions/{id}/execute-all   # Run M0→M2→M5
GET    /sessions/{id}/stories       # Get discovered stories
POST   /sessions/{id}/stories/approve  # Approve stories, trigger M9→M10→M8
GET    /sessions/{id}/shorts        # Get generated shorts
POST   /stories/{id}/retry          # Retry failed generation
```

Interactive docs: http://localhost:8000/docs

---

## Development

```bash
# View logs
docker-compose logs -f app

# Rebuild
docker-compose up -d --build

# Clean restart
docker-compose down -v && docker-compose up -d

# Run tests
docker-compose exec app pytest
```

---

## Environment Variables

**Required:**
- `OPENAI_API_KEY` - GPT-4o access
- `RIOT_API_KEY` - League match data

**Optional:**
- `IDEATION_MODEL` (default: gpt-4o)
- `CAPTION_GEN_MODEL` (default: gpt-4o-mini)
- `FFMPEG_TIMEOUT` (default: 300)

See [.env.example](.env.example) for all options.

---

## Documentation

- [DATABASE_SCHEMA.md](docs/DATABASE_SCHEMA.md) - Schema & state tracking
- [POC_DEVELOPMENT.md](docs/POC_DEVELOPMENT.md) - Architecture overview
- [M*_POC.md](docs/) - Individual module specs
- [.github/copilot-instructions.md](.github/copilot-instructions.md) - Code conventions
