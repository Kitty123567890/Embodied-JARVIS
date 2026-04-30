# Embodied-JARVIS
A multi-agent embodied robotic assistant integrating speech interaction, visual perception, landmark-based localization, and robotic arm control.

## Architecture
- `speech_agent`: wakeup, ASR, TTS
- `main_agent`: state machine, vision context fetch, LLM decision, tool execution
- `vision_agent`: HTTP service for scene context and target landmark lookup
- `machanical_control_agent`: HTTP service exposing `POST /commands`

Action layers:
- `mechanical.*`: low-level arm actions such as `home`, `stop`, `look_*`
- `robot.*`: high-level tasks orchestrated by `main_agent`
- v1 high-level task: `robot.touch_target`

## Speech Stack
- Wakeup: manual wakeup for now
- ASR: local microphone + FunASR `paraformer-zh-streaming`
- TTS: local `pyttsx3`
- LLM: Gemini API with structured JSON decisions

## HTTP Contracts
### Vision
`GET /context?request_id=<uuid>`

Success:
```json
{
  "request_id": "uuid",
  "status": "success",
  "message": "context returned",
  "data": {
    "scene_summary": "桌上有一个杯子和一个苹果"
  }
}
```

`POST /landmark/locate`
```json
{
  "request_id": "uuid",
  "target": "杯子"
}
```

### Mechanical
`POST /commands`
```json
{
  "request_id": "uuid",
  "cmd": "home",
  "params": {}
}
```

Unified failure payload:
```json
{
  "request_id": "uuid",
  "status": "failed",
  "message": "target not found",
  "data": {},
  "error": {
    "code": "target_not_found",
    "message": "target 杯子 not found",
    "details": {}
  }
}
```

## Startup
1. Create a local config from the example:
```bash
cp config/config.example.yaml config/app.yaml
```

2. Export the Gemini key:
```bash
export GEMINI_API_KEY=your_key
```

3. Start mock vision server:
```bash
python3 demos/mock_vision_server.py
```

4. Start mock mechanical server:
```bash
python3 demos/mock_mechanical_server.py
```

5. Start the main agent:
```bash
python3 -m main_agent.app --config config/app.yaml
```

## Configuration
Tracked example config:
- `config/config.example.yaml`

Ignored local config:
- `config/app.yaml`
- `config/*.local.yaml`

Default assumptions:
- manual wakeup
- microphone ASR with local FunASR model
- local `pyttsx3` TTS
- Gemini API for decision making
- mock HTTP endpoints on `127.0.0.1:18081` and `127.0.0.1:18082`

ASR model path:
- `/mnt/f/embodied_AI/Embodied-JARVIS/models/paraformer-zh-streaming`

Gemini key loading order:
1. `llm.api_key` in local config
2. `GEMINI_API_KEY` environment variable

Recommended approach: keep `llm.api_key` empty and use `GEMINI_API_KEY`.

## Dependencies
Install:
```bash
pip install -r requirements.txt
```

If `pyttsx3` cannot speak Chinese on your machine, verify that your OS has a Chinese voice installed.

## Example Commands
- `回到初始位置`
- `看左边`
- `看前面`
- `碰一下那个杯子`

## Tests
```bash
python3 -m unittest discover -s tests
```
