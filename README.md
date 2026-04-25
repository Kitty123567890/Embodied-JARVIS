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
1. Start mock vision server:
```bash
python demos/mock_vision_server.py
```

2. Start mock mechanical server:
```bash
python demos/mock_mechanical_server.py
```

3. Start the main agent:
```bash
python -m main_agent.app --config config/app.yaml
```

## Configuration
Default `config/app.yaml` is development-friendly:
- manual wakeup
- stdin-based ASR input
- local `pyttsx3` TTS
- mock LLM decision module
- mock HTTP endpoints on `127.0.0.1:18081` and `127.0.0.1:18082`

To use DeepSeek, change:
```yaml
llm:
  provider: deepseek
```
And export `DEEPSEEK_API_KEY`.

## Example Commands
- `回到初始位置`
- `看左边`
- `看前面`
- `碰一下那个杯子`

## Tests
```bash
python -m unittest discover -s tests
```
