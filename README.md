# Embodied-JARVIS
A multi-agent embodied robotic assistant integrating speech interaction, visual perception, landmark-based localization, and robotic arm control.

## Architecture
- `speech_agent`: wakeup, ASR, TTS
- `main_agent`: state machine, vision context fetch, LLM decision, tool execution
- `vision_agent`: HTTP service for scene context, scan sessions, and text-to-3D landmark lookup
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

## Vision Stack
- Object detection: local YOLO weights
- Face detection: local RetinaFace ONNX weights
- Scene/behavior summary: VLM API
- 3D landmark: migrated `landmark_demo_v2` runtime, outputting `camera_point`

## HTTP Contracts
### Vision
`GET /context?request_id=<uuid>`

`POST /scan/start`
```json
{"request_id": "uuid"}
```

`POST /scan/capture`
```json
{
  "request_id": "uuid",
  "scan_session_id": "scan_xxx",
  "pose_label": "look_left",
  "robot_state": {"joint_angles": [0, 20, 35, 0, 15, 0]}
}
```

`POST /scan/finalize`
```json
{"request_id": "uuid", "scan_session_id": "scan_xxx"}
```

`POST /landmark/locate`
```json
{
  "request_id": "uuid",
  "target": "杯子",
  "scan_session_id": "scan_xxx"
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

## Startup
1. Create local config from examples:
```bash
cp config/config.example.yaml config/app.yaml
cp config/vision.example.yaml config/vision.local.yaml
```

2. Export the Gemini key:
```bash
export GEMINI_API_KEY=your_key
```

3. Start the real vision agent:
```bash
python3 -m vision_agent.app --config config/vision.local.yaml
```

4. Start mock mechanical server or your real mechanical service:
```bash
python3 demos/mock_mechanical_server.py
```

5. Start the main agent:
```bash
python3 -m main_agent.app --config config/app.yaml
```

## Configuration
Tracked example configs:
- `config/config.example.yaml`
- `config/vision.example.yaml`

Ignored local configs:
- `config/app.yaml`
- `config/*.local.yaml`

Vision model files expected locally:
- `vision_agent/assets/models/yolo.pt`
- `vision_agent/assets/models/retinaface.onnx`

Landmark runtime assets are migrated into:
- `vision_agent/assets/checkpoints/`
- `vision_agent/assets/calibration/`
- `vision_agent/assets/robot_runtime/`

The vision agent outputs 3D landmarks in camera coordinates only. Coordinate conversion to robot base remains the responsibility of the mechanical control agent.

## Tests
```bash
python3 -m unittest discover -s tests
```
