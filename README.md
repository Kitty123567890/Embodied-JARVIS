# Embodied-JARVIS

Embodied-JARVIS 是一个面向桌面机械臂的多 Agent 具身智能助手，集成语音交互、视觉理解、目标定位、目标跟踪和机械臂控制。

项目地址：<https://github.com/Kitty123567890/Embodied-JARVIS>

## 系统架构

系统由四类 Agent/服务组成：

- `speech_agent`：唤醒、ASR 和 TTS。
- `main_agent`：主状态机、LLM 决策、工具调用和任务编排。
- `vision_agent`：相机采集、YOLO/RetinaFace 检测、Qwen VLM 画面理解、三视角扫描和 landmark 定位。
- `machanical_control_agent`：机械臂 HTTP 控制服务，负责姿态命令、关节运动、IK 和串口舵机通信。

主要通信方式：

- `main_agent -> vision_agent`：HTTP，获取上下文、目标观察、VLM 问答、扫描和 landmark 定位。
- `main_agent -> machanical_control_agent`：HTTP，发送 `home`、`look_*`、`move_joints`、`move_to_landmark` 等命令。
- `main_agent -> online LLM`：DeepSeek API，用于把自然语言转为结构化工具调用。
- `vision_agent -> online VLM`：DashScope/Qwen VLM API，用于画面问答和视觉辅助选择。

## 功能

### 语音交互

- 唤醒：支持手动唤醒。
- ASR：本地 FunASR `paraformer-zh-streaming`，配置项为 `asr.mode: funasr_mic`。
- TTS：本地 `pyttsx3` / `pyttsx3_subprocess`。

### 画面问答

用户询问“画面里面有什么”“我在电脑上做什么”等问题时，`main_agent` 会调用 `vision.ask_vlm`。`vision_agent` 连续拍摄多帧，取最后一帧输入 Qwen VLM，并将自然语言回答交给 TTS 播报。

相关配置：

```yaml
vision_agent:
  vlm_capture_count: 5
  vlm_capture_interval_sec: 0.2
```

### 目标触碰

用户说“碰一下瓶子”时，系统执行：

1. `vision_agent` 开启 scan session。
2. `machanical_control_agent` 依次移动到三视角扫描姿态。
3. `vision_agent` 保存图像和机械臂状态，进行多视角目标匹配与三角化。
4. `machanical_control_agent` 将 `camera_point` 转到机械臂基坐标并求 IK。
5. 机械臂执行触碰动作。

### 目标跟踪

用户说“跟踪那个人/瓶子”时，系统循环调用 `vision_agent /track/observe` 获取目标框偏移，并通过 PID 控制 `shoulder_pan` 和 `shoulder_lift`。目标丢失时进入扫描模式，只转动 `shoulder_pan` 搜索目标；用户要求停止前不会主动退出。

## 技术栈

本地模块：

- Python HTTP services: `http.server`
- ASR: FunASR / ModelScope
- TTS: pyttsx3
- 目标检测: Ultralytics YOLO
- 人脸检测: RetinaFace / InsightFace 相关模型
- 图像处理: OpenCV
- ONNX 推理: ONNX Runtime
- 机械臂控制: pyserial + 舵机同步读写
- 几何定位: LoDoDo/lododo-arm 风格的 landmark、多视角三角化和重投影检验

线上模型：

- LLM: DeepSeek
- VLM: DashScope Qwen-VL 兼容 OpenAI-style Chat Completions API

## HTTP 接口

### Vision Agent

`GET /context?request_id=<uuid>`

获取场景摘要、检测结果、人脸状态和行为信息。

`POST /vlm/ask`

```json
{
  "request_id": "uuid",
  "prompt": "画面里面有什么",
  "capture_count": 5,
  "capture_interval_sec": 0.2
}
```

`POST /track/observe`

```json
{
  "request_id": "uuid",
  "target": "person",
  "include_image": false
}
```

`POST /scan/start`

```json
{"request_id": "uuid"}
```

`POST /scan/capture`

```json
{
  "request_id": "uuid",
  "scan_session_id": "scan_xxx",
  "pose_label": "scan_view_front",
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
  "target": "bottle",
  "scan_session_id": "scan_xxx"
}
```

### Mechanical Control Agent

`POST /commands`

```json
{
  "request_id": "uuid",
  "cmd": "home",
  "params": {}
}
```

常用命令包括 `home`、`stop`、`look_front`、`look_left`、`look_right`、`look_up`、`look_down`、`move_joints`、`move_to_landmark`。

## 启动方式

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 准备本地配置：

```bash
cp config/config.example.yaml config/app.yaml
cp config/vision.example.yaml config/vision.local.yaml
```

3. 启动视觉服务：

```bash
python -m vision_agent.app --config config/vision.local.yaml
```

4. 启动机械臂控制服务：

```bash
python -m machanical_control_agent.app --config machanical_control_agent/config.json
```

5. 启动主控：

```bash
python -m main_agent.app --config config/app.yaml
```

## 调试脚本

目标触碰：

```bash
python demos/debug_touch_target.py bottle --config config/app.yaml
```

目标跟踪：

```bash
python demos/debug_track_target.py person --config config/app.yaml --show
```

VLM 画面理解：

```bash
python demos/debug_vlm_summarizer.py
```

如果 `vision_agent` 已经占用摄像头：

```bash
python demos/debug_vlm_summarizer.py --from-vision-agent
```

## 配置说明

本地配置文件默认不提交：

- `config/app.yaml`
- `config/*.local.yaml`

模型和运行时资源默认放在：

- `models/`
- `vision_agent/assets/models/`
- `vision_agent/assets/checkpoints/`
- `vision_agent/assets/calibration/`
- `vision_agent/assets/robot_runtime/`

