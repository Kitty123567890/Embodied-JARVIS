from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import yaml

from main_agent.clients.http import JsonHttpClient
from main_agent.clients.mechanical_client import MechanicalClient
from main_agent.clients.vision_client import VisionClient
from main_agent.llm_decider import LLMDecider
from main_agent.router import MainRouter, RouterDependencies
from main_agent.session import SessionState
from main_agent.tool_executor import DEFAULT_SCAN_CAPTURE_REPEATS, DEFAULT_SCAN_POSE_SEQUENCE, ToolExecutor
from speech_agent.asr import ASRConfig, ASRService
from speech_agent.tts import TTSConfig, TTSService
from speech_agent.wakeup import WakeupConfig, WakeupService


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file_obj:
        return yaml.safe_load(file_obj) or {}


def build_router(config_path: str) -> MainRouter:
    config = load_yaml(config_path)
    prompts = load_yaml(config["prompts_file"])

    wakeup_service = WakeupService(WakeupConfig(**config.get("wakeup", {})))
    asr_service = ASRService(ASRConfig(**config.get("asr", {})))
    tts_service = TTSService(TTSConfig(**config.get("tts", {})))

    vision_http = JsonHttpClient(config["vision_agent"]["base_url"], timeout=config["vision_agent"].get("timeout", 5.0))
    mech_http = JsonHttpClient(config["mechanical_agent"]["base_url"], timeout=config["mechanical_agent"].get("timeout", 5.0))

    vision_client = VisionClient(vision_http)
    mechanical_client = MechanicalClient(mech_http)
    llm_decider = LLMDecider(config=config.get("llm", {}), prompts=prompts)
    tool_executor = ToolExecutor(
        vision_client,
        mechanical_client,
        default_speed=config.get("robot", {}).get("touch_speed", 0.2),
        scan_pose_sequence=config.get("vision_agent", {}).get("scan_pose_sequence", DEFAULT_SCAN_POSE_SEQUENCE),
        scan_capture_repeats=config.get("vision_agent", {}).get("scan_capture_repeats", DEFAULT_SCAN_CAPTURE_REPEATS),
        scan_pose_tolerance_deg=config.get("vision_agent", {}).get("scan_pose_tolerance_deg", 2.0),
        scan_pose_timeout_sec=config.get("vision_agent", {}).get("scan_pose_timeout_sec", 8.0),
        scan_poll_interval_sec=config.get("vision_agent", {}).get("scan_poll_interval_sec", 0.25),
        scan_settle_sec=config.get("vision_agent", {}).get("scan_settle_sec", 0.5),
        vlm_capture_count=config.get("vision_agent", {}).get("vlm_capture_count", 5),
        vlm_capture_interval_sec=config.get("vision_agent", {}).get("vlm_capture_interval_sec", 0.2),
        tracking_config=config.get("tracking", {}),
        tracking_notify=lambda message, trace_id: tts_service.speak(message, trace_id),
    )

    deps = RouterDependencies(
        wakeup_service=wakeup_service,
        asr_service=asr_service,
        tts_service=tts_service,
        llm_decider=llm_decider,
        tool_executor=tool_executor,
        session=SessionState(),
        vision_client=vision_client,
    )
    return MainRouter(deps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embodied-JARVIS main agent")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    router = build_router(args.config)
    router.run_forever()


if __name__ == "__main__":
    main()
