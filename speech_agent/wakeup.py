from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class WakeupConfig:
    keyword: str = "jarvis"
    mode: str = "manual"
    prompt: str = "Press Enter to wake the robot"


class WakeupService:
    """Development-friendly wakeup service.

    `manual` mode blocks on stdin and returns when the user presses Enter.
    A future microphone-based wakeup detector can be added behind the same interface.
    """

    def __init__(self, config: WakeupConfig):
        self.config = config

    def wait_for_wakeup(self) -> None:
        if self.config.mode != "manual":
            logger.warning("Unsupported wakeup mode '%s', falling back to manual", self.config.mode)
        input(f"[Wakeup] {self.config.prompt}: ")
