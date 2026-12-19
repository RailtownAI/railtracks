"""Kaomoji file decorator: a playful demo of FileToolSet.

Points a Railtracks agent at a scratch folder of sample notes. The agent reads
every file, chooses a kaomoji matching its mood, and appends it with edit_file().

Run:
    uv run python examples/harness/kaomoji_files.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

import railtracks as rt
from railtracks.prebuilt.middleware import MaxCalls, Timeout
from railtracks.prebuilt.tools import FileToolSet

MODEL_NAME = os.environ.get("HARNESS_MODEL", "gpt-6-luna")

SAMPLE_FILES: dict[str, str] = {
    "monday_todo.txt": "Monday Checklist\n- Finish report before 10am\n- Fix Friday's broken CI\n- Replace coffee-soaked keyboard\n",
    "pancakes.md": "# Sunday Pancakes\nWhisk flour, milk, egg, and melted butter. Fold in blueberries and drown in maple syrup.\n",
    "mystery_bug.txt": "Incident Note\nCache expires early at 3:14 AM Tuesdays and vanishes whenever you add a print statement.\n",
    "launch_day.txt": "Release 2.0\nAll tests green, latency down 40%, zero alerts! Celebratory boba at 4pm.\n",
    "rainy_haiku.txt": "Soft rain on the glass,\nsteam curls from a quiet cup,\nautumn slows the clock.\n",
}


def prepare_workspace() -> Path:
    workspace = Path(tempfile.gettempdir()) / "railtracks_kaomoji_demo"
    workspace.mkdir(parents=True, exist_ok=True)
    for name, content in SAMPLE_FILES.items():
        (workspace / name).write_text(content, encoding="utf-8")
    return workspace


def build_flow(workspace: Path) -> rt.Flow:
    files = FileToolSet(root=workspace)
    agent = rt.agent_node(
        name="Kaomoji Decorator",
        llm=rt.llm.OpenAILLM(MODEL_NAME),
        system_message=(
            "Read every text file in the workspace, pick a fitting kaomoji for its mood "
            "(such as (╯°□°)╯︵ ┻━┻, (っ˘ڡ˘ς), (⊙_⊙;), ヽ(✿ﾟ▽ﾟ)ノ, or (´ー｀)), and append it "
            "on a new line at the end with edit_file(). Keep existing text intact.\n\n"
            + FileToolSet.prompt()
        ),
        tool_nodes=files.tool_set(),
        middleware=[Timeout(120)],
        model_middleware=[MaxCalls(25)],
    )
    return rt.Flow("kaomoji-files", entry_point=agent)


async def main() -> None:
    workspace = prepare_workspace()
    result = await build_flow(workspace).ainvoke(
        "Find every file in this workspace, read each one, and add a fitting kaomoji."
    )
    print(result.content)
    for path in sorted(p for p in workspace.rglob("*") if p.is_file()):
        print(f"\n--- {path.relative_to(workspace).as_posix()} ---")
        print(path.read_text(encoding="utf-8").rstrip())


if __name__ == "__main__":
    asyncio.run(main())
