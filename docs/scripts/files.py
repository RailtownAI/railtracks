# --8<-- [start: files_basic]
import railtracks as rt

# Create a file toolset rooted at your workspace (writable=True by default).
files = rt.prebuilt.tools.FileToolSet(root="./workspace")

CodingAgent = rt.agent_node(
    name="Coding Agent",
    tool_nodes=[*files.tool_set()],
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    system_message=rt.prebuilt.tools.FileToolSet.prompt(),
)
# --8<-- [end: files_basic]

# --8<-- [start: files_read_only]
import railtracks as rt

# Pass writable=False to expose only read_file, list_dir, find_files, and grep.
read_only = rt.prebuilt.tools.FileToolSet(root="./workspace", writable=False)

ReviewAgent = rt.agent_node(
    name="Review Agent",
    tool_nodes=[*read_only.tool_set()],
    llm=rt.llm.OpenAILLM("gpt-6-luna"),
    system_message=rt.prebuilt.tools.FileToolSet.prompt(),
)
# --8<-- [end: files_read_only]

# --8<-- [start: files_middleware]
import asyncio

import railtracks as rt
from railtracks.middleware import Verdict
from railtracks.prebuilt.middleware import pre_verifier


async def approve_mutation(path: str, *args: object, **kwargs: object) -> Verdict:
    answer = (await asyncio.to_thread(input, f"Allow modifying '{path}'? [y/N] ")).strip().lower()
    if answer == "y":
        return Verdict(accepted=True)
    return Verdict(accepted=False, comment="Declined by operator.")


files = rt.prebuilt.tools.FileToolSet(root="./workspace")
mutating = {"write_file", "edit_file"}
tools = [
    rt.couple(tool, middleware=[pre_verifier(approve_mutation)])
    if tool.node_type.tool_info().name in mutating
    else tool
    for tool in files.tool_set()
]
# --8<-- [end: files_middleware]
