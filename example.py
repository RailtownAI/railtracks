import asyncio
import warnings

import railtracks as rt


@rt.function_node
def node(user_input: str) -> str:
    """Echo the input back.

    Args:
        user_input (str): The text to echo.
    """
    return f"echo: {user_input}"


async def main():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await rt.call(node, "hi")

    for w in caught:
        print(f"[{w.category.__name__}] {w.message}")
        print(f"  attributed to: {w.filename}:{w.lineno}")


asyncio.run(main())
