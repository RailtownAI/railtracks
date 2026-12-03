# --8<-- [start: defer_basics]
import railtracks as rt


def refresh_cache(user_id: str) -> None:
    print(f"refreshing the cache for {user_id}")


@rt.function_node
def answer(user_id: str) -> str:
    """Answer a request, then refresh the user's cache without making the caller wait.

    Args:
        user_id: The user making the request.

    Returns:
        The answer.
    """
    rt.defer(refresh_cache, user_id)
    return "done"


flow = rt.Flow("deferred-flow", entry_point=answer)
print(flow.invoke("u-1"))  # returns without waiting for refresh_cache
flow.drain(timeout=10)  # optional: wait for it, in a script or a test
# --8<-- [end: defer_basics]


# --8<-- [start: defer_async]
import asyncio


async def notify(user_id: str) -> None:
    await asyncio.sleep(0.1)
    print(f"notified {user_id}")


@rt.function_node
def answer_and_notify(user_id: str) -> str:
    """Answer a request and send a notification afterwards.

    Args:
        user_id: The user making the request.

    Returns:
        The answer.
    """
    rt.defer(notify, user_id)  # a coroutine function is run to completion
    return "done"


async def main() -> None:
    notify_flow = rt.Flow("notify-flow", entry_point=answer_and_notify)
    print(await notify_flow.ainvoke("u-2"))
    await asyncio.to_thread(notify_flow.drain, 10)  # drain blocks, so keep it off the loop


asyncio.run(main())
# --8<-- [end: defer_async]


# --8<-- [start: defer_context]
def audit(user: str, action: str) -> None:
    print(f"{user} did {action}")


@rt.function_node
def act(action: str) -> str:
    """Perform an action and audit it afterwards.

    Args:
        action: What to do.

    Returns:
        The outcome.
    """
    user = rt.context.get("user")  # read the value now, while the run is active
    rt.defer(audit, user, action)  # inside the job, rt.context is not available
    return "done"


audit_flow = rt.Flow("audit-flow", entry_point=act, context={"user": "alice"})
audit_flow.invoke("deploy")
audit_flow.drain(timeout=10)
# --8<-- [end: defer_context]
