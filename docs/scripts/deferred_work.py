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
# --8<-- [end: defer_context]


# --8<-- [start: defer_after_commit]
def charge_card(order_id: str) -> None:
    print(f"charged {order_id}")


def send_receipt(order_id: str) -> None:
    print(f"receipt sent for {order_id}")


@rt.function_node
def checkout(order_id: str) -> str:
    """Charge an order, then send its receipt after the flow returns.

    Args:
        order_id: The order to charge.

    Returns:
        The order's status.
    """
    charge_card(order_id)  # if this raises, nothing below runs and no receipt is queued
    rt.defer(send_receipt, order_id)  # queued only once the charge has succeeded
    return "paid"


checkout_flow = rt.Flow("checkout-flow", entry_point=checkout)
checkout_flow.invoke("order-42")
# --8<-- [end: defer_after_commit]
