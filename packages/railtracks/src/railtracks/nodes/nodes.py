from __future__ import annotations

import inspect
import time
import uuid
from abc import ABC, abstractmethod
from contextvars import copy_context
from copy import deepcopy
from typing import Any, Generic, Literal, ParamSpec, TypeVar

from railtracks._attempt import (
    accepts_work,
    bind_request,
    current_request,
    run_in_worker,
)
from railtracks.events.node import (
    NodeDestruction,
    failure_details,
)
from railtracks.events.send import emit, emit_nowait
from railtracks.llm.middleware import ModelMiddleware
from railtracks.llm.tools.tool import Tool, to_tool_name
from railtracks.middleware.chain import MiddlewareChain
from railtracks.middleware.core import Middleware
from railtracks.scope_manager import NullScopeManager, ScopeManager
from railtracks.validation.node_creation.validation import (
    check_classmethod,
)

_TOutput = TypeVar("_TOutput")

_TNode = TypeVar("_TNode", bound="Node")


class NodeState(Generic[_TNode]):
    """
    A stripped down representation of a Node which can be passed along the process barrier.
    """

    # This object should json serializable such that it can be passed across the process barrier
    # TODO come up with a more intelligent way to recreate the node
    def __init__(
        self,
        node: _TNode,
    ):
        self.node = node

    def instantiate(self) -> _TNode:
        """
        Creates a pass by reference copy of the node in the state.
        """
        return self.node


class DebugDetails(dict[str, Any]):
    """
    A simple debug detail object that operates like a dictionary that can be used to store debug information about
    the node.
    """

    pass


class LatencyDetails:
    def __init__(
        self,
        total_time: float,
    ):
        """
        A simple class that contains latency details for a node during execution.

        Args:
            total_time (float): The total time taken for the node to execute, in seconds.
        """
        self.total_time = total_time

    def encode(self) -> dict[str, Any]:
        return {
            "total_time": self.total_time,
        }


_P = ParamSpec("_P")


class Node(ABC, Generic[_P, _TOutput]):
    """An abstract base class which defines some the functionality of a node"""

    def __init_subclass__(cls):
        # now we need to make sure the invoke method is a coroutine, if not we should automatically switch it here.
        method_name = "invoke"

        if method_name in cls.__dict__ and callable(cls.__dict__[method_name]):
            method = cls.__dict__[method_name]

            # a simple wrapper to convert any async function to a non async one.
            async def async_wrapper(self, *args, **kwargs):
                if inspect.iscoroutinefunction(
                    method
                ):  # check if the method is a coroutine
                    return await method(self, *args, **kwargs)
                else:
                    return await run_in_worker(method, self, *args, **kwargs)

            setattr(cls, method_name, async_wrapper)

        # ================= Checks for Creation ================
        # 1. Check if the class methods are all classmethods, else raise an exception
        class_method_checklist = [
            "tool_info",
            "prepare_tool",
            "prepare_args",
            "name",
            "tool_nodes",
        ]
        for method_name in class_method_checklist:
            if method_name in cls.__dict__ and callable(cls.__dict__[method_name]):
                method = cls.__dict__[method_name]
                check_classmethod(method, method_name)

        # without this direct call to the parent __init_subclass__ method the generic resolutions will not work correctly
        super().__init_subclass__()

    _exterior_middleware: list[Middleware[_P, _TOutput]] = []
    _user_middleware: list[Middleware[_P, _TOutput]] = []
    _interior_middleware: list[Middleware[_P, _TOutput]] = []

    _user_model_middleware: list[ModelMiddleware] = []

    def __init__(
        self,
    ):
        # each fresh node will have a generated uuid that identifies it.
        self.uuid = str(uuid.uuid4())
        self._scope_manager: ScopeManager = NullScopeManager()
        self.middleware = MiddlewareChain[_P, _TOutput](
            middleware=[
                *self._exterior_middleware,
                *self._user_middleware,
                *self._interior_middleware,
            ],
        )

    def bind_scope_manager(self, scope_manager: ScopeManager) -> None:
        """Binds the real ScopeManager for this node's execution."""
        self._scope_manager = scope_manager

    @classmethod
    @abstractmethod
    def name(cls) -> str:
        """
        Returns a pretty name for the node. This name is used to identify the node type of the system.
        """
        pass

    @abstractmethod
    async def invoke(self, *args: _P.args, **kwargs: _P.kwargs) -> _TOutput:
        """
        The main method that runs when this node is called
        """
        pass

    async def wrapped_invoke(self, *args: _P.args, **kwargs: _P.kwargs) -> _TOutput:
        """
        Runs ``invoke`` through the node-level middleware.
        """

        async def body(*a: _P.args, **kw: _P.kwargs) -> _TOutput:
            with self._scope_manager.enter_node_body():
                result = await self.invoke(*a, **kw)
                return result

        async def record_outcome(event: NodeDestruction) -> None:
            request = current_request.get()
            if request is not None and not accepts_work(request.attempt, request):
                return
            if request is not None and request.running_workers():
                scope = copy_context()

                def publish() -> None:
                    with bind_request(None):
                        emit_nowait(event)

                request.record_outcome = lambda: scope.run(publish)
            else:
                await emit(event)

        # reassigned per-call since Node.safe_copy() means __init__'s closure can go stale
        self.middleware.get_scope_manager = lambda: self._scope_manager
        start_time = time.perf_counter()
        try:
            result = await self.middleware.run(body, *args, **kwargs)
        except Exception as error:
            await record_outcome(
                NodeDestruction(
                    response=None,
                    duration_seconds=time.perf_counter() - start_time,
                    status="failure",
                    **failure_details(error),
                )
            )
            raise
        await record_outcome(
            NodeDestruction(
                response=result,
                duration_seconds=time.perf_counter() - start_time,
                status="success",
            )
        )
        return result

    @classmethod
    def extend_middleware(
        cls, *middleware: Middleware[_P, _TOutput]
    ) -> type[Node[_P, _TOutput]]:
        new_middleware = [
            *middleware,
            *cls._user_middleware,
        ]  # new middleware goes outermost; a fresh list, but the instances stay shared
        return type(cls.__name__, (cls,), {"_user_middleware": new_middleware})

    @classmethod
    def extend_model_middleware(
        cls, *middleware: ModelMiddleware
    ) -> type[Node[_P, _TOutput]]:
        new_middleware = [
            *middleware,
            *cls._user_model_middleware,
        ]  # new middleware goes outermost; a fresh list, but the instances stay shared
        return type(cls.__name__, (cls,), {"_user_model_middleware": new_middleware})

    @classmethod
    def _with_name(cls, name: str) -> type[Node[_P, _TOutput]]:
        """
        Return a subclass of this node that goes by another name.

        The subclass's `name()` returns `name`, and its `tool_info()` carries
        `to_tool_name(name)` while keeping this node's description and parameters.
        This node is not modified.

        Args:
            name: The new name of the node.

        Returns:
            The renamed subclass.
        """

        def _name(_cls: type[Node]) -> str:
            return name

        def _tool_info(sub: type[Node]) -> Tool:
            tool = super(renamed, sub).tool_info()
            tool_name = to_tool_name(sub.name())
            if tool.name == tool_name:
                return tool
            return Tool(name=tool_name, detail=tool.detail, parameters=tool.parameters)

        renamed = type(
            cls.__name__,
            (cls,),
            {"name": classmethod(_name), "tool_info": classmethod(_tool_info)},
        )
        return renamed

    def __repr__(self):
        return f"{self.name()} <{hex(id(self))}>"

    @classmethod
    @abstractmethod
    def type(cls) -> Literal["Tool", "Agent", "Other"]:
        pass

    @classmethod
    def tool_info(cls) -> Tool:
        """
        A method used to provide information about the node in the form of a tool definition.
        This is commonly used with LLMs Tool Calling tooling.

        Raises:
            NotImplementedError: If the node does not override this method, so it cannot be
                used as a tool.
        """
        raise NotImplementedError(
            f"{cls.__name__} cannot be used as a tool because it does not implement "
            "tool_info(). Override tool_info() to return the Tool the calling agent should see."
        )

    @classmethod
    def tool_nodes(cls) -> list[type[Node]]:
        """
        The node types this node can call as tools.

        Returns a fresh list so callers cannot mutate the node's internal state.
        Nodes with no tools return an empty list, never ``None``.

        This is a frozen snapshot taken at node-creation time -- there is currently no
        supported way to add or remove tools on an already-built node.
        """
        return []

    @classmethod
    def prepare_args(cls, **kwargs) -> dict[str, Any]:
        """
        This method creates a new instance of the node by unpacking the tool parameters.

        If you would like any custom behavior please override this method.
        """
        return kwargs

    def safe_copy(self) -> Node[_P, _TOutput]:
        """
        Creates a copy of the node that is safe to pass across process barriers. This is done by creating a new instance
        of the node and copying over any relevant information. Note that this will not copy over any non picklable
        information such as open file handles or database connections.
        """
        cls = self.__class__
        result = cls.__new__(cls)  # type: ignore
        for key, value in self.__dict__.items():
            setattr(result, key, deepcopy(value))
        return result
