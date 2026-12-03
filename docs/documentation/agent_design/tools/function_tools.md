## What a Function Node Is

A **function node** is one of your own Python functions turned into a [node](../overview.md#node) by the `@rt.function_node` decorator. Railtracks reads the function's type hints to build its parameter schema and its docstring to describe it, so one decorated function serves two purposes at once: a step you can invoke yourself with [`rt.call`](../../invocation/call.md), and a tool an agent is allowed to choose.

Use a function node wherever the work has one correct implementation, such as a calculation, a database query, or an API call. That keeps deterministic work out of the model's hands and leaves the [agent node](../overview.md#agent-node) responsible only for deciding *when* the work should happen.

## Defining a Function Node

Allowing your agents to use your `python` functions as tools for your agents is quite straight forward. You can choose one of the following ways:
!!! warning "Docstrings"
    Your Python functions need to contain **_typehints_** for parameters and **_docstrings_** as that is what Railtracks automatically parses to inform your LLM about the capability of the tool. Parameter descriptions can be written as [Google-style](https://google.github.io/styleguide/pyguide.html#:~:text=one%2Dline%20docstring.-,Args%3A,-List%20each%20parameter), [NumPy-style](https://numpydoc.readthedocs.io/en/latest/format.html), or [reST/Sphinx-style](https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html#field-lists) docstrings. Typehints always belong on the function signature itself, whatever style you pick.
=== "Globally"
    ```python
    import railtracks as rt

    @rt.function_node # (1)!
    def tool_name(arg1: arg1_type, arg2: arg2_type)->return_type:
        """
        Information on what this tool does

        Args:
            arg1: what this arg is
            arg2: what this arg is

        Returns:
            information about return type
        """
        ...
    
    Agent = rt.agent_node(
        ...
        tool_nodes=[rt.function_node(some_tool)]
    )
    ```

    1. Simply add the `railtracks.function_node` decorator before the definition of your function.

=== "Agent Specific"

    ```python
    import railtracks as rt
    from your_tool_module import some_tool

    Agent = rt.agent_node(
        ...
        tool_nodes=[rt.function_node(some_tool)]
    )
    ```

!!! warning "Tool names must be unique"
    Two *different* tools cannot share a name — the model would have no way to address them apart

    ```python
    square = rt.function_node(functools.partial(power, exp=2), name="square")
    cube = rt.function_node(functools.partial(power, exp=3), name="cube")
    ```

    Tool names keep only ASCII letters, digits, `_` and `-`, up to 64 characters, because that is what model providers accept. Any other character becomes `_`, so `name="Get Weather"` reaches the model as `Get_Weather`, and two names that differ only in such characters collide.

## Supported docstring styles

The same tool written in each of the three supported styles. All three produce identical parameter descriptions for the LLM.

=== "Google"

    ```python
    @rt.function_node
    def power(base: float, exp: float) -> float:
        """
        Raise base to the power of exp.

        Args:
            base: The number to raise.
            exp: The exponent applied to base.

        Returns:
            base raised to exp.
        """
        return base**exp
    ```

=== "NumPy"

    ```python
    @rt.function_node
    def power(base: float, exp: float) -> float:
        """
        Raise base to the power of exp.

        Parameters
        ----------
        base : float
            The number to raise.
        exp : float
            The exponent applied to base.

        Returns
        -------
        float
            base raised to exp.
        """
        return base**exp
    ```

=== "reST/Sphinx"

    ```python
    @rt.function_node
    def power(base: float, exp: float) -> float:
        """
        Raise base to the power of exp.

        :param base: The number to raise.
        :param exp: The exponent applied to base.
        :return: base raised to exp.
        """
        return base**exp
    ```

The Google `Args:` header can also be written as `Arguments:` or `Parameters:`, and reST accepts every Sphinx parameter field name (`:param`, `:parameter`, `:arg`, `:argument`, `:key`, `:keyword`). Use one style per docstring: if a docstring mixes them, Railtracks warns and reads only one, in the order Google, NumPy, reST.

## Inspecting an agent's tools

`tool_nodes()` returns the tools avaliable to the agent, and `tool_info()` returns the tool schema that the LLM sees. 

```python
Agent = rt.agent_node("agent", llm=..., tool_nodes=[fn_a, fn_b])

Agent.tool_nodes()                            # -> [FnANode, FnBNode]
[t.tool_info() for t in Agent.tool_nodes()]   # the Tool schemas the LLM sees
```
## Tool costs are not tracked

Railtracks records the cost of LLM calls it makes through `rt` models, not what a
function node spends on the APIs it calls itself. A search, scraping, image, or
speech API called inside a function node does not appear in the visualizer's
node or session cost totals.

Track that spend yourself next to the call, and see
[Tool and API Cost](../../../observability/agenthub/tool_cost.md) for the
workaround and the open reporting-API request
([#1860](https://github.com/RailtownAI/railtracks/issues/1860)).
