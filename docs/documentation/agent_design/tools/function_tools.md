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

## Returning images and files

A tool can hand the model an image, a PDF or other media by returning an [`Attachment`](../llms/modalities.md#the-attachment-object), or a list of text and attachments in the order the model should read them:

```python
@rt.function_node
def sales_chart(quarter: str) -> list[str | rt.llm.Attachment]:
    """Draw the sales chart for a quarter.

    Args:
        quarter: The quarter, such as "2026-Q3".
    """
    chart = rt.llm.Attachment.from_bytes(render_chart(quarter), mime_type="image/png")
    return [f"Sales for {quarter}:", chart]
```

In a list that holds an attachment, an item of any other type, such as a number, is sent as its text. Any other return value reaches the model as its text, as before, so a list of strings still arrives as one string. An [agent used as a tool](agents_as_tools.md) passes the attachments in its reply up the same way.

Anthropic models get images and PDFs inside the tool result. On other providers, such as OpenAI and Gemini, media goes in a user message right after the tool results. That message says the media came from the tools and should be treated as untrusted data, and each result keeps a note in the media's place. Media the model cannot take at all, such as audio for a Claude model, is replaced by a note in the tool result, such as `['voicemail.wav' not shown: this model does not accept audio input]`. Railtracks logs a warning and the run carries on with the rest of the result. This differs from an attachment on a user message, which raises an error, because the user chose to send it. A model missing from litellm's catalog, such as a custom deployment, is sent any media its provider takes.

!!! warning "Check a path or URL the model chose"
    `Attachment` opens any image, PDF, audio or video file your process can read, and takes any URL. If a tool builds one from an argument the model fills in, such as `view_image(path)`, check the argument first, for example against an allowed folder or a list of hosts. Otherwise the model can read files you did not mean to share, or put data in the query string of a URL that gets requested. See [Attachment URLs in production](../llms/modalities.md#attachment-urls-in-production).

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