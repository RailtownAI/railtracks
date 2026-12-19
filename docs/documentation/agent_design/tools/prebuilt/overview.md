Railtracks provides a set of built-in tools that help you skip the engineering phase and drop them into your agent right away. These tools are designed to be flexible and adaptable to a wide range of use cases. If there is a tool you think others would use and you would like to see pre-built, please consider [filing an issue](https://github.com/RailtownAI/railtracks/issues).


## Overview of Pre-Built Tools
- [File Access Tool](files.md): A toolset for reading, listing, finding, grepping, writing, and editing UTF-8 files with bounded output and a swappable backend.
- [To Do Tool](todos.md): A tool for your agent to track and plan out todo's. This tool allows your agent to create, manage, and persist to do items across interactions.
- [Key-Value Memory Tool](key_value_memory.md): A tool for your agent to remember facts under keys and recall them later. Supports listing, substring search, and optional persistence across runs.
- [Web Search Tool](websearch.md): A tool for your agent to search the live web and fetch clean page content. Search and fetch backends are both swappable.

The tools a toolset returns come without middleware. To add some, such as logging or retries, see [Attaching to every tool in a list](../../middleware/overview.md#attaching-to-every-tool-in-a-list).
