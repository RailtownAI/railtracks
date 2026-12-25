# Categorical metrics

Use a categorical metric when you want a [JudgeEvaluator](../evaluators/judge_evaluator.md) to choose one label for each agent response.

## Usage

Set `categories` to the allowed labels. The optional `shots` field gives the judge examples of how to apply those labels. Each pair contains a category name and an example response.

```python
--8<-- "docs/scripts/evaluations/categorical.py"
```

Each example's label must match a category name exactly. If you use a `Category` object, use its `name` as the label. You can give several examples for the same category or leave some categories without examples. The judge can still choose any of the configured labels.
