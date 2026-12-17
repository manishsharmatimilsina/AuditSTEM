# AuditSTEM assistant integration

The service provides a real provider adapter and a disclosed deterministic command assistant. Provider requests are made only when an API key is configured. Local mode is usable without an account and invokes the same scientific application tools; it does not impersonate GPT or Claude.

## Django integration contract

```python
from auditstem.assistant import respond

result = respond(
    message=request_data["message"],
    history=request_data.get("history", []),
    context={"dataset_id": dataset.pk, "frame_id": frame.pk,
             "experiment_id": selected_experiment_id},
    tool_executor=execute_authorized_tool,
    provider="auto",  # auto, local, openai, anthropic; gpt/claude aliases work
    model=None,       # optional explicit model override
    api_key=None,     # optional runtime-only credential; never write to the DB
)
```

The result contains `message`, `mode`, `tool_calls` and `sources`. Provider results also identify `model` and aggregate token `usage`. A fallback includes a `warning`; errors do not include provider exception text or credentials.

The backend callback accepts `(name, arguments)` and returns a JSON-serializable result. Required tool arguments are:

| Name | Arguments |
| --- | --- |
| `run_analysis` | `dataset_id`, `frame_id`, `method` (`direct`, `reconstruction`, `full`), `fraction` in `(0,1]`, `seed` |
| `compare_runs` | `experiment_ids`, a list of positive integers |
| `inspect_region` | `experiment_id`, zero-based `detection_index` |
| `export_report` | `experiment_id` |

The callback enforces authentication, ownership, model/dataset compatibility, observation budget and locked-reference access. Package validation is an additional guard, not a replacement for Django permissions. Async analysis results should include `experiment_id`, `status` and an authorized `url` or `experiment_url`. No precision or recall should be returned until the evaluator actually computes it. Report results can supply `report_url` or `download_url`.

## Configuration

Set one provider's credentials in the process environment, outside source control:

```text
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-5.4
# or
ANTHROPIC_API_KEY=...
ANTHROPIC_MODEL=claude-sonnet-5-5
```

`auto` selects an available OpenAI key first, then Anthropic, otherwise local mode. An explicitly supplied Anthropic key with its standard prefix is recognized in auto mode. Defaults were verified against the [GPT-5.4 model reference](https://developers.openai.com/api/docs/models/gpt-5.4) and [Claude model overview](https://platform.claude.com/docs/en/models/overview) on 15 December 2026. Record the configured model in experiment-assistant logs; deployments may override it with any compatible model available to their account.

The OpenAI adapter implements the [Responses function-calling loop](https://developers.openai.com/api/docs/guides/function-calling). The Anthropic adapter implements the [Messages tool-use loop](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview). A request is bounded to five application tool calls and six provider rounds. Each provider call has a timeout and no automatic SDK retries. No external API request or paid integration check is performed by the unit tests.

When a provider fails before executing a tool, the service can execute the user's command through disclosed local mode. If a provider fails after executing tools, their actual results are returned without replaying actions. Long-running scientific work remains in the application's worker; the API assistant is outside the measured scientific inference loop.

## Local commands

With a selected dataset and frame:

- `Analyze this frame at 20% sampling`
- `Compare direct and reconstruction at 10% and 20%`
- `Compare experiments 1 and 2`
- `Inspect candidate 1` (UI numbering starts at one; dispatched index is zero)
- `Export report` (requires a selected experiment)

The local assistant dispatches at most five analyses per request and describes queued jobs as queued, without inventing results. It needs explicit dataset/frame selection for a new analysis.

## Scientific boundaries

System instructions distinguish measured benchmark metrics, predictions and unvalidated hypotheses. Hidden references and credential fields are stripped from context before provider use; the backend must still provide only authorized observed-pixel evidence. An unlabelled upload cannot receive measured recall or a known missed-defect count. Model confidence is not a statistical guarantee. A classical baseline must remain labelled as classical. Retrospective sampling does not establish physical dose savings.

API prose is generated text and still needs inspection. Scientific tables and figures should render directly from backend results. The assistant should link to those artifacts so a researcher can assess its explanation.

Run offline tests from the workspace root:

```text
python -m unittest auditstem.assistant.test_assistant -v
```
