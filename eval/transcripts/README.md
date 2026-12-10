Six real transcripts are checked in here, from three different codebases:

From this project's own build session (CompactAI):
- `real_tiktoken_offline_failure.json` -- a genuine `pytest tests/ -v` collection
  failure (tiktoken's BPE download blocked by the sandbox's proxy).
- `real_pip_install_verification.json` -- a genuine `pip install -e ".[dev]"` log.
- `real_pytest_green_run.json` -- a genuine, later, all-green `pytest tests/ -v` run.

From SuhaibHasan/AgentMeshAI (a multi-agent orchestration framework, unrelated
codebase and domain):
- `real_agentmesh_integration_auth_failure.json` -- a genuine integration-test
  run failing on missing API credentials, notable for very long single-line
  `E` assertions (full `repr()` dumps of RunState/Event objects).

From SuhaibHasan/ProdSupportBuddy (a RAG-powered production-support assistant,
also unrelated to CompactAI and AgentMeshAI):
- `real_psb_chunker_tiktoken_failure.json` -- the same tiktoken-network-block
  failure as the CompactAI one above, but shaped completely differently: it
  surfaces inside a proper pytest FAILURES section (not a collection error),
  through a deep real `requests`/`urllib3` traceback, repeated across 4
  failing tests. 26k raw tokens, compresses to ~1k (96%) while keeping the
  root cause in every failure.
- `real_psb_green_run.json` -- a genuine all-green run (21 passed) over its
  rate-limiting and API-main test files.

Each wraps its real tool output in the schema `eval/run_eval.py` expects: a
`messages` list ending in a `tool_result` block holding the verbatim output, a
`tools` list (one `run_command` tool), a `system` prompt, and a
`task_success_criteria` string describing what a correct answer to the
transcript's question must contain (checked against these real logs, not
invented).

Status: these are real, but 6 transcripts is still a small, cherry-picked
sample -- a starting point for exercising the harness end-to-end and for
offline regression coverage (see `tests/test_eval_transcripts.py`), not a
validated benchmark. `eval/run_eval.py` has now been executed against all 6
(results and analysis in the main README's Results section) -- 5/6 held task
success at 4-96% token reduction; the 1 `unknown`-classified transcript (LLM
fallback path) showed a real regression, which is documented rather than
re-run away. Before treating these numbers as representative, add more
transcripts (aim for 15-25) drawn from a wider variety of real coding-agent
sessions and codebases, to avoid overfitting the compressors to a handful of
known failure shapes. Drop new files here following the same schema,
documented in the header of `eval/run_eval.py`.
