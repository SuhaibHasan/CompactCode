# Project memory — `agentmeshai.memory`

A checked-in `COMPY.md` file, read into `compy do`/`compy fix`/
`compy chat`'s system prompt on every run, and appended to only on
explicit request — `/remember` inside `compy chat`, or `compy remember`
from the CLI.

This closes the cold-start gap: without it, every run starts knowing
nothing about a project beyond what it can (re-)discover in that one
run. With it, a convention recorded once — the real test command, a
file that must never be touched, a naming rule, why some pattern that
looks like a bug actually isn't — is there again next time, for every
mode, without anyone re-explaining it.

## What this deliberately isn't

**Not the model editing its own instructions.** `COMPY.md` only ever
changes because a person asked it to — the same shape Claude Code's own
`CLAUDE.md`-plus-`#` convention has. An agent deciding for itself what's
"worth remembering" and writing that into a file every future run
treats as trusted context would be a different, much riskier feature:
a bad "learned" convention would silently steer every later run, human
oversight or not. `append_memory_note` is never called except in direct
response to `/remember`/`compy remember` — never from inside the agent
loop, never as a tool a model can call.

## Usage

```bash
compy remember "Run tests via ./scripts/test.sh, not pytest directly." --project-root ./myproject
```

```
Remembered in myproject/COMPY.md.
```

From inside `compy chat`:

```
you> /remember Never touch legacy/ -- it's frozen and unmaintained.
Remembered in ./COMPY.md.
```

Either creates `COMPY.md` (with a short header) if it doesn't exist yet,
or appends a new bullet if it does. From then on, every `compy do`/
`compy fix`/`compy chat` run against this project directory sees it:

```
$ cat COMPY.md
# Project memory

Notes for compy (`compy do`/`compy fix`/`compy chat`) about this
project -- conventions, gotchas, anything worth carrying into the next
session. Added via `/remember` (inside `compy chat`) or `compy remember`.

- Run tests via ./scripts/test.sh, not pytest directly.
- Never touch legacy/ -- it's frozen and intentionally unmaintained.
```

## How it reaches the model

`build_system_prompt(base, project_root)` is the one seam every mode's
own system-prompt construction calls through:

```python
system_prompt=build_system_prompt(SYSTEM_PROMPT, project_root)
```

If `<project_root>/COMPY.md` exists, its content is prepended, wrapped
in a clearly-labeled block (`render_memory_section`) so the model can
tell "background the project left for me" apart from "what this tool
can do" — never silently merged into the mode's own instructions.
Without a `COMPY.md`, `build_system_prompt` returns `base` completely
unchanged — no cost, no empty section, for the common case of a project
that hasn't recorded anything yet.

Wired into `compy do` (`run_task`), `compy fix` (`fix_finding` —
including under `--open-pr`, both variants of its system prompt), and
`compy chat` (`ChatSession`). **Not wired into `compy scan`**: its
per-file review nodes demand a strict "respond with ONLY a JSON array,
no other text" output, and free-form project prose injected into that
system prompt is a real risk to that contract in a way it isn't for
do/fix/chat's ordinary conversational prompts.

## `ChatSession.remember()` takes effect immediately

Unlike `compy do`/`compy fix` (each a fresh, one-shot run — a note
recorded mid-run only ever helps a *later* invocation), `compy chat` is
a long-lived session. `ChatSession.remember(note)` appends the note to
`COMPY.md` and then rebuilds `self.config.system_prompt` from the
file's new content, in place, on the exact `AgentConfig` object the
underlying `Agent` already holds. `Agent` reads `config.system_prompt`
fresh on every model call, so a note you `/remember` mid-session is
already in effect on that same session's very next turn — no restart
needed to see it take hold.

## Truncation

A large `COMPY.md` is truncated before injection (`DEFAULT_MAX_MEMORY_CHARS`,
8,000 characters), the same stopgap `run_command`'s own output cap is —
a truncation marker (`"... [truncated N characters]"`) is appended so a
cut-off memory file is visible as such, never silently shortened.

## Known limitations

- **One file, unstructured, whole-file injection.** `COMPY.md` isn't
  parsed or sectioned — its entire (possibly truncated) content is
  injected as one block every run. There's no per-mode or per-note
  targeting (a note relevant only to `compy fix` still reaches
  `compy do`'s prompt too) and no way to remove or edit an individual
  note short of hand-editing the file.
- **Not wired into `compy scan`.** See [above](#how-it-reaches-the-model)
  — a deliberate scope boundary, matching `web_fetch`'s and MCP's own
  exclusion from scan mode's strict-output nodes, not an oversight.
- **`compy do`/`compy fix --open-pr`'s new branch never sees a note
  `/remember`ed mid-run** — there's no mid-run equivalent of `compy
  chat`'s live prompt rebuild for a one-shot run; a note only affects a
  *later* invocation of `compy do`/`compy fix`.
- **No automatic pruning or summarization.** `COMPY.md` only ever grows
  by appending; a long-lived project's memory file is something a human
  is expected to occasionally read and trim by hand, the same way a
  team maintains its own `CLAUDE.md`/`README.md` over time.
