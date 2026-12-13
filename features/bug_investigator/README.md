# Historical bug investigator

Answers a question like "why does this function return wrong results now, when
it worked before?" by collecting evidence from the project's history and ranking
candidate commits.

## Guard rails

- **Never claim a cause.** Present candidate commits, the evidence for each, and
  a confidence level. The output is a ranked list to investigate, not a verdict.
- **Say what wasn't checked**, such as tests that don't exist or history that
  couldn't be followed through a rename.
- **Validate later with `git bisect`**, using a test command the user supplies,
  before any candidate is treated as likely.

## Steps

1. **Locate the function's history**, following renames and moves between files.
2. **Collect commits that changed its behaviour**: changes to its body and to its
   signature or return value.
3. **Check dependent code**: commits that changed functions it calls, and
   configuration or data it reads.
4. **Gather context**: relevant tests, and commit messages that mention the
   function or symptom.
5. **Rank candidates** by the strength and number of evidence items.
6. **Optionally bisect** a chosen test command across the candidate range.

## Planned modules

| Module | Purpose |
|---|---|
| `evidence.py` | data types for evidence and candidates (interfaces included) |
| `history_trace.py` | follow one function through commits and renames |
| `dependency_changes.py` | commits that changed functions it depends on |
| `bisect.py` | run `git bisect` with a user-supplied test (later) |

## Open questions

- **How to identify the function across renames:** by name and file, or by
  matching the body.
- **How to describe the symptom:** a free-text question only, or also an expected
  result and an example input.
