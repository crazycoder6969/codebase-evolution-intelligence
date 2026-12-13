# Experimental features

This folder holds optional features that build on the main RAG. They are kept
separate so you can drop any of them without affecting the project.

| Feature | Folder | Status |
|---|---|---|
| Architecture evolution explorer | `architecture_evolution/` | planned, interfaces only |
| Historical bug investigator | `bug_investigator/` | planned, interfaces only |

## Rules that keep this folder removable

1. **Nothing in `src/cei/` imports from `features/`.** `tests/test_isolation.py`
   checks this on every test run.
2. **Features may import from `cei`** (chunks, embeddings, search, git history).
3. **To remove a feature, delete its folder.** Nothing else needs to change.
4. **Each feature has its own README** with its goal, inputs, planned modules
   and open questions.

## What both features need from the main project

Both features depend on **git history ingestion**, which is planned for the
main project. Until it exists, they can only work with the current snapshot of
the code.
