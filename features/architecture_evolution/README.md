# Architecture evolution explorer

Shows how a project's structure changes over time, as a dependency graph with a
timeline slider that compares architectural snapshots.

## Questions it should answer

- Which modules were introduced, and which were removed?
- Which functions moved between files?
- Which components became more dependent on each other?
- When did the project move from a monolith to separate services?

## Inputs

- **Git history** from the main project (planned `cei.history`): the list of
  commits and the files each one changed.
- **Python source at each commit**, analysed with the standard `ast` module,
  which the ingestion step already uses.

## Planned modules

| Module | Purpose |
|---|---|
| `snapshots.py` | build one snapshot per commit: modules, functions, classes, imports |
| `diff.py` | compare two snapshots: added, removed and moved symbols |
| `coupling.py` | count import edges between modules, and how they change |
| `viz/` | a timeline page; can reuse the dashboard's server |

## Open questions

- **Language scope:** start with Python only.
- **Which commits to sample:** every commit, merge commits only, or one per
  week. Analysing every commit is slow for long histories.
- **How to detect "moved":** a function renamed or moved between files needs a
  matching rule (for example same name and same body hash).
