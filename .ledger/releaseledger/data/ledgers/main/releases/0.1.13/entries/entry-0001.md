---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: 0.1.13
kind: added
summary:
  Added exact-zero terminal padding analysis for multichannel audio, including
  empty and all-zero input diagnostics
status: accepted
audience: null
scopes: []
source_refs:
  - git:1be590d0a6bf655503725e15113cb93a1e438989
paths:
  - .ledger/conceptledger/.ledger-project.toml
  - .ledger/conceptledger/config.toml
  - .ledger/ledger.toml
  - .ledger/planledger/.ledger-project.toml
  - .ledger/planledger/config.toml
  - audiosig/__init__.py
  - audiosig/_validation.py
  - audiosig/boundaries.py
  - docs/api-reference.md
  - tests/test_boundaries.py
issues: []
prs: []
sources:
  - git:1be590d0a6bf655503725e15113cb93a1e438989
contributors:
  - "@holgern"
breaking: false
internal: false
order: 1
---
