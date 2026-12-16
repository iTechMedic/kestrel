# Publication line: `development`

The `development` branch of this repository is a **sanitized mirror** of the private integration
line. It is published one-way; nothing from it is merged back.

## How this history was built

The private history is replayed onto the already-published base, commit by commit:

* Upstream commits (`mw00/project-maya`, MIT) and every previously-published commit pass through
  **byte-for-byte unchanged** — author, date, message, GPG signature, and therefore hash.
  `development` shares the existing public history instead of forking it.
* Unpublished private-line commits are recreated with the same author, committer, timestamps and
  parents; their trees and messages are re-hashed through a fixed replacement rule set that swaps
  operator-local identifiers (account names, home paths, rig hostnames, LAN addresses) for neutral
  placeholders. In the initial publication only 11 commits were replayed and 13 files differ from
  the unsanitized tip — documentation, tool doc-comments, and test-fixture strings. No engine,
  tool logic, benchmark corpus or manifest file was touched.

## Update procedure (deterministic replay)

1. Clone the current private-line tip into a fresh scratch clone (never operate inside the
   private repository; its evidence branches stay untouched by construction).
2. Replay every commit not already shared with the published base through the sanitization
   script and rule set, which live in the private repository only. Replay is deterministic:
   identical input reproduces already-pushed hashes bit-for-bit, so a new `development` tip is
   always a fast-forward of the pushed one.
3. **Audit gate** — scan the entire reachable history (messages and every intermediate diff)
   for credential patterns, operator account names, home paths, rig hostnames and private
   network addresses. Any hit blocks publication until fixed or the rule set is extended.
4. Verify the corpus manifests and run the full CPU regression suite on the replayed tip.
5. Push only when steps 3 and 4 pass, as a normal (non-force) push of `development`.

## Rules

* Upstream merges land on the private line first; merged upstream content passes through the
  replay unchanged, and the audit gate catches personal-data regressions before publication.
* Never merge `development` into the private line: replayed hashes differ by design and must
  not propagate backwards.
* Raw diagnostic evidence stays in the private evidence store; only its sha256 index is
  published (`docs/hardware-validation/RAW_INDEX.sha256`).
* Replayed commit messages may quote pre-sanitization hashes (e.g. `407c2a51`); such references
  are dangling in the public view by design.
