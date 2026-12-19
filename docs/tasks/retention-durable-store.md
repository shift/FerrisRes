# Retention: episodic memory must survive a restart

Status: **task, ready to delegate.** Source: `context-management.md` §4.
One behaviour, one test, one file.

## Why

`context-management.md` §4 puts retention — memory held past compaction — above
the other context mechanisms, because it is the only one not bounded by the
window. The current store cannot carry that weight: `EpisodicMemory` is a `Vec`
and a `VecDeque`, and the module header claims "Persistent — save/load across
sessions" that does not exist. If the process ends, the memory ends, so the
store cannot outlive a compaction or a restart.

Until this lands, every claim that a compacted conversation is recoverable is
false.

## Behaviour

An `EpisodicMemory` written to disk and loaded back is indistinguishable from the
one that was saved:

1. every episode retrievable by `get(id)` with identical fields;
2. the recent buffer keeps its order (oldest first, newest last);
3. `next_id` continues past the highest stored id, so a later `store()` cannot
   reuse an id;
4. a load from a path that does not exist yields an empty memory, not an error.

## Files

- `src/inference/episodic_memory.rs` — `save(&self, path) -> io::Result<()>` and
  `load(path, config) -> io::Result<Self>`; a private `Stored { recent,
  persistent, next_id, total_stored, total_compressed }` with
  `serde::Serialize`/`Deserialize`. `Episode` already derives both.

Write atomically: a sibling temp file, then `rename`. A partially written file
must never be readable as a memory.

No new dependency. `serde_json` is already in the crate.

## Tests (name them)

- `save_then_load_round_trips_every_episode` — store three episodes, save, load,
  assert `len()`, order, each `get(id)` field-for-field, and that a further
  `store()` returns id 4 or higher.
- `load_missing_file_is_an_empty_memory` — load a path that does not exist;
  assert empty, and that the next `store()` returns `Some(1)`.

## Verify

```
VERIFY: cargo test -p ferrisres episodic_memory::
```

Run it the house way, under the shared build lock:

```
flock -w 7200 /tmp/opencode/build.lock env CARGO_TARGET_DIR=/tmp/opencode/target-retention \
  CARGO_BUILD_JOBS=4 cargo test -p ferrisres episodic_memory::
```

Report the pass/fail counts. A compile is not a result.

## Out of scope — do not fix these here

- **`store()` drops silently.** An episode below `importance_threshold` returns
  `None` and is gone with no record. That is a real defect and the next task, not
  this one: this task only makes what *is* stored durable.
- **The entity store.** Durable files are not a queryable memory with type, id,
  provenance and revision (`context-management.md` §4.4). This task is the floor
  that store will be built on, not the store.
- **Wiring compaction to it.** The write-before-drop rule needs a compaction path
  that does not exist yet.
- Changing `compress()`, the importance formula, or the retrieval scoring.

## Authoring rules

Base: `main` at the time of the worktree. Branch: `feat/retention-durable`.
Worktree under `/tmp/opencode/wt-retention`. Push the branch; never merge, never
push `main`. One source file plus its tests; no reformatting of the module.
