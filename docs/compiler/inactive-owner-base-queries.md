# Inactive function owners and report-base queries

Status: proposed design for independent review, 2026-11-11. This note authorizes no implementation. Gate L's coordinator patch remains frozen; the corpus manifest is not repinned.

Source inspection and the recorded probes below use `5a5cfd824670ff9a61c2bc761a386da6a549cfca`, with the separately approved Lean-only Gate L changes. Those Lean changes do not change either owner inventory. The user is committing that unit separately; this note does not claim that commit has already landed.

## Decision and narrow boundary

**Recommend Alternative B: retain the formal bases and supply native Base evidence for inactive private owners in a vacuity-only mode.** Keep runtime-body obligation selection unchanged. B is viable at the existing semantic boundary and is the shorter honest path, subject to the extraction/accounting separation and compatibility controls below. It has not been implemented or experimentally validated by this note.

The original proposal is **Alternative A**, retained below for comparison: authenticate inactivity and omit only a generated standalone report-base query. Its exclusion ledger, schema revision, new report, and ten theorem groups are not necessary prerequisites for B. They are not the shortest path if B passes its compatibility checks. Neither alternative may drop real proof targets, waive matching for surviving rows, or infer inactivity from an absent SMT row. An inactive helper with real proof targets may continue to refuse; closing that separate completeness gap is outside this base-row repair.

The immediate defect is a false rejection. In the frozen full Gate L candidate, `fv_test.ora` reaches:

```text
unmatched_report_row: formal query has no matching SMT prepared-query row: id=59 kind=base role=none owner=getTotalBalance guard_id=none
Automatic Lean proof gate did not authorize artifact emission: blocking_diagnostic
```

It exits 1, writes no hex, and remains blocked. The native report has no `getTotalBalance` query. All 32 native query objects are identical between the recorded baseline and full Gate L candidate, without normalization. The user also reproduced the ownership failure on HEAD with a plain-invariant control. Literal-product admission exposes the pre-existing mismatch; it does not cause it.

Evidence: [scope stop](../../artifacts/gate-l-integration/scope-stop.txt), [reduced controls](../../artifacts/gate-l-integration/base-owner-diagnosis/results.json), [native query comparison](../../artifacts/gate-l-integration/base-owner-diagnosis/native-query-comparison.json). The isolated proof of `fv_test`'s loop is not whole-file authorization.

## Alternatives: retain native evidence (B) or exclude formal bases (A)

### B: assumption extraction and Base only for inactive private owners

Keep the structural runtime-selected/inactive distinction. The new inactive-owner mode extracts the assumption annotations needed for the existing Base query and emits that query, but does not prepare body safety, ensures, guard-erasure, loop, call-proof, or lifecycle obligations for that owner. Active functions use the existing full path. Formal collection and its query IDs remain unchanged, so the ordinary overlay can match a real native Base row instead of suppressing a formal row.

This is more than deleting one `continue`. There are two current fences in `src/z3/verification.zig`: `walkMLIRRegion` skips the inactive body around line 781, and `buildPreparedQueries` skips its owner around line 5269. Normal traversal calls `observeStateOperation` and `recordEncodedAnnotation`, which can themselves append safety and imported-callee obligations. B must separate assumption collection/base preparation from body proving at those seams; simply marking the owner verification-enabled would violate B.

The existing query builder supplies the semantics to preserve:

- `isAssumptionKind` selects `Requires` and `Assume`. Their actual conditions and defining constraints retain current scope/state semantics. `PathAssume` is handled separately; predicates from mutually exclusive branches must not be conjoined into the unconditional Base.
- An owner whose only formal facts are branch-path assumptions still needs its Base. Register that candidate structurally even when it has no unconditional assumption annotations: the empty conjunction is checked by the existing solver as an empty Base, not recorded as a fabricated source assumption or an assumed SAT result. An owner with no formal base candidate need not acquire a new one.
- Reuse ordinary Base result handling: SAT establishes consistency only; UNSAT is an inconsistent-assumptions failure; UNKNOWN, timeout, degradation, or encoding failure remains a failure. None proves the helper body, supplies a postcondition, or removes a runtime guard.
- Keep each inactive owner's encoder/assumption state isolated from active owners and from the next extraction pass. No lifecycle facts or imported unchecked callee postconditions may enter its Base. If preserving an assumption's real encoding needs unsupported state/call semantics, refuse by name rather than replace it with `true`, drop it, or turn a safety obligation into an assumption.
- Preserve runtime-body selection for source accounting too. There is a concrete trap: `collectPreparedIdentity` derives `runtime_function_names` from *all* query rows, and `source_accounting_pipeline.run` uses that list to select runtime owners. Adding a Base alone would otherwise activate the inactive helper's accounting template. B must keep vacuity-only owner names out of that activation decision using the already authenticated structural inactive inventory, without discarding the Base's query evidence or changing the existing fold rules. Missing/ambiguous identity fails closed. This bounded separation is part of B's cost, not an optional follow-up.

Specification-only helpers gain no proof exemption under B. If the native call walk already selects the helper, full verification remains required. If a retained specification genuinely depends on a skipped helper body, a SAT Base cannot prove that dependency: the existing obligation/call/accounting failure must remain. The spec-only false-helper negative is required for B as well as A.

### Comparison and recommendation

| Question | Alternative A: omit authenticated inactive bases | Alternative B: retain bases, add vacuity-only native evidence |
|---|---|---|
| Soundness | Removes a currently required check. Needs complete identity/dependency evidence proving that the omitted candidate cannot support a required proof. A mistaken exclusion can hide missing coverage. | Drops no formal row and leaves active obligations unchanged. SAT proves consistency only. Main hazards are leaking inactive assumptions into active queries, activating accounting from a new report row, or accidentally treating a Base as proof of a helper. All must be excluded by implementation and negative controls. |
| Folded comptime-only helper concern in `shouldVerifyFunctionOp` | Avoids checking an irrelevant declaration at arbitrary symbolic inputs once inactivity and specification independence are authenticated. Better completeness for such declarations. | Preserves the comment's prohibition on arbitrary symbolic **body obligations**: a folded helper whose body is safe only at its folded arguments must not suddenly get safety queries. It does, however, check the residual declaration's assumptions for consistency. Contradictory or hard/unsupported assumptions in an unused helper can newly reject or time out. That is a real compatibility/performance cost, not a reason to weaken vacuity policy. |
| Report counts and goldens | Formal base count decreases; query IDs must stay stable. Adds exclusion counts/ledger, a versioned report, dump-schema/checker changes, and model evidence. | Formal counts and semantic payload stay fixed. Native Base/report counts grow by the eligible inactive owners previously absent; native row ordinals and their consumers may shift. No omission ledger or new exclusion schema is needed. Inventory exact report/digest/test changes and prove existing active query formulas/results unchanged; do not call it zero-delta by count. |
| SIR/runtime surface | No runtime semantics or SIR operation change intended. | Also no runtime/SIR operation change intended: inactive owners have no guard-erasure authorization. Pin migrations, if any, require an individual cause; no blanket refresh. |
| R14 | Requires the new exclusion/coverage model described in section 4 before native routing changes. | No new semantic model is needed **if** this only extends extraction to feed the already specified Base-consistency check, with no rows dropped, new assumptions imported, or totality/denotation changed. Run existing formal checks and the semantic/identity negatives. If B needs an abstraction, a new assumption rule, altered fold accounting semantics, or weakened Base policy, stop: that change needs its own Lean-first model. “Nothing dropped” alone does not excuse a semantic change. |
| Estimated gross production size | Roughly 200–350 native/report/checker lines, plus roughly 150–250 Lean model lines for the proposed theorem groups. | Roughly 60–120 native/accounting lines: extraction mode and isolation 25–50; Base-only owner scheduling/preparation 20–40; accounting separation 15–30. |

These are design-level ranges from the named seams, excluding tests; no patch has been measured, and they are not an approved numeric stop. B's lower estimate assumes it can reuse the existing assumption encoder and Base executor. If it requires a second symbolic executor or a broad owner redesign, return the reduced diagnosis and re-price instead of forcing it into this range. A's cost includes the new machinery the original note proposed; deletions give neither alternative budget credit.

**Choose B first.** It repairs the producer/consumer mismatch by supplying ordinary missing evidence, keeps strict matching, and avoids granting a new omission authority. Its smaller review surface outweighs A's completeness advantage for the immediate unused-branch controls. Required compatibility controls include: a folded comptime-only helper safe at its actual arguments but unsafe for arbitrary arguments (no new body obligation); contradictory inactive requires (honest Base refusal); branch-only helper (empty Base SAT, no branch-conjunction contradiction); inactive unsupported assumption (named refusal, not erasure); repeat-pass state isolation; and unchanged active source-accounting/fold evidence despite additional Base rows. Enumerate every accept-to-reject or timing change before approval. If that blast radius is unacceptable, A remains a separately priced, model-first alternative; do not silently fall back to exclusions.

The detailed exclusion contract in sections 1–4 below applies **only if A is chosen**. B follows the existing complete formal-owner surface and native obligation-selection inventory, adding assumption/Base coverage without declaring any owner dropped. For B, section 3's answer is consequently simple: no dropped-owner records are needed; print each inactive owner's ordinary named `[base]` result and an explicit “vacuity-only; body not verified” explanation, retain its row in the existing SMT report, and count zero new checked proofs. A helper's display name never substitutes for structural binding. No corpus row is repinned in this note.

## 1. Which owner inventory should collection follow?

There are three distinct inventories today:

| Inventory | Producer and meaning | Appropriate use |
|---|---|---|
| HIR traversal and source-bound function instances | `RuntimeOwnerBinding` in `src/formal/obligation_from_mlir.zig` | Structural identity evidence. Bindings require source metadata; they are not by themselves proof that every live function was represented. |
| Native selected functions and explicit inactive owners | `collectRuntimeReachableFunctions`, `shouldVerifyFunctionOp`, and `preparedQueryManifestFromQueries` in `src/z3/verification.zig` | Source of the native body-selection decision, independent of query counts and solver outcomes. |
| `PreparedIdentityView.runtime_function_names` | `collectPreparedIdentity` in `src/formal/source_accounting_from_z3.zig` collects names from query rows | Query-owner evidence only. **Not** a complete reachable-function set. A selected function can have zero queries. |

The native walk starts at public functions; missing visibility is conservatively treated as an entrypoint. It follows `func.call`/`call` through nested regions. The same selection controls native annotation extraction. Its explicit `inactive_runtime_owners` rows contain a live `source_op_id`, `module_path`, and `owner_key`, rather than being inferred from absent queries. Only private functions with the required metadata receive an inactive record. Failure to obtain such a record must not mean inactive.

`src/main.zig` already passes those structural inactive rows to source accounting. `collectInactiveFoldRoots` in `src/formal/source_accounting_pipeline.zig` authenticates the live operation against the formal census, checks module/owner identity and `runtime_body` activation, rejects duplicate or foreign identities, and retains a source root if any specialization is not inactive. This is the right provenance pattern to reuse. Its current authorization is narrower: `source_accounting_from_comptime.zig` uses it only for a validated, childless, abandoned speculative-fold root. That accounting decision is **not** a general permission to erase formal rows.

The collector currently walks all functions and `addBaseQueriesForFunctionOwners` creates a standalone base for every function owning an assumption or obligation. Branches introduce `path_assume` rows, which explains why an unused branching helper triggers the mismatch while an unused straight-line helper may not. The base generator also deduplicates by function name alone. Name-only membership or deduplication cannot be the new exclusion authority.

The proposed complete census must cross-check the live traversal against its source bindings. `runtime_owner_bindings` is appended only when source owner, module, activation, and live-operation identity are available. Likewise, `function_ops` serves projected function summaries, not an unconditional all-function inventory. Neither array's length proves completeness. A candidate lacking an authentic binding is retained or refuses; it is never silently absent from the exclusion check.

### Alternative A selection contract

1. Collect the complete canonical HIR surface and its live-owner bindings. Keep every source fact, assumption, obligation, loop/function summary, runtime check, and accounting binding.
2. Obtain a fresh body-selection snapshot from the **same producer** that controls native extraction, before solving. Reuse/factor that producer; do not build another approximate call graph. The existing `lifecycleRuntimeFunctions` census demonstrates a pre-query entry point, but lifecycle authorization is not involved here. Function-filtered or otherwise partial verification cannot authorize exclusions.
3. Join by the live function operation within this compilation, then cross-check module, owner key, activation, specialization, and trait identity. The report uses deterministic identities, never pointer addresses. An unresolved, duplicate, detached, foreign, stale, or ambiguously named owner refuses as `inactive_owner_identity_mismatch` or `inactive_owner_inventory_incomplete` (proposed diagnostic names).
4. Establish the specification-dependency condition in section 2. An explicit inactive-runtime record is necessary but not sufficient.
5. Select only the standalone bases created by `addBaseQueryForOwner`. Require the original generator identity, `.report/.base`, empty assumption/obligation links, and no loop/function/certificate/lifecycle/discharge dependency. A generic query that happens to have empty links is not eligible. A referenced candidate refuses as `inactive_owner_base_has_dependency`.
6. Record each selection decision before the prepared-row overlay. Preserve allocated IDs for retained rows; an omitted base reserves its original ID in the disposition ledger. Do not renumber remaining proof targets or make their hashes depend on list compaction.
7. Keep `overlayPreparedQueryResults` and its matching obligations strict for every remaining row. A missing native row for an active owner remains a failure. No `unmatchedCleanUnsatRow`, `diagnostic_only`, annotation-purity, or result-dependent escape is introduced.

The fresh snapshot must be consumed against the same pre-optimization HIR revision as collection and native extraction. A HIR mutation invalidates it. The existing native name-based lookup is not upgraded to identity authority merely by copying its strings: duplicate symbols or inability to bind its decision to a unique live instance must refuse in this lane, pending a separately scoped owner-representation repair.

Missing selection evidence leaves bases required; it never makes their owners inactive. The `--no-verify` path gains no exclusion-based proof or authorization. Native safety, base satisfiability, accounting, totality, loops, calls, and lifecycle gates remain independent conjuncts.

## 2. A ghost helper referenced only by a specification

“Not executed at runtime” and “not needed to justify a specification” are different predicates. If `ensures helper(x)` or a loop invariant depends on `helper`, deleting its proof dependency because its body has no native rows would be an under-approximation. This is the principal negative for the design.

The current native walk does not test `ora.ghost` or exclude verification regions when following calls. Consequently, a `func.call` surviving in an ensures/invariant operand's HIR can select the helper even if the call will not exist in deployed bytecode. The premise “native skips every specification-only ghost body” is therefore not universal. The lowered call and its accounting/proof dependencies must be inspected; the source keyword alone decides nothing.

The required behavior is:

| Lowered situation | Base-query treatment |
|---|---|
| Public or transitively native-selected helper | Retain its candidate base and require the ordinary native match, even if it has no other query. |
| Runtime-inactive helper still referenced by a retained specification, summary, or proof target | Do not omit its base. If native coverage is absent, refuse explicitly as `inactive_owner_spec_dependency`; name the helper and the referencing source fact/query. Do not fabricate a native row or assume the helper's postcondition. |
| Helper call fully folded or projected into caller-owned facts | Keep and check all committed fold/call-boundary evidence and caller-owned obligations. This slice does not infer that a successful fold makes the declaration disposable. Without an authenticated dependency-elimination result, conservatively retain/refuse it as above. |
| Unused private helper, explicit inactive record, no specification dependency, standalone base only | Eligible to omit that base, with the visible disposition below. Other rows remain intact. |
| Unknown dependency edge, unresolved call, recursion/closure the inventory cannot account for, or incomplete fold provenance | Named refusal: `inactive_owner_spec_dependency_unknown`. Absence from native queries is not evidence of independence. |

The dependency check must cover source verification facts and their lowered formulas, calls/summaries, and committed comptime provenance, including transitive helper references. Merely searching HIR call names after folding is insufficient. Source accounting supplies provenance to validate, not a blanket exemption. Existing committed folds, symbolic-boundary obligations, and nested speculative ancestry keep their current rules.

Dependency roots are facts needed by selected entrypoints and retained proof targets, not every syntactic mention inside the inactive declaration itself. An unused helper's own unreferenced `requires` or branch predicate does not create a caller dependency. Those rows nevertheless remain collected; if an actual retained proof target uses them or the helper, that dependency prevents omission. This distinction is what lets the unused-requires control exercise the base-only repair without treating the requires as proved.

For a global contract invariant, Tier-1's `UnbootstrappedContractInvariant` preflight still takes precedence. This lane does not authenticate the invariant, bootstrap it, or bypass that refusal. For a loop invariant or an ensures, the surviving caller-owned proof target remains mandatory. No helper return fact is imported just because a function has the expected name or type.

If complete dependency exclusion requires new call semantics or stronger fold accounting than the existing inventories provide, stop with that reduced dependency. The bounded fallback is a named refusal, not a new assumption. This note does not promise that every ghost-containing file will accept.

## 3. Visible owner dispositions: manifest and terminal (A)

Do not delete the owner from the formal census. Record the narrower action **base query omitted**, not “function verified” or “proof discharged.” Add a compiler-owned `owner_base_disposition` ledger to the native/formal report layer, separate from Lean proof counts. Record retained candidates as well so that the original candidate inventory partitions exactly into retained and omitted rows.

Each record must bind:

- compilation/HIR inventory digest and source-module content digest;
- canonical module path, contract-qualified source `owner_key`, runtime symbol, source location, template activation, specialization bindings, and trait identity where applicable;
- deterministic live-function ordinal, original generated-base query ID and generator kind;
- disposition (`retained` or `omitted_inactive`), exact reason, and authenticated runtime-selection/specification-dependency evidence identities;
- the full candidate-owner inventory digest and original/retained/omitted counts. An absent, duplicate, or foreign disposition is a validation failure.

The local pointer is used only for the live join. It is neither persisted as custody nor accepted from an external file. A matching name in a different contract/module or a stale snapshot cannot authorize an omission. No source annotation, user-supplied JSON, receipt, or cached result can grant the status.

Proposed exact omission reason: `inactive_runtime_owner_no_spec_dependency`. Example terminal line (identity fields shown schematically):

```text
Formal base omitted (not a proof): ora-example/verification/fv_test.ora::<contract-qualified getTotalBalance owner> [base=59, instance=<ordinal>] reason=inactive_runtime_owner_no_spec_dependency
```

Print one line per omitted base and a retained/omitted summary in normal output, not only debug output; flush before every failure return. Print named dependency/identity refusals with the responsible source and owner. An output failure remains an error, not a successful silent omission.

The obligation dump currently uses schema 12. Adding these typed records and counts requires an explicit schema revision, with decoder/golden inventory and mutation tests; old readers must reject the new schema rather than silently ignore exclusions. The normal CLI currently writes the loop report rather than the complete obligation dump: implementation must also persist the disposition ledger in an always-emitted, versioned owner-selection report registered with the artifact registry. Updating only `writeJsonLines` would leave normal runs unauditable. That report is evidence, not a certificate, and must be emitted on both accepted and rejected verified runs once selection has occurred.

`tests/default-fv-corpus.json` is a different manifest. No row changes in this design task. The later implementation must make the checker bind fresh owner-selection evidence and exact per-file omission identities through a reviewed schema/data change; it must not create an expected-success category for the mismatch. An accepted file may have inactive-base dispositions, but those add zero checked proofs. Existing automatic refusals and exclusions stay in place until independently reprobed and reviewed. Gate L cannot repin `fv_test` to hide `unmatched_report_row`.

## 4. Lean manifest, totality, and R14 formalization

### Existing semantics stay unchanged for this boundary

`formal/Ora/Obligation/Manifest.lean` contains `terms`, `assumptions`, `obligations`, and `proofArtifacts`; it has no report-base-query list. `formal/Ora/ObligationTotalitySync.lean` checks decoding and denotability of the terms, assumptions, and formula/effect/resource targets. Neither currently defines runtime reachability.

For either narrow alternative, those structures and denotations do **not** change: the entire Lean semantic payload is preserved. A changes generated report-base selection; B supplies native evidence for the existing bases. This is not a license to broaden totality, remove an unsupported row, or convert it to a trivially true target. Record and test semantic-payload equality, not just equal totals.

For **A**, changing which base evidence is required changes an authorization boundary. R14 therefore requires a **new selection/coverage model first**, even though the existing Lean manifest need not gain fields. Place it beside the obligation/accounting models and reuse the real manifest and owner/source identities where available. The model must not redefine `EntrySound`, proof validity, or formula denotation. For **B**, the existing consistency semantics suffice under the conditions in the alternatives section: A's ten theorem groups are not a mandatory detour. No Lean file is added by this note, and none of the proposed theorems below is being claimed as already kernel-checked.

### Alternative A model and theorem statements for review

Model a finite, complete owner-instance census `U`, entry roots `E`, authenticated runtime call edges `C`, specification roots/edges `S`, and generated-base candidates `B`. Define required owners by closure from entry and retained specification roots, with unresolved dependencies causing refusal rather than an empty edge set. Model an independent structural native selection and a proposed omission set `D`; solver verdicts are not inputs to either selection.

An omission certificate must establish: the owner is in `U`; its exact instance is explicitly inactive under the complete native selection; it is outside the required dependency closure; the candidate is a standalone generated base; no retained proof/query references its ID; and its original identity appears exactly once in the disposition ledger. The semantic manifest is an unchanged parameter.

Required theorems (proposed names and mathematical statements):

1. **`required_owner_base_retained`**: valid selection implies every candidate base belonging to an entry-reachable or specification-required owner remains selected. A required owner with no candidate is not invented into a query; ordinary source coverage still applies.
2. **`selected_base_coverage_preserves_required_coverage`**: given the authentic completeness/binding premises, native base evidence for every retained required candidate supplies base coverage for every required candidate in the original census. This is a coverage theorem, not a proof of the program's safety or of solver soundness.
3. **`selection_preserves_semantic_manifest`**: terms, assumptions, obligations, and proof artifacts are equal before/after selection; therefore their existing denotations and totality judgments are equal. Prove against the real manifest projection, not a copied toy formula language.
4. **`selection_preserves_retained_dependencies`**: every retained query/loop/call/lifecycle/proof dependency still refers to the same original ID and payload; no omitted ID can discharge another row. Partition plus no-reference checks are premises that the implementation must validate.
5. **`selection_independent_of_solver_results`**: changing SAT/UNSAT/UNKNOWN, timing, or the number of prepared rows cannot change a selection computed from the same authenticated inventories.
6. **`query_absence_does_not_imply_inactive`**: construct an entry-reachable, query-free owner. Its absence from query-derived names does not justify an inactive disposition.
7. **`spec_reference_prevents_omission`**: construct a runtime-inactive helper referenced by an active ensures/invariant. Runtime inactivity alone does not satisfy the omission certificate; omitting it violates required coverage. Include a false helper-dependent proposition so the test cannot be satisfied merely by renaming an unused owner.
8. **`hidden_callee_breaks_inventory_completeness`**: removing an edge to a live runtime/specification callee invalidates coverage. A declared empty edge list is not its own proof of completeness.
9. **`same_name_is_not_owner_identity`**: two owners with equal symbols but different module/contract/instance identity cannot share an omission certificate. Include mixed active/inactive specializations.
10. **`missing_or_stale_inventory_cannot_exclude`** and **`omitted_base_is_not_a_proof`**: absent/foreign identity cannot produce a valid omission; removing an inactive base supplies no term, assumption, checked certificate, or proof of any retained obligation.

These are conditional theorems: Lean does not inspect live MLIR. Complete HIR traversal, specification-edge collection, the exact native selection, source-accounting provenance, and same-compilation custody are implementation obligations, not trusted booleans copied from the report. Their executable corruption tests must be reviewed with the later binding.

Before native routing changes, land the reviewed model, kernel-check it and its negatives, and audit axioms to a subset of `{propext, Quot.sound}` with no `sorry`, `native_decide`, `Classical`, or solver premise. If implementation needs to remove assumptions/obligations/summaries, change helper semantics, or alter existing Lean totality, stop and expand the model in a separately reviewed Lean-first gate. That is outside this base-only proposal.

## Reduced controls and corpus sentinels

### Recorded reduced controls

The four scratch sources are preserved under [base-owner-diagnosis](../../artifacts/gate-l-integration/base-owner-diagnosis/). These recorded runs used the frozen full Gate L candidate, whose literal-product admission lets their loop reach the owner gate. The user independently reproduced the branching case with a plain invariant on HEAD.

| Control | Recorded result | Required result under recommended B |
|---|---|---|
| `ghost_branch.ora`: unused branching `helper` | Exit 1, no hex; unmatched base 14, owner `helper`; native owner list only `count` | Native vacuity-only Base matches formal base 14 and is SAT; no helper body obligations, then pass all remaining gates. |
| `public_branch.ora`: same helper made public | Exit 0 and hex; native owners `count`, `helper` | Keep native helper coverage and its base. |
| `ghost_no_branch.ora`: unused helper without branch | Exit 0 and hex; native owner list only `count` | Remain accepted; no fabricated base or checked proof. |
| `ghost_requires_branch.ora`: unused branching helper with requires | Exit 1, no hex; unmatched base 15 | Encode its actual requires into a vacuity-only Base; SAT consistency matches base 15 without proving the body or changing runtime reachability. |

Add, during the eventual binding gate, explicit specification-only ensures and loop-invariant calls (true and false variants), a reachable query-free public function, runtime/transitive helper calls, identical symbols across contracts/modules, mixed specializations, and missing/foreign/duplicate/stale inventories. For A also test a dependency on an omitted ID and changed solver outcomes with unchanged selection; for B test the additional compatibility/accounting controls in the alternatives section. A folded specification call must retain committed accounting evidence. An unresolved specification-only dependency must still refuse. The existing C1 inactive-fold tests around `src/compiler.test.formal.zig:14755` supply identity and query-free controls, but do not already validate either proposed change.

### Four scoped corpus sentinels

These are the four loop-gated files with the inactive-helper surface relevant to this lane. Distinguish a reproduced unmatched base from a mismatch masked by an earlier fence; do not claim four demonstrated acceptance flips.

| File | Owner surface to inspect | Current Lean-only/default result and limitation |
|---|---|---|
| `ora-example/verification/fv_test.ora` | Unused branching `getTotalBalance` | `automatic_refusal`: `automatic_nonlinear_arithmetic`. Full Gate L exposes the **reproduced** unmatched base 59. After the owner lane, rerun the frozen coordinator candidate; no acceptance is claimed yet. |
| `ora-example/smt/verification/ghost_combined.ora` | The unused branching helpers are `getTotalBalance` and `getOldTotalBalance`. `deposit` calls `getAverageTransaction`; `checkHealth` reaches `getBalanceRatio` through `isBalanceHealthy`. Those two called helpers retain full native obligation coverage. | `automatic_refusal`: `automatic_term_kind_unsupported` for `countToN`. Owner repair does not supply this missing proof capability. |
| `ora-example/smt/verification/ghost_functions.ora` | Unused branching helpers plus inactive `arraySum`; `expectedSum` is also actually called from `sumToN` | `excluded`: `arraySum` has `loop_formula_unsupported` and `loop_invariant_missing`. Do not drop that loop or treat the actually used helper as inactive. Inactive-loop selection needs its own scope if still blocking. |
| `ora-example/corpus/patterns/kitchen_sink.ora` | Unused branching `netDeposits` | `capability_refusal`: `automatic_storage_timeline_requires_external_certificate`. No timeline proof is supplied by this lane. |

The existing full-run evidence is [Lean-only corpus results](../../artifacts/gate-l-lean-only/corpus/results.json): 666 rows, zero unexpected, 15 checked loops, three performance holds unrun. It records the current fences above, not a repaired-owner run.

The source scan also finds the surface outside those four: `corpus/patterns/verified_vault.ora` has unused branching `netFlow` and currently accepts without a mandatory loop gate; `apps/defi_lending_pool_fv.ora` has `availableLiquidity` but is blocked earlier by global-invariant Tier-1. Keep both as regression sentinels; explicit Lean-mode behavior of `verified_vault` is not established by its default acceptance. The four-file table is not a claim that no other latent owner mismatch can exist.

## Review/implementation ordering

This deliverable ends at the revised note. If B is approved, first measure its extraction/Base/accounting delta and agree the numeric stop; preserve existing semantics, run the targeted and compatibility controls, inventory report/digest changes, then run the full gate and corpus without repinning unexpected outcomes. No new R14 model is required for B unless it crosses the semantic boundary described above. If A is chosen instead, its reviewed selection model must land first, before its separately priced native/report/checker implementation. Only after the chosen lane closes may Gate L's frozen coordinator patch resume.

No compiler, Lean, resolver, test fixture, held file, coordinator patch, or corpus row is changed by this note. No limits move. Any proposed owner omission must be visible, authenticated, result-independent, and worth zero proofs.

## Production implementation record — Alternative B, 2026-11-11

This record supersedes the proposal-only status above. The isolated production unit starts at `092eabbc93700b37074d48b074ece2058ccb5c50` in `/private/tmp/ora-inactive-owner-production-20261111`. Nothing is staged or committed by the implementor. Gate L’s coordinator patch remains frozen; its production source is unchanged in this unit.

### Trimmed implementation and bound

The two production files total **+15/−11 lines**, against the **+120 gross** stop (no deletion credit): `src/z3/verification.zig` +6/−8 and `src/formal/source_accounting_pipeline.zig` +9/−3. The scratch empty-Base registration loop and the `base_only` exception to the zero-annotation skip are removed. Existing path annotations already populate the owner group. An annotation-free inactive helper receives no fabricated Base. The `base_only` continue after the ordinary Base and the visible `vacuity-only; body not verified` suffix remain.

This reuses annotation/state traversal while the owner’s verification-enabled flag remains false; internal body annotations can be collected, but no inactive-body safety, ensures, guard, or loop query is prepared. Existing structural inactive identities are authenticated before filtering runtime accounting activations. Additional Base evidence cannot activate an inactive body template. Native/formal matching stays strict; no Lean manifest, totality model, schema, checker, proof recipe, solver limit, or runtime operation changes.

Four behavior-named native tests replace the probe labels. There are 12 unique fixture files, all under `tests/formal/inactive_owner_probe/`: one `repeat_pass.ora`, and `ghost_branch.ora` also supplies the branch-only control (no duplicate `branch_only.ora`). The unsupported-assumption MLIR fixture lives in the same directory.

### Controls on the trimmed unit

| Control | Baseline → production | Evidence |
|---|---|---|
| `ghost_branch` | reject → accept, hex emitted | One matched helper Base, SAT, zero constraints; no helper body query. |
| `ghost_requires_branch` | reject → accept, hex emitted | One matched helper Base, SAT, two requires constraints. |
| `public_branch` | accept → accept | Query records and bytecode unchanged. |
| `ghost_no_branch` | accept → accept | No helper Base; query records and bytecode unchanged. |

The four targeted native tests pass (the command reports 81/81 including 77 shared/preflight tests); all eleven fresh CLI fixture runs have their expected outcomes. Folded `plusOne` receives only an empty SAT Base, never its unsafe-at-arbitrary-input body obligation. Contradictory inactive requires produce an UNSAT Base, blocked authority, and no hex. Unsupported inactive assumptions refuse as exact `UnsupportedOperation`. Three repeated passes preserve query hashes and inactive identities. The owner test joins the live `source_op_id`, module, owner key, and symbol against the formal census, including the annotation-free owner. Specification-only true/false controls retain acceptance/SAT rejection respectively. `active_accounting` and `committed_fold` have byte-identical accounting reports and bytecode against baseline.

### Full census and individually justified pins

The unchanged-manifest census executed all 666 rows (663 compiler runs; three performance holds unrun). It found exactly six strict evidence-pin mismatches, **zero actual compiler exit-code flips**, **zero bytecode changes**, and **15 checked loops**. The trimmed unit adds **212 SAT Base rows in 51 files**, versus the scratch probe’s 339 in 76. No existing query is removed and no non-Base query is added after the previously documented, narrowly scoped checkout-path/pointer-symbol normalization. Raw signatures are retained. Accounting graphs compare equal after cross-linking their sequential native-query references to the actual unchanged formulas; standalone accounting controls are raw-byte identical.

| Evidence row | Added inactive-owner Base owners | Pin cause |
|---|---|---|
| `ora-example/corpus/patterns/kitchen_sink.ora` | `netDeposits` | Diagnostic query IDs shift; formula, result, owner, and guard binding unchanged. |
| `ora-example/corpus/patterns/verified_vault.ora` | `netFlow` | Diagnostic query IDs shift; formula, result, owner, and guard binding unchanged. |
| `ora-example/protocols/superfluid/ora_pure_super_token.ora` | `SettledBalance.Settled.available`, `SettledBalance.Settled.critical` | Diagnostic query IDs shift; formula, result, owner, and guard binding unchanged. |
| `ora-example/refinements/patterns/fee_calculation.ora` | `calculateFee` | Diagnostic query IDs shift; formula, result, owner, and guard binding unchanged. |
| `ora-example/smt/verification/ghost_combined.ora` | `getOldTotalBalance`, `getTotalBalance`, `getVerifiedTotal` | Native-query inventory and derived accounting references/digest change; refusal, loops, gates, and emitted Lean module unchanged. |
| `ora-example/verification/fv_test.ora` | `getTotalBalance` | Native-query inventory and derived accounting references/digest change; refusal, loops, gates, and emitted Lean module unchanged. |

Only those evidence fields are re-pinned, with an individual cause sentence in top-level `review_status` naming their added owners. No category, source digest, refusal reason, loop row, open finding, or other manifest row changes. Fresh reruns use the unchanged checker’s owned collector and validators, including fresh-file provenance for automatic refusals. `fv_test` remains `automatic_nonlinear_arithmetic`; `ghost_combined` remains `automatic_term_kind_unsupported`. The two called helpers `getAverageTransaction` and `getBalanceRatio` retain their ordinary body coverage. The additional `getVerifiedTotal` Base in this inventory comes from its inactive annotated owner, not from classifying either called helper as inactive.

### Measured timing cost

`scaled_arithmetic_test.ora` remains accepted but takes **14.321s** in the production census versus **1.742s** on baseline (the accepted probe’s paired baseline runs were 1.712s and 1.772s). Its six new inactive-owner Base rows are SAT. The variable-division requires in `calculateTokenAmount`, `testScaleMismatch`, and `testScaledMultiplication` take **2116ms, 2120ms, and 2004ms**, respectively: **6.240s** of native solving. Wall time also includes additional extraction/preparation; the remainder is not attributed to solving. The other three Base solves round to 0ms. This is a real compatibility/performance cost, not a new body proof, and no limit is increased. Every corpus wall-time and native-query timing delta is retained in the inventory, including small uncontrolled run-to-run differences. The final enforcing run again accepts this file, in 13.620s.

### Acceptance commands and evidence

From the isolated unit:

```sh
zig build -Dskip-mlir=true --summary all
zig build test-compiler -Dskip-mlir=true "-Dcompiler-test-filter=inactive private functions" --summary all
python3 scripts/test-default-fv-corpus.py
zig build gate-core -Dskip-mlir=true --summary all
python3 scripts/check-default-fv-corpus.py --compiler ./zig-out/bin/ora --output /Users/logic/Ora/Ora/artifacts/inactive-owner-production/corpus-final
```

Acceptance complete: **gate-core exits 0**, with **220/220 steps succeeded** and **2948/2948 reported tests passed**, including formal-sync, the **1316-declaration whole-tree axiom audit**, ORA-MLIR, SIR-MLIR, and SIR-text checks. The compiler suite is **1836/1836**, up from 1832 with the four new behavior tests. The unchanged 11-test preflight lane is cached after passing in the targeted run; this explains the headline 2955 → 2948 count without removing a test (`gate-count-comparison.json`). The manifest harness passes **35/35**. The final enforcing corpus exits **0**: **666 rows, zero unexpected, 529 accepted, 30 excluded, 2 automatic refusals, 5 capability refusals, 47 invalid, 43 unsafe, 7 verification negatives, 15 checked loops, and 3 performance holds unrun**. Every category is unchanged; only the six documented evidence rows and their review-status causes differ.

Evidence is under `artifacts/inactive-owner-production/`: raw build/control/gate/corpus logs, `control-comparison.json`, `corpus-pin-triage.json`, `corpus-comparison.json`, the full timing CSV, and the fresh pin-collection directories. `commit-files.txt` names the isolated unit. The initial build failed only because the new worktree lacked its MLIR-header dependency link; after restoring that link, `build-linked.log` records exit 0. No source change was needed for that setup failure.

Proposed subject-only commit: **Check assumption consistency for inactive private functions**. The frozen coordinator patch and held main-worktree sources are outside this unit.
