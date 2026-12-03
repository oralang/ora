import Ora.Storage.LifecycleEntry
import Ora.Storage.Address

/- E2a isolated model. No production module is replaced. The capture is an
   explicit runtime premise; a digest, a source spelling, and a chosen witness
   cannot authenticate it. The existing timeline executor is reused. -/
namespace Ora.CallerIdentityModel
open Ora.Obligation Ora.Loop Ora.StorageLifecycle

structure InvocationKey where
  moduleDigest : String
  functionId : Nat
  serial : Nat
  deriving DecidableEq

structure Capture where
  key : InvocationKey
  caller : BitVec 160

/-- Ora's execution environment excludes zero, matching the native
    `msg.sender != ZERO_ADDRESS` premise and the local EVM harness. -/
def Capture.WellFormed (capture : Capture) : Prop := capture.caller ≠ 0

/-- Context is a separate namespace; it is never a FreeVarId or parameter. -/
structure ContextEnv where
  ordinary : Env
  invocation : Option Capture

def ContextEnv.WellFormed (env : ContextEnv) : Prop :=
  ∀ capture, env.invocation = some capture → capture.WellFormed

def callerValue? (expected : InvocationKey) (env : ContextEnv) : Option Value := do
  let captured ← env.invocation
  if captured.key = expected then some (Ora.Storage.addressValue captured.caller) else none

def capturedEnv (captured : Capture) : ContextEnv :=
  { ordinary := Env.empty, invocation := some captured }

def setSource (env : ContextEnv) (id : FreeVarId) (value : Value) : ContextEnv :=
  { env with ordinary := env.ordinary.setFree id value }

def bindReads (env : ContextEnv) (reads : List StorageReadBinding) : ContextEnv :=
  { env with ordinary := bindStorageReads env.ordinary reads }

def storeViews (env : ContextEnv) (context : StorageFormulaContext)
    (state : StorageActionState) : ContextEnv :=
  { env with ordinary := context.withStoreViews env.ordinary state }

theorem captured_caller_exact (captured : Capture) :
    callerValue? captured.key (capturedEnv captured) =
      some (Ora.Storage.addressValue captured.caller) := by
  simp [callerValue?, capturedEnv]

theorem absent_context_refuses (expected : InvocationKey) (ordinary : Env) :
    callerValue? expected {ordinary, invocation := none} = none := rfl

theorem stale_invocation_refuses (captured : Capture) (expected : InvocationKey)
    (different : captured.key ≠ expected) :
    callerValue? expected (capturedEnv captured) = none := by
  simp [callerValue?, capturedEnv, different]

theorem foreign_function_refuses (captured : Capture) (expected : InvocationKey)
    (different : captured.key.functionId ≠ expected.functionId) :
    callerValue? expected (capturedEnv captured) = none := by
  apply stale_invocation_refuses
  intro equal
  exact different (congrArg InvocationKey.functionId equal)

theorem foreign_module_refuses (captured : Capture) (expected : InvocationKey)
    (different : captured.key.moduleDigest ≠ expected.moduleDigest) :
    callerValue? expected (capturedEnv captured) = none := by
  apply stale_invocation_refuses
  intro equal
  exact different (congrArg InvocationKey.moduleDigest equal)

theorem source_binding_cannot_spoof_caller (expected : InvocationKey)
    (env : ContextEnv) (id : FreeVarId) (value : Value) :
    callerValue? expected (setSource env id value) = callerValue? expected env := rfl

theorem reads_cannot_change_caller (expected : InvocationKey)
    (env : ContextEnv) (reads : List StorageReadBinding) :
    callerValue? expected (bindReads env reads) = callerValue? expected env := rfl

theorem storage_views_cannot_change_caller (expected : InvocationKey)
    (env : ContextEnv) (context : StorageFormulaContext) (state : StorageActionState) :
    callerValue? expected (storeViews env context state) = callerValue? expected env := rfl

theorem caller_exact_address_sort (captured : Capture) :
    storageValueMatchesTy (Ora.Storage.addressValue captured.caller)
      (.compilerTypeId 14) = true := Ora.Storage.addressValueTyped _

theorem caller_identity_cannot_change_within_invocation
    (captured : Capture) (first second : Value)
    (a : callerValue? captured.key (capturedEnv captured) = some first)
    (b : callerValue? captured.key (capturedEnv captured) = some second) : first = second := by
  exact Option.some.inj (a.symm.trans b)

theorem different_callers_are_not_interchangeable (left right : Capture)
    (different : left.caller ≠ right.caller) :
    callerValue? left.key (capturedEnv left) ≠
      callerValue? right.key (capturedEnv right) := by
  rw [captured_caller_exact, captured_caller_exact]
  intro equal
  exact different ((Ora.Storage.addressValueInjective _ _).mp (Option.some.inj equal))

theorem captured_environment_well_formed (capture : Capture) :
    (capturedEnv capture).WellFormed ↔ capture.WellFormed := by
  simp [ContextEnv.WellFormed, capturedEnv]

theorem zero_caller_environment_invalid (key : InvocationKey) :
    ¬ (capturedEnv {key, caller := 0}).WellFormed := by
  simp [captured_environment_well_formed, Capture.WellFormed]

theorem caller_nonzero_of_well_formed (env : ContextEnv) (capture : Capture)
    (valid : env.WellFormed) (live : env.invocation = some capture) :
    capture.caller ≠ 0 := valid capture live

theorem source_binding_preserves_well_formed (env : ContextEnv)
    (id : FreeVarId) (value : Value) (valid : env.WellFormed) :
    (setSource env id value).WellFormed := valid

theorem reads_preserve_well_formed (env : ContextEnv)
    (reads : List StorageReadBinding) (valid : env.WellFormed) :
    (bindReads env reads).WellFormed := valid

theorem storage_views_preserve_well_formed (env : ContextEnv)
    (context : StorageFormulaContext) (state : StorageActionState)
    (valid : env.WellFormed) : (storeViews env context state).WellFormed := valid

theorem per_event_fresh_caller_is_unsound :
    (∃ caller : BitVec 160, caller ≠ 0 ∧ caller = 1) ∧
    (∃ caller : BitVec 160, caller ≠ 0 ∧ caller = 2) ∧
    ¬ (∃ caller : BitVec 160, caller = 1 ∧ caller = 2) := by
  refine ⟨⟨1, by decide, rfl⟩, ⟨2, by decide, rfl⟩, ?_⟩
  rintro ⟨caller, one, two⟩
  have different : (1 : BitVec 160) ≠ 2 := by decide
  exact different (one.symm.trans two)

theorem distinct_invocations_may_share_caller (key : InvocationKey) (word : BitVec 160) :
    callerValue? key (capturedEnv {key, caller := word}) =
      callerValue? {key with serial := key.serial + 1}
        (capturedEnv {key := {key with serial := key.serial + 1}, caller := word}) := by
  simp [callerValue?, capturedEnv]

theorem boolean_is_not_address :
    storageValueMatchesTy (.bool true) (.compilerTypeId 14) = false := rfl

theorem wide_word_is_not_address (word : BitVec 256) :
    storageValueMatchesTy (.integer {shape := .unsigned .w256, bits := word})
      (.compilerTypeId 14) = false := rfl

/-- A family closes over ONE captured invocation for its entry predicate and
    every event, reusing TimelineExec. New invocations may choose any nonzero caller. -/
structure Family (F L V C : Type) where
  semantics : Capture → TimelineSemantics F L V C
  events : List (EventOf F L V C)
  entry : Capture → StorageActionState → Prop

def Family.step (family : Family F L V C) : Transition := fun before after =>
  ∃ capture state count result, capture.WellFormed ∧ family.entry capture state ∧
    state.loop.storage = before ∧
    TimelineExec (family.semantics capture) (family.events.take count) state result ∧
    result.state.loop.storage = after

def Family.Checked (family : Family F L V C) (claims : List Claim) : Prop :=
  ∀ capture state, capture.WellFormed → family.entry capture state → Invariant claims state.loop.storage →
    PrefixesHold claims (family.semantics capture) family.events state

theorem every_caller_every_prefix (family : Family F L V C)
    (checked : family.Checked claims) (valid : Invariant claims before)
    (executed : family.step before after) : Invariant claims after := by
  obtain ⟨capture, state, count, result, wellFormed, entry, start, trace, finish⟩ := executed
  rw [← finish]
  exact checked capture state wellFormed entry (start.symm ▸ valid) count result trace

theorem complete_caller_coverage (family : Family F L V C) (actual : Transition)
    (authenticated : ∀ before after, actual before after →
      ∃ capture state count result, capture.WellFormed ∧ family.entry capture state ∧
        state.loop.storage = before ∧
        TimelineExec (family.semantics capture) (family.events.take count) state result ∧
        result.state.loop.storage = after) : Covers actual [family.step] := by
  intro before after executed
  exact ⟨family.step, by simp, authenticated before after executed⟩

theorem caller_family_certificate (families : List (Family F L V C))
    (witness : ∃ store, initial store)
    (bootstrap : ∀ store, initial store → Invariant claims store)
    (checked : ∀ family ∈ families, family.Checked claims) :
    Certificate claims initial (families.map Family.step) := by
  refine ⟨witness, bootstrap, ?_⟩
  intro step member before after valid executed
  obtain ⟨family, inFamilies, same⟩ := List.mem_map.mp member
  subst step
  exact every_caller_every_prefix family (checked family inFamilies) valid executed

/-- Existential witness success cannot restrict the universal caller domain. -/
theorem one_witness_does_not_cover_callers :
    (∃ caller : BitVec 160, caller ≠ 0 ∧ caller = 1) ∧
      ¬ (∀ caller : BitVec 160, caller ≠ 0 → caller = 1) := by
  constructor
  · exact ⟨1, by decide, rfl⟩
  · intro all
    have impossible := all 2 (by decide)
    have different : (2 : BitVec 160) ≠ 1 := by decide
    exact different impossible

theorem matching_caller_values_do_not_authenticate_identity (key : InvocationKey) :
    callerValue? key (capturedEnv {key := {key with serial := key.serial + 1}, caller := 1}) = none := by
  apply stale_invocation_refuses
  intro equal
  have bad := congrArg InvocationKey.serial equal
  exact Nat.succ_ne_self key.serial bad

/-- Only a checked capture supplies the interpreter's invocation namespace. -/
def ContextEnv.toEnv (expected : InvocationKey) (env : ContextEnv) : Env :=
  { env.ordinary with invocationCaller := do
      let capture ← env.invocation
      if capture.key = expected then some (expected.functionId, capture.caller) else none }

theorem interpreter_caller_agrees (expected : InvocationKey) (env : ContextEnv)
    (positive : expected.functionId > 0) :
    (env.toEnv expected).callerValue? expected.functionId (.compilerTypeId 14) =
      callerValue? expected env := by
  cases h : env.invocation with
  | none => simp [ContextEnv.toEnv, callerValue?, Env.callerValue?, h]
  | some capture =>
      by_cases equal : capture.key = expected <;>
        simp [ContextEnv.toEnv, callerValue?, Env.callerValue?, h, positive, equal,
          Ora.Storage.addressValue]
      rfl

end Ora.CallerIdentityModel
