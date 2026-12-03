//===----------------------------------------------------------------------===//
//
// MLIR to SMT Encoder
//
//===----------------------------------------------------------------------===//
//
// Converts MLIR operations and types to Z3 SMT expressions.
// This is the core of the formal verification system.
//
//===----------------------------------------------------------------------===//

const std = @import("std");
const z3 = @import("c.zig");
const mlir = @import("mlir_c_api").c;
const Context = @import("context.zig").Context;
const mlir_helpers = @import("mlir_helpers.zig");
const state_symbols = @import("state_symbols.zig");

const finite_scf_for_unroll_limit: usize = 8;
const finite_scf_while_unroll_limit: usize = 64;

/// MLIR to SMT encoder
pub const Encoder = struct {
    pub const default_max_summary_inline_depth: u32 = 8;

    pub const PendingObligationSourceKind = enum(u8) {
        local,
        imported_callee_obligation,
        imported_callee_ensures,
        callee_precondition,
    };

    pub const PendingConstraintSourceKind = enum(u8) {
        generic,
        assume,
        path_assume,
        binding,
        two_state_linkage,
        env_assume,
        frame,
    };

    /// Typed soundness-loss report entries. Keep the cap marker last; insert new
    /// specific losses before it so truncation remains visually distinct.
    pub const SoundnessLoss = enum {
        user_disabled_state_verification,
        user_disabled_call_verification,
        missing_type_metadata,
        missing_product_metadata,
        missing_control_flow_summary,
        unsupported_operation,
        unsupported_error_encoding,
        unsupported_sort_coercion,
        unresolved_callee,
        inexact_call_summary,
        inexact_state_summary,
        internal_encoding_failure,
        soundness_loss_cap_exceeded,
    };

    pub const PrecisionNoteKind = enum(u8) {
        path_precise_modifies_fallback_unavailable,
        precision_note_cap_exceeded,
    };

    pub const PrecisionNoteEvent = struct {
        kind: PrecisionNoteKind,
        function_name: ?[]const u8 = null,
        callee: ?[]const u8 = null,
        storage_root: ?[]const u8 = null,
        declared_path: ?[]const u8 = null,
        location: ?[]const u8 = null,
    };

    // SENTINEL: check-verifier-introspection extracts soundness-loss labels from this function.
    pub fn soundnessLossLabel(loss: SoundnessLoss) []const u8 {
        return switch (loss) {
            .user_disabled_state_verification => "user_disabled_state_verification",
            .user_disabled_call_verification => "user_disabled_call_verification",
            .missing_type_metadata => "missing_type_metadata",
            .missing_product_metadata => "missing_product_metadata",
            .missing_control_flow_summary => "missing_control_flow_summary",
            .unsupported_operation => "unsupported_operation",
            .unsupported_error_encoding => "unsupported_error_encoding",
            .unsupported_sort_coercion => "unsupported_sort_coercion",
            .unresolved_callee => "unresolved_callee",
            .inexact_call_summary => "inexact_call_summary",
            .inexact_state_summary => "inexact_state_summary",
            .internal_encoding_failure => "internal_encoding_failure",
            .soundness_loss_cap_exceeded => "soundness_loss_cap_exceeded",
        };
    }

    pub fn precisionNoteLabel(note: PrecisionNoteKind) []const u8 {
        return switch (note) {
            .path_precise_modifies_fallback_unavailable => "path_precise_modifies_fallback_unavailable",
            .precision_note_cap_exceeded => "precision_note_cap_exceeded",
        };
    }

    pub const PendingConstraint = struct {
        ast: z3.Z3_ast,
        source_kind: PendingConstraintSourceKind = .generic,
        detail: ?[]const u8 = null,
    };

    pub const BranchMergeConstraintScope = struct {
        start_index: usize,
        records: []PendingConstraint,
    };

    pub const PendingObligation = struct {
        ast: z3.Z3_ast,
        imported_callee_name: ?[]const u8 = null,
        imported_source_fact_id: ?u32 = null,
        source_kind: PendingObligationSourceKind = .local,
    };

    const SwitchCaseMetadata = struct {
        case_kinds: []i64,
        case_values: []i64,
        range_starts: []i64,
        range_ends: []i64,
        default_case_index: ?i64,

        fn deinit(self: *SwitchCaseMetadata, allocator: std.mem.Allocator) void {
            allocator.free(self.case_kinds);
            allocator.free(self.case_values);
            allocator.free(self.range_starts);
            allocator.free(self.range_ends);
        }
    };

    pub const CallSlotState = struct {
        name: []const u8,
        pre: z3.Z3_ast,
        sort: z3.Z3_sort,
        is_write: bool,
        post: ?z3.Z3_ast = null,
    };

    pub const CertifiedCallEvidence = struct { source_op_id: usize, function_id: u32, digest: [32]u8 };
    pub const CertifiedCallRelation = struct { ready: z3.Z3_ast, joint: z3.Z3_ast, evidence: CertifiedCallEvidence };
    pub const CertifiedCallProvider = struct {
        data: *anyopaque,
        function_ops: []const usize,
        instantiate: *const fn (*anyopaque, *Encoder, mlir.MlirOperation, usize, []const z3.Z3_ast, []CallSlotState, []?z3.Z3_ast) anyerror!CertifiedCallRelation,
    };

    pub fn certifiedCallee(self: *Encoder, op: mlir.MlirOperation) EncodeError!?usize {
        const provider = self.certified_calls orelse return null;
        const callee = try self.getOpaqueCalleeKey(op);
        defer self.allocator.free(callee);
        const function = self.function_ops.get(callee) orelse return null;
        for (provider.function_ops, 0..) |id, index| if (id == @intFromPtr(function.ptr)) return index;
        return null;
    }

    pub fn certifiedOutcome(self: *Encoder, op: mlir.MlirOperation, error_id: ?u32, values: []const z3.Z3_ast) !?z3.Z3_ast {
        if (mlir.oraOperationGetNumResults(op) == 0) return if (error_id == null and values.len == 0) null else error.UnsupportedOperation;
        const ty = mlir.oraValueGetType(mlir.oraOperationGetResult(op, 0));
        const success = mlir.oraErrorUnionTypeGetSuccessType(ty);
        if (mlir.oraTypeIsNull(success)) {
            if (error_id != null or values.len != 1 or !z3.Z3_is_eq_sort(self.context.ctx, z3.Z3_get_sort(self.context.ctx, values[0]), try self.encodeMLIRType(ty))) return error.UnsupportedOperation;
            return values[0];
        }
        const union_sort = try self.getErrorUnionSort(ty, success);
        if (error_id) |id| {
            for (union_sort.error_variants) |variant| {
                const name = errorVariantSymbolName(variant) orelse return error.UnsupportedOperation;
                if (self.lookupErrorDeclId(op, name) != id) continue;
                const payload = if (try self.getProductSort(variant.payload_type)) |product| blk: {
                    if (values.len != z3.Z3_get_arity(self.context.ctx, product.ctor)) return error.UnsupportedOperation;
                    for (values, 0..) |value, index| if (!z3.Z3_is_eq_sort(self.context.ctx, z3.Z3_get_sort(self.context.ctx, value), z3.Z3_get_domain(self.context.ctx, product.ctor, @intCast(index)))) return error.UnsupportedOperation;
                    break :blk z3.Z3_mk_app(self.context.ctx, product.ctor, @intCast(values.len), values.ptr);
                } else if (values.len == 0 and try self.errorPayloadFieldCount(variant.payload_type) == 0)
                    try self.encodeUnsignedToSort(id, variant.payload_sort)
                else
                    return error.UnsupportedOperation;
                return z3.Z3_mk_app(self.context.ctx, variant.ctor, 1, &[_]z3.Z3_ast{payload});
            }
        } else {
            const payload = if (values.len == 1) values[0] else if (values.len == 0 and mlir.oraTypeIsANone(success)) try self.encodeUnsignedToSort(0, union_sort.ok_sort) else return error.UnsupportedOperation;
            if (!z3.Z3_is_eq_sort(self.context.ctx, z3.Z3_get_sort(self.context.ctx, payload), union_sort.ok_sort)) return error.UnsupportedOperation;
            return z3.Z3_mk_app(self.context.ctx, union_sort.ok_ctor, 1, &[_]z3.Z3_ast{payload});
        }
        return error.UnsupportedOperation;
    }

    const EffectPathSegments = struct {
        root: []const u8,
        keys: []const []const u8,

        fn deinit(self: EffectPathSegments, allocator: std.mem.Allocator) void {
            allocator.free(self.keys);
        }
    };

    const ActiveLockFrame = struct {
        path: []u8,
        // Unowned encoder-context values. The frame owns only `path`; the AST
        // and MLIR type remain valid for the encoder/Z3 context lifetime.
        key_ast: ?z3.Z3_ast = null,
        key_type: ?mlir.MlirType = null,
    };

    const ComputedStorageModelKind = enum {
        derived,
        parameter,
    };

    const ComputedStorageSlotModel = struct {
        slot: z3.Z3_ast,
        kind: ComputedStorageModelKind,
        namespace_hash: u256,
        keys: []z3.Z3_ast,
    };
    const computed_storage_effect_root = "$computed_storage";
    const max_computed_storage_erase_smt_words = 1024;

    const TensorDimKey = struct {
        source_identity: u64,
        dim_identity: u256,
        dim_is_constant: bool,
        is_old: bool,
    };

    const QuantifiedBinding = struct {
        name: []u8,
        ast: z3.Z3_ast,
    };

    const TrackedStorageRangeState = struct {
        slot: ?z3.Z3_ast = null,
        len: ?z3.Z3_ast = null,
    };

    pub const TrackedMemrefState = struct {
        value: z3.Z3_ast,
        initialized: z3.Z3_ast,
        storage_range: ?TrackedStorageRangeState = null,
    };

    const ProductField = struct {
        name: []u8,
        sort: z3.Z3_sort,
        projection: z3.Z3_func_decl,
    };

    const ProductSort = struct {
        sort: z3.Z3_sort,
        ctor: z3.Z3_func_decl,
        fields: []ProductField,

        fn deinit(self: *ProductSort, allocator: std.mem.Allocator) void {
            for (self.fields) |field| allocator.free(field.name);
            allocator.free(self.fields);
        }

        fn findField(self: *const ProductSort, field_name: []const u8) ?ProductField {
            for (self.fields) |field| {
                if (std.mem.eql(u8, field.name, field_name)) return field;
            }
            return null;
        }

        fn fieldAt(self: *const ProductSort, index: usize) ?ProductField {
            if (index >= self.fields.len) return null;
            return self.fields[index];
        }
    };

    const EnumVariant = struct {
        name: []u8,
        ctor: z3.Z3_func_decl,
        tester: z3.Z3_func_decl,
    };

    const EnumSort = struct {
        sort: z3.Z3_sort,
        variants: []EnumVariant,

        fn deinit(self: *EnumSort, allocator: std.mem.Allocator) void {
            for (self.variants) |variant| allocator.free(variant.name);
            allocator.free(self.variants);
        }

        fn findVariant(self: EnumSort, name: []const u8) ?EnumVariant {
            for (self.variants) |variant| {
                if (std.mem.eql(u8, variant.name, name)) return variant;
            }
            return null;
        }
    };

    const AdtVariant = struct {
        name: []u8,
        ctor: z3.Z3_func_decl,
        tester: z3.Z3_func_decl,
        projection: z3.Z3_func_decl,
        payload_sort: z3.Z3_sort,
        payload_type: mlir.MlirType,
        payload_is_unit: bool,
    };

    const AdtSort = struct {
        sort: z3.Z3_sort,
        variants: []AdtVariant,

        fn deinit(self: *AdtSort, allocator: std.mem.Allocator) void {
            for (self.variants) |variant| allocator.free(variant.name);
            allocator.free(self.variants);
        }

        fn findVariant(self: AdtSort, name: []const u8) ?AdtVariant {
            for (self.variants) |variant| {
                if (std.mem.eql(u8, variant.name, name)) return variant;
            }
            return null;
        }
    };

    certified_calls: ?CertifiedCallProvider = null,
    certified_invocation: u32 = 0,
    certified_evidence: std.ArrayList(CertifiedCallEvidence) = .empty,
    obligation_prefix: ?z3.Z3_ast = null,
    context: *Context,
    allocator: std.mem.Allocator,
    verify_calls: bool,
    verify_state: bool,
    max_summary_inline_depth: u32,
    summary_only_imported_calls: bool,
    separate_function_body_verification: bool,
    debug_assert_simplify: bool,

    /// Map from MLIR value to Z3 AST (for caching encoded values)
    value_map: std.HashMap(u64, z3.Z3_ast, std.hash_map.AutoContext(u64), std.hash_map.default_max_load_percentage),
    /// Cache for old() encodings of MLIR values (separate from current-state encodings).
    value_map_old: std.HashMap(u64, z3.Z3_ast, std.hash_map.AutoContext(u64), std.hash_map.default_max_load_percentage),
    /// Explicit MLIR value bindings (used for call summary argument substitution).
    value_bindings: std.HashMap(u64, z3.Z3_ast, std.hash_map.AutoContext(u64), std.hash_map.default_max_load_percentage),
    /// Deterministic display ordinals for otherwise unnamed MLIR values.
    value_symbol_ids: std.AutoHashMap(u64, u64),
    /// Deterministic display ordinals for operations that own symbolic state.
    operation_symbol_ids: std.AutoHashMap(u64, u64),
    next_value_symbol_id: u64,
    next_operation_symbol_id: u64,
    /// Map from global storage name to Z3 AST (for consistent storage symbols)
    global_map: std.StringHashMap(z3.Z3_ast),
    /// Map from global storage name to Z3 AST (for old() storage symbols)
    global_old_map: std.StringHashMap(z3.Z3_ast),
    /// Snapshot of global storage symbols at function entry.
    global_entry_map: std.StringHashMap(z3.Z3_ast),
    /// Global storage roots actually written by this encoder instance.
    written_global_slots: std.StringHashMap(void),
    /// Runtime lock frames currently known to be held on all active paths.
    active_lock_frames: std.ArrayList(ActiveLockFrame),
    /// Map from environment symbol name (e.g. msg.sender) to Z3 AST.
    env_map: std.StringHashMap(z3.Z3_ast),
    /// Scalar memref local state threaded during verification extraction.
    memref_map: std.AutoHashMap(u64, TrackedMemrefState),
    /// Scalar memref local state for old() mode.
    memref_old_map: std.AutoHashMap(u64, TrackedMemrefState),
    /// Stable symbolic dimensions for tensor.dim/memref.dim on dynamic shapes.
    tensor_dim_map: std.AutoHashMap(TensorDimKey, z3.Z3_ast),
    /// Logical computed-storage slot metadata keyed by encoded StorageSlot AST.
    computed_storage_slot_models: std.AutoHashMap(u64, ComputedStorageSlotModel),
    /// Non-owning index from original/simplified Z3 AST ids to slot model ids.
    computed_storage_slot_model_index: std.AutoHashMap(u64, u64),
    /// Logical computed-storage slot metadata keyed by MLIR StorageSlot value.
    computed_storage_value_models: std.AutoHashMap(u64, ComputedStorageSlotModel),
    /// Map from function symbol name to MLIR function operation.
    function_ops: std.StringHashMap(mlir.MlirOperation),
    /// Map from struct symbol name to comma-separated field names in declaration order.
    struct_field_names_csv: std.StringHashMap([]u8),
    /// Map from struct symbol name to its declaration op for field type lookup.
    struct_decl_ops: std.StringHashMap(mlir.MlirOperation),
    /// Map from enum symbol name to its declaration op for variant lookup.
    enum_decl_ops: std.StringHashMap(mlir.MlirOperation),
    /// Calls already materialized for current-state summary (avoid double state transitions).
    materialized_calls: std.AutoHashMap(u64, void),
    /// Active summary inlining stack for recursion guard.
    inline_function_stack: std.ArrayList([]u8),
    /// Keep Z3 symbol names alive for the life of the encoder.
    string_storage: std.ArrayList([]u8),
    /// Pending constraints emitted during encoding (e.g., error.unwrap validity).
    pending_constraints: std.ArrayList(PendingConstraint),
    /// Constraints drained for branch-local assumptions that must survive the
    /// branch merge. Scoped by start index so nested branch walks restore only
    /// their own condition constraints.
    branch_merge_constraints: std.ArrayList(PendingConstraint),
    /// Pending safety obligations emitted during encoding (e.g., div-by-zero, overflow).
    pending_obligations: std.ArrayList(PendingObligation),
    /// Set once encoding drops or skips any verification-relevant information.
    encoding_degraded: bool,
    /// Human-readable reason for the first degradation encountered.
    encoding_degraded_reason: ?[]const u8,
    /// Bounded list of degradation reasons in encounter order.
    encoding_degraded_reasons: std.ArrayList([]const u8),
    /// Bounded list of structured soundness-loss kinds in encounter order.
    encoding_soundness_losses: std.ArrayList(SoundnessLoss),
    /// Bounded list of precision notes that do not taint soundness.
    encoding_precision_notes: std.ArrayList(PrecisionNoteKind),
    /// Bounded precision-note provenance for attributing notes to report findings.
    encoding_precision_note_events: std.ArrayList(PrecisionNoteEvent),
    /// Cache of error_union tuple sorts by MLIR type pointer.
    error_union_sorts: std.StringHashMap(ErrorUnionSort),
    /// Cache of product tuple sorts for tuples and structs.
    product_sorts: std.StringHashMap(ProductSort),
    /// Cache of tag-only enum datatype sorts.
    enum_sorts: std.StringHashMap(EnumSort),
    /// Cache of payload-carrying ADT datatype sorts.
    adt_sorts: std.StringHashMap(AdtSort),
    /// Stack of active quantified variable bindings (innermost binding last).
    quantified_bindings: std.ArrayList(QuantifiedBinding),
    /// Active branch assumptions used during pure-return extraction.
    return_path_assumptions: std.ArrayList(z3.Z3_ast),
    /// Monotonic suffix for the emergency fallback if Z3_mk_fresh_const fails.
    degraded_coercion_fallback_id: u64,

    pub fn init(context: *Context, allocator: std.mem.Allocator) Encoder {
        return .{
            .context = context,
            .allocator = allocator,
            .verify_calls = true,
            .verify_state = true,
            .max_summary_inline_depth = default_max_summary_inline_depth,
            .summary_only_imported_calls = true,
            .separate_function_body_verification = true,
            .debug_assert_simplify = false,
            .value_map = std.HashMap(u64, z3.Z3_ast, std.hash_map.AutoContext(u64), std.hash_map.default_max_load_percentage).init(allocator),
            .value_map_old = std.HashMap(u64, z3.Z3_ast, std.hash_map.AutoContext(u64), std.hash_map.default_max_load_percentage).init(allocator),
            .value_bindings = std.HashMap(u64, z3.Z3_ast, std.hash_map.AutoContext(u64), std.hash_map.default_max_load_percentage).init(allocator),
            .value_symbol_ids = std.AutoHashMap(u64, u64).init(allocator),
            .operation_symbol_ids = std.AutoHashMap(u64, u64).init(allocator),
            .next_value_symbol_id = 0,
            .next_operation_symbol_id = 0,
            .global_map = std.StringHashMap(z3.Z3_ast).init(allocator),
            .global_old_map = std.StringHashMap(z3.Z3_ast).init(allocator),
            .global_entry_map = std.StringHashMap(z3.Z3_ast).init(allocator),
            .written_global_slots = std.StringHashMap(void).init(allocator),
            .active_lock_frames = std.ArrayList(ActiveLockFrame).empty,
            .env_map = std.StringHashMap(z3.Z3_ast).init(allocator),
            .memref_map = std.AutoHashMap(u64, TrackedMemrefState).init(allocator),
            .memref_old_map = std.AutoHashMap(u64, TrackedMemrefState).init(allocator),
            .tensor_dim_map = std.AutoHashMap(TensorDimKey, z3.Z3_ast).init(allocator),
            .computed_storage_slot_models = std.AutoHashMap(u64, ComputedStorageSlotModel).init(allocator),
            .computed_storage_slot_model_index = std.AutoHashMap(u64, u64).init(allocator),
            .computed_storage_value_models = std.AutoHashMap(u64, ComputedStorageSlotModel).init(allocator),
            .function_ops = std.StringHashMap(mlir.MlirOperation).init(allocator),
            .struct_field_names_csv = std.StringHashMap([]u8).init(allocator),
            .struct_decl_ops = std.StringHashMap(mlir.MlirOperation).init(allocator),
            .enum_decl_ops = std.StringHashMap(mlir.MlirOperation).init(allocator),
            .materialized_calls = std.AutoHashMap(u64, void).init(allocator),
            .inline_function_stack = std.ArrayList([]u8).empty,
            .string_storage = std.ArrayList([]u8).empty,
            .pending_constraints = std.ArrayList(PendingConstraint).empty,
            .branch_merge_constraints = std.ArrayList(PendingConstraint).empty,
            .pending_obligations = std.ArrayList(PendingObligation).empty,
            .encoding_degraded = false,
            .encoding_degraded_reason = null,
            .encoding_degraded_reasons = std.ArrayList([]const u8).empty,
            .encoding_soundness_losses = std.ArrayList(SoundnessLoss).empty,
            .encoding_precision_notes = std.ArrayList(PrecisionNoteKind).empty,
            .encoding_precision_note_events = std.ArrayList(PrecisionNoteEvent).empty,
            .error_union_sorts = std.StringHashMap(ErrorUnionSort).init(allocator),
            .product_sorts = std.StringHashMap(ProductSort).init(allocator),
            .enum_sorts = std.StringHashMap(EnumSort).init(allocator),
            .adt_sorts = std.StringHashMap(AdtSort).init(allocator),
            .quantified_bindings = std.ArrayList(QuantifiedBinding).empty,
            .return_path_assumptions = std.ArrayList(z3.Z3_ast).empty,
            .degraded_coercion_fallback_id = 0,
        };
    }

    // Internal test hook for reduced-trust encoder cases. Production verifier
    // entrypoints keep call reasoning enabled.
    pub fn setVerifyCalls(self: *Encoder, enabled: bool) void {
        self.verify_calls = enabled;
    }

    // Internal test hook for reduced-trust encoder cases. Production verifier
    // entrypoints keep storage/map state reasoning enabled.
    pub fn setVerifyState(self: *Encoder, enabled: bool) void {
        self.verify_state = enabled;
    }

    // Internal recursive-encoder knob: summary encoders inherit this setting so
    // nested imported calls keep the same boundary semantics. Not user-facing.
    pub fn setSummaryOnlyImportedCalls(self: *Encoder, enabled: bool) void {
        self.summary_only_imported_calls = enabled;
    }

    pub fn setSeparateFunctionBodyVerification(self: *Encoder, enabled: bool) void {
        self.separate_function_body_verification = enabled;
    }

    pub fn setDebugAssertSimplify(self: *Encoder, enabled: bool) void {
        self.debug_assert_simplify = enabled;
    }

    pub fn clearDegradation(self: *Encoder) void {
        self.encoding_degraded = false;
        self.encoding_degraded_reason = null;
        self.encoding_degraded_reasons.clearRetainingCapacity();
        self.encoding_soundness_losses.clearRetainingCapacity();
        self.encoding_precision_notes.clearRetainingCapacity();
        self.encoding_precision_note_events.clearRetainingCapacity();
    }

    pub fn isDegraded(self: *const Encoder) bool {
        return self.encoding_degraded;
    }

    pub fn degradationReason(self: *const Encoder) ?[]const u8 {
        return self.encoding_degraded_reason;
    }

    pub fn degradationReasons(self: *const Encoder) []const []const u8 {
        return self.encoding_degraded_reasons.items;
    }

    pub fn soundnessLosses(self: *const Encoder) []const SoundnessLoss {
        return self.encoding_soundness_losses.items;
    }

    pub fn precisionNotes(self: *const Encoder) []const PrecisionNoteKind {
        return self.encoding_precision_notes.items;
    }

    pub fn precisionNoteEvents(self: *const Encoder) []const PrecisionNoteEvent {
        return self.encoding_precision_note_events.items;
    }

    /// Public wrapper used by verifier-side test hooks and other callers that need
    /// to taint the current encoder state without reaching into private internals.
    pub fn noteDegradation(self: *Encoder, reason: []const u8) void {
        self.recordDegradation(reason);
    }

    pub fn noteDegradationAtOp(self: *Encoder, op: mlir.MlirOperation, reason: []const u8) void {
        self.recordDegradation(self.formatDegradationAtOp(op, reason));
    }

    pub fn noteSoundnessLoss(self: *Encoder, loss: SoundnessLoss, detail: []const u8) void {
        self.recordSoundnessLoss(loss, detail);
    }

    pub fn noteSoundnessLossAtOp(self: *Encoder, loss: SoundnessLoss, op: mlir.MlirOperation, detail: []const u8) void {
        self.recordSoundnessLoss(loss, self.formatDegradationAtOp(op, detail));
    }

    pub fn notePrecision(self: *Encoder, note: PrecisionNoteKind) void {
        self.recordPrecisionNote(note);
    }

    pub fn getOrCreateCurrentGlobal(self: *Encoder, name: []const u8, sort: z3.Z3_sort) EncodeError!z3.Z3_ast {
        return try self.getOrCreateGlobal(name, sort);
    }

    fn recordDegradation(self: *Encoder, reason: []const u8) void {
        const degradation_reason_cap = 10;
        const persistent_reason = self.allocPersistentMessage(reason) catch reason;
        self.encoding_degraded = true;
        if (self.encoding_degraded_reason == null) {
            self.encoding_degraded_reason = persistent_reason;
        }
        if (self.encoding_degraded_reasons.items.len < degradation_reason_cap) {
            self.encoding_degraded_reasons.append(self.allocator, persistent_reason) catch {};
        }
    }

    fn recordSoundnessLoss(self: *Encoder, loss: SoundnessLoss, detail: []const u8) void {
        const degradation_reason_cap = 10;
        if (self.encoding_soundness_losses.items.len >= degradation_reason_cap) {
            // Preserve bounded report size while making truncation visible. Once
            // overflow happens, the bucket holds up to 9 specific losses plus this marker.
            self.encoding_soundness_losses.items[degradation_reason_cap - 1] = .soundness_loss_cap_exceeded;
        } else {
            self.encoding_soundness_losses.append(self.allocator, loss) catch {};
        }
        // The detail bucket has its own cap and keeps the first diagnostic
        // strings even after the typed soundness-loss bucket has overflowed.
        self.recordDegradation(detail);
    }

    fn recordPrecisionNote(self: *Encoder, note: PrecisionNoteKind) void {
        const precision_note_cap = 10;
        if (self.encoding_precision_notes.items.len >= precision_note_cap) {
            // Preserve bounded report size while making truncation visible. Once
            // overflow happens, the bucket holds up to 9 specific notes plus this marker.
            self.encoding_precision_notes.items[precision_note_cap - 1] = .precision_note_cap_exceeded;
            return;
        }
        self.encoding_precision_notes.append(self.allocator, note) catch {};
    }

    fn recordPrecisionNoteEvent(self: *Encoder, event: PrecisionNoteEvent) void {
        self.recordPrecisionNote(event.kind);

        const precision_note_cap = 10;
        if (self.encoding_precision_note_events.items.len >= precision_note_cap) {
            self.encoding_precision_note_events.items[precision_note_cap - 1] = .{
                .kind = .precision_note_cap_exceeded,
            };
            return;
        }

        self.encoding_precision_note_events.append(self.allocator, event) catch {};
    }

    fn recordPrecisionNoteForCall(
        self: *Encoder,
        note: PrecisionNoteKind,
        call_op: mlir.MlirOperation,
        callee: []const u8,
        storage_root: []const u8,
        declared_path: []const u8,
    ) void {
        const event = PrecisionNoteEvent{
            .kind = note,
            .function_name = self.getEnclosingFunctionNameForOperation(call_op) catch null,
            .callee = self.allocPersistentMessage(callee) catch null,
            .storage_root = self.allocPersistentMessage(storage_root) catch null,
            .declared_path = self.allocPersistentMessage(declared_path) catch null,
            .location = self.getOperationLocationText(call_op) catch null,
        };
        self.recordPrecisionNoteEvent(event);
    }

    fn allocPersistentMessage(self: *Encoder, message: []const u8) ![]const u8 {
        const copy = try self.allocator.dupeSentinel(u8, message, 0);
        try self.string_storage.append(self.allocator, copy[0 .. message.len + 1]);
        return copy[0..message.len];
    }

    fn getEnclosingFunctionNameForOperation(self: *Encoder, op: mlir.MlirOperation) !?[]const u8 {
        var current = op;
        var depth: usize = 0;
        while (!mlir.oraOperationIsNull(current) and depth < 64) : (depth += 1) {
            const block = mlir.mlirOperationGetBlock(current);
            if (mlir.oraBlockIsNull(block)) return null;
            const parent = mlir.mlirBlockGetParentOperation(block);
            if (mlir.oraOperationIsNull(parent)) return null;

            const name_ref = mlir.oraOperationGetName(parent);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            if (name_ref.data != null and name_ref.length > 0) {
                const op_name = name_ref.data[0..name_ref.length];
                if (std.mem.eql(u8, op_name, "func.func") or std.mem.eql(u8, op_name, "ora.func_decl")) {
                    if (self.getStringAttr(parent, "sym_name")) |name| {
                        return try self.allocPersistentMessage(name);
                    }
                    const resolved = try self.resolveCalleeName(parent);
                    defer if (resolved) |name| self.allocator.free(name);
                    return if (resolved) |name| try self.allocPersistentMessage(name) else null;
                }
            }

            current = parent;
        }
        return null;
    }

    fn getOperationLocationText(self: *Encoder, op: mlir.MlirOperation) !?[]const u8 {
        const loc = mlir.oraOperationGetLocation(op);
        if (mlir.oraLocationIsNull(loc)) return null;

        const loc_ref = mlir.oraLocationPrintToString(loc);
        defer @import("mlir_c_api").freeStringRef(loc_ref);
        if (loc_ref.data == null or loc_ref.length == 0) return null;

        const loc_text = loc_ref.data[0..loc_ref.length];
        return try self.allocPersistentMessage(loc_text);
    }

    fn formatDegradationAtOp(self: *Encoder, op: mlir.MlirOperation, reason: []const u8) []const u8 {
        const loc_text = self.getOperationLocationText(op) catch null;
        if (loc_text) |loc| {
            const owned = std.fmt.allocPrint(self.allocator, "{s} at {s}", .{ reason, loc }) catch return reason;
            defer self.allocator.free(owned);
            return self.allocPersistentMessage(owned) catch reason;
        }
        return reason;
    }

    fn recordCalleeResultDegradation(self: *Encoder, call_op: mlir.MlirOperation, callee: []const u8, reason: []const u8) void {
        const loc_text = self.getOperationLocationText(call_op) catch null;
        const full_reason = if (loc_text) |loc|
            std.fmt.allocPrint(self.allocator, "{s} for callee '{s}' at {s}", .{ reason, callee, loc })
        else
            std.fmt.allocPrint(self.allocator, "{s} for callee '{s}'", .{ reason, callee });

        if (full_reason) |owned| {
            defer self.allocator.free(owned);
            const persistent = self.allocPersistentMessage(owned) catch {
                self.recordSoundnessLoss(.inexact_call_summary, reason);
                return;
            };
            self.recordSoundnessLoss(.inexact_call_summary, persistent);
            return;
        } else |_| {}

        self.recordSoundnessLoss(.inexact_call_summary, reason);
    }

    fn astEquivalent(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) bool {
        return z3.c.Z3_is_eq_ast(self.context.ctx, lhs, rhs);
    }

    fn astSimplifiesToBool(self: *Encoder, ast: z3.Z3_ast) ?bool {
        const simplified = z3.Z3_simplify(self.context.ctx, ast);
        if (self.astEquivalent(simplified, self.boolTrue())) return true;
        if (self.astEquivalent(simplified, self.boolFalse())) return false;
        return null;
    }

    fn boolTrue(self: *Encoder) z3.Z3_ast {
        return z3.Z3_mk_true(self.context.ctx);
    }

    fn boolFalse(self: *Encoder) z3.Z3_ast {
        return z3.Z3_mk_false(self.context.ctx);
    }

    fn isBoolConst(self: *Encoder, ast: z3.Z3_ast, expected: bool) bool {
        const target = if (expected) self.boolTrue() else self.boolFalse();
        return astEquivalent(self, ast, target);
    }

    fn activeReturnPathContains(self: *Encoder, needle: z3.Z3_ast) bool {
        for (self.return_path_assumptions.items) |assume| {
            if (astEquivalent(self, assume, needle)) return true;
        }
        return false;
    }

    fn astContainsConjunct(self: *Encoder, haystack: z3.Z3_ast, needle: z3.Z3_ast) bool {
        if (astEquivalent(self, haystack, needle)) return true;
        if (z3.Z3_get_ast_kind(self.context.ctx, haystack) != z3.Z3_APP_AST) return false;
        const app = z3.Z3_to_app(self.context.ctx, haystack);
        const decl = z3.Z3_get_app_decl(self.context.ctx, app);
        if (z3.Z3_get_decl_kind(self.context.ctx, decl) != z3.Z3_OP_AND) return false;
        const num_args = z3.Z3_get_app_num_args(self.context.ctx, app);
        var idx: c_uint = 0;
        while (idx < num_args) : (idx += 1) {
            if (self.astContainsConjunct(z3.Z3_get_app_arg(self.context.ctx, app, idx), needle)) return true;
        }
        return false;
    }

    fn activeReturnPathImplies(self: *Encoder, needle: z3.Z3_ast) bool {
        for (self.return_path_assumptions.items) |assume| {
            if (self.astContainsConjunct(assume, needle)) return true;
        }
        if (self.return_path_assumptions.items.len == 0) return false;

        const solver = z3.Z3_mk_solver(self.context.ctx) orelse return false;
        z3.Z3_solver_inc_ref(self.context.ctx, solver);
        defer z3.Z3_solver_dec_ref(self.context.ctx, solver);

        for (self.return_path_assumptions.items) |assume| {
            z3.Z3_solver_assert(self.context.ctx, solver, self.coerceToBool(assume));
        }
        z3.Z3_solver_assert(self.context.ctx, solver, z3.Z3_mk_not(self.context.ctx, self.coerceToBool(needle)));
        return z3.Z3_solver_check(self.context.ctx, solver) == z3.Z3_L_FALSE;
    }

    pub fn mergeInitPredicate(self: *Encoder, condition: z3.Z3_ast, then_init: z3.Z3_ast, else_init: z3.Z3_ast) z3.Z3_ast {
        const cond = self.coerceToBool(condition);
        if (astEquivalent(self, then_init, else_init)) return then_init;
        if (self.isBoolConst(then_init, true) and self.isBoolConst(else_init, false)) return cond;
        if (self.isBoolConst(then_init, false) and self.isBoolConst(else_init, true)) {
            return z3.Z3_mk_not(self.context.ctx, cond);
        }
        return self.encodeIte(cond, then_init, else_init);
    }

    fn anyResultSlotMissing(result_exprs: []const ?z3.Z3_ast) bool {
        for (result_exprs) |expr| {
            if (expr == null) return true;
        }
        return false;
    }

    fn markGlobalSlotWritten(self: *Encoder, name: []const u8) EncodeError!void {
        if (self.written_global_slots.contains(name)) return;
        try self.written_global_slots.put(try self.allocator.dupe(u8, name), {});
    }

    fn putOwnedStringAst(
        self: *Encoder,
        map: *std.StringHashMap(z3.Z3_ast),
        name: []const u8,
        value: z3.Z3_ast,
    ) EncodeError!void {
        if (map.getPtr(name)) |existing| {
            existing.* = value;
            return;
        }
        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);
        try map.put(key, value);
    }

    fn putOwnedStringVoid(
        self: *Encoder,
        map: *std.StringHashMap(void),
        name: []const u8,
    ) EncodeError!void {
        if (map.contains(name)) return;
        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);
        try map.put(key, {});
    }

    fn deinitLockFrames(self: *Encoder, frames: []ActiveLockFrame) void {
        for (frames) |frame| self.allocator.free(frame.path);
    }

    fn clearComputedStorageSlotModels(self: *Encoder) void {
        var it = self.computed_storage_slot_models.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.value_ptr.keys);
        }
        self.computed_storage_slot_models.clearRetainingCapacity();
        self.computed_storage_slot_model_index.clearRetainingCapacity();
    }

    fn clearComputedStorageValueModels(self: *Encoder) void {
        var it = self.computed_storage_value_models.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.value_ptr.keys);
        }
        self.computed_storage_value_models.clearRetainingCapacity();
    }

    fn clearActiveLockFrames(self: *Encoder) void {
        self.deinitLockFrames(self.active_lock_frames.items);
        self.active_lock_frames.clearRetainingCapacity();
    }

    fn lockFramesMatch(self: *Encoder, lhs: ActiveLockFrame, rhs: ActiveLockFrame) bool {
        if (!std.mem.eql(u8, lhs.path, rhs.path)) return false;
        if (lhs.key_ast == null or rhs.key_ast == null) return lhs.key_ast == null and rhs.key_ast == null;
        return self.astEquivalent(lhs.key_ast.?, rhs.key_ast.?);
    }

    fn lockFrameInSlice(self: *Encoder, frames: []const ActiveLockFrame, frame: ActiveLockFrame) bool {
        for (frames) |existing| {
            if (self.lockFramesMatch(existing, frame)) return true;
        }
        return false;
    }

    fn appendLockFrameCopy(self: *Encoder, frames: *std.ArrayList(ActiveLockFrame), frame: ActiveLockFrame) EncodeError!void {
        if (self.lockFrameInSlice(frames.items, frame)) return;
        try frames.append(self.allocator, .{
            .path = try self.allocator.dupe(u8, frame.path),
            .key_ast = frame.key_ast,
            .key_type = frame.key_type,
        });
    }

    fn appendActiveLockFrame(self: *Encoder, path: []const u8, key_ast: ?z3.Z3_ast, key_type: ?mlir.MlirType) EncodeError!void {
        const candidate = ActiveLockFrame{
            .path = @constCast(path),
            .key_ast = key_ast,
            .key_type = key_type,
        };
        if (self.lockFrameInSlice(self.active_lock_frames.items, candidate)) return;
        try self.active_lock_frames.append(self.allocator, .{
            .path = try self.allocator.dupe(u8, path),
            .key_ast = key_ast,
            .key_type = key_type,
        });
    }

    fn removeActiveLockFrame(self: *Encoder, path: []const u8, key_ast: ?z3.Z3_ast) void {
        const candidate = ActiveLockFrame{
            .path = @constCast(path),
            .key_ast = key_ast,
            .key_type = null,
        };
        var i: usize = 0;
        while (i < self.active_lock_frames.items.len) {
            if (self.lockFramesMatch(self.active_lock_frames.items[i], candidate)) {
                self.allocator.free(self.active_lock_frames.items[i].path);
                _ = self.active_lock_frames.swapRemove(i);
                continue;
            }
            i += 1;
        }
    }

    fn lockFrameRoot(path: []const u8) []const u8 {
        return effectSlotPathRoot(path);
    }

    fn applyLockFrameOp(self: *Encoder, op: mlir.MlirOperation, is_lock: bool) EncodeError!void {
        const path = self.getStringAttr(op, "key") orelse return error.UnsupportedOperation;
        if (path.len == 0) return error.UnsupportedOperation;

        var key_ast: ?z3.Z3_ast = null;
        var key_type: ?mlir.MlirType = null;
        if (std.mem.indexOfScalar(u8, path, '[') != null) {
            if (mlir.oraOperationGetNumOperands(op) < 1) return error.UnsupportedOperation;
            const key_value = mlir.oraOperationGetOperand(op, 0);
            key_ast = try self.encodeValue(key_value);
            key_type = mlir.oraValueGetType(key_value);
        }

        if (is_lock) {
            try self.appendActiveLockFrame(path, key_ast, key_type);
        } else {
            self.removeActiveLockFrame(path, key_ast);
        }
    }

    fn refreshLockFramesFromSingleBlockPrefix(self: *Encoder, target_op: mlir.MlirOperation) EncodeError!void {
        const block = mlir.mlirOperationGetBlock(target_op);
        if (mlir.oraBlockIsNull(block)) return;

        var op = mlir.oraBlockGetFirstOperation(block);
        while (!mlir.oraOperationIsNull(op)) : (op = mlir.oraOperationGetNextInBlock(op)) {
            if (op.ptr == target_op.ptr) return;

            const name_ref = mlir.oraOperationGetName(op);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const op_name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, op_name, "ora.lock")) {
                try self.applyLockFrameOp(op, true);
            } else if (std.mem.eql(u8, op_name, "ora.unlock")) {
                try self.applyLockFrameOp(op, false);
            }
        }
    }

    fn refreshActiveLockFramesFromBlockPrefix(self: *Encoder, target_op: mlir.MlirOperation) EncodeError!void {
        var ancestors = std.ArrayList(mlir.MlirOperation).empty;
        defer ancestors.deinit(self.allocator);

        var cursor = target_op;
        while (!mlir.oraOperationIsNull(cursor)) {
            try ancestors.append(self.allocator, cursor);
            cursor = mlir.mlirOperationGetParentOperation(cursor);
        }

        var idx = ancestors.items.len;
        while (idx > 0) {
            idx -= 1;
            try self.refreshLockFramesFromSingleBlockPrefix(ancestors.items[idx]);
        }
    }

    fn parseTupleElementTypeTexts(self: *Encoder, tuple_type_text: []const u8) ![][]u8 {
        const trimmed = std.mem.trim(u8, tuple_type_text, " \t\n\r");
        const prefix = "!ora.tuple<";
        if (!std.mem.startsWith(u8, trimmed, prefix) or trimmed.len <= prefix.len or trimmed[trimmed.len - 1] != '>') {
            return &.{};
        }
        const body = trimmed[prefix.len .. trimmed.len - 1];
        if (body.len == 0) return &.{};

        return self.splitTopLevelTypeList(body);
    }

    fn splitTopLevelTypeList(self: *Encoder, body: []const u8) error{ OutOfMemory, UnsupportedOperation }![][]u8 {
        var elements = std.ArrayList([]u8).empty;
        errdefer {
            for (elements.items) |entry| self.allocator.free(entry);
            elements.deinit(self.allocator);
        }

        var start: usize = 0;
        var angle_depth: usize = 0;
        var square_depth: usize = 0;
        var paren_depth: usize = 0;
        var index: usize = 0;
        while (index < body.len) : (index += 1) {
            switch (body[index]) {
                '<' => angle_depth += 1,
                '>' => {
                    if (angle_depth > 0) angle_depth -= 1;
                },
                '[' => square_depth += 1,
                ']' => {
                    if (square_depth > 0) square_depth -= 1;
                },
                '(' => paren_depth += 1,
                ')' => {
                    if (paren_depth > 0) paren_depth -= 1;
                },
                ',' => {
                    if (angle_depth == 0 and square_depth == 0 and paren_depth == 0) {
                        const part = std.mem.trim(u8, body[start..index], " \t\n\r");
                        try elements.append(self.allocator, try self.allocator.dupe(u8, part));
                        start = index + 1;
                    }
                },
                else => {},
            }
        }

        const tail = std.mem.trim(u8, body[start..], " \t\n\r");
        if (tail.len > 0) {
            try elements.append(self.allocator, try self.allocator.dupe(u8, tail));
        }
        return elements.toOwnedSlice(self.allocator);
    }

    fn parseAnonymousStructFieldTexts(
        self: *Encoder,
        struct_type_text: []const u8,
    ) error{ OutOfMemory, UnsupportedOperation }!struct { names: [][]u8, types: [][]u8 } {
        const trimmed = std.mem.trim(u8, struct_type_text, " \t\n\r");
        const prefix = "!ora.struct_anon<";
        if (!std.mem.startsWith(u8, trimmed, prefix) or trimmed.len <= prefix.len or trimmed[trimmed.len - 1] != '>') {
            return .{ .names = &.{}, .types = &.{} };
        }
        const body = trimmed[prefix.len .. trimmed.len - 1];
        if (body.len == 0) return .{ .names = &.{}, .types = &.{} };

        const entries = try self.splitTopLevelTypeList(body);
        defer {
            for (entries) |entry| self.allocator.free(entry);
            self.allocator.free(entries);
        }

        var field_names = std.ArrayList([]u8).empty;
        errdefer {
            for (field_names.items) |name| self.allocator.free(name);
            field_names.deinit(self.allocator);
        }
        var field_types = std.ArrayList([]u8).empty;
        errdefer {
            for (field_types.items) |ty| self.allocator.free(ty);
            field_types.deinit(self.allocator);
        }

        for (entries) |entry| {
            const field = std.mem.trim(u8, entry, " \t\n\r");
            if (field.len < 5 or field[0] != '(' or field[field.len - 1] != ')') return error.UnsupportedOperation;
            const inner = std.mem.trim(u8, field[1 .. field.len - 1], " \t\n\r");
            if (inner.len < 4 or inner[0] != '"') return error.UnsupportedOperation;
            const name_rest = inner[1..];
            const name_end = std.mem.indexOfScalar(u8, name_rest, '"') orelse return error.UnsupportedOperation;
            const field_name = name_rest[0..name_end];
            const after_name = std.mem.trim(u8, name_rest[name_end + 1 ..], " \t\n\r");
            if (after_name.len < 2 or after_name[0] != ',') return error.UnsupportedOperation;
            const field_type = std.mem.trim(u8, after_name[1..], " \t\n\r");
            if (field_name.len == 0 or field_type.len == 0) return error.UnsupportedOperation;
            try field_names.append(self.allocator, try self.allocator.dupe(u8, field_name));
            try field_types.append(self.allocator, try self.allocator.dupe(u8, field_type));
        }

        return .{
            .names = try field_names.toOwnedSlice(self.allocator),
            .types = try field_types.toOwnedSlice(self.allocator),
        };
    }

    fn createProductSortFromPrintedFields(
        self: *Encoder,
        key: []const u8,
        field_names: []const []const u8,
        field_type_texts: []const []const u8,
    ) error{ OutOfMemory, UnsupportedOperation }!ProductSort {
        if (field_names.len == 0 or field_type_texts.len != field_names.len) return error.UnsupportedOperation;

        var field_sorts = try self.allocator.alloc(z3.Z3_sort, field_names.len);
        defer self.allocator.free(field_sorts);
        var field_symbols = try self.allocator.alloc(z3.Z3_symbol, field_names.len);
        defer self.allocator.free(field_symbols);

        for (field_type_texts, 0..) |field_type_text, index| {
            field_sorts[index] = try self.sortFromPrintedType(field_type_text);
        }
        for (field_names, 0..) |field_name, index| {
            field_symbols[index] = self.mkSymbol(field_name) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.UnsupportedOperation,
            };
        }

        const tuple_symbol = self.mkSymbol(key) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.UnsupportedOperation,
        };
        var ctor: z3.Z3_func_decl = undefined;
        const projections = try self.allocator.alloc(z3.Z3_func_decl, field_names.len);
        errdefer self.allocator.free(projections);
        const sort = z3.Z3_mk_tuple_sort(
            self.context.ctx,
            tuple_symbol,
            @intCast(field_names.len),
            field_symbols.ptr,
            field_sorts.ptr,
            &ctor,
            projections.ptr,
        );

        const fields = try self.allocator.alloc(ProductField, field_names.len);
        for (fields) |*field| {
            field.* = .{
                .name = &.{},
                .sort = undefined,
                .projection = undefined,
            };
        }
        errdefer {
            for (fields[0..field_names.len]) |field| {
                if (field.name.len != 0) self.allocator.free(field.name);
            }
            self.allocator.free(fields);
        }
        for (field_names, 0..) |field_name, index| {
            fields[index] = .{
                .name = try self.allocator.dupe(u8, field_name),
                .sort = field_sorts[index],
                .projection = projections[index],
            };
        }
        self.allocator.free(projections);

        return .{
            .sort = sort,
            .ctor = ctor,
            .fields = fields,
        };
    }

    fn getProductSortFromTypeText(self: *Encoder, type_text: []const u8) error{ OutOfMemory, UnsupportedOperation }!?ProductSort {
        const trimmed = std.mem.trim(u8, type_text, " \t\n\r");
        var key = try self.allocator.dupe(u8, trimmed);
        errdefer self.allocator.free(key);
        if (std.mem.startsWith(u8, trimmed, "!ora.struct<")) {
            const parsed_name = parseStructTypeName(trimmed) orelse return null;
            const canonical_name = self.resolveRegisteredStructName(parsed_name) orelse parsed_name;
            self.allocator.free(key);
            key = try std.fmt.allocPrint(self.allocator, "!ora.struct<\"{s}\">", .{canonical_name});
        } else if (!std.mem.startsWith(u8, trimmed, "!ora.tuple<") and !std.mem.startsWith(u8, trimmed, "!ora.struct_anon<")) {
            return null;
        }

        if (self.product_sorts.get(key)) |cached| {
            self.allocator.free(key);
            return cached;
        }

        const product = if (std.mem.startsWith(u8, key, "!ora.tuple<")) blk: {
            const field_type_texts = try self.parseTupleElementTypeTexts(key);
            defer {
                for (field_type_texts) |entry| self.allocator.free(entry);
                self.allocator.free(field_type_texts);
            }
            if (field_type_texts.len == 0) return error.UnsupportedOperation;
            const field_names = try self.allocator.alloc([]const u8, field_type_texts.len);
            defer self.allocator.free(field_names);
            for (field_type_texts, 0..) |_, index| {
                field_names[index] = try std.fmt.allocPrint(self.allocator, "{d}", .{index});
                errdefer self.allocator.free(@constCast(field_names[index]));
            }
            defer for (field_names) |field_name| self.allocator.free(@constCast(field_name));
            break :blk try self.createProductSortFromPrintedFields(key, field_names, field_type_texts);
        } else if (std.mem.startsWith(u8, key, "!ora.struct_anon<")) blk: {
            const parsed = try self.parseAnonymousStructFieldTexts(key);
            defer {
                for (parsed.names) |name| self.allocator.free(name);
                for (parsed.types) |ty| self.allocator.free(ty);
                self.allocator.free(parsed.names);
                self.allocator.free(parsed.types);
            }
            if (parsed.names.len == 0) return error.UnsupportedOperation;
            break :blk try self.createProductSortFromPrintedFields(key, parsed.names, parsed.types);
        } else blk: {
            const parsed_name = parseStructTypeName(key) orelse return error.UnsupportedOperation;
            const struct_name = self.resolveRegisteredStructName(parsed_name) orelse parsed_name;
            const struct_decl = self.struct_decl_ops.get(struct_name) orelse return error.UnsupportedOperation;
            var field_names_attr = mlir.oraOperationGetAttributeByName(struct_decl, mlir.oraStringRefCreate("ora.field_names", 15));
            var field_types_attr = mlir.oraOperationGetAttributeByName(struct_decl, mlir.oraStringRefCreate("ora.field_types", 15));
            if (mlir.oraAttributeIsNull(field_names_attr)) {
                field_names_attr = mlir.oraOperationGetAttributeByName(struct_decl, mlir.oraStringRefCreate("ora.param_names", 15));
            }
            if (mlir.oraAttributeIsNull(field_types_attr)) {
                field_types_attr = mlir.oraOperationGetAttributeByName(struct_decl, mlir.oraStringRefCreate("ora.param_types", 15));
            }
            if (mlir.oraAttributeIsNull(field_names_attr) or mlir.oraAttributeIsNull(field_types_attr)) {
                return error.UnsupportedOperation;
            }
            const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(field_names_attr));
            if (count == 0 or count != @as(usize, @intCast(mlir.oraArrayAttrGetNumElements(field_types_attr)))) {
                return error.UnsupportedOperation;
            }
            const field_names = try self.allocator.alloc([]const u8, count);
            defer self.allocator.free(field_names);
            const field_types = try self.allocator.alloc([]const u8, count);
            defer self.allocator.free(field_types);
            for (0..count) |index| {
                const field_name_attr = mlir.oraArrayAttrGetElement(field_names_attr, index);
                const field_name_ref = mlir.oraStringAttrGetValue(field_name_attr);
                if (field_name_ref.data == null or field_name_ref.length == 0) return error.UnsupportedOperation;
                field_names[index] = try self.allocator.dupe(u8, field_name_ref.data[0..field_name_ref.length]);
                errdefer self.allocator.free(@constCast(field_names[index]));

                const field_type_attr = mlir.oraArrayAttrGetElement(field_types_attr, index);
                const field_type_text = try self.printMlirAttributeOwned(field_type_attr);
                defer self.allocator.free(field_type_text);
                var field_type_slice = std.mem.trim(u8, field_type_text, " \t\n\r");
                const type_prefix = "type<";
                if (std.mem.startsWith(u8, field_type_slice, type_prefix) and field_type_slice.len > type_prefix.len and field_type_slice[field_type_slice.len - 1] == '>') {
                    field_type_slice = field_type_slice[type_prefix.len .. field_type_slice.len - 1];
                }
                field_types[index] = try self.allocator.dupe(u8, field_type_slice);
                errdefer self.allocator.free(@constCast(field_types[index]));
            }
            defer {
                for (field_names) |field_name| self.allocator.free(@constCast(field_name));
                for (field_types) |field_type| self.allocator.free(@constCast(field_type));
            }
            break :blk try self.createProductSortFromPrintedFields(key, field_names, field_types);
        };

        try self.product_sorts.put(key, product);
        return product;
    }

    fn productSortKey(self: *Encoder, ty: mlir.MlirType) !?[]u8 {
        const type_text = try self.printMlirTypeOwned(ty);
        errdefer self.allocator.free(type_text);
        const trimmed = std.mem.trim(u8, type_text, " \t\n\r");
        if (std.mem.startsWith(u8, trimmed, "!ora.tuple<") or
            std.mem.startsWith(u8, trimmed, "!ora.struct_anon<"))
        {
            return type_text;
        }
        if (std.mem.startsWith(u8, trimmed, "!ora.struct<")) {
            const parsed_name = parseStructTypeName(trimmed) orelse return type_text;
            const canonical_name = self.resolveRegisteredStructName(parsed_name) orelse parsed_name;
            const canonical_name_copy = try self.allocator.dupe(u8, canonical_name);
            defer self.allocator.free(canonical_name_copy);
            self.allocator.free(type_text);
            return try std.fmt.allocPrint(self.allocator, "!ora.struct<\"{s}\">", .{canonical_name_copy});
        }
        return blk: {
            self.allocator.free(type_text);
            break :blk null;
        };
    }

    fn getEnumSort(self: *Encoder, ty: mlir.MlirType) EncodeError!?EnumSort {
        if (!mlir.oraTypeIsAEnum(ty)) return null;
        const type_text = try self.printMlirTypeOwned(ty);
        defer self.allocator.free(type_text);
        const enum_name = self.resolveRegisteredEnumName(type_text) orelse
            parseEnumTypeName(type_text) orelse return error.UnsupportedOperation;
        const canonical_name = self.resolveRegisteredEnumName(enum_name) orelse enum_name;
        return try self.getEnumSortByName(canonical_name);
    }

    fn getEnumSortByName(self: *Encoder, enum_name: []const u8) EncodeError!EnumSort {
        if (self.enum_sorts.get(enum_name)) |cached| return cached;

        const enum_decl = self.enum_decl_ops.get(enum_name) orelse return error.UnsupportedOperation;
        const variant_names_attr = mlir.oraOperationGetAttributeByName(enum_decl, mlir.oraStringRefCreate("ora.variant_names", 17));
        if (mlir.oraAttributeIsNull(variant_names_attr)) return error.UnsupportedOperation;
        const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(variant_names_attr));
        if (count == 0) return error.UnsupportedOperation;

        const datatype_name = try std.fmt.allocPrint(self.allocator, "ora.enum.{s}", .{enum_name});
        defer self.allocator.free(datatype_name);
        const datatype_symbol = try self.mkSymbol(datatype_name);

        var constructors = try self.allocator.alloc(z3.Z3_constructor, count);
        defer self.allocator.free(constructors);
        var variants = try self.allocator.alloc(EnumVariant, count);
        errdefer self.allocator.free(variants);
        for (variants) |*variant| {
            variant.* = .{
                .name = &.{},
                .ctor = undefined,
                .tester = undefined,
            };
        }
        errdefer {
            for (variants) |variant| {
                if (variant.name.len != 0) self.allocator.free(variant.name);
            }
        }

        for (0..count) |index| {
            const variant_attr = mlir.oraArrayAttrGetElement(variant_names_attr, index);
            const variant_ref = mlir.oraStringAttrGetValue(variant_attr);
            if (variant_ref.data == null or variant_ref.length == 0) return error.UnsupportedOperation;
            const variant_name = variant_ref.data[0..variant_ref.length];
            variants[index].name = try self.allocator.dupe(u8, variant_name);

            const ctor_name = try std.fmt.allocPrint(self.allocator, "{s}.{s}", .{ datatype_name, variant_name });
            defer self.allocator.free(ctor_name);
            const tester_name = try std.fmt.allocPrint(self.allocator, "{s}.is_{s}", .{ datatype_name, variant_name });
            defer self.allocator.free(tester_name);
            constructors[index] = z3.Z3_mk_constructor(
                self.context.ctx,
                try self.mkSymbol(ctor_name),
                try self.mkSymbol(tester_name),
                0,
                null,
                null,
                null,
            );
        }
        defer for (constructors) |constructor| z3.Z3_del_constructor(self.context.ctx, constructor);

        const sort = z3.Z3_mk_datatype(self.context.ctx, datatype_symbol, @intCast(count), constructors.ptr);
        for (0..count) |index| {
            var ctor: z3.Z3_func_decl = undefined;
            var tester: z3.Z3_func_decl = undefined;
            z3.Z3_query_constructor(self.context.ctx, constructors[index], 0, &ctor, &tester, null);
            variants[index].ctor = ctor;
            variants[index].tester = tester;
        }

        const key = try self.allocator.dupe(u8, enum_name);
        errdefer self.allocator.free(key);
        const enum_sort = EnumSort{
            .sort = sort,
            .variants = variants,
        };
        try self.enum_sorts.put(key, enum_sort);
        return enum_sort;
    }

    fn getAdtSort(self: *Encoder, adt_type: mlir.MlirType) EncodeError!AdtSort {
        if (!mlir.oraTypeIsAAdt(adt_type)) return error.UnsupportedOperation;

        const printed_key = try self.printMlirTypeOwned(adt_type);
        defer self.allocator.free(printed_key);
        const key = std.mem.trim(u8, printed_key, " \t\n\r");
        if (self.adt_sorts.get(key)) |cached| return cached;
        const stored_key = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(stored_key);

        const adt_name_ref = mlir.oraAdtTypeGetName(adt_type);
        if (adt_name_ref.data == null or adt_name_ref.length == 0) return error.UnsupportedOperation;
        const adt_name = adt_name_ref.data[0..adt_name_ref.length];
        const variant_count: usize = @intCast(mlir.oraAdtTypeGetNumVariants(adt_type));
        if (variant_count == 0) return error.UnsupportedOperation;

        const datatype_hash = std.hash.Wyhash.hash(0, key);
        const datatype_name = try std.fmt.allocPrint(self.allocator, "ora.adt.{s}.{x}", .{ adt_name, datatype_hash });
        defer self.allocator.free(datatype_name);
        const datatype_symbol = try self.mkSymbol(datatype_name);

        var constructors = try self.allocator.alloc(z3.Z3_constructor, variant_count);
        defer self.allocator.free(constructors);
        var variants = try self.allocator.alloc(AdtVariant, variant_count);
        errdefer self.allocator.free(variants);
        for (variants) |*variant| {
            variant.* = .{
                .name = &.{},
                .ctor = undefined,
                .tester = undefined,
                .projection = undefined,
                .payload_sort = undefined,
                .payload_type = mlir.MlirType{ .ptr = null },
                .payload_is_unit = false,
            };
        }
        errdefer {
            for (variants) |variant| {
                if (variant.name.len != 0) self.allocator.free(variant.name);
            }
        }

        for (0..variant_count) |index| {
            const variant_ref = mlir.oraAdtTypeGetVariantName(adt_type, index);
            if (variant_ref.data == null or variant_ref.length == 0) return error.UnsupportedOperation;
            const variant_name = variant_ref.data[0..variant_ref.length];
            const payload_type = mlir.oraAdtTypeGetVariantPayloadType(adt_type, index);
            if (mlir.oraTypeIsNull(payload_type)) return error.UnsupportedOperation;
            const payload_is_unit = mlir.oraTypeIsANone(payload_type);
            variants[index].name = try self.allocator.dupe(u8, variant_name);
            variants[index].payload_type = payload_type;
            variants[index].payload_is_unit = payload_is_unit;

            const ctor_name = try std.fmt.allocPrint(self.allocator, "{s}.{s}", .{ datatype_name, variant_name });
            defer self.allocator.free(ctor_name);
            const tester_name = try std.fmt.allocPrint(self.allocator, "{s}.is_{s}", .{ datatype_name, variant_name });
            defer self.allocator.free(tester_name);
            if (payload_is_unit) {
                constructors[index] = z3.Z3_mk_constructor(
                    self.context.ctx,
                    try self.mkSymbol(ctor_name),
                    try self.mkSymbol(tester_name),
                    0,
                    null,
                    null,
                    null,
                );
            } else {
                const payload_sort = try self.encodeMLIRType(payload_type);
                variants[index].payload_sort = payload_sort;
                var field_names = [_]z3.Z3_symbol{try self.mkSymbol("payload")};
                var field_sorts = [_]z3.Z3_sort{payload_sort};
                var sort_refs = [_]c_uint{0};
                constructors[index] = z3.Z3_mk_constructor(
                    self.context.ctx,
                    try self.mkSymbol(ctor_name),
                    try self.mkSymbol(tester_name),
                    1,
                    field_names[0..].ptr,
                    field_sorts[0..].ptr,
                    sort_refs[0..].ptr,
                );
            }
        }
        defer for (constructors) |constructor| z3.Z3_del_constructor(self.context.ctx, constructor);

        const sort = z3.Z3_mk_datatype(self.context.ctx, datatype_symbol, @intCast(constructors.len), constructors.ptr);
        for (0..variant_count) |index| {
            var ctor: z3.Z3_func_decl = undefined;
            var tester: z3.Z3_func_decl = undefined;
            if (variants[index].payload_is_unit) {
                z3.Z3_query_constructor(self.context.ctx, constructors[index], 0, &ctor, &tester, null);
            } else {
                var accessors: [1]z3.Z3_func_decl = undefined;
                z3.Z3_query_constructor(self.context.ctx, constructors[index], 1, &ctor, &tester, &accessors);
                variants[index].projection = accessors[0];
            }
            variants[index].ctor = ctor;
            variants[index].tester = tester;
        }

        const adt_sort = AdtSort{
            .sort = sort,
            .variants = variants,
        };
        try self.adt_sorts.put(stored_key, adt_sort);
        return adt_sort;
    }

    fn createProductSortFromFields(
        self: *Encoder,
        key: []const u8,
        field_names: []const []const u8,
        field_types: []const mlir.MlirType,
    ) !ProductSort {
        if (field_names.len == 0 or field_types.len != field_names.len) return error.UnsupportedOperation;

        var field_sorts = try self.allocator.alloc(z3.Z3_sort, field_names.len);
        defer self.allocator.free(field_sorts);
        var field_symbols = try self.allocator.alloc(z3.Z3_symbol, field_names.len);
        defer self.allocator.free(field_symbols);

        for (field_types, 0..) |field_type, index| {
            field_sorts[index] = try self.encodeMLIRType(field_type);
        }
        for (field_names, 0..) |field_name, index| {
            field_symbols[index] = try self.mkSymbol(field_name);
        }

        const tuple_symbol = try self.mkSymbol(key);
        var ctor: z3.Z3_func_decl = undefined;
        const projections = try self.allocator.alloc(z3.Z3_func_decl, field_names.len);
        errdefer self.allocator.free(projections);
        const sort = z3.Z3_mk_tuple_sort(
            self.context.ctx,
            tuple_symbol,
            @intCast(field_names.len),
            field_symbols.ptr,
            field_sorts.ptr,
            &ctor,
            projections.ptr,
        );

        const fields = try self.allocator.alloc(ProductField, field_names.len);
        for (fields) |*field| {
            field.* = .{
                .name = &.{},
                .sort = undefined,
                .projection = undefined,
            };
        }
        errdefer {
            for (fields[0..field_names.len]) |field| {
                if (field.name.len != 0) self.allocator.free(field.name);
            }
            self.allocator.free(fields);
        }
        for (field_names, 0..) |field_name, index| {
            fields[index] = .{
                .name = try self.allocator.dupe(u8, field_name),
                .sort = field_sorts[index],
                .projection = projections[index],
            };
        }
        self.allocator.free(projections);

        return .{
            .sort = sort,
            .ctor = ctor,
            .fields = fields,
        };
    }

    fn createTupleProductSort(self: *Encoder, ty: mlir.MlirType, key: []const u8) !ProductSort {
        const arity = mlir.oraTupleTypeGetNumElements(ty);
        if (arity == 0) return error.UnsupportedOperation;

        const field_names = try self.allocator.alloc([]const u8, arity);
        defer self.allocator.free(field_names);
        const field_types = try self.allocator.alloc(mlir.MlirType, arity);
        defer self.allocator.free(field_types);

        for (0..arity) |index| {
            field_names[index] = try std.fmt.allocPrint(self.allocator, "{d}", .{index});
            errdefer self.allocator.free(@constCast(field_names[index]));
            field_types[index] = mlir.oraTupleTypeGetElementType(ty, index);
            if (mlir.oraTypeIsNull(field_types[index])) return error.UnsupportedOperation;
        }
        defer for (field_names) |field_name| self.allocator.free(@constCast(field_name));

        return self.createProductSortFromFields(key, field_names, field_types);
    }

    fn createAnonymousStructProductSort(self: *Encoder, ty: mlir.MlirType, key: []const u8) !ProductSort {
        const field_count = mlir.oraAnonymousStructTypeGetFieldCount(ty);
        if (field_count == 0) return error.UnsupportedOperation;

        const field_names = try self.allocator.alloc([]const u8, field_count);
        defer self.allocator.free(field_names);
        const field_types = try self.allocator.alloc(mlir.MlirType, field_count);
        defer self.allocator.free(field_types);

        for (0..field_count) |index| {
            const name_ref = mlir.oraAnonymousStructTypeGetFieldName(ty, index);
            if (name_ref.data == null or name_ref.length == 0) return error.UnsupportedOperation;
            field_names[index] = try self.allocator.dupe(u8, name_ref.data[0..name_ref.length]);
            errdefer self.allocator.free(@constCast(field_names[index]));
            field_types[index] = mlir.oraAnonymousStructTypeGetFieldType(ty, index);
            if (mlir.oraTypeIsNull(field_types[index])) return error.UnsupportedOperation;
        }
        defer for (field_names) |field_name| self.allocator.free(@constCast(field_name));

        return self.createProductSortFromFields(key, field_names, field_types);
    }

    fn createNamedStructProductSort(self: *Encoder, ty: mlir.MlirType, key: []const u8) !ProductSort {
        const csv = try self.lookupStructFieldNames(ty) orelse return error.UnsupportedOperation;
        var count: usize = 0;
        var count_it = std.mem.tokenizeScalar(u8, csv, ',');
        while (count_it.next()) |_| count += 1;
        if (count == 0) return error.UnsupportedOperation;

        const field_names = try self.allocator.alloc([]const u8, count);
        defer self.allocator.free(field_names);
        const field_types = try self.allocator.alloc(mlir.MlirType, count);
        defer self.allocator.free(field_types);

        var it = std.mem.tokenizeScalar(u8, csv, ',');
        var index: usize = 0;
        while (it.next()) |field_name_raw| : (index += 1) {
            const field_name = std.mem.trim(u8, field_name_raw, " \t\n\r");
            field_names[index] = try self.allocator.dupe(u8, field_name);
            errdefer self.allocator.free(@constCast(field_names[index]));
            field_types[index] = try self.lookupStructFieldType(ty, index);
            if (mlir.oraTypeIsNull(field_types[index])) return error.UnsupportedOperation;
        }
        defer for (field_names) |field_name| self.allocator.free(@constCast(field_name));

        return self.createProductSortFromFields(key, field_names, field_types);
    }

    fn ensureProductSortFromFieldInfo(
        self: *Encoder,
        ty: mlir.MlirType,
        field_names: []const []const u8,
        field_types: []const mlir.MlirType,
    ) !?ProductSort {
        const key = try self.productSortKey(ty) orelse return null;
        errdefer self.allocator.free(key);
        if (self.product_sorts.get(key)) |cached| {
            self.allocator.free(key);
            return cached;
        }
        if (!std.mem.startsWith(u8, key, "!ora.struct<") and
            !std.mem.startsWith(u8, key, "!ora.struct_anon<"))
        {
            self.allocator.free(key);
            return null;
        }
        const sort = try self.createProductSortFromFields(key, field_names, field_types);
        try self.product_sorts.put(key, sort);
        return sort;
    }

    fn ensureNamedStructProductSortFromFieldInfo(
        self: *Encoder,
        ty: mlir.MlirType,
        field_names: []const []const u8,
        field_types: []const mlir.MlirType,
    ) !?ProductSort {
        return self.ensureProductSortFromFieldInfo(ty, field_names, field_types);
    }

    fn recoverProductSortFromStructMetadata(
        self: *Encoder,
        scope_op: mlir.MlirOperation,
        ty: mlir.MlirType,
        source_value: mlir.MlirValue,
        missing_names_reason: ?[]const u8,
        missing_type_reason: ?[]const u8,
    ) !?ProductSort {
        const existing_product = self.getProductSort(ty) catch |err| switch (err) {
            error.UnsupportedOperation => null,
            else => return err,
        };
        if (existing_product) |product| return product;

        var field_names_csv = self.lookupStructFieldNames(ty) catch null;
        var field_names_csv_owned = false;
        defer if (field_names_csv_owned and field_names_csv != null) self.allocator.free(field_names_csv.?);

        if (field_names_csv == null) {
            field_names_csv = self.lookupStructFieldNamesInScope(scope_op, ty) catch null;
            field_names_csv_owned = field_names_csv != null;
        }
        if (field_names_csv == null) {
            field_names_csv = self.tryLookupStructFieldNamesFromValue(source_value) catch null;
            field_names_csv_owned = field_names_csv != null;
        }
        const csv = field_names_csv orelse {
            if (missing_names_reason) |reason| self.recordSoundnessLoss(.missing_product_metadata, reason);
            return null;
        };

        var names = std.ArrayList([]const u8).empty;
        defer names.deinit(self.allocator);
        var types = std.ArrayList(mlir.MlirType).empty;
        defer types.deinit(self.allocator);

        var it = std.mem.splitScalar(u8, csv, ',');
        var field_index: usize = 0;
        while (it.next()) |part| : (field_index += 1) {
            const trimmed = std.mem.trim(u8, part, " \t\n\r");
            if (trimmed.len == 0) continue;

            var field_type = self.lookupStructFieldType(ty, field_index) catch mlir.MlirType{ .ptr = null };
            if (mlir.oraTypeIsNull(field_type)) {
                field_type = self.lookupStructFieldTypeInScope(scope_op, ty, field_index);
            }
            if (mlir.oraTypeIsNull(field_type)) {
                field_type = self.tryLookupStructFieldTypeFromValue(source_value, field_index) catch mlir.MlirType{ .ptr = null };
            }
            if (mlir.oraTypeIsNull(field_type)) {
                if (missing_type_reason) |reason| self.recordSoundnessLoss(.missing_product_metadata, reason);
                return null;
            }

            try names.append(self.allocator, trimmed);
            try types.append(self.allocator, field_type);
        }
        if (names.items.len == 0 or names.items.len != types.items.len) return null;

        return try self.ensureProductSortFromFieldInfo(ty, names.items, types.items);
    }

    fn getProductSort(self: *Encoder, ty: mlir.MlirType) !?ProductSort {
        const key = try self.productSortKey(ty) orelse return null;
        errdefer self.allocator.free(key);
        if (self.product_sorts.get(key)) |cached| {
            self.allocator.free(key);
            return cached;
        }

        const sort = if (std.mem.startsWith(u8, key, "!ora.tuple<"))
            try self.createTupleProductSort(ty, key)
        else if (std.mem.startsWith(u8, key, "!ora.struct_anon<"))
            try self.createAnonymousStructProductSort(ty, key)
        else if (std.mem.startsWith(u8, key, "!ora.struct<"))
            try self.createNamedStructProductSort(ty, key)
        else
            return blk: {
                self.allocator.free(key);
                break :blk null;
            };

        try self.product_sorts.put(key, sort);
        return sort;
    }

    pub fn sortFromPrintedTypeForTesting(self: *Encoder, type_text: []const u8) !z3.Z3_sort {
        return self.sortFromPrintedType(type_text);
    }

    pub fn quantifiedVarSortFromTypeStringForTesting(self: *Encoder, type_name: []const u8) EncodeError!z3.Z3_sort {
        return self.quantifiedVarSortFromTypeString(type_name);
    }

    fn parsePrintedShapedType(self: *Encoder, body: []const u8, default_rank: usize) !struct { element_text: []const u8, rank: usize } {
        _ = self;
        var angle_depth: usize = 0;
        var square_depth: usize = 0;
        var paren_depth: usize = 0;
        var last_separator: usize = 0;
        var rank: usize = 0;

        for (body, 0..) |ch, index| {
            switch (ch) {
                '<' => angle_depth += 1,
                '>' => {
                    if (angle_depth > 0) angle_depth -= 1;
                },
                '[' => square_depth += 1,
                ']' => {
                    if (square_depth > 0) square_depth -= 1;
                },
                '(' => paren_depth += 1,
                ')' => {
                    if (paren_depth > 0) paren_depth -= 1;
                },
                'x' => {
                    if (angle_depth == 0 and square_depth == 0 and paren_depth == 0) {
                        rank += 1;
                        last_separator = index + 1;
                    }
                },
                else => {},
            }
        }

        const element_text = std.mem.trim(u8, body[last_separator..], " \t\n\r");
        if (element_text.len == 0) return error.UnsupportedOperation;
        return .{ .element_text = element_text, .rank = if (rank == 0) default_rank else rank };
    }

    fn parsePrintedIntegerWidth(self: *Encoder, width_text: []const u8, detail: []const u8) error{UnsupportedOperation}!u32 {
        const trimmed_width = std.mem.trim(u8, width_text, " \t\n\r");
        if (trimmed_width.len == 0) {
            self.recordSoundnessLoss(.missing_type_metadata, detail);
            return error.UnsupportedOperation;
        }
        const width = std.fmt.parseInt(u32, trimmed_width, 10) catch {
            self.recordSoundnessLoss(.missing_type_metadata, detail);
            return error.UnsupportedOperation;
        };
        if (width == 0) {
            self.recordSoundnessLoss(.missing_type_metadata, detail);
            return error.UnsupportedOperation;
        }
        return width;
    }

    fn parsePrintedOraIntegerWidth(self: *Encoder, trimmed: []const u8) error{UnsupportedOperation}!u32 {
        const prefix = "!ora.int<";
        if (!std.mem.endsWith(u8, trimmed, ">")) {
            self.recordSoundnessLoss(.missing_type_metadata, "malformed printed Ora integer type missing width");
            return error.UnsupportedOperation;
        }
        const body = trimmed[prefix.len .. trimmed.len - 1];
        var width_end: usize = 0;
        while (width_end < body.len) : (width_end += 1) {
            switch (body[width_end]) {
                ',', ' ', '\t', '\n', '\r' => break,
                else => {},
            }
        }
        return self.parsePrintedIntegerWidth(body[0..width_end], "malformed printed Ora integer type missing width");
    }

    fn sortFromPrintedType(self: *Encoder, type_text: []const u8) error{ OutOfMemory, UnsupportedOperation }!z3.Z3_sort {
        const trimmed = std.mem.trim(u8, type_text, " \t\n\r");
        if (trimmed.len == 0) return error.UnsupportedOperation;
        if (std.mem.eql(u8, trimmed, "i1") or std.mem.eql(u8, trimmed, "bool")) return z3.Z3_mk_bool_sort(self.context.ctx);
        if (std.mem.eql(u8, trimmed, "index")) return self.mkBitVectorSort(256);
        if (std.mem.eql(u8, trimmed, "!ora.address") or std.mem.eql(u8, trimmed, "address")) return self.mkBitVectorSort(160);
        if (std.mem.eql(u8, trimmed, "!ora.bytes") or std.mem.eql(u8, trimmed, "bytes")) return self.byteSequenceSort();
        if (std.mem.eql(u8, trimmed, "!ora.string") or std.mem.eql(u8, trimmed, "string")) return self.byteSequenceSort();
        if (std.mem.eql(u8, trimmed, "none") or std.mem.eql(u8, trimmed, "!ora.none")) return z3.Z3_mk_bool_sort(self.context.ctx);
        if (trimmed[0] == 'i' or trimmed[0] == 'u') {
            const width = try self.parsePrintedIntegerWidth(trimmed[1..], "malformed printed integer type missing width");
            if (width == 1) return z3.Z3_mk_bool_sort(self.context.ctx);
            return self.mkBitVectorSort(width);
        }
        if (std.mem.startsWith(u8, trimmed, "!ora.int<")) {
            const width = try self.parsePrintedOraIntegerWidth(trimmed);
            if (width == 1) return z3.Z3_mk_bool_sort(self.context.ctx);
            return self.mkBitVectorSort(width);
        }
        if (std.mem.startsWith(u8, trimmed, "!ora.tuple<") or
            std.mem.startsWith(u8, trimmed, "!ora.struct<") or
            std.mem.startsWith(u8, trimmed, "!ora.struct_anon<"))
        {
            if (self.getProductSortFromTypeText(trimmed) catch |err| switch (err) {
                error.UnsupportedOperation => null,
                else => return err,
            }) |product| return product.sort;
            self.recordSoundnessLoss(.missing_product_metadata, "printed product type requires exact metadata-backed sort reconstruction");
            return error.UnsupportedOperation;
        }
        if ((std.mem.startsWith(u8, trimmed, "memref<") or std.mem.startsWith(u8, trimmed, "tensor<")) and trimmed[trimmed.len - 1] == '>') {
            const body = trimmed[std.mem.indexOfScalar(u8, trimmed, '<').? + 1 .. trimmed.len - 1];
            const parsed = try self.parsePrintedShapedType(body, 0);
            var sort = try self.sortFromPrintedType(parsed.element_text);
            const index_sort = self.mkBitVectorSort(256);
            for (0..parsed.rank) |_| {
                sort = self.mkArraySort(index_sort, sort);
            }
            return sort;
        }
        if (std.mem.startsWith(u8, trimmed, "!ora.slice<") and trimmed[trimmed.len - 1] == '>') {
            const body = trimmed["!ora.slice<".len .. trimmed.len - 1];
            const parsed = try self.parsePrintedShapedType(body, 1);
            var sort = try self.sortFromPrintedType(parsed.element_text);
            const index_sort = self.mkBitVectorSort(256);
            for (0..parsed.rank) |_| {
                sort = self.mkArraySort(index_sort, sort);
            }
            return sort;
        }
        self.recordSoundnessLoss(.unsupported_operation, "unsupported printed type has no exact SMT sort metadata");
        return error.UnsupportedOperation;
    }

    fn hasWrittenGlobalSlot(self: *const Encoder, name: []const u8) bool {
        return self.written_global_slots.contains(name);
    }

    const StateSnapshot = struct {
        global_map: std.StringHashMap(z3.Z3_ast),
        memref_map: std.AutoHashMap(u64, TrackedMemrefState),
        written_global_slots: std.StringHashMap(void),
        active_lock_frames: std.ArrayList(ActiveLockFrame),

        fn init(allocator: std.mem.Allocator) StateSnapshot {
            return .{
                .global_map = std.StringHashMap(z3.Z3_ast).init(allocator),
                .memref_map = std.AutoHashMap(u64, TrackedMemrefState).init(allocator),
                .written_global_slots = std.StringHashMap(void).init(allocator),
                .active_lock_frames = std.ArrayList(ActiveLockFrame).empty,
            };
        }

        fn deinit(self: *StateSnapshot, allocator: std.mem.Allocator) void {
            var g_it = self.global_map.iterator();
            while (g_it.next()) |entry| allocator.free(entry.key_ptr.*);
            self.global_map.deinit();

            self.memref_map.deinit();

            var w_it = self.written_global_slots.iterator();
            while (w_it.next()) |entry| allocator.free(entry.key_ptr.*);
            self.written_global_slots.deinit();

            for (self.active_lock_frames.items) |frame| allocator.free(frame.path);
            self.active_lock_frames.deinit(allocator);
        }
    };

    fn captureStateSnapshot(self: *Encoder) !StateSnapshot {
        var snap = StateSnapshot.init(self.allocator);
        errdefer snap.deinit(self.allocator);

        var g_it = self.global_map.iterator();
        while (g_it.next()) |entry| {
            try snap.global_map.put(try self.allocator.dupe(u8, entry.key_ptr.*), entry.value_ptr.*);
        }

        var m_it = self.memref_map.iterator();
        while (m_it.next()) |entry| {
            try snap.memref_map.put(entry.key_ptr.*, entry.value_ptr.*);
        }

        var w_it = self.written_global_slots.iterator();
        while (w_it.next()) |entry| {
            try snap.written_global_slots.put(try self.allocator.dupe(u8, entry.key_ptr.*), {});
        }

        for (self.active_lock_frames.items) |frame| {
            try snap.active_lock_frames.append(self.allocator, .{
                .path = try self.allocator.dupe(u8, frame.path),
                .key_ast = frame.key_ast,
                .key_type = frame.key_type,
            });
        }

        return snap;
    }

    fn clearCurrentStateMaps(self: *Encoder) void {
        var g_it = self.global_map.iterator();
        while (g_it.next()) |entry| self.allocator.free(entry.key_ptr.*);
        self.global_map.clearRetainingCapacity();

        self.memref_map.clearRetainingCapacity();

        var w_it = self.written_global_slots.iterator();
        while (w_it.next()) |entry| self.allocator.free(entry.key_ptr.*);
        self.written_global_slots.clearRetainingCapacity();

        self.clearActiveLockFrames();
    }

    fn restoreStateSnapshot(self: *Encoder, snap: *const StateSnapshot) !void {
        self.clearCurrentStateMaps();

        var g_it = snap.global_map.iterator();
        while (g_it.next()) |entry| {
            try self.global_map.put(try self.allocator.dupe(u8, entry.key_ptr.*), entry.value_ptr.*);
        }

        var m_it = snap.memref_map.iterator();
        while (m_it.next()) |entry| {
            try self.memref_map.put(entry.key_ptr.*, entry.value_ptr.*);
        }

        var w_it = snap.written_global_slots.iterator();
        while (w_it.next()) |entry| {
            try self.written_global_slots.put(try self.allocator.dupe(u8, entry.key_ptr.*), {});
        }

        for (snap.active_lock_frames.items) |frame| {
            try self.appendLockFrameCopy(&self.active_lock_frames, frame);
        }
    }

    fn stateSnapshotsEquivalent(self: *Encoder, lhs: *const StateSnapshot, rhs: *const StateSnapshot) bool {
        if (lhs.global_map.count() != rhs.global_map.count()) return false;
        if (lhs.memref_map.count() != rhs.memref_map.count()) return false;
        if (lhs.written_global_slots.count() != rhs.written_global_slots.count()) return false;
        if (lhs.active_lock_frames.items.len != rhs.active_lock_frames.items.len) return false;

        var lhs_g = lhs.global_map.iterator();
        while (lhs_g.next()) |entry| {
            const rhs_value = rhs.global_map.get(entry.key_ptr.*) orelse return false;
            if (!self.astEquivalent(entry.value_ptr.*, rhs_value)) return false;
        }

        var lhs_m = lhs.memref_map.iterator();
        while (lhs_m.next()) |entry| {
            const rhs_value = rhs.memref_map.get(entry.key_ptr.*) orelse return false;
            if (!self.astEquivalent(entry.value_ptr.*.value, rhs_value.value)) return false;
            if (!self.astEquivalent(entry.value_ptr.*.initialized, rhs_value.initialized)) return false;
        }

        var lhs_w = lhs.written_global_slots.iterator();
        while (lhs_w.next()) |entry| {
            if (!rhs.written_global_slots.contains(entry.key_ptr.*)) return false;
        }

        for (lhs.active_lock_frames.items) |frame| {
            if (!self.lockFrameInSlice(rhs.active_lock_frames.items, frame)) return false;
        }

        return true;
    }

    fn appendUniqueStateName(
        self: *Encoder,
        names: *std.ArrayList([]const u8),
        name: []const u8,
    ) !void {
        for (names.items) |existing| {
            if (std.mem.eql(u8, existing, name)) return;
        }
        try names.append(self.allocator, name);
    }

    fn lessThanString(_: void, lhs: []const u8, rhs: []const u8) bool {
        return std.mem.order(u8, lhs, rhs) == .lt;
    }

    fn lessThanU64(_: void, lhs: u64, rhs: u64) bool {
        return lhs < rhs;
    }

    fn sortStateNames(names: [][]const u8) void {
        std.mem.sort([]const u8, names, {}, lessThanString);
    }

    fn restoreCommonLockFramesPair(
        self: *Encoder,
        lhs: []const ActiveLockFrame,
        rhs: []const ActiveLockFrame,
    ) EncodeError!void {
        for (lhs) |frame| {
            if (self.lockFrameInSlice(rhs, frame)) {
                try self.appendLockFrameCopy(&self.active_lock_frames, frame);
            }
        }
    }

    fn restoreCommonLockFramesMany(
        self: *Encoder,
        branch_states: []const StateSnapshot,
    ) EncodeError!void {
        if (branch_states.len == 0) return;
        for (branch_states[0].active_lock_frames.items) |frame| {
            var present_in_all = true;
            for (branch_states[1..]) |*branch_state| {
                if (!self.lockFrameInSlice(branch_state.active_lock_frames.items, frame)) {
                    present_in_all = false;
                    break;
                }
            }
            if (present_in_all) try self.appendLockFrameCopy(&self.active_lock_frames, frame);
        }
    }

    fn collectSortedMemKeys(
        self: *Encoder,
        map: *const std.AutoHashMap(u64, void),
    ) !std.ArrayList(u64) {
        var keys = std.ArrayList(u64).empty;
        errdefer keys.deinit(self.allocator);

        var it = map.iterator();
        while (it.next()) |entry| {
            try keys.append(self.allocator, entry.key_ptr.*);
        }

        std.mem.sort(u64, keys.items, {}, lessThanU64);
        return keys;
    }

    fn mergeStateSnapshotsIf(
        self: *Encoder,
        condition: z3.Z3_ast,
        base: *const StateSnapshot,
        then_state: *const StateSnapshot,
        else_state: *const StateSnapshot,
    ) !void {
        self.clearCurrentStateMaps();

        var global_names = std.ArrayList([]const u8).empty;
        defer global_names.deinit(self.allocator);

        var base_g_it = base.global_map.iterator();
        while (base_g_it.next()) |entry| try self.appendUniqueStateName(&global_names, entry.key_ptr.*);
        var then_g_it = then_state.global_map.iterator();
        while (then_g_it.next()) |entry| try self.appendUniqueStateName(&global_names, entry.key_ptr.*);
        var else_g_it = else_state.global_map.iterator();
        while (else_g_it.next()) |entry| try self.appendUniqueStateName(&global_names, entry.key_ptr.*);
        sortStateNames(global_names.items);

        for (global_names.items) |name| {
            const base_opt = base.global_map.get(name);
            const then_opt = then_state.global_map.get(name);
            const else_opt = else_state.global_map.get(name);
            const fallback = base_opt orelse blk: {
                const branch_val = then_opt orelse else_opt orelse break :blk null;
                const branch_sort = z3.Z3_get_sort(self.context.ctx, branch_val);
                break :blk try self.getOrCreateCurrentGlobal(name, branch_sort);
            } orelse continue;
            const then_val = then_opt orelse fallback;
            const else_val = else_opt orelse fallback;
            const merged = if (then_val == else_val)
                then_val
            else
                self.encodeIte(condition, then_val, else_val);
            try self.putOwnedStringAst(&self.global_map, name, merged);
        }

        var mem_keys = std.AutoHashMap(u64, void).init(self.allocator);
        defer mem_keys.deinit();

        var base_m_it = base.memref_map.iterator();
        while (base_m_it.next()) |entry| try mem_keys.put(entry.key_ptr.*, {});
        var then_m_it = then_state.memref_map.iterator();
        while (then_m_it.next()) |entry| try mem_keys.put(entry.key_ptr.*, {});
        var else_m_it = else_state.memref_map.iterator();
        while (else_m_it.next()) |entry| try mem_keys.put(entry.key_ptr.*, {});
        var sorted_mem_keys = try self.collectSortedMemKeys(&mem_keys);
        defer sorted_mem_keys.deinit(self.allocator);

        for (sorted_mem_keys.items) |key| {
            const base_opt = base.memref_map.get(key);
            const then_opt = then_state.memref_map.get(key);
            const else_opt = else_state.memref_map.get(key);
            const fallback_value = if (base_opt) |base_state|
                base_state.value
            else if (then_opt) |then_state_entry|
                then_state_entry.value
            else if (else_opt) |else_state_entry|
                else_state_entry.value
            else
                continue;
            const fallback_init = if (base_opt) |base_state|
                base_state.initialized
            else
                self.boolFalse();
            const then_state_entry = then_opt orelse TrackedMemrefState{
                .value = fallback_value,
                .initialized = fallback_init,
            };
            const else_state_entry = else_opt orelse TrackedMemrefState{
                .value = fallback_value,
                .initialized = fallback_init,
            };
            const then_val = then_state_entry.value;
            const else_val = else_state_entry.value;
            const merged = if (then_val == else_val)
                then_val
            else
                self.encodeIte(condition, then_val, else_val);
            try self.memref_map.put(key, .{
                .value = merged,
                .initialized = blk: {
                    const merged_init = self.mergeInitPredicate(condition, then_state_entry.initialized, else_state_entry.initialized);
                    if (self.astSimplifiesToBool(merged_init)) |const_init| {
                        break :blk if (const_init) self.boolTrue() else self.boolFalse();
                    }
                    break :blk merged_init;
                },
            });
        }

        var written_names = std.ArrayList([]const u8).empty;
        defer written_names.deinit(self.allocator);
        var then_w_it = then_state.written_global_slots.iterator();
        while (then_w_it.next()) |entry| try self.appendUniqueStateName(&written_names, entry.key_ptr.*);
        var else_w_it = else_state.written_global_slots.iterator();
        while (else_w_it.next()) |entry| try self.appendUniqueStateName(&written_names, entry.key_ptr.*);
        sortStateNames(written_names.items);
        for (written_names.items) |name| {
            try self.putOwnedStringVoid(&self.written_global_slots, name);
        }

        try self.restoreCommonLockFramesPair(then_state.active_lock_frames.items, else_state.active_lock_frames.items);
    }

    fn mergeStateSnapshotsMany(
        self: *Encoder,
        conditions: []const z3.Z3_ast,
        base: *const StateSnapshot,
        branch_states: []const StateSnapshot,
    ) !void {
        self.clearCurrentStateMaps();

        var global_names = std.ArrayList([]const u8).empty;
        defer global_names.deinit(self.allocator);

        var base_g_it = base.global_map.iterator();
        while (base_g_it.next()) |entry| try self.appendUniqueStateName(&global_names, entry.key_ptr.*);
        for (branch_states) |*branch_state| {
            var branch_it = branch_state.global_map.iterator();
            while (branch_it.next()) |entry| try self.appendUniqueStateName(&global_names, entry.key_ptr.*);
        }
        sortStateNames(global_names.items);

        for (global_names.items) |name| {
            const base_opt = base.global_map.get(name);
            var fallback = base_opt orelse blk: {
                for (branch_states) |*branch_state| {
                    if (branch_state.global_map.get(name)) |value| {
                        const branch_sort = z3.Z3_get_sort(self.context.ctx, value);
                        break :blk try self.getOrCreateCurrentGlobal(name, branch_sort);
                    }
                }
                continue;
            };

            var idx = branch_states.len;
            while (idx > 0) {
                idx -= 1;
                const branch_val = branch_states[idx].global_map.get(name) orelse fallback;
                fallback = if (branch_val == fallback)
                    branch_val
                else
                    self.encodeIte(conditions[idx], branch_val, fallback);
            }

            try self.putOwnedStringAst(&self.global_map, name, fallback);
        }

        var mem_keys = std.AutoHashMap(u64, void).init(self.allocator);
        defer mem_keys.deinit();

        var base_m_it = base.memref_map.iterator();
        while (base_m_it.next()) |entry| try mem_keys.put(entry.key_ptr.*, {});
        for (branch_states) |*branch_state| {
            var branch_it = branch_state.memref_map.iterator();
            while (branch_it.next()) |entry| try mem_keys.put(entry.key_ptr.*, {});
        }
        var sorted_mem_keys = try self.collectSortedMemKeys(&mem_keys);
        defer sorted_mem_keys.deinit(self.allocator);

        for (sorted_mem_keys.items) |key| {
            const base_opt = base.memref_map.get(key);
            var fallback_value = if (base_opt) |base_state|
                base_state.value
            else blk: {
                for (branch_states) |*branch_state| {
                    if (branch_state.memref_map.get(key)) |state| break :blk state.value;
                }
                continue;
            };
            var fallback_init = if (base_opt) |base_state|
                base_state.initialized
            else
                self.boolFalse();

            var idx = branch_states.len;
            while (idx > 0) {
                idx -= 1;
                const branch_state_entry = branch_states[idx].memref_map.get(key) orelse TrackedMemrefState{
                    .value = fallback_value,
                    .initialized = fallback_init,
                };
                const branch_val = branch_state_entry.value;
                fallback_value = if (branch_val == fallback_value)
                    branch_val
                else
                    self.encodeIte(conditions[idx], branch_val, fallback_value);
                fallback_init = self.mergeInitPredicate(conditions[idx], branch_state_entry.initialized, fallback_init);
            }

            try self.memref_map.put(key, .{
                .value = fallback_value,
                .initialized = blk: {
                    if (self.astSimplifiesToBool(fallback_init)) |const_init| {
                        break :blk if (const_init) self.boolTrue() else self.boolFalse();
                    }
                    break :blk fallback_init;
                },
            });
        }

        var written_names = std.ArrayList([]const u8).empty;
        defer written_names.deinit(self.allocator);
        for (branch_states) |*branch_state| {
            var written_it = branch_state.written_global_slots.iterator();
            while (written_it.next()) |entry| try self.appendUniqueStateName(&written_names, entry.key_ptr.*);
        }
        sortStateNames(written_names.items);
        for (written_names.items) |name| {
            try self.putOwnedStringVoid(&self.written_global_slots, name);
        }

        try self.restoreCommonLockFramesMany(branch_states);
    }

    fn opaqueTryStateSlotId(name: []const u8, op_id: u64) u64 {
        var hasher = std.hash.Wyhash.init(0);
        hasher.update(name);
        return hasher.final() ^ op_id;
    }

    fn restoreEquivalentTryStateSnapshot(
        self: *Encoder,
        base: *const StateSnapshot,
        try_state: *const StateSnapshot,
        catch_state: *const StateSnapshot,
        op_id: u64,
    ) !void {
        self.clearCurrentStateMaps();

        var global_names = std.ArrayList([]const u8).empty;
        defer global_names.deinit(self.allocator);

        var base_g_it = base.global_map.iterator();
        while (base_g_it.next()) |entry| try self.appendUniqueStateName(&global_names, entry.key_ptr.*);
        var try_g_it = try_state.global_map.iterator();
        while (try_g_it.next()) |entry| try self.appendUniqueStateName(&global_names, entry.key_ptr.*);
        var catch_g_it = catch_state.global_map.iterator();
        while (catch_g_it.next()) |entry| try self.appendUniqueStateName(&global_names, entry.key_ptr.*);
        sortStateNames(global_names.items);

        for (global_names.items) |name| {
            const base_opt = base.global_map.get(name);
            const try_opt = try_state.global_map.get(name);
            const catch_opt = catch_state.global_map.get(name);
            const fallback = base_opt orelse try_opt orelse catch_opt orelse continue;
            const try_val = try_opt orelse fallback;
            const catch_val = catch_opt orelse fallback;

            const preserved = if (self.astEquivalent(try_val, catch_val))
                try_val
            else
                try self.soundnessLossUndef(
                    z3.Z3_get_sort(self.context.ctx, fallback),
                    "try_state_global",
                    opaqueTryStateSlotId(name, op_id),
                    .inexact_state_summary,
                    "try state summary merged incompatible branch state",
                );
            try self.putOwnedStringAst(&self.global_map, name, preserved);

            const wrote_slot = try_state.written_global_slots.contains(name) or catch_state.written_global_slots.contains(name);
            if (!wrote_slot) continue;

            const base_same = if (base_opt) |base_val|
                self.astEquivalent(preserved, base_val)
            else
                false;
            if (!base_same) {
                try self.putOwnedStringVoid(&self.written_global_slots, name);
            }
        }

        var mem_keys = std.AutoHashMap(u64, void).init(self.allocator);
        defer mem_keys.deinit();

        var base_m_it = base.memref_map.iterator();
        while (base_m_it.next()) |entry| try mem_keys.put(entry.key_ptr.*, {});
        var try_m_it = try_state.memref_map.iterator();
        while (try_m_it.next()) |entry| try mem_keys.put(entry.key_ptr.*, {});
        var catch_m_it = catch_state.memref_map.iterator();
        while (catch_m_it.next()) |entry| try mem_keys.put(entry.key_ptr.*, {});
        var sorted_mem_keys = try self.collectSortedMemKeys(&mem_keys);
        defer sorted_mem_keys.deinit(self.allocator);

        for (sorted_mem_keys.items) |key| {
            const base_opt = base.memref_map.get(key);
            const try_opt = try_state.memref_map.get(key);
            const catch_opt = catch_state.memref_map.get(key);

            if (base_opt) |base_state| {
                const try_state_entry = try_opt orelse base_state;
                const catch_state_entry = catch_opt orelse base_state;
                if (self.astEquivalent(try_state_entry.value, catch_state_entry.value) and
                    self.astEquivalent(try_state_entry.initialized, catch_state_entry.initialized))
                {
                    try self.memref_map.put(key, try_state_entry);
                }
                continue;
            }

            if (try_opt) |try_state_entry| {
                if (catch_opt) |catch_state_entry| {
                    if (self.astEquivalent(try_state_entry.value, catch_state_entry.value) and
                        self.astEquivalent(try_state_entry.initialized, catch_state_entry.initialized))
                    {
                        try self.memref_map.put(key, try_state_entry);
                    }
                }
            }
        }

        try self.restoreCommonLockFramesPair(try_state.active_lock_frames.items, catch_state.active_lock_frames.items);
    }

    pub fn resetFunctionState(self: *Encoder) void {
        var g_it = self.global_map.iterator();
        while (g_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.global_map.clearRetainingCapacity();

        var old_it = self.global_old_map.iterator();
        while (old_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.global_old_map.clearRetainingCapacity();

        var entry_it = self.global_entry_map.iterator();
        while (entry_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.global_entry_map.clearRetainingCapacity();

        var written_it = self.written_global_slots.iterator();
        while (written_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.written_global_slots.clearRetainingCapacity();

        self.clearActiveLockFrames();

        var env_it = self.env_map.iterator();
        while (env_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.env_map.clearRetainingCapacity();

        self.memref_map.clearRetainingCapacity();
        self.memref_old_map.clearRetainingCapacity();
        self.tensor_dim_map.clearRetainingCapacity();
        self.clearComputedStorageSlotModels();
        self.clearComputedStorageValueModels();
        self.value_map.clearRetainingCapacity();
        self.value_map_old.clearRetainingCapacity();
        self.value_bindings.clearRetainingCapacity();
        self.value_symbol_ids.clearRetainingCapacity();
        self.operation_symbol_ids.clearRetainingCapacity();
        self.next_value_symbol_id = 0;
        self.next_operation_symbol_id = 0;
        self.materialized_calls.clearRetainingCapacity();
        for (self.inline_function_stack.items) |fn_name| {
            self.allocator.free(fn_name);
        }
        self.inline_function_stack.clearRetainingCapacity();
        for (self.quantified_bindings.items) |binding| {
            self.allocator.free(binding.name);
        }
        self.quantified_bindings.clearRetainingCapacity();
        self.return_path_assumptions.clearRetainingCapacity();
        self.branch_merge_constraints.clearRetainingCapacity();
    }

    pub fn deinit(self: *Encoder) void {
        self.certified_evidence.deinit(self.allocator);
        var it = self.global_map.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.global_map.deinit();
        var old_it = self.global_old_map.iterator();
        while (old_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.global_old_map.deinit();
        var entry_it = self.global_entry_map.iterator();
        while (entry_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.global_entry_map.deinit();

        var written_it = self.written_global_slots.iterator();
        while (written_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.written_global_slots.deinit();
        self.deinitLockFrames(self.active_lock_frames.items);
        self.active_lock_frames.deinit(self.allocator);
        var env_it = self.env_map.iterator();
        while (env_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.env_map.deinit();
        self.memref_map.deinit();
        self.memref_old_map.deinit();
        self.tensor_dim_map.deinit();
        self.clearComputedStorageSlotModels();
        self.computed_storage_slot_models.deinit();
        self.computed_storage_slot_model_index.deinit();
        self.clearComputedStorageValueModels();
        self.computed_storage_value_models.deinit();
        var fn_it = self.function_ops.iterator();
        while (fn_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.function_ops.deinit();
        var struct_it = self.struct_field_names_csv.iterator();
        while (struct_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            self.allocator.free(entry.value_ptr.*);
        }
        self.struct_field_names_csv.deinit();
        var struct_decl_it = self.struct_decl_ops.iterator();
        while (struct_decl_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.struct_decl_ops.deinit();
        var enum_decl_it = self.enum_decl_ops.iterator();
        while (enum_decl_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.enum_decl_ops.deinit();
        self.materialized_calls.deinit();
        for (self.inline_function_stack.items) |fn_name| {
            self.allocator.free(fn_name);
        }
        self.inline_function_stack.deinit(self.allocator);
        for (self.string_storage.items) |buf| {
            self.allocator.free(buf);
        }
        self.string_storage.deinit(self.allocator);
        self.pending_constraints.deinit(self.allocator);
        self.branch_merge_constraints.deinit(self.allocator);
        self.pending_obligations.deinit(self.allocator);
        self.encoding_degraded_reasons.deinit(self.allocator);
        self.encoding_soundness_losses.deinit(self.allocator);
        self.encoding_precision_notes.deinit(self.allocator);
        self.encoding_precision_note_events.deinit(self.allocator);
        var error_union_it = self.error_union_sorts.iterator();
        while (error_union_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            self.allocator.free(entry.value_ptr.error_variants);
        }
        self.error_union_sorts.deinit();
        var product_it = self.product_sorts.iterator();
        while (product_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.allocator);
        }
        self.product_sorts.deinit();
        var enum_it = self.enum_sorts.iterator();
        while (enum_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.allocator);
        }
        self.enum_sorts.deinit();
        var adt_it = self.adt_sorts.iterator();
        while (adt_it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.allocator);
        }
        self.adt_sorts.deinit();
        for (self.quantified_bindings.items) |binding| {
            self.allocator.free(binding.name);
        }
        self.quantified_bindings.deinit(self.allocator);
        self.return_path_assumptions.deinit(self.allocator);
        self.value_map.deinit();
        self.value_map_old.deinit();
        self.value_bindings.deinit();
        self.value_symbol_ids.deinit();
        self.operation_symbol_ids.deinit();
    }

    pub fn stableOperationSymbolId(self: *Encoder, op: mlir.MlirOperation) EncodeError!u64 {
        const entry = try self.operation_symbol_ids.getOrPut(@intFromPtr(op.ptr));
        if (!entry.found_existing) {
            entry.value_ptr.* = self.next_operation_symbol_id;
            self.next_operation_symbol_id += 1;
        }
        return entry.value_ptr.*;
    }

    pub fn registerFunctionOperation(self: *Encoder, func_op: mlir.MlirOperation) !void {
        const name = self.getStringAttr(func_op, "sym_name") orelse blk: {
            const resolved = try self.resolveCalleeName(func_op);
            break :blk resolved orelse return;
        };
        if (self.function_ops.contains(name)) return;
        const key = try self.allocator.dupe(u8, name);
        try self.function_ops.put(key, func_op);
    }

    pub fn registerStructDeclOperation(self: *Encoder, struct_op: mlir.MlirOperation) !void {
        const name = self.getStringAttr(struct_op, "sym_name") orelse
            self.getStringAttr(struct_op, "name") orelse return;
        if (self.struct_field_names_csv.contains(name)) return;

        const fields_attr = mlir.oraOperationGetAttributeByName(struct_op, mlir.oraStringRefCreate("ora.field_names", 15));
        var csv_builder = std.ArrayList(u8).empty;
        defer csv_builder.deinit(self.allocator);
        if (!mlir.oraAttributeIsNull(fields_attr)) {
            const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(fields_attr));
            for (0..count) |i| {
                const field_attr = mlir.oraArrayAttrGetElement(fields_attr, i);
                if (mlir.oraAttributeIsNull(field_attr)) continue;
                const field_ref = mlir.oraStringAttrGetValue(field_attr);
                if (field_ref.data == null or field_ref.length == 0) continue;
                if (csv_builder.items.len > 0) try csv_builder.append(self.allocator, ',');
                try csv_builder.appendSlice(self.allocator, field_ref.data[0..field_ref.length]);
            }
        }

        try self.registerStructDeclAlias(name, csv_builder.items, struct_op);

        const canonical_type_key = try std.fmt.allocPrint(self.allocator, "!ora.struct<\"{s}\">", .{name});
        defer self.allocator.free(canonical_type_key);
        try self.registerStructDeclAlias(canonical_type_key, csv_builder.items, struct_op);
    }

    pub fn registerErrorDeclOperation(self: *Encoder, error_op: mlir.MlirOperation) !void {
        const name = self.getStringAttr(error_op, "sym_name") orelse
            self.getStringAttr(error_op, "name") orelse return;
        if (self.struct_field_names_csv.contains(name)) return;

        const params_attr = mlir.oraOperationGetAttributeByName(error_op, mlir.oraStringRefCreate("ora.param_names", 15));
        var csv_builder = std.ArrayList(u8).empty;
        defer csv_builder.deinit(self.allocator);
        if (!mlir.oraAttributeIsNull(params_attr)) {
            const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(params_attr));
            for (0..count) |i| {
                const field_attr = mlir.oraArrayAttrGetElement(params_attr, i);
                if (mlir.oraAttributeIsNull(field_attr)) continue;
                const field_ref = mlir.oraStringAttrGetValue(field_attr);
                if (field_ref.data == null or field_ref.length == 0) continue;
                if (csv_builder.items.len > 0) try csv_builder.append(self.allocator, ',');
                try csv_builder.appendSlice(self.allocator, field_ref.data[0..field_ref.length]);
            }
        }

        try self.registerStructDeclAlias(name, csv_builder.items, error_op);

        const canonical_type_key = try std.fmt.allocPrint(self.allocator, "!ora.struct<\"{s}\">", .{name});
        defer self.allocator.free(canonical_type_key);
        try self.registerStructDeclAlias(canonical_type_key, csv_builder.items, error_op);
    }

    pub fn registerEnumDeclOperation(self: *Encoder, enum_op: mlir.MlirOperation) !void {
        const name = self.getStringAttr(enum_op, "sym_name") orelse
            self.getStringAttr(enum_op, "name") orelse return;
        if (self.enum_decl_ops.contains(name)) return;
        const key = try self.allocator.dupe(u8, name);
        try self.enum_decl_ops.put(key, enum_op);
    }

    fn registerStructDeclAlias(self: *Encoder, alias: []const u8, field_names_csv: []const u8, struct_op: mlir.MlirOperation) !void {
        if (!self.struct_field_names_csv.contains(alias)) {
            const key = try self.allocator.dupe(u8, alias);
            errdefer self.allocator.free(key);
            const value = try self.allocator.dupe(u8, field_names_csv);
            errdefer self.allocator.free(value);
            try self.struct_field_names_csv.put(key, value);
        }
        if (!self.struct_decl_ops.contains(alias)) {
            const decl_key = try self.allocator.dupe(u8, alias);
            errdefer self.allocator.free(decl_key);
            try self.struct_decl_ops.put(decl_key, struct_op);
        }
    }

    fn copyFunctionRegistryFrom(self: *Encoder, other: *const Encoder) !void {
        var it = other.function_ops.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (self.function_ops.contains(name)) continue;
            const key = try self.allocator.dupe(u8, name);
            try self.function_ops.put(key, entry.value_ptr.*);
        }
    }

    fn copyStructRegistryFrom(self: *Encoder, other: *const Encoder) !void {
        var it = other.struct_field_names_csv.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (self.struct_field_names_csv.contains(name)) continue;
            const key = try self.allocator.dupe(u8, name);
            const value = try self.allocator.dupe(u8, entry.value_ptr.*);
            try self.struct_field_names_csv.put(key, value);
        }
        var decl_it = other.struct_decl_ops.iterator();
        while (decl_it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (self.struct_decl_ops.contains(name)) continue;
            const key = try self.allocator.dupe(u8, name);
            try self.struct_decl_ops.put(key, entry.value_ptr.*);
        }
    }

    fn copyEnumRegistryFrom(self: *Encoder, other: *const Encoder) !void {
        var it = other.enum_decl_ops.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (self.enum_decl_ops.contains(name)) continue;
            const key = try self.allocator.dupe(u8, name);
            try self.enum_decl_ops.put(key, entry.value_ptr.*);
        }
    }

    fn copyErrorUnionRegistryFrom(self: *Encoder, other: *const Encoder) !void {
        var it = other.error_union_sorts.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (self.error_union_sorts.contains(key)) continue;
            const key_copy = try self.allocator.dupe(u8, key);
            errdefer self.allocator.free(key_copy);
            const variants_copy = try self.allocator.dupe(ErrorVariantSort, entry.value_ptr.error_variants);
            errdefer self.allocator.free(variants_copy);
            var sort_copy = entry.value_ptr.*;
            sort_copy.error_variants = variants_copy;
            try self.error_union_sorts.put(key_copy, sort_copy);
        }
    }

    fn copyProductSortRegistryFrom(self: *Encoder, other: *const Encoder) !void {
        var it = other.product_sorts.iterator();
        while (it.next()) |entry| {
            const key_text = entry.key_ptr.*;
            if (self.product_sorts.contains(key_text)) continue;

            const key = try self.allocator.dupe(u8, key_text);
            errdefer self.allocator.free(key);

            const source = entry.value_ptr.*;
            var fields = try self.allocator.alloc(ProductField, source.fields.len);
            errdefer self.allocator.free(fields);

            var copied: usize = 0;
            errdefer {
                for (0..copied) |i| self.allocator.free(fields[i].name);
            }

            for (source.fields, 0..) |field, index| {
                fields[index] = .{
                    .name = try self.allocator.dupe(u8, field.name),
                    .sort = field.sort,
                    .projection = field.projection,
                };
                copied += 1;
            }

            try self.product_sorts.put(key, .{
                .sort = source.sort,
                .ctor = source.ctor,
                .fields = fields,
            });
        }
    }

    fn copyAdtSortRegistryFrom(self: *Encoder, other: *const Encoder) !void {
        var it = other.adt_sorts.iterator();
        while (it.next()) |entry| {
            const key_text = entry.key_ptr.*;
            if (self.adt_sorts.contains(key_text)) continue;

            const key = try self.allocator.dupe(u8, key_text);
            errdefer self.allocator.free(key);

            const source = entry.value_ptr.*;
            var variants = try self.allocator.alloc(AdtVariant, source.variants.len);
            errdefer self.allocator.free(variants);

            var copied: usize = 0;
            errdefer {
                for (0..copied) |i| self.allocator.free(variants[i].name);
            }

            for (source.variants, 0..) |variant, index| {
                variants[index] = .{
                    .name = try self.allocator.dupe(u8, variant.name),
                    .ctor = variant.ctor,
                    .tester = variant.tester,
                    .projection = variant.projection,
                    .payload_sort = variant.payload_sort,
                    .payload_type = variant.payload_type,
                    .payload_is_unit = variant.payload_is_unit,
                };
                copied += 1;
            }

            try self.adt_sorts.put(key, .{
                .sort = source.sort,
                .variants = variants,
            });
        }
    }

    fn copyInlineStackFrom(self: *Encoder, other: *const Encoder) !void {
        for (other.inline_function_stack.items) |fn_name| {
            try self.inline_function_stack.append(self.allocator, try self.allocator.dupe(u8, fn_name));
        }
    }

    fn copyEnvMapFrom(self: *Encoder, other: *const Encoder) !void {
        var it = other.env_map.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (self.env_map.contains(name)) continue;
            const key = try self.allocator.dupe(u8, name);
            try self.env_map.put(key, entry.value_ptr.*);
        }
    }

    fn copyReturnPathAssumptionsFrom(self: *Encoder, other: *const Encoder) !void {
        for (other.return_path_assumptions.items) |assume| {
            try self.return_path_assumptions.append(self.allocator, assume);
        }
    }

    fn copyComputedStorageSlotModelsFrom(self: *Encoder, other: *const Encoder) !void {
        var it = other.computed_storage_slot_models.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (self.computed_storage_slot_models.contains(key)) {
                try self.indexComputedStorageSlotModel(key, entry.value_ptr.slot);
                continue;
            }

            const source = entry.value_ptr.*;
            const keys = try self.allocator.dupe(z3.Z3_ast, source.keys);
            errdefer self.allocator.free(keys);

            try self.computed_storage_slot_models.put(key, .{
                .slot = source.slot,
                .kind = source.kind,
                .namespace_hash = source.namespace_hash,
                .keys = keys,
            });
            try self.indexComputedStorageSlotModel(key, source.slot);
        }
    }

    fn copyComputedStorageValueModelsFrom(self: *Encoder, other: *const Encoder) !void {
        var it = other.computed_storage_value_models.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (self.computed_storage_value_models.contains(key)) continue;

            const source = entry.value_ptr.*;
            const keys = try self.allocator.dupe(z3.Z3_ast, source.keys);
            errdefer self.allocator.free(keys);

            try self.computed_storage_value_models.put(key, .{
                .slot = source.slot,
                .kind = source.kind,
                .namespace_hash = source.namespace_hash,
                .keys = keys,
            });
        }
    }

    fn copyComputedStorageModelsFrom(self: *Encoder, other: *const Encoder) !void {
        try self.copyComputedStorageSlotModelsFrom(other);
        try self.copyComputedStorageValueModelsFrom(other);
    }

    fn copyComputedStorageSlotModelForAstFrom(
        self: *Encoder,
        target_slot: z3.Z3_ast,
        source_encoder: *Encoder,
        source_slot: z3.Z3_ast,
    ) !void {
        if (self.computedStorageSlotModelIdForAst(target_slot) != null) return;
        const target_id = self.z3AstId(target_slot);
        const source = source_encoder.computedStorageSlotModelForAst(source_slot) orelse return;
        const keys = try self.allocator.dupe(z3.Z3_ast, source.keys);
        errdefer self.allocator.free(keys);
        try self.computed_storage_slot_models.put(target_id, .{
            .slot = target_slot,
            .kind = source.kind,
            .namespace_hash = source.namespace_hash,
            .keys = keys,
        });
        try self.indexComputedStorageSlotModel(target_id, target_slot);
    }

    fn recordComputedStorageValueModel(
        self: *Encoder,
        value: mlir.MlirValue,
        slot: z3.Z3_ast,
        kind: ComputedStorageModelKind,
        namespace_hash: u256,
        keys: []const z3.Z3_ast,
    ) EncodeError!void {
        const value_id = @intFromPtr(value.ptr);
        const owned_keys = try self.allocator.dupe(z3.Z3_ast, keys);
        errdefer self.allocator.free(owned_keys);
        if (self.computed_storage_value_models.getPtr(value_id)) |existing| {
            self.allocator.free(existing.keys);
            existing.* = .{
                .slot = slot,
                .kind = kind,
                .namespace_hash = namespace_hash,
                .keys = owned_keys,
            };
            return;
        }
        try self.computed_storage_value_models.put(value_id, .{
            .slot = slot,
            .kind = kind,
            .namespace_hash = namespace_hash,
            .keys = owned_keys,
        });
    }

    fn computedStorageSlotModelForValue(self: *Encoder, value: mlir.MlirValue) ?ComputedStorageSlotModel {
        const value_id = @intFromPtr(value.ptr);
        if (self.computed_storage_value_models.get(value_id)) |model| return model;
        if (self.value_bindings.get(value_id)) |slot| {
            if (self.computedStorageSlotModelForAst(slot)) |model| return model;
        }
        return null;
    }

    fn copyComputedStorageValueModelForValueFrom(
        self: *Encoder,
        target_value: mlir.MlirValue,
        target_slot: z3.Z3_ast,
        source_encoder: *Encoder,
        source_value: mlir.MlirValue,
    ) !void {
        const source = source_encoder.computedStorageSlotModelForValue(source_value) orelse blk: {
            const source_slot = source_encoder.encodeValueWithMode(source_value, .Current) catch break :blk null;
            break :blk source_encoder.computedStorageSlotModelForAst(source_slot);
        } orelse source_encoder.computedStorageSlotModelForAst(target_slot) orelse
            return;
        try self.recordComputedStorageValueModel(target_value, target_slot, source.kind, source.namespace_hash, source.keys);
        try self.copyComputedStorageSlotModelForAstFrom(target_slot, source_encoder, source.slot);
    }

    fn bindValueWithComputedStorageModel(self: *Encoder, value: mlir.MlirValue, ast: z3.Z3_ast) !void {
        try self.bindValue(value, ast);
        try self.copyComputedStorageSlotModelForAstFrom(ast, self, ast);
        if (self.computedStorageSlotModelForAst(ast)) |model| {
            try self.recordComputedStorageValueModel(value, ast, model.kind, model.namespace_hash, model.keys);
        }
    }

    fn preserveComputedStorageModelForValue(self: *Encoder, value: mlir.MlirValue, ast: z3.Z3_ast) !void {
        if (self.computedStorageSlotModelForValue(value)) |model| {
            try self.recordComputedStorageSlotModelWithKind(ast, model.kind, model.namespace_hash, model.keys);
            try self.recordComputedStorageValueModel(value, ast, model.kind, model.namespace_hash, model.keys);
            return;
        }
        if (try self.recoverComputedStorageParameterModel(value, ast)) |model| {
            try self.recordComputedStorageSlotModelWithKind(ast, model.kind, model.namespace_hash, model.keys);
            try self.recordComputedStorageValueModel(value, ast, model.kind, model.namespace_hash, model.keys);
            return;
        }
        if (self.computedStorageSlotModelForAst(ast)) |model| {
            try self.recordComputedStorageValueModel(value, ast, model.kind, model.namespace_hash, model.keys);
        }
    }

    fn clearTrackedMemrefStateForValue(self: *Encoder, value: mlir.MlirValue) void {
        const value_id = @intFromPtr(value.ptr);
        _ = self.memref_map.remove(value_id);
        _ = self.memref_old_map.remove(value_id);
    }

    fn copyTrackedMemrefStateForValueFrom(
        self: *Encoder,
        target_value: mlir.MlirValue,
        source_encoder: *Encoder,
        source_value: mlir.MlirValue,
    ) !void {
        const source_id = @intFromPtr(source_value.ptr);
        const target_id = @intFromPtr(target_value.ptr);

        _ = self.memref_map.remove(target_id);
        _ = self.memref_old_map.remove(target_id);

        if (source_encoder.memref_map.get(source_id)) |state| {
            try self.memref_map.put(target_id, state);
            try self.copyComputedStorageSlotModelForAstFrom(state.value, source_encoder, state.value);
            if (state.storage_range) |range| {
                if (range.slot) |slot| {
                    try self.copyComputedStorageSlotModelForAstFrom(slot, source_encoder, slot);
                }
            }
        }
        if (source_encoder.memref_old_map.get(source_id)) |state| {
            try self.memref_old_map.put(target_id, state);
            try self.copyComputedStorageSlotModelForAstFrom(state.value, source_encoder, state.value);
            if (state.storage_range) |range| {
                if (range.slot) |slot| {
                    try self.copyComputedStorageSlotModelForAstFrom(slot, source_encoder, slot);
                }
            }
        }
    }

    fn copyGlobalEntryMapFrom(self: *Encoder, other: *const Encoder) !void {
        var it = other.global_entry_map.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (self.global_entry_map.contains(name)) continue;
            const key = try self.allocator.dupe(u8, name);
            try self.global_entry_map.put(key, entry.value_ptr.*);
        }
    }

    fn seedCallSiteGlobalSnapshotFrom(self: *Encoder, other: *const Encoder, use_old: bool) !void {
        const source = if (use_old) &other.global_old_map else &other.global_map;
        var it = source.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;

            if (!self.global_map.contains(name)) {
                try self.global_map.put(try self.allocator.dupe(u8, name), entry.value_ptr.*);
            }
            if (!self.global_old_map.contains(name)) {
                try self.global_old_map.put(try self.allocator.dupe(u8, name), entry.value_ptr.*);
            }
            if (!self.global_entry_map.contains(name)) {
                try self.global_entry_map.put(try self.allocator.dupe(u8, name), entry.value_ptr.*);
            }
        }
    }

    fn inlineStackContains(self: *const Encoder, name: []const u8) bool {
        for (self.inline_function_stack.items) |fn_name| {
            if (std.mem.eql(u8, fn_name, name)) return true;
        }
        return false;
    }

    fn pushInlineFunction(self: *Encoder, name: []const u8) !void {
        try self.inline_function_stack.append(self.allocator, try self.allocator.dupe(u8, name));
    }

    fn popInlineFunction(self: *Encoder) void {
        const popped = self.inline_function_stack.pop() orelse return;
        self.allocator.free(popped);
    }

    fn pushQuantifiedBinding(self: *Encoder, name: []const u8, ast: z3.Z3_ast) !void {
        try self.quantified_bindings.append(self.allocator, .{
            .name = try self.allocator.dupe(u8, name),
            .ast = ast,
        });
    }

    fn popQuantifiedBinding(self: *Encoder) void {
        const popped = self.quantified_bindings.pop() orelse return;
        self.allocator.free(popped.name);
    }

    fn lookupQuantifiedBinding(self: *const Encoder, name: []const u8, expected_sort: z3.Z3_sort) ?z3.Z3_ast {
        var idx = self.quantified_bindings.items.len;
        while (idx > 0) : (idx -= 1) {
            const binding = self.quantified_bindings.items[idx - 1];
            if (!std.mem.eql(u8, binding.name, name)) continue;
            const binding_sort = z3.Z3_get_sort(self.context.ctx, binding.ast);
            if (binding_sort == expected_sort) return binding.ast;
        }
        return null;
    }

    pub fn bindValue(self: *Encoder, value: mlir.MlirValue, ast: z3.Z3_ast) !void {
        const value_id = @intFromPtr(value.ptr);
        try self.value_bindings.put(value_id, ast);
    }

    fn unbindValue(self: *Encoder, value: mlir.MlirValue) void {
        _ = self.value_bindings.remove(@intFromPtr(value.ptr));
    }

    fn scalarMemrefStoreValue(
        self: *Encoder,
        store_op: mlir.MlirOperation,
        memref_value: mlir.MlirValue,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        if (!self.operationNameEq(store_op, "memref.store")) return null;
        const num_operands = mlir.oraOperationGetNumOperands(store_op);
        if (num_operands != 2) return null;
        const store_memref = mlir.oraOperationGetOperand(store_op, 1);
        if (!mlir.mlirValueEqual(store_memref, memref_value)) return null;
        return try self.encodeValueWithMode(mlir.oraOperationGetOperand(store_op, 0), mode);
    }

    fn tryRecoverDominatingScalarMemrefStoreInBlock(
        self: *Encoder,
        block: mlir.MlirBlock,
        before_op: mlir.MlirOperation,
        memref_value: mlir.MlirValue,
        mode: EncodeMode,
    ) EncodeError!?TrackedMemrefState {
        if (mlir.oraBlockIsNull(block)) return null;
        var current = mlir.oraBlockGetFirstOperation(block);
        var recovered: ?TrackedMemrefState = null;
        while (!mlir.oraOperationIsNull(current) and !mlir.mlirOperationEqual(current, before_op)) {
            if (try self.scalarMemrefStoreValue(current, memref_value, mode)) |stored_value| {
                recovered = .{
                    .value = stored_value,
                    .initialized = self.boolTrue(),
                };
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }
        return recovered;
    }

    fn tryRecoverDominatingScalarMemrefState(
        self: *Encoder,
        load_op: mlir.MlirOperation,
        memref_value: mlir.MlirValue,
        mode: EncodeMode,
    ) EncodeError!?TrackedMemrefState {
        const owner_block = mlir.mlirOperationGetBlock(load_op);
        if (mlir.oraBlockIsNull(owner_block)) return null;

        if (try self.tryRecoverDominatingScalarMemrefStoreInBlock(owner_block, load_op, memref_value, mode)) |state| {
            return state;
        }

        const parent_op = mlir.mlirBlockGetParentOperation(owner_block);
        if (mlir.oraOperationIsNull(parent_op)) return null;
        if (!self.operationNameEq(parent_op, "scf.while")) return null;

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(parent_op);
        if (!mlir.oraBlockIsNull(before_block) and before_block.ptr == owner_block.ptr) {
            const parent_block = mlir.mlirOperationGetBlock(parent_op);
            if (mlir.oraBlockIsNull(parent_block)) return null;
            return try self.tryRecoverDominatingScalarMemrefStoreInBlock(parent_block, parent_op, memref_value, mode);
        }

        return null;
    }

    fn encodeShapedReadFromBase(
        self: *Encoder,
        base: z3.Z3_ast,
        indices: []const z3.Z3_ast,
        index_types: []const mlir.MlirType,
        result_type: mlir.MlirType,
        result_sort: z3.Z3_sort,
    ) EncodeError!z3.Z3_ast {
        var current = base;
        for (indices, index_types) |raw_index, index_type| {
            const current_sort = z3.Z3_get_sort(self.context.ctx, current);
            if (!self.isArraySort(current_sort)) return error.UnsupportedOperation;
            const index_sort = z3.Z3_get_array_sort_domain(self.context.ctx, current_sort);
            const index = try self.coerceTypedAstToSortOrUndef(raw_index, index_type, index_sort, "shaped_read_index", 0);
            current = self.encodeSelect(current, index);
        }
        return try self.coerceTypedAstToSortOrUndef(current, result_type, result_sort, "shaped_read_result", 0);
    }

    fn encodeShapedWriteToBase(
        self: *Encoder,
        base: z3.Z3_ast,
        value: z3.Z3_ast,
        indices: []const z3.Z3_ast,
        index_types: []const mlir.MlirType,
        value_type: mlir.MlirType,
    ) EncodeError!z3.Z3_ast {
        if (indices.len == 0) return value;

        var containers = try self.allocator.alloc(z3.Z3_ast, indices.len);
        defer self.allocator.free(containers);
        var cast_indices = try self.allocator.alloc(z3.Z3_ast, indices.len);
        defer self.allocator.free(cast_indices);

        var cursor = base;
        for (indices, index_types, 0..) |raw_index, index_type, i| {
            const container_sort = z3.Z3_get_sort(self.context.ctx, cursor);
            if (!self.isArraySort(container_sort)) return error.UnsupportedOperation;

            containers[i] = cursor;
            const index_sort = z3.Z3_get_array_sort_domain(self.context.ctx, container_sort);
            cast_indices[i] = try self.coerceTypedAstToSortOrUndef(raw_index, index_type, index_sort, "shaped_write_index", 0);

            if (i + 1 < indices.len) {
                cursor = self.encodeSelect(cursor, cast_indices[i]);
            }
        }

        const leaf_container = containers[indices.len - 1];
        const leaf_sort = z3.Z3_get_sort(self.context.ctx, leaf_container);
        const leaf_range = z3.Z3_get_array_sort_range(self.context.ctx, leaf_sort);
        var updated = self.encodeStore(
            leaf_container,
            cast_indices[indices.len - 1],
            try self.coerceTypedAstToSortOrUndef(value, value_type, leaf_range, "shaped_write_value", 0),
        );

        if (indices.len == 1) return updated;

        var rev_index = indices.len - 1;
        while (rev_index > 0) {
            rev_index -= 1;
            const container = containers[rev_index];
            updated = self.encodeStore(container, cast_indices[rev_index], updated);
        }

        return updated;
    }

    pub fn encodeValueOld(self: *Encoder, mlir_value: mlir.MlirValue) EncodeError!z3.Z3_ast {
        return self.encodeValueWithMode(mlir_value, .Old);
    }

    //===----------------------------------------------------------------------===//
    // type Encoding
    //===----------------------------------------------------------------------===//

    /// Create Z3 bitvector sort of given width
    pub fn mkBitVectorSort(self: *Encoder, width: u32) z3.Z3_sort {
        return z3.Z3_mk_bv_sort(self.context.ctx, width);
    }

    //===----------------------------------------------------------------------===//
    // constant Encoding
    //===----------------------------------------------------------------------===//

    /// Encode integer constant to Z3 bitvector
    pub fn encodeIntegerConstant(self: *Encoder, value: u256, width: u32) EncodeError!z3.Z3_ast {
        const sort = self.mkBitVectorSort(width);
        const narrowed = self.normalizeUnsignedToWidth(value, width);
        // z3_mk_unsigned_int64 only handles 64-bit, so we need to handle larger values
        // for u256, we'll need to use Z3_mk_numeral with string representation
        if (width <= 64) {
            return z3.Z3_mk_unsigned_int64(self.context.ctx, @intCast(narrowed), sort);
        } else {
            // for larger bitvectors, use string representation
            // format as decimal string for Z3_mk_numeral
            const value_str = try std.fmt.allocPrint(self.allocator, "{d}", .{narrowed});
            defer self.allocator.free(value_str);
            const value_z = try self.allocator.dupeSentinel(u8, value_str, 0);
            defer self.allocator.free(value_z);
            return z3.Z3_mk_numeral(self.context.ctx, value_z.ptr, sort);
        }
    }

    /// Encode boolean constant
    pub fn encodeBoolConstant(self: *Encoder, value: bool) z3.Z3_ast {
        return if (value) z3.Z3_mk_true(self.context.ctx) else z3.Z3_mk_false(self.context.ctx);
    }

    //===----------------------------------------------------------------------===//
    // variable Encoding
    //===----------------------------------------------------------------------===//

    /// Create Z3 variable (uninterpreted constant) from name and sort
    pub fn mkVariable(self: *Encoder, name: []const u8, sort: z3.Z3_sort) EncodeError!z3.Z3_ast {
        const name_copy = try self.allocator.dupeSentinel(u8, name, 0);
        errdefer self.allocator.free(name_copy);
        try self.string_storage.append(self.allocator, name_copy[0 .. name.len + 1]);

        const symbol = z3.Z3_mk_string_symbol(self.context.ctx, name_copy);
        const ast = z3.Z3_mk_const(self.context.ctx, symbol, sort);
        try self.addImplicitSortConstraints(ast, sort);
        return ast;
    }

    fn addImplicitSortConstraints(self: *Encoder, ast: z3.Z3_ast, sort: z3.Z3_sort) EncodeError!void {
        const sort_kind = z3.Z3_get_sort_kind(self.context.ctx, sort);
        if (sort_kind != z3.Z3_SEQ_SORT) return;
        try self.addByteSequenceLengthBound(ast);
    }

    fn addByteSequenceLengthBound(self: *Encoder, seq_ast: z3.Z3_ast) EncodeError!void {
        const int_sort = z3.Z3_mk_int_sort(self.context.ctx);
        const max_len = try self.encodeU256NumeralToSort(std.math.maxInt(u256), int_sort);
        const length = z3.Z3_mk_seq_length(self.context.ctx, seq_ast);
        const bounded = z3.Z3_mk_le(self.context.ctx, length, max_len);
        self.addGlobalConstraintWithSource(bounded, .env_assume, "environment assumption (byte-sequence length <= U256_MAX)");
    }

    /// Get or create a global storage symbol for "old" values
    fn getOrCreateOldGlobal(self: *Encoder, name: []const u8, sort: z3.Z3_sort) EncodeError!z3.Z3_ast {
        if (self.global_old_map.get(name)) |existing| {
            // Re-assert old(x) == entry(x) on every access so each annotation
            // query that mentions old(...) carries the linkage constraint,
            // even if the old symbol was materialized by an earlier assertion.
            const entry_symbol_existing = try self.getOrCreateGlobalEntry(name, sort);
            const eq_existing = z3.Z3_mk_eq(self.context.ctx, existing, entry_symbol_existing);
            self.addGlobalConstraintWithSource(eq_existing, .two_state_linkage, "two-state linkage");
            return existing;
        }

        const prefixed = try state_symbols.oldStorageName(self.allocator, name);
        defer self.allocator.free(prefixed);
        const symbol = try self.mkVariable(prefixed, sort);
        const key = try self.allocator.dupe(u8, name);
        try self.global_old_map.put(key, symbol);

        // old(x) is the entry-state value of x; tie it to the entry snapshot.
        const entry_symbol = try self.getOrCreateGlobalEntry(name, sort);
        const eq = z3.Z3_mk_eq(self.context.ctx, symbol, entry_symbol);
        self.addGlobalConstraintWithSource(eq, .two_state_linkage, "two-state linkage");
        return symbol;
    }

    fn getOrCreateGlobalEntry(self: *Encoder, name: []const u8, sort: z3.Z3_sort) EncodeError!z3.Z3_ast {
        if (self.global_entry_map.get(name)) |existing| {
            return existing;
        }

        // If current state doesn't exist yet, create a dedicated entry symbol.
        // getOrCreateGlobal() will reuse this symbol as the initial current state.
        const entry_name = try state_symbols.entryStorageName(self.allocator, name);
        defer self.allocator.free(entry_name);
        const entry_symbol = try self.mkVariable(entry_name, sort);
        const key = try self.allocator.dupe(u8, name);
        try self.global_entry_map.put(key, entry_symbol);
        return entry_symbol;
    }

    fn mkSymbol(self: *Encoder, name: []const u8) EncodeError!z3.Z3_symbol {
        const name_copy = try self.allocator.dupeSentinel(u8, name, 0);
        errdefer self.allocator.free(name_copy);
        try self.string_storage.append(self.allocator, name_copy[0 .. name.len + 1]);
        return z3.Z3_mk_string_symbol(self.context.ctx, name_copy);
    }

    fn freshSymbol(self: *Encoder, sort: z3.Z3_sort, label: []const u8, id: u64) EncodeError!z3.Z3_ast {
        const name = try std.fmt.allocPrint(self.allocator, "undef_{s}_{d}", .{ label, id });
        defer self.allocator.free(name);
        return try self.mkVariable(name, sort);
    }

    fn soundnessLossUndef(
        self: *Encoder,
        sort: z3.Z3_sort,
        label: []const u8,
        id: u64,
        loss: SoundnessLoss,
        detail: []const u8,
    ) EncodeError!z3.Z3_ast {
        self.recordSoundnessLoss(loss, detail);
        return try self.freshSymbol(sort, label, id);
    }

    fn getValueConstUnsigned(self: *Encoder, value: mlir.MlirValue, width: u32) ?u256 {
        if (!mlir.oraValueIsAOpResult(value)) return null;
        const owner = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(owner)) return null;

        const name_ref = mlir.oraOperationGetName(owner);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (!std.mem.eql(u8, op_name, "arith.constant") and !std.mem.eql(u8, op_name, "ora.const")) {
            return null;
        }

        const value_attr = mlir.oraOperationGetAttributeByName(
            owner,
            mlir.oraStringRefCreate("value".ptr, "value".len),
        );
        return self.parseConstAttrValue(value_attr, width);
    }

    fn encodeUnsignedToSort(self: *Encoder, value: u64, sort: z3.Z3_sort) EncodeError!z3.Z3_ast {
        const value_str = try std.fmt.allocPrint(self.allocator, "{d}", .{value});
        defer self.allocator.free(value_str);
        const value_z = try self.allocator.dupeSentinel(u8, value_str, 0);
        defer self.allocator.free(value_z);
        return z3.Z3_mk_numeral(self.context.ctx, value_z.ptr, sort);
    }

    fn encodeU256NumeralToSort(self: *Encoder, value: u256, sort: z3.Z3_sort) EncodeError!z3.Z3_ast {
        const value_str = try std.fmt.allocPrint(self.allocator, "{d}", .{value});
        defer self.allocator.free(value_str);
        const value_z = try self.allocator.dupeSentinel(u8, value_str, 0);
        defer self.allocator.free(value_z);
        return z3.Z3_mk_numeral(self.context.ctx, value_z.ptr, sort);
    }

    fn getOrCreateShapedDimSymbol(self: *Encoder, key: TensorDimKey, result_sort: z3.Z3_sort) EncodeError!z3.Z3_ast {
        if (self.tensor_dim_map.get(key)) |existing| {
            return existing;
        }

        const mode_tag = if (key.is_old) "old" else "cur";
        const dim_tag = if (key.dim_is_constant) "axis" else "value";
        const name = try std.fmt.allocPrint(
            self.allocator,
            "shape_dim_{d}_{s}_{d}_{s}",
            .{ key.source_identity, dim_tag, key.dim_identity, mode_tag },
        );
        defer self.allocator.free(name);
        const dim_ast = try self.mkVariable(name, result_sort);
        try self.tensor_dim_map.put(key, dim_ast);
        return dim_ast;
    }

    fn encodeShapedDimOp(self: *Encoder, mlir_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!z3.Z3_ast {
        const num_results = mlir.oraOperationGetNumResults(mlir_op);
        if (num_results < 1) return error.UnsupportedOperation;
        const result_value = mlir.oraOperationGetResult(mlir_op, 0);
        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRTypeForSymbol(result_type);

        const num_operands = mlir.oraOperationGetNumOperands(mlir_op);
        if (num_operands < 1) return error.InvalidOperandCount;

        const source_value = mlir.oraOperationGetOperand(mlir_op, 0);
        var dim_identity: u256 = 0;
        var dim_is_constant = false;
        var dim_index: ?u256 = null;
        if (num_operands >= 2) {
            const dim_value = mlir.oraOperationGetOperand(mlir_op, 1);
            dim_index = self.getValueConstUnsigned(dim_value, 64);
            if (dim_index) |index| {
                // Axis constants denote the same dimension even when lowering
                // materializes distinct constant operations at each read.
                dim_identity = index;
                dim_is_constant = true;
            } else {
                dim_identity = try self.valueSymbolId(dim_value);
            }
        }

        const source_type = mlir.oraValueGetType(source_value);
        if (!mlir.oraTypeIsNull(source_type) and mlir.oraTypeIsAShaped(source_type)) {
            if (dim_index) |idx| {
                const rank_i64 = mlir.oraShapedTypeGetRank(source_type);
                const rank_u64: u64 = if (rank_i64 > 0) @intCast(rank_i64) else 0;
                if (idx < rank_u64) {
                    const dim_axis: i64 = @intCast(idx);
                    const dim_size = mlir.oraShapedTypeGetDimSize(source_type, dim_axis);
                    if (dim_size >= 0) {
                        return try self.encodeUnsignedToSort(@intCast(dim_size), result_sort);
                    }
                }
            }
        }

        const key = TensorDimKey{
            .source_identity = try self.valueSymbolId(source_value),
            .dim_identity = dim_identity,
            .dim_is_constant = dim_is_constant,
            .is_old = mode == .Old,
        };
        return try self.getOrCreateShapedDimSymbol(key, result_sort);
    }

    fn maybeGuardConstraintWithActivePath(self: *Encoder, constraint: z3.Z3_ast) z3.Z3_ast {
        if (self.return_path_assumptions.items.len == 0) return constraint;
        return self.encodeImplies(self.encodeAnd(self.return_path_assumptions.items), constraint);
    }

    fn addGlobalConstraintWithSource(
        self: *Encoder,
        constraint: z3.Z3_ast,
        source_kind: PendingConstraintSourceKind,
        detail: ?[]const u8,
    ) void {
        const persisted_detail = if (detail) |text|
            self.allocPersistentMessage(text) catch null
        else
            null;
        self.pending_constraints.append(self.allocator, .{
            .ast = constraint,
            .source_kind = source_kind,
            .detail = persisted_detail,
        }) catch {
            self.recordSoundnessLoss(.internal_encoding_failure, "failed to record SMT constraint");
        };
    }

    fn addConstraintWithSource(
        self: *Encoder,
        constraint: z3.Z3_ast,
        source_kind: PendingConstraintSourceKind,
        detail: ?[]const u8,
    ) void {
        self.addGlobalConstraintWithSource(
            self.maybeGuardConstraintWithActivePath(constraint),
            source_kind,
            detail,
        );
    }

    pub fn replayPendingConstraintRecord(self: *Encoder, record: PendingConstraint) !void {
        const detail = if (record.detail) |text|
            try self.persistOwnedString(text)
        else
            null;
        // Replaying under the current path composes guards rather than discarding
        // the original ones: replay_path => captured_constraint. If the captured
        // record was already guarded, this becomes the conjunction of both paths.
        self.addConstraintWithSource(record.ast, record.source_kind, detail);
    }

    fn persistOwnedString(self: *Encoder, text: []const u8) ![]const u8 {
        const dup = try self.allocator.dupe(u8, text);
        try self.string_storage.append(self.allocator, dup);
        return dup;
    }

    fn addObligationWithSource(
        self: *Encoder,
        obligation: z3.Z3_ast,
        imported_callee_name: ?[]const u8,
        imported_source_fact_id: ?u32,
        source_kind: PendingObligationSourceKind,
    ) void {
        const guarded_obligation = if (self.return_path_assumptions.items.len == 0)
            obligation
        else
            self.encodeImplies(self.encodeAnd(self.return_path_assumptions.items), obligation);
        const stored_callee_name = if (imported_callee_name) |name|
            self.persistOwnedString(name) catch blk: {
                self.recordSoundnessLoss(.internal_encoding_failure, "failed to persist imported callee obligation name");
                break :blk null;
            }
        else
            null;
        // Loop replay captures the prefix at the checkpoint, including inside
        // a branch; a later call's absent return cannot erase this obligation.
        var staged = guarded_obligation;
        if (self.obligation_prefix) |prefix| {
            var condition = prefix;
            for (self.branch_merge_constraints.items) |record| condition = self.encodeAnd(&.{ condition, record.ast });
            for (self.pending_constraints.items) |record| condition = self.encodeAnd(&.{ condition, record.ast });
            staged = self.encodeImplies(condition, staged);
        }
        self.pending_obligations.append(self.allocator, .{
            .ast = staged,
            .imported_callee_name = stored_callee_name,
            .imported_source_fact_id = imported_source_fact_id,
            .source_kind = source_kind,
        }) catch {
            self.recordSoundnessLoss(.internal_encoding_failure, "failed to record SMT obligation");
        };
    }

    fn addObligationWithImportedCallee(self: *Encoder, obligation: z3.Z3_ast, imported_callee_name: ?[]const u8) void {
        self.addObligationWithSource(
            obligation,
            imported_callee_name,
            null,
            if (imported_callee_name != null) .imported_callee_obligation else .local,
        );
    }

    fn addImportedCalleeEnsures(
        self: *Encoder,
        obligation: z3.Z3_ast,
        imported_callee_name: []const u8,
        imported_source_fact_id: ?u32,
    ) void {
        self.addObligationWithSource(obligation, imported_callee_name, imported_source_fact_id, .imported_callee_ensures);
    }

    pub fn addCalleePrecondition(
        self: *Encoder,
        obligation: z3.Z3_ast,
        callee_name: []const u8,
        imported_source_fact_id: ?u32,
    ) void {
        self.addObligationWithSource(obligation, callee_name, imported_source_fact_id, .callee_precondition);
    }

    fn addCalleePreconditions(
        self: *Encoder,
        obligations: []const z3.Z3_ast,
        source_fact_ids: []const ?u32,
        callee_name: []const u8,
    ) void {
        if (obligations.len != source_fact_ids.len) {
            self.recordSoundnessLoss(.internal_encoding_failure, "callee precondition source identities are incomplete");
            return;
        }
        for (obligations, source_fact_ids) |obligation, source_fact_id| {
            self.addCalleePrecondition(obligation, callee_name, source_fact_id);
        }
    }

    fn addObligation(self: *Encoder, obligation: z3.Z3_ast) void {
        self.addObligationWithSource(obligation, null, null, .local);
    }

    pub fn takeConstraints(self: *Encoder, allocator: std.mem.Allocator) ![]z3.Z3_ast {
        const records = try self.takeConstraintRecords(allocator);
        defer if (records.len > 0) allocator.free(records);
        if (records.len == 0) return &[_]z3.Z3_ast{};
        const slice = try allocator.alloc(z3.Z3_ast, records.len);
        for (records, 0..) |record, idx| slice[idx] = record.ast;
        return slice;
    }

    pub fn takeConstraintRecords(self: *Encoder, allocator: std.mem.Allocator) ![]PendingConstraint {
        if (self.pending_constraints.items.len == 0) return &[_]PendingConstraint{};
        const slice = try allocator.dupe(PendingConstraint, self.pending_constraints.items);
        self.pending_constraints.clearRetainingCapacity();
        return slice;
    }

    pub fn takeConstraintRecordsForBranchMerge(self: *Encoder, allocator: std.mem.Allocator) !BranchMergeConstraintScope {
        const start_index = self.branch_merge_constraints.items.len;
        if (self.pending_constraints.items.len == 0) {
            return .{
                .start_index = start_index,
                .records = &[_]PendingConstraint{},
            };
        }

        const records = try allocator.dupe(PendingConstraint, self.pending_constraints.items);
        errdefer allocator.free(records);
        try self.branch_merge_constraints.appendSlice(self.allocator, records);
        self.pending_constraints.clearRetainingCapacity();
        return .{
            .start_index = start_index,
            .records = records,
        };
    }

    pub fn restoreBranchMergeConstraintScope(self: *Encoder, scope: BranchMergeConstraintScope) !void {
        if (scope.start_index >= self.branch_merge_constraints.items.len) return;
        const records = self.branch_merge_constraints.items[scope.start_index..];
        try self.pending_constraints.appendSlice(self.allocator, records);
        self.branch_merge_constraints.shrinkRetainingCapacity(scope.start_index);
    }

    pub fn takeObligations(self: *Encoder, allocator: std.mem.Allocator) ![]z3.Z3_ast {
        const records = try self.takeObligationRecords(allocator);
        defer if (records.len > 0) allocator.free(records);
        if (records.len == 0) return &[_]z3.Z3_ast{};
        const slice = try allocator.alloc(z3.Z3_ast, records.len);
        for (records, 0..) |record, idx| slice[idx] = record.ast;
        return slice;
    }

    pub fn takeObligationRecords(self: *Encoder, allocator: std.mem.Allocator) ![]PendingObligation {
        if (self.pending_obligations.items.len == 0) return &[_]PendingObligation{};
        const slice = try allocator.dupe(PendingObligation, self.pending_obligations.items);
        self.pending_obligations.clearRetainingCapacity();
        return slice;
    }

    fn getOrCreateGlobal(self: *Encoder, name: []const u8, sort: z3.Z3_sort) EncodeError!z3.Z3_ast {
        if (self.global_map.get(name)) |existing| {
            return existing;
        }

        // If old(name) was encoded first, reuse the entry snapshot as the
        // initial current-state value.
        if (self.global_entry_map.get(name)) |entry_symbol| {
            const key = try self.allocator.dupe(u8, name);
            errdefer self.allocator.free(key);
            try self.global_map.put(key, entry_symbol);
            return entry_symbol;
        }

        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);

        const global_name = try state_symbols.currentStorageName(self.allocator, name);
        defer self.allocator.free(global_name);
        const ast = try self.mkVariable(global_name, sort);
        try self.global_map.put(key, ast);

        const entry_key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(entry_key);
        try self.global_entry_map.put(entry_key, ast);
        return ast;
    }

    /// Called only at a fresh function entry by the authenticated lifecycle
    /// provider. Never constrain a post-write value or infer a carrier width.
    pub fn lifecycleEntry(self: *Encoder, name: []const u8, ty: mlir.MlirType, width: u16, minimum: u256, maximum: u256) !struct { value: z3.Z3_ast, fact: z3.Z3_ast } {
        if (self.global_map.contains(name) or self.global_entry_map.contains(name)) return error.LifecycleEntryAlreadyBound;
        const sort = try self.encodeMLIRType(ty);
        if (width == 0 or width > 256 or z3.Z3_get_sort_kind(self.context.ctx, sort) != z3.Z3_BV_SORT or
            z3.Z3_get_bv_sort_size(self.context.ctx, sort) != width) return error.LifecycleEntrySortMismatch;
        if (minimum > maximum or (width < 256 and maximum >> @intCast(width) != 0)) return error.LifecycleEntryBoundsMismatch;
        const value = try self.getOrCreateGlobal(name, sort);
        if (self.global_entry_map.get(name) != value) return error.LifecycleEntryIdentityMismatch;
        const low = try self.encodeU256NumeralToSort(minimum, sort);
        const high = try self.encodeU256NumeralToSort(maximum, sort);
        var bounds = [_]z3.Z3_ast{ z3.Z3_mk_bvuge(self.context.ctx, value, low), z3.Z3_mk_bvule(self.context.ctx, value, high) };
        const fact = z3.Z3_mk_and(self.context.ctx, bounds.len, &bounds);
        try self.context.checkNoError();
        return .{ .value = value, .fact = fact };
    }

    fn getOrCreateEnv(self: *Encoder, name: []const u8, sort: z3.Z3_sort) EncodeError!z3.Z3_ast {
        if (self.env_map.get(name)) |existing| {
            return existing;
        }
        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);

        const env_name = try std.fmt.allocPrint(self.allocator, "env_{s}", .{name});
        defer self.allocator.free(env_name);
        const ast = try self.mkVariable(env_name, sort);
        try self.env_map.put(key, ast);
        return ast;
    }

    const EvmEnvOp = struct {
        op_name: []const u8,
        env_name: []const u8,
        expected_bv_bits: u32,
    };

    const evm_env_ops = [_]EvmEnvOp{
        .{ .op_name = "ora.evm.origin", .env_name = "evm_origin", .expected_bv_bits = 160 },
        .{ .op_name = "ora.evm.caller", .env_name = "evm_caller", .expected_bv_bits = 160 },
        .{ .op_name = "ora.evm.gasprice", .env_name = "evm_gasprice", .expected_bv_bits = 256 },
        .{ .op_name = "ora.evm.callvalue", .env_name = "evm_callvalue", .expected_bv_bits = 256 },
        .{ .op_name = "ora.evm.gas", .env_name = "evm_gas", .expected_bv_bits = 256 },
        .{ .op_name = "ora.evm.timestamp", .env_name = "evm_timestamp", .expected_bv_bits = 256 },
        .{ .op_name = "ora.evm.number", .env_name = "evm_number", .expected_bv_bits = 256 },
        .{ .op_name = "ora.evm.coinbase", .env_name = "evm_coinbase", .expected_bv_bits = 160 },
        .{ .op_name = "ora.evm.difficulty", .env_name = "evm_difficulty", .expected_bv_bits = 256 },
        .{ .op_name = "ora.evm.prevrandao", .env_name = "evm_prevrandao", .expected_bv_bits = 256 },
        .{ .op_name = "ora.evm.gaslimit", .env_name = "evm_gaslimit", .expected_bv_bits = 256 },
        .{ .op_name = "ora.evm.chainid", .env_name = "evm_chainid", .expected_bv_bits = 256 },
        .{ .op_name = "ora.evm.basefee", .env_name = "evm_basefee", .expected_bv_bits = 256 },
    };

    fn envEntryForEvmOp(op_name: []const u8) ?EvmEnvOp {
        inline for (evm_env_ops) |entry| {
            if (std.mem.eql(u8, op_name, entry.op_name)) return entry;
        }
        return null;
    }

    fn encodeEvmEnvOp(self: *Encoder, mlir_op: mlir.MlirOperation, entry: EvmEnvOp) EncodeError!z3.Z3_ast {
        const num_results = mlir.oraOperationGetNumResults(mlir_op);
        if (num_results < 1) return error.UnsupportedOperation;

        const result_value = mlir.oraOperationGetResult(mlir_op, 0);
        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRType(result_type);
        if (z3.Z3_get_sort_kind(self.context.ctx, result_sort) != z3.Z3_BV_SORT) return error.UnsupportedOperation;
        const actual_bits: u32 = @intCast(z3.Z3_get_bv_sort_size(self.context.ctx, result_sort));
        if (actual_bits != entry.expected_bv_bits) return error.UnsupportedOperation;
        if (std.mem.eql(u8, entry.env_name, "evm_gas")) {
            // GAS observations use a reserved namespace; only reuse the same SSA result.
            const name = try std.fmt.allocPrint(self.allocator, "$ora.evm.gas.{d}", .{try self.valueSymbolId(result_value)});
            defer self.allocator.free(name);
            return self.getOrCreateEnv(name, result_sort);
        }
        const env = try self.getOrCreateEnv(entry.env_name, result_sort);
        if (std.mem.eql(u8, entry.env_name, "evm_caller")) {
            const zero = try self.encodeIntegerConstant(0, actual_bits);
            const non_zero = z3.Z3_mk_not(self.context.ctx, z3.Z3_mk_eq(self.context.ctx, env, zero));
            self.addGlobalConstraintWithSource(non_zero, .env_assume, "environment assumption (msg.sender != ZERO_ADDRESS)");
        }
        return env;
    }

    const PrecompileOp = struct {
        op_name: []const u8,
        symbol_name: []const u8,
        expected_operand_count: usize,
        expected_bv_bits: ?u32,
    };

    const precompile_ops = [_]PrecompileOp{
        .{ .op_name = "ora.precompile.ecrecover", .symbol_name = "precompile_ecrecover", .expected_operand_count = 4, .expected_bv_bits = 160 },
        .{ .op_name = "ora.precompile.sha256", .symbol_name = "precompile_sha256", .expected_operand_count = 1, .expected_bv_bits = 256 },
        .{ .op_name = "ora.precompile.ripemd160", .symbol_name = "precompile_ripemd160", .expected_operand_count = 1, .expected_bv_bits = 160 },
        .{ .op_name = "ora.precompile.identity", .symbol_name = "precompile_identity", .expected_operand_count = 1, .expected_bv_bits = null },
        .{ .op_name = "ora.precompile.modexp", .symbol_name = "precompile_modexp", .expected_operand_count = 3, .expected_bv_bits = 256 },
        .{ .op_name = "ora.precompile.ecadd", .symbol_name = "precompile_ecadd", .expected_operand_count = 4, .expected_bv_bits = 256 },
        .{ .op_name = "ora.precompile.ecmul", .symbol_name = "precompile_ecmul", .expected_operand_count = 3, .expected_bv_bits = 256 },
        .{ .op_name = "ora.precompile.ecpairing", .symbol_name = "precompile_ecpairing", .expected_operand_count = 1, .expected_bv_bits = 256 },
        .{ .op_name = "ora.precompile.blake2f", .symbol_name = "precompile_blake2f", .expected_operand_count = 6, .expected_bv_bits = 256 },
    };

    fn precompileEntryForOp(op_name: []const u8) ?PrecompileOp {
        inline for (precompile_ops) |entry| {
            if (std.mem.eql(u8, op_name, entry.op_name)) return entry;
        }
        return null;
    }

    fn encodePrecompileOp(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        entry: PrecompileOp,
        operands: []const z3.Z3_ast,
    ) EncodeError!z3.Z3_ast {
        const num_results = mlir.oraOperationGetNumResults(mlir_op);
        if (num_results < 1) return error.UnsupportedOperation;
        if (operands.len != entry.expected_operand_count) return error.UnsupportedOperation;

        const result_value = mlir.oraOperationGetResult(mlir_op, 0);
        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRTypeForSymbol(result_type);
        if (entry.expected_bv_bits) |expected_bits| {
            if (z3.Z3_get_sort_kind(self.context.ctx, result_sort) != z3.Z3_BV_SORT) return error.UnsupportedOperation;
            const actual_bits: u32 = @intCast(z3.Z3_get_bv_sort_size(self.context.ctx, result_sort));
            if (actual_bits != expected_bits) return error.UnsupportedOperation;
        }

        var domain = try self.allocator.alloc(z3.Z3_sort, operands.len);
        defer self.allocator.free(domain);
        for (operands, 0..) |operand, index| {
            domain[index] = z3.Z3_get_sort(self.context.ctx, operand);
        }

        const symbol = try self.mkSymbol(entry.symbol_name);
        const decl = z3.Z3_mk_func_decl(self.context.ctx, symbol, @intCast(domain.len), domain.ptr, result_sort);
        return z3.Z3_mk_app(self.context.ctx, decl, @intCast(operands.len), operands.ptr);
    }

    fn encodeKeccak256Op(self: *Encoder, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation) EncodeError!z3.Z3_ast {
        if (operands.len < 1) return error.InvalidOperandCount;
        const num_results = mlir.oraOperationGetNumResults(mlir_op);
        if (num_results < 1) return error.UnsupportedOperation;

        const result_value = mlir.oraOperationGetResult(mlir_op, 0);
        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRType(result_type);
        const domain = [_]z3.Z3_sort{z3.Z3_get_sort(self.context.ctx, operands[0])};
        const symbol = z3.Z3_mk_string_symbol(self.context.ctx, "keccak256");
        const decl = z3.Z3_mk_func_decl(self.context.ctx, symbol, @intCast(domain.len), domain[0..].ptr, result_sort);
        return z3.Z3_mk_app(self.context.ctx, decl, 1, &[_]z3.Z3_ast{operands[0]});
    }

    fn encodeComputedStorageDeriveOp(self: *Encoder, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation) EncodeError!z3.Z3_ast {
        const num_results = mlir.oraOperationGetNumResults(mlir_op);
        if (num_results < 1) return error.UnsupportedOperation;

        const result_value = mlir.oraOperationGetResult(mlir_op, 0);
        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRType(result_type);
        if (z3.Z3_get_sort_kind(self.context.ctx, result_sort) != z3.Z3_BV_SORT) return error.UnsupportedOperation;

        const namespace_attr = mlir.oraOperationGetAttributeByName(
            mlir_op,
            mlir.oraStringRefCreate("namespace_hash".ptr, "namespace_hash".len),
        );
        const namespace_hash = self.parseConstAttrValue(namespace_attr, 256) orelse return error.UnsupportedOperation;
        const namespace_ast = try self.encodeU256NumeralToSort(namespace_hash, result_sort);

        var args = try self.allocator.alloc(z3.Z3_ast, operands.len + 1);
        defer self.allocator.free(args);
        args[0] = namespace_ast;
        if (operands.len > 0) @memcpy(args[1..], operands);

        var domain = try self.allocator.alloc(z3.Z3_sort, args.len);
        defer self.allocator.free(domain);
        for (args, 0..) |arg, index| {
            domain[index] = z3.Z3_get_sort(self.context.ctx, arg);
        }

        const symbol = try self.mkSymbol("computed_storage_slot");
        const decl = z3.Z3_mk_func_decl(self.context.ctx, symbol, @intCast(domain.len), domain.ptr, result_sort);
        const slot = z3.Z3_mk_app(self.context.ctx, decl, @intCast(args.len), args.ptr);
        try self.recordComputedStorageSlotModel(slot, namespace_hash, operands);
        try self.recordComputedStorageValueModel(result_value, slot, .derived, namespace_hash, operands);
        return slot;
    }

    fn recordComputedStorageSlotModel(self: *Encoder, slot: z3.Z3_ast, namespace_hash: u256, keys: []const z3.Z3_ast) EncodeError!void {
        try self.recordComputedStorageSlotModelWithKind(slot, .derived, namespace_hash, keys);
    }

    fn z3AstId(self: *Encoder, ast: z3.Z3_ast) u64 {
        return @intCast(z3.Z3_get_ast_id(self.context.ctx, ast));
    }

    fn indexComputedStorageSlotModel(self: *Encoder, model_id: u64, slot: z3.Z3_ast) EncodeError!void {
        const direct_id = self.z3AstId(slot);
        if (!self.computed_storage_slot_model_index.contains(direct_id)) {
            try self.computed_storage_slot_model_index.put(direct_id, model_id);
        }

        const simplified = z3.Z3_simplify(self.context.ctx, slot);
        const simplified_id = self.z3AstId(simplified);
        if (!self.computed_storage_slot_model_index.contains(simplified_id)) {
            try self.computed_storage_slot_model_index.put(simplified_id, model_id);
        }
    }

    fn computedStorageSlotModelIdForAst(self: *Encoder, slot: z3.Z3_ast) ?u64 {
        if (self.computed_storage_slot_model_index.get(self.z3AstId(slot))) |model_id| return model_id;

        const simplified = z3.Z3_simplify(self.context.ctx, slot);
        if (self.computed_storage_slot_model_index.get(self.z3AstId(simplified))) |model_id| return model_id;

        return null;
    }

    fn recordComputedStorageSlotModelWithKind(self: *Encoder, slot: z3.Z3_ast, kind: ComputedStorageModelKind, namespace_hash: u256, keys: []const z3.Z3_ast) EncodeError!void {
        if (self.computedStorageSlotModelIdForAst(slot) != null) return;
        const slot_id = self.z3AstId(slot);
        const owned_keys = try self.allocator.dupe(z3.Z3_ast, keys);
        errdefer self.allocator.free(owned_keys);
        try self.computed_storage_slot_models.put(slot_id, .{
            .slot = slot,
            .kind = kind,
            .namespace_hash = namespace_hash,
            .keys = owned_keys,
        });
        try self.indexComputedStorageSlotModel(slot_id, slot);
    }

    fn computedStorageRootName(self: *Encoder, model: ComputedStorageSlotModel) EncodeError![]const u8 {
        var buffer = std.Io.Writer.Allocating.init(self.allocator);
        errdefer buffer.deinit();
        const writer = &buffer.writer;
        const kind_tag: []const u8 = switch (model.kind) {
            .derived => "derived",
            .parameter => "param",
        };
        writer.print("$computed_storage:{s}:{d}:keys{d}", .{ kind_tag, model.namespace_hash, model.keys.len }) catch return error.OutOfMemory;
        for (model.keys) |key| {
            const sort = z3.Z3_get_sort(self.context.ctx, key);
            const kind = z3.Z3_get_sort_kind(self.context.ctx, sort);
            writer.print(":k{d}", .{@as(u32, @intCast(kind))}) catch return error.OutOfMemory;
            if (kind == z3.Z3_BV_SORT) {
                writer.print("b{d}", .{z3.Z3_get_bv_sort_size(self.context.ctx, sort)}) catch return error.OutOfMemory;
            } else {
                const sort_ast = z3.Z3_sort_to_ast(self.context.ctx, sort);
                writer.print("s{x}", .{@intFromPtr(sort_ast)}) catch return error.OutOfMemory;
            }
        }
        return try buffer.toOwnedSlice();
    }

    fn computedStorageRootSort(self: *Encoder, model: ComputedStorageSlotModel) z3.Z3_sort {
        const word_sort = self.mkBitVectorSort(256);
        var sort = z3.Z3_mk_array_sort(self.context.ctx, word_sort, word_sort);
        var index = model.keys.len;
        while (index > 0) {
            index -= 1;
            const key_sort = z3.Z3_get_sort(self.context.ctx, model.keys[index]);
            sort = z3.Z3_mk_array_sort(self.context.ctx, key_sort, sort);
        }
        return sort;
    }

    fn getComputedStorageRoot(self: *Encoder, model: ComputedStorageSlotModel, mode: EncodeMode) EncodeError!z3.Z3_ast {
        const name = try self.computedStorageRootName(model);
        defer self.allocator.free(name);
        const sort = self.computedStorageRootSort(model);
        if (mode == .Old) return try self.getOrCreateOldGlobal(name, sort);
        return try self.getOrCreateGlobal(name, sort);
    }

    fn updateComputedStorageRoot(self: *Encoder, model: ComputedStorageSlotModel, value: z3.Z3_ast) EncodeError!void {
        const name = try self.computedStorageRootName(model);
        defer self.allocator.free(name);
        _ = try self.getOrCreateGlobal(name, self.computedStorageRootSort(model));
        if (self.global_map.getPtr(name)) |existing| {
            existing.* = value;
            try self.markGlobalSlotWritten(name);
        }
    }

    fn computedStorageSelect(self: *Encoder, root: z3.Z3_ast, model: ComputedStorageSlotModel, offset: z3.Z3_ast) z3.Z3_ast {
        var cursor = root;
        for (model.keys) |key| {
            cursor = self.encodeSelect(cursor, key);
        }
        return self.encodeSelect(cursor, offset);
    }

    fn computedStorageStore(self: *Encoder, root: z3.Z3_ast, model: ComputedStorageSlotModel, offset: z3.Z3_ast, value: z3.Z3_ast) EncodeError!z3.Z3_ast {
        var containers = try self.allocator.alloc(z3.Z3_ast, model.keys.len + 1);
        defer self.allocator.free(containers);
        containers[0] = root;

        var cursor = root;
        for (model.keys, 0..) |key, index| {
            cursor = self.encodeSelect(cursor, key);
            containers[index + 1] = cursor;
        }

        var updated = self.encodeStore(cursor, offset, value);
        var index = model.keys.len;
        while (index > 0) {
            index -= 1;
            updated = self.encodeStore(containers[index], model.keys[index], updated);
        }
        return updated;
    }

    fn computedStorageSlotModelForAst(self: *Encoder, slot: z3.Z3_ast) ?ComputedStorageSlotModel {
        const model_id = self.computedStorageSlotModelIdForAst(slot) orelse return null;
        if (self.computed_storage_slot_models.get(model_id)) |model| return model;
        return null;
    }

    fn functionMentionsComputedStorageParam(self: *Encoder, func_op: mlir.MlirOperation, arg_index: usize) bool {
        _ = self;
        const attrs = [_][]const u8{ "ora.write_slots", "ora.read_slots", "ora.modifies_slots" };
        var pattern_buf: [64]u8 = undefined;
        const pattern = std.fmt.bufPrint(&pattern_buf, "$computed_storage[param#{d}]", .{arg_index}) catch return false;

        for (attrs) |attr_name| {
            const attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate(attr_name.ptr, attr_name.len));
            if (mlir.oraAttributeIsNull(attr)) continue;
            const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(attr));
            for (0..count) |index| {
                const elem = mlir.oraArrayAttrGetElement(attr, @intCast(index));
                if (mlir.oraAttributeIsNull(elem)) continue;
                const value = mlir.oraStringAttrGetValue(elem);
                if (value.data == null or value.length == 0) continue;
                if (std.mem.indexOf(u8, value.data[0..value.length], pattern) != null) return true;
            }
        }

        return false;
    }

    fn recoverComputedStorageParameterModel(self: *Encoder, slot_value: mlir.MlirValue, slot_ast: z3.Z3_ast) EncodeError!?ComputedStorageSlotModel {
        if (!mlir.mlirValueIsABlockArgument(slot_value)) return null;

        const owner_block = mlir.mlirBlockArgumentGetOwner(slot_value);
        if (mlir.oraBlockIsNull(owner_block)) return null;
        const parent_op = mlir.mlirBlockGetParentOperation(owner_block);
        if (mlir.oraOperationIsNull(parent_op)) return null;

        const op_name_ref = mlir.oraOperationGetName(parent_op);
        defer @import("mlir_c_api").freeStringRef(op_name_ref);
        const op_name = if (op_name_ref.data == null or op_name_ref.length == 0)
            ""
        else
            op_name_ref.data[0..op_name_ref.length];
        if (!std.mem.eql(u8, op_name, "func.func") and !std.mem.eql(u8, op_name, "ora.func_decl")) return null;

        const arg_index: usize = @intCast(mlir.mlirBlockArgumentGetArgNumber(slot_value));
        if (!self.functionMentionsComputedStorageParam(parent_op, arg_index)) return null;

        // Parameter-backed slots are a distinct logical storage root from
        // derived namespace slots. The namespace hash is intentionally unused
        // here; computedStorageRootName includes kind=.parameter, so hash zero
        // cannot alias a real derived namespace whose hash happens to be zero.
        const keys = [_]z3.Z3_ast{slot_ast};
        try self.recordComputedStorageSlotModelWithKind(slot_ast, .parameter, 0, keys[0..]);
        try self.recordComputedStorageValueModel(slot_value, slot_ast, .parameter, 0, keys[0..]);
        return self.computedStorageSlotModelForAst(slot_ast);
    }

    fn recoverOrCreateComputedStorageSlotModel(self: *Encoder, slot_value: mlir.MlirValue, slot_ast: z3.Z3_ast) EncodeError!ComputedStorageSlotModel {
        if (self.computedStorageSlotModelForAst(slot_ast)) |model| return model;
        if (self.computedStorageSlotModelForValue(slot_value)) |model| return model;
        if (try self.recoverComputedStorageParameterModel(slot_value, slot_ast)) |model| return model;

        return error.UnsupportedOperation;
    }

    fn encodeComputedStorageWordLoad(self: *Encoder, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!z3.Z3_ast {
        if (operands.len < 2) return error.InvalidOperandCount;
        const num_results = mlir.oraOperationGetNumResults(mlir_op);
        if (num_results < 1) return error.UnsupportedOperation;
        const result_value = mlir.oraOperationGetResult(mlir_op, 0);
        const result_sort = try self.encodeMLIRType(mlir.oraValueGetType(result_value));
        if (!self.verify_state) {
            return try self.soundnessLossUndef(result_sort, "computed_storage_word_load", @intFromPtr(mlir_op.ptr), .user_disabled_state_verification, "state verification is disabled; computed storage loads are unknown");
        }
        const slot_value = mlir.oraOperationGetOperand(mlir_op, 0);
        const model = self.recoverOrCreateComputedStorageSlotModel(slot_value, operands[0]) catch
            return try self.soundnessLossUndef(result_sort, "computed_storage_word_load", @intFromPtr(mlir_op.ptr), .inexact_state_summary, "computed storage slot model could not be recovered");
        const root = try self.getComputedStorageRoot(model, mode);
        return try self.coerceTypedAstToSortOrUndef(
            self.computedStorageSelect(root, model, operands[1]),
            mlir.oraValueGetType(result_value),
            result_sort,
            "computed_storage_word_load",
            @intFromPtr(mlir_op.ptr),
        );
    }

    fn encodeComputedStorageWordStore(self: *Encoder, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!z3.Z3_ast {
        if (operands.len < 3) return error.InvalidOperandCount;
        if (!self.verify_state) {
            self.recordSoundnessLoss(.user_disabled_state_verification, "state verification is disabled; computed storage stores are not modeled");
            return operands[2];
        }
        const slot_value = mlir.oraOperationGetOperand(mlir_op, 0);
        const model = self.recoverOrCreateComputedStorageSlotModel(slot_value, operands[0]) catch {
            self.recordSoundnessLoss(.inexact_state_summary, "computed storage slot model could not be recovered");
            return operands[2];
        };
        if (mode == .Old) return operands[2];
        const root = try self.getComputedStorageRoot(model, mode);
        const stored = try self.computedStorageStore(root, model, operands[1], operands[2]);
        try self.updateComputedStorageRoot(model, stored);
        return operands[2];
    }

    fn encodeComputedStorageRangeErase(self: *Encoder, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!z3.Z3_ast {
        if (operands.len < 1) return error.InvalidOperandCount;
        const placeholder = operands[0];
        if (!self.verify_state) {
            self.recordSoundnessLoss(.user_disabled_state_verification, "state verification is disabled; computed storage range erases are not modeled");
            return placeholder;
        }
        const slot_value = mlir.oraOperationGetOperand(mlir_op, 0);
        const model = self.recoverOrCreateComputedStorageSlotModel(slot_value, operands[0]) catch {
            self.recordSoundnessLoss(.inexact_state_summary, "computed storage slot model could not be recovered");
            return placeholder;
        };
        if (mode == .Old) return placeholder;
        var root = try self.getComputedStorageRoot(model, mode);
        const word_count_attr = mlir.oraOperationGetAttributeByName(
            mlir_op,
            mlir.oraStringRefCreate("word_count".ptr, "word_count".len),
        );
        const len = self.parseConstAttrValue(word_count_attr, 64) orelse {
            self.recordSoundnessLoss(.inexact_state_summary, "computed storage range erase is missing a bounded word_count attribute");
            return placeholder;
        };
        if (len > max_computed_storage_erase_smt_words) {
            self.recordSoundnessLoss(.inexact_state_summary, "computed storage range erase length exceeds SMT expansion limit");
            return placeholder;
        }

        const offset_sort = self.mkBitVectorSort(256);
        const zero = try self.encodeU256NumeralToSort(0, self.mkBitVectorSort(256));
        var offset: u256 = 0;
        while (offset < len) : (offset += 1) {
            const offset_ast = try self.encodeU256NumeralToSort(offset, offset_sort);
            root = try self.computedStorageStore(root, model, offset_ast, zero);
        }
        try self.updateComputedStorageRoot(model, root);
        return placeholder;
    }

    fn constIndexValue(self: *Encoder, value: mlir.MlirValue) ?u256 {
        if (self.tryGetConstIntValue(value)) |constant| return constant;
        if (!mlir.oraValueIsAOpResult(value)) return null;
        const owner = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(owner)) return null;
        const name_ref = mlir.oraOperationGetName(owner);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];
        if (!std.mem.eql(u8, op_name, "arith.index_cast") and
            !std.mem.eql(u8, op_name, "arith.index_castui") and
            !std.mem.eql(u8, op_name, "arith.index_castsi"))
        {
            return null;
        }
        if (mlir.oraOperationGetNumOperands(owner) < 1) return null;
        return self.tryGetConstIntValue(mlir.oraOperationGetOperand(owner, 0));
    }

    fn tryRecoverDominatingIndexedMemrefLoadValue(self: *Encoder, value: mlir.MlirValue, mode: EncodeMode) EncodeError!?z3.Z3_ast {
        if (!mlir.oraValueIsAOpResult(value)) return null;
        const load_op = mlir.oraOpResultGetOwner(value);
        if (!self.operationNameEq(load_op, "memref.load")) return null;
        if (mlir.oraOperationGetNumOperands(load_op) != 2) return null;

        const memref_value = mlir.oraOperationGetOperand(load_op, 0);
        const load_index = self.constIndexValue(mlir.oraOperationGetOperand(load_op, 1)) orelse return null;
        const owner_block = mlir.mlirOperationGetBlock(load_op);
        if (mlir.oraBlockIsNull(owner_block)) return null;

        var recovered: ?z3.Z3_ast = null;
        var current = mlir.oraBlockGetFirstOperation(owner_block);
        while (!mlir.oraOperationIsNull(current) and !mlir.mlirOperationEqual(current, load_op)) {
            if (self.operationNameEq(current, "memref.store") and mlir.oraOperationGetNumOperands(current) == 3) {
                const store_memref = mlir.oraOperationGetOperand(current, 1);
                if (mlir.mlirValueEqual(store_memref, memref_value)) {
                    const store_index = self.constIndexValue(mlir.oraOperationGetOperand(current, 2));
                    if (store_index != null and store_index.? == load_index) {
                        recovered = try self.encodeValueWithMode(mlir.oraOperationGetOperand(current, 0), mode);
                    }
                }
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }
        return recovered;
    }

    fn encodeComputedStorageRangeEraseOp(self: *Encoder, mlir_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!z3.Z3_ast {
        if (mlir.oraOperationGetNumOperands(mlir_op) < 1) return error.InvalidOperandCount;
        const slot_value = mlir.oraOperationGetOperand(mlir_op, 0);
        var operands = [_]z3.Z3_ast{
            (try self.tryRecoverDominatingIndexedMemrefLoadValue(slot_value, mode)) orelse try self.encodeValueWithMode(slot_value, mode),
        };
        return try self.encodeComputedStorageRangeErase(operands[0..], mlir_op, mode);
    }

    //===----------------------------------------------------------------------===//
    // arithmetic Operations
    //===----------------------------------------------------------------------===//

    /// Encode arithmetic operation (add, sub, mul, div, rem)
    pub fn encodeArithmeticOp(
        self: *Encoder,
        op: ArithmeticOp,
        lhs: z3.Z3_ast,
        rhs: z3.Z3_ast,
    ) !z3.Z3_ast {
        return switch (op) {
            .Add => z3.Z3_mk_bv_add(self.context.ctx, lhs, rhs),
            .Sub => z3.Z3_mk_bv_sub(self.context.ctx, lhs, rhs),
            .Mul => z3.Z3_mk_bv_mul(self.context.ctx, lhs, rhs),
            .DivUnsigned => self.encodeUnsignedDivTotal(lhs, rhs),
            .RemUnsigned => self.encodeUnsignedRemTotal(lhs, rhs),
            .DivSigned => self.encodeSignedDivTotal(lhs, rhs),
            .RemSigned => self.encodeSignedRemTotal(lhs, rhs),
        };
    }

    fn signedMinIntAst(self: *Encoder, sort: z3.Z3_sort) z3.Z3_ast {
        const width = z3.Z3_get_bv_sort_size(self.context.ctx, sort);
        const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, sort);
        const shift_amount = z3.Z3_mk_unsigned_int64(self.context.ctx, width - 1, sort);
        return z3.Z3_mk_bvshl(self.context.ctx, one, shift_amount);
    }

    fn signedMinDivNegOneCondition(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast, sort: z3.Z3_sort) z3.Z3_ast {
        const min_int = self.signedMinIntAst(sort);
        const neg_one = z3.Z3_mk_numeral(self.context.ctx, "-1", sort);
        const lhs_is_min = z3.Z3_mk_eq(self.context.ctx, lhs, min_int);
        const rhs_is_neg_one = z3.Z3_mk_eq(self.context.ctx, rhs, neg_one);
        return z3.Z3_mk_and(self.context.ctx, 2, &[_]z3.Z3_ast{ lhs_is_min, rhs_is_neg_one });
    }

    fn encodeUnsignedDivTotal(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        const divisor_zero = z3.Z3_mk_eq(self.context.ctx, rhs, zero);
        const raw = z3.Z3_mk_bv_udiv(self.context.ctx, lhs, rhs);
        return z3.Z3_mk_ite(self.context.ctx, divisor_zero, zero, raw);
    }

    fn encodeUnsignedRemTotal(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        const divisor_zero = z3.Z3_mk_eq(self.context.ctx, rhs, zero);
        const raw = z3.Z3_mk_bv_urem(self.context.ctx, lhs, rhs);
        return z3.Z3_mk_ite(self.context.ctx, divisor_zero, zero, raw);
    }

    fn encodeSignedDivTotal(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        const divisor_zero = z3.Z3_mk_eq(self.context.ctx, rhs, zero);
        const min_int = self.signedMinIntAst(sort);
        const special = self.signedMinDivNegOneCondition(lhs, rhs, sort);
        const raw = z3.Z3_mk_bvsdiv(self.context.ctx, lhs, rhs);
        const nonzero_result = z3.Z3_mk_ite(self.context.ctx, special, min_int, raw);
        return z3.Z3_mk_ite(self.context.ctx, divisor_zero, zero, nonzero_result);
    }

    fn encodeSignedRemTotal(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        const divisor_zero = z3.Z3_mk_eq(self.context.ctx, rhs, zero);
        const special = self.signedMinDivNegOneCondition(lhs, rhs, sort);
        const raw = z3.Z3_mk_bvsrem(self.context.ctx, lhs, rhs);
        const nonzero_result = z3.Z3_mk_ite(self.context.ctx, special, zero, raw);
        return z3.Z3_mk_ite(self.context.ctx, divisor_zero, zero, nonzero_result);
    }

    /// Arithmetic operation types
    pub const ArithmeticOp = enum {
        Add,
        Sub,
        Mul,
        DivUnsigned,
        RemUnsigned,
        DivSigned,
        RemSigned,
    };

    pub const BitwiseOp = enum {
        And,
        Or,
        Xor,
    };

    pub const ShiftOp = enum {
        Shl,
        ShrSigned,
        ShrUnsigned,
    };

    fn coerceBitwiseOperands(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) EncodeError!struct { lhs: z3.Z3_ast, rhs: z3.Z3_ast } {
        const lhs_sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const rhs_sort = z3.Z3_get_sort(self.context.ctx, rhs);
        const lhs_kind = z3.Z3_get_sort_kind(self.context.ctx, lhs_sort);
        const rhs_kind = z3.Z3_get_sort_kind(self.context.ctx, rhs_sort);

        var lhs_bv = lhs;
        var rhs_bv = rhs;
        var target_sort = lhs_sort;

        if (lhs_kind == z3.Z3_BOOL_SORT and rhs_kind == z3.Z3_BOOL_SORT) {
            return .{ .lhs = lhs, .rhs = rhs };
        }

        if (lhs_kind == z3.Z3_BOOL_SORT and rhs_kind == z3.Z3_BV_SORT) {
            target_sort = rhs_sort;
            const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, target_sort);
            const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, target_sort);
            lhs_bv = z3.Z3_mk_ite(self.context.ctx, lhs, one, zero);
        } else if (rhs_kind == z3.Z3_BOOL_SORT and lhs_kind == z3.Z3_BV_SORT) {
            target_sort = lhs_sort;
            const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, target_sort);
            const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, target_sort);
            rhs_bv = z3.Z3_mk_ite(self.context.ctx, rhs, one, zero);
        } else if (lhs_kind == z3.Z3_BV_SORT and rhs_kind == z3.Z3_BV_SORT) {
            const lhs_width = z3.Z3_get_bv_sort_size(self.context.ctx, lhs_sort);
            const rhs_width = z3.Z3_get_bv_sort_size(self.context.ctx, rhs_sort);
            if (lhs_width != rhs_width) {
                self.recordSoundnessLoss(.unsupported_sort_coercion, "bitwise operands have unequal bitvector widths; sema must reject before SMT encoding");
                return error.UnsupportedOperation;
            }
            target_sort = lhs_sort;
        } else {
            self.recordSoundnessLoss(.unsupported_sort_coercion, "bitwise operands must be bool or equal-width bitvectors");
            return error.UnsupportedOperation;
        }

        return .{
            .lhs = self.extendBitVectorForComparison(lhs_bv, target_sort, false),
            .rhs = self.extendBitVectorForComparison(rhs_bv, target_sort, false),
        };
    }

    fn coerceShiftAmount(
        self: *Encoder,
        lhs: z3.Z3_ast,
        rhs: z3.Z3_ast,
        rhs_type: mlir.MlirType,
        op_id: usize,
    ) EncodeError!z3.Z3_ast {
        const lhs_sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const rhs_sort = z3.Z3_get_sort(self.context.ctx, rhs);
        const lhs_kind = z3.Z3_get_sort_kind(self.context.ctx, lhs_sort);
        const rhs_kind = z3.Z3_get_sort_kind(self.context.ctx, rhs_sort);
        if (lhs_kind != z3.Z3_BV_SORT) return rhs;
        if (rhs_kind == z3.Z3_BOOL_SORT) {
            const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, lhs_sort);
            const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, lhs_sort);
            return z3.Z3_mk_ite(self.context.ctx, rhs, one, zero);
        }
        if (rhs_kind != z3.Z3_BV_SORT) {
            return try self.coerceTypedAstToSortOrUndef(rhs, rhs_type, lhs_sort, "shift_amount", op_id);
        }
        return self.extendBitVectorForComparison(rhs, lhs_sort, false);
    }

    pub fn encodeBitwiseOp(self: *Encoder, op: BitwiseOp, lhs: z3.Z3_ast, rhs: z3.Z3_ast) !z3.Z3_ast {
        const lhs_sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const rhs_sort = z3.Z3_get_sort(self.context.ctx, rhs);
        const lhs_kind = z3.Z3_get_sort_kind(self.context.ctx, lhs_sort);
        const rhs_kind = z3.Z3_get_sort_kind(self.context.ctx, rhs_sort);

        // If both are boolean, use boolean operations
        if (lhs_kind == z3.Z3_BOOL_SORT and rhs_kind == z3.Z3_BOOL_SORT) {
            return switch (op) {
                .And => z3.Z3_mk_and(self.context.ctx, 2, &[_]z3.Z3_ast{ lhs, rhs }),
                .Or => z3.Z3_mk_or(self.context.ctx, 2, &[_]z3.Z3_ast{ lhs, rhs }),
                .Xor => z3.Z3_mk_xor(self.context.ctx, lhs, rhs),
            };
        }

        const coerced = try self.coerceBitwiseOperands(lhs, rhs);
        const lhs_bv = coerced.lhs;
        const rhs_bv = coerced.rhs;

        return switch (op) {
            .And => z3.Z3_mk_bvand(self.context.ctx, lhs_bv, rhs_bv),
            .Or => z3.Z3_mk_bvor(self.context.ctx, lhs_bv, rhs_bv),
            .Xor => z3.Z3_mk_bvxor(self.context.ctx, lhs_bv, rhs_bv),
        };
    }

    pub fn encodeShiftOp(
        self: *Encoder,
        op: ShiftOp,
        lhs: z3.Z3_ast,
        rhs: z3.Z3_ast,
        rhs_type: mlir.MlirType,
        op_id: usize,
    ) !z3.Z3_ast {
        const coerced_rhs = try self.coerceShiftAmount(lhs, rhs, rhs_type, op_id);
        // Checked-shift safety is represented by the source-anchored ora.assert
        // emitted by HIR. A raw shift operation has total bitvector semantics and
        // must not independently invent a source-level verification obligation.
        return switch (op) {
            .Shl => z3.Z3_mk_bvshl(self.context.ctx, lhs, coerced_rhs),
            .ShrSigned => z3.Z3_mk_bvashr(self.context.ctx, lhs, coerced_rhs),
            .ShrUnsigned => z3.Z3_mk_bvlshr(self.context.ctx, lhs, coerced_rhs),
        };
    }

    fn encodeWrappingShiftOp(
        self: *Encoder,
        op: ShiftOp,
        lhs: z3.Z3_ast,
        rhs: z3.Z3_ast,
        rhs_type: mlir.MlirType,
        op_id: usize,
    ) !z3.Z3_ast {
        const coerced_rhs = try self.coerceShiftAmount(lhs, rhs, rhs_type, op_id);
        return switch (op) {
            .Shl => z3.Z3_mk_bvshl(self.context.ctx, lhs, coerced_rhs),
            .ShrSigned => z3.Z3_mk_bvashr(self.context.ctx, lhs, coerced_rhs),
            .ShrUnsigned => z3.Z3_mk_bvlshr(self.context.ctx, lhs, coerced_rhs),
        };
    }

    /// Encode modular exponentiation over bitvectors using exponentiation by squaring.
    /// This is exact for EVM-style arithmetic: all intermediate results wrap to bit-width.
    pub fn encodePowerOp(
        self: *Encoder,
        base_in: z3.Z3_ast,
        base_type: mlir.MlirType,
        exponent_in: z3.Z3_ast,
        exponent_type: mlir.MlirType,
        op_id: usize,
    ) EncodeError!z3.Z3_ast {
        const base_sort = z3.Z3_get_sort(self.context.ctx, base_in);
        if (z3.Z3_get_sort_kind(self.context.ctx, base_sort) != z3.Z3_BV_SORT) {
            return error.UnsupportedOperation;
        }

        const width = z3.Z3_get_bv_sort_size(self.context.ctx, base_sort);
        const base = try self.coerceTypedAstToSortOrUndef(base_in, base_type, base_sort, "power_base", op_id);
        const exponent = try self.coerceTypedAstToSortOrUndef(exponent_in, exponent_type, base_sort, "power_exponent", op_id);

        const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, base_sort);

        if (self.tryParseBitVectorNumeral(exponent)) |constant_exponent| {
            var result = one;
            var factor = base;
            var remaining = constant_exponent;
            while (remaining != 0) : (remaining >>= 1) {
                if ((remaining & 1) != 0) {
                    result = z3.Z3_mk_bv_mul(self.context.ctx, result, factor);
                }
                if (remaining != 1) {
                    factor = z3.Z3_mk_bv_mul(self.context.ctx, factor, factor);
                }
            }
            return result;
        }

        const bit_sort = self.mkBitVectorSort(1);
        const bit_one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, bit_sort);

        var result = one;
        var factor = base;
        var bit_index: u32 = 0;
        while (bit_index < width) : (bit_index += 1) {
            const bit = z3.Z3_mk_extract(self.context.ctx, bit_index, bit_index, exponent);
            const bit_is_set = z3.Z3_mk_eq(self.context.ctx, bit, bit_one);
            const multiplied = z3.Z3_mk_bv_mul(self.context.ctx, result, factor);
            result = z3.Z3_mk_ite(self.context.ctx, bit_is_set, multiplied, result);
            factor = z3.Z3_mk_bv_mul(self.context.ctx, factor, factor);
        }

        return result;
    }

    fn tryParseBitVectorNumeral(self: *Encoder, ast: z3.Z3_ast) ?u256 {
        const sort = z3.Z3_get_sort(self.context.ctx, ast);
        if (z3.Z3_get_sort_kind(self.context.ctx, sort) != z3.Z3_BV_SORT) return null;
        if (z3.Z3_get_numeral_string(self.context.ctx, ast)) |numeral_z| {
            const numeral = std.mem.span(numeral_z);
            return std.fmt.parseInt(u256, numeral, 10) catch null;
        }
        const simplified = z3.Z3_simplify(self.context.ctx, ast);
        if (astEquivalent(self, simplified, ast)) return null;
        if (z3.Z3_get_numeral_string(self.context.ctx, simplified)) |numeral_z| {
            const numeral = std.mem.span(numeral_z);
            return std.fmt.parseInt(u256, numeral, 10) catch null;
        }
        return null;
    }

    /// Check for overflow in addition (u256 + u256 can overflow)
    pub fn checkAddOverflow(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) z3.Z3_ast {
        // Unsigned overflow iff lhs > MAX - rhs. This is equivalent to the
        // usual wraparound check (lhs + rhs) < lhs, but matches the guard form
        // Ora users write and keeps Z3 out of expensive bit-blasting paths.
        const sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, sort);
        const max_value = z3.Z3_mk_bv_sub(self.context.ctx, zero, one);
        const max_minus_rhs = z3.Z3_mk_bv_sub(self.context.ctx, max_value, rhs);
        return z3.Z3_mk_bvugt(self.context.ctx, lhs, max_minus_rhs);
    }

    /// Check for underflow in subtraction (u256 - u256 can underflow)
    pub fn checkSubUnderflow(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) z3.Z3_ast {
        // underflow occurs when rhs > lhs
        return z3.Z3_mk_bvult(self.context.ctx, lhs, rhs);
    }

    pub fn checkSignedNonNegative(self: *Encoder, value: z3.Z3_ast) z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, value);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        return z3.Z3_mk_bvsge(self.context.ctx, value, zero);
    }

    pub fn checkSignedAddOverflowFromNonNegativeAmount(self: *Encoder, previous: z3.Z3_ast, amount: z3.Z3_ast) z3.Z3_ast {
        const updated = z3.Z3_mk_bv_add(self.context.ctx, previous, amount);
        return z3.Z3_mk_bvslt(self.context.ctx, updated, previous);
    }

    pub fn checkSignedSubUnderflowFromNonNegativeAmount(self: *Encoder, previous: z3.Z3_ast, amount: z3.Z3_ast) z3.Z3_ast {
        const updated = z3.Z3_mk_bv_sub(self.context.ctx, previous, amount);
        return z3.Z3_mk_bvsgt(self.context.ctx, updated, previous);
    }

    /// Check for overflow in multiplication
    pub fn checkMulOverflow(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) z3.Z3_ast {
        // Unsigned overflow check:
        // overflow iff rhs != 0 and lhs > MAX / rhs.
        //
        // This is equivalent to the usual mathematical overflow condition for
        // fixed-width unsigned integers, but it is much easier for Z3 than the
        // older recovery-division identity ((lhs * rhs) / lhs) != rhs.
        const sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);

        const width = z3.Z3_get_bv_sort_size(self.context.ctx, sort);
        const max_value = self.bitMaskForWidth(width);
        const max_value_ast = if (width <= 64) blk: {
            const max_u64: u64 = if (width == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(width)) - 1;
            break :blk z3.Z3_mk_unsigned_int64(self.context.ctx, max_u64, sort);
        } else blk: {
            var remaining = width;
            var assembled: ?z3.Z3_ast = null;
            while (remaining > 0) {
                const chunk_width: u32 = if (assembled == null and remaining % 64 != 0) remaining % 64 else @min(remaining, 64);
                const chunk_sort = z3.Z3_mk_bv_sort(self.context.ctx, chunk_width);
                const chunk_value: u64 = if (chunk_width == 64)
                    std.math.maxInt(u64)
                else
                    (@as(u64, 1) << @intCast(chunk_width)) - 1;
                const chunk = z3.Z3_mk_unsigned_int64(self.context.ctx, chunk_value, chunk_sort);
                assembled = if (assembled) |existing|
                    z3.Z3_mk_concat(self.context.ctx, existing, chunk)
                else
                    chunk;
                remaining -= chunk_width;
            }
            break :blk assembled orelse zero;
        };

        if (self.tryParseBitVectorNumeral(rhs)) |rhs_value| {
            const narrowed_rhs = self.normalizeUnsignedToWidth(rhs_value, width);
            if (narrowed_rhs == 0) return self.boolFalse();
            const bound_value = max_value / narrowed_rhs;
            const bound_ast = self.encodeIntegerConstant(bound_value, width) catch max_value_ast;
            return z3.Z3_mk_bvugt(self.context.ctx, lhs, bound_ast);
        }
        if (self.tryParseBitVectorNumeral(lhs)) |lhs_value| {
            const narrowed_lhs = self.normalizeUnsignedToWidth(lhs_value, width);
            if (narrowed_lhs == 0) return self.boolFalse();
            const bound_value = max_value / narrowed_lhs;
            const bound_ast = self.encodeIntegerConstant(bound_value, width) catch max_value_ast;
            return z3.Z3_mk_bvugt(self.context.ctx, rhs, bound_ast);
        }

        const rhs_non_zero = z3.Z3_mk_not(self.context.ctx, z3.Z3_mk_eq(self.context.ctx, rhs, zero));
        const max_div_rhs = z3.Z3_mk_bv_udiv(self.context.ctx, max_value_ast, rhs);
        const lhs_too_large = z3.Z3_mk_bvugt(self.context.ctx, lhs, max_div_rhs);
        return z3.Z3_mk_and(self.context.ctx, 2, &[_]z3.Z3_ast{ rhs_non_zero, lhs_too_large });
    }

    /// Check for division by zero
    pub fn checkDivByZero(self: *Encoder, divisor: z3.Z3_ast) z3.Z3_ast {
        // create zero constant of same width as divisor
        const sort = z3.Z3_get_sort(self.context.ctx, divisor);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        return z3.Z3_mk_eq(self.context.ctx, divisor, zero);
    }

    // helper function to get sort from Z3 AST
    fn getSort(self: *Encoder, ast: z3.Z3_ast) z3.Z3_sort {
        return z3.Z3_get_sort(self.context.ctx, ast);
    }

    //===----------------------------------------------------------------------===//
    // comparison Operations
    //===----------------------------------------------------------------------===//

    /// Encode comparison operation
    pub fn encodeComparisonOp(
        self: *Encoder,
        op: ComparisonOp,
        lhs: z3.Z3_ast,
        rhs: z3.Z3_ast,
    ) z3.Z3_ast {
        const lhs_sort = z3.Z3_get_sort(self.context.ctx, lhs);
        if (z3.Z3_is_string_sort(self.context.ctx, lhs_sort)) {
            return switch (op) {
                .Eq => z3.Z3_mk_eq(self.context.ctx, lhs, rhs),
                .Ne => z3.Z3_mk_not(self.context.ctx, z3.Z3_mk_eq(self.context.ctx, lhs, rhs)),
                .Lt => z3.Z3_mk_str_lt(self.context.ctx, lhs, rhs),
                .Le => z3.Z3_mk_str_le(self.context.ctx, lhs, rhs),
                .Gt => z3.Z3_mk_str_lt(self.context.ctx, rhs, lhs),
                .Ge => z3.Z3_mk_str_le(self.context.ctx, rhs, lhs),
            };
        }
        const coerced = self.coerceComparisonOperands(lhs, rhs, false);
        return switch (op) {
            .Eq => z3.Z3_mk_eq(self.context.ctx, coerced.lhs, coerced.rhs),
            .Ne => z3.Z3_mk_not(self.context.ctx, z3.Z3_mk_eq(self.context.ctx, coerced.lhs, coerced.rhs)),
            .Lt => z3.Z3_mk_bvult(self.context.ctx, coerced.lhs, coerced.rhs), // Unsigned less than
            .Le => z3.Z3_mk_bvule(self.context.ctx, coerced.lhs, coerced.rhs), // Unsigned less than or equal
            .Gt => z3.Z3_mk_bvugt(self.context.ctx, coerced.lhs, coerced.rhs), // Unsigned greater than
            .Ge => z3.Z3_mk_bvuge(self.context.ctx, coerced.lhs, coerced.rhs), // Unsigned greater than or equal
        };
    }

    fn encodeTypedComparisonOp(
        self: *Encoder,
        op: ComparisonOp,
        lhs: z3.Z3_ast,
        lhs_type: mlir.MlirType,
        rhs: z3.Z3_ast,
        rhs_type: mlir.MlirType,
        op_id: usize,
    ) EncodeError!z3.Z3_ast {
        const lhs_sort = z3.Z3_get_sort(self.context.ctx, lhs);
        if (z3.Z3_is_string_sort(self.context.ctx, lhs_sort)) {
            return switch (op) {
                .Eq => z3.Z3_mk_eq(self.context.ctx, lhs, rhs),
                .Ne => z3.Z3_mk_not(self.context.ctx, z3.Z3_mk_eq(self.context.ctx, lhs, rhs)),
                .Lt => z3.Z3_mk_str_lt(self.context.ctx, lhs, rhs),
                .Le => z3.Z3_mk_str_le(self.context.ctx, lhs, rhs),
                .Gt => z3.Z3_mk_str_lt(self.context.ctx, rhs, lhs),
                .Ge => z3.Z3_mk_str_le(self.context.ctx, rhs, lhs),
            };
        }
        const coerced = try self.coerceTypedComparisonOperands(lhs, lhs_type, rhs, rhs_type, false, op_id);
        return switch (op) {
            .Eq => z3.Z3_mk_eq(self.context.ctx, coerced.lhs, coerced.rhs),
            .Ne => z3.Z3_mk_not(self.context.ctx, z3.Z3_mk_eq(self.context.ctx, coerced.lhs, coerced.rhs)),
            .Lt => z3.Z3_mk_bvult(self.context.ctx, coerced.lhs, coerced.rhs),
            .Le => z3.Z3_mk_bvule(self.context.ctx, coerced.lhs, coerced.rhs),
            .Gt => z3.Z3_mk_bvugt(self.context.ctx, coerced.lhs, coerced.rhs),
            .Ge => z3.Z3_mk_bvuge(self.context.ctx, coerced.lhs, coerced.rhs),
        };
    }

    /// Comparison operation types
    pub const ComparisonOp = enum {
        Eq,
        Ne,
        Lt,
        Le,
        Gt,
        Ge,
    };

    //===----------------------------------------------------------------------===//
    // boolean Operations
    //===----------------------------------------------------------------------===//

    /// Encode boolean AND
    pub fn encodeAnd(self: *Encoder, args: []const z3.Z3_ast) z3.Z3_ast {
        if (args.len == 0) return z3.Z3_mk_true(self.context.ctx);
        if (args.len == 1) return args[0];
        if (args.len == 2) {
            return z3.Z3_mk_and(self.context.ctx, 2, args.ptr);
        }
        // for more than 2 arguments, chain them
        var result = z3.Z3_mk_and(self.context.ctx, 2, args[0..2].ptr);
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            const args_slice = [_]z3.Z3_ast{ result, args[i] };
            result = z3.Z3_mk_and(self.context.ctx, 2, &args_slice);
        }
        return result;
    }

    /// Encode boolean OR
    pub fn encodeOr(self: *Encoder, args: []const z3.Z3_ast) z3.Z3_ast {
        if (args.len == 0) return z3.Z3_mk_false(self.context.ctx);
        if (args.len == 1) return args[0];
        if (args.len == 2) {
            return z3.Z3_mk_or(self.context.ctx, 2, args.ptr);
        }
        // for more than 2 arguments, chain them
        var result = z3.Z3_mk_or(self.context.ctx, 2, args[0..2].ptr);
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            const args_slice = [_]z3.Z3_ast{ result, args[i] };
            result = z3.Z3_mk_or(self.context.ctx, 2, &args_slice);
        }
        return result;
    }

    /// Encode boolean NOT
    pub fn encodeNot(self: *Encoder, arg: z3.Z3_ast) z3.Z3_ast {
        return z3.Z3_mk_not(self.context.ctx, self.coerceToBool(arg));
    }

    /// Encode implication (A => B)
    pub fn encodeImplies(self: *Encoder, antecedent: z3.Z3_ast, consequent: z3.Z3_ast) z3.Z3_ast {
        return z3.Z3_mk_implies(self.context.ctx, self.coerceToBool(antecedent), self.coerceToBool(consequent));
    }

    pub fn addConstraintForTesting(self: *Encoder, constraint: z3.Z3_ast) void {
        if (!@import("builtin").is_test) unreachable;
        self.addConstraintWithSource(constraint, .generic, null);
    }

    pub fn addGlobalConstraintForTesting(self: *Encoder, constraint: z3.Z3_ast) void {
        if (!@import("builtin").is_test) unreachable;
        self.addGlobalConstraintWithSource(constraint, .generic, null);
    }

    /// Encode if-then-else (ite)
    pub fn encodeIte(self: *Encoder, condition: z3.Z3_ast, then_expr: z3.Z3_ast, else_expr: z3.Z3_ast) z3.Z3_ast {
        return z3.Z3_mk_ite(self.context.ctx, self.coerceToBool(condition), then_expr, else_expr);
    }

    //===----------------------------------------------------------------------===//
    // array/Storage Operations
    //===----------------------------------------------------------------------===//

    /// Create array sort (for storage maps: address -> value)
    pub fn mkArraySort(self: *Encoder, domain_sort: z3.Z3_sort, range_sort: z3.Z3_sort) z3.Z3_sort {
        return z3.Z3_mk_array_sort(self.context.ctx, domain_sort, range_sort);
    }

    /// Encode array select (read from array/map)
    pub fn encodeSelect(self: *Encoder, array: z3.Z3_ast, index: z3.Z3_ast) z3.Z3_ast {
        return z3.Z3_mk_select(self.context.ctx, array, index);
    }

    /// Encode array store (write to array/map)
    pub fn encodeStore(self: *Encoder, array: z3.Z3_ast, index: z3.Z3_ast, value: z3.Z3_ast) z3.Z3_ast {
        return z3.Z3_mk_store(self.context.ctx, array, index, value);
    }

    pub fn coerceAstToSortForTesting(self: *Encoder, ast: z3.Z3_ast, target_sort: z3.Z3_sort) z3.Z3_ast {
        if (!@import("builtin").is_test) unreachable;
        return self.coerceAstToSort(ast, target_sort);
    }

    pub fn coerceAstToSeqIndexIntForTesting(self: *Encoder, ast: z3.Z3_ast, signed: bool) z3.Z3_ast {
        if (!@import("builtin").is_test) unreachable;
        return self.coerceAstToSeqIndexInt(ast, signed);
    }

    pub fn encodeByteSequenceConcatForTesting(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) EncodeError!z3.Z3_ast {
        if (!@import("builtin").is_test) unreachable;
        return self.encodeByteSequenceConcat(lhs, rhs);
    }

    pub fn encodeByteSequenceSliceForTesting(self: *Encoder, seq_ast: z3.Z3_ast, offset_bv: z3.Z3_ast, len_bv: z3.Z3_ast) EncodeError!z3.Z3_ast {
        if (!@import("builtin").is_test) unreachable;
        return self.encodeByteSequenceSlice(seq_ast, offset_bv, len_bv);
    }

    pub fn encodeByteSequenceLengthBvForTesting(self: *Encoder, seq_ast: z3.Z3_ast) z3.Z3_ast {
        if (!@import("builtin").is_test) unreachable;
        return self.encodeByteSequenceLengthBv(seq_ast);
    }

    pub fn encodeOperationWithModeForTesting(self: *Encoder, mlir_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!z3.Z3_ast {
        if (!@import("builtin").is_test) unreachable;
        return self.encodeOperationWithMode(mlir_op, mode);
    }

    pub fn encodeOperationResultWithModeForTesting(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!z3.Z3_ast {
        if (!@import("builtin").is_test) unreachable;
        return self.encodeOperationResultWithMode(mlir_op, result_index, mode);
    }

    fn degradeAstCoercion(self: *Encoder, target_sort: z3.Z3_sort, reason: []const u8) z3.Z3_ast {
        self.recordSoundnessLoss(.unsupported_sort_coercion, reason);
        if (z3.Z3_mk_fresh_const(self.context.ctx, "ora_degraded_coercion", target_sort)) |fresh| {
            return fresh;
        }

        const fallback_id = self.degraded_coercion_fallback_id;
        self.degraded_coercion_fallback_id +%= 1;
        var name_buf: [96]u8 = undefined;
        const fallback_name = std.mem.printSentinel(
            &name_buf,
            "ora_degraded_coercion_fallback_{d}",
            .{fallback_id},
            0,
        ) catch "ora_degraded_coercion_fallback_overflow";
        return z3.Z3_mk_const(
            self.context.ctx,
            z3.Z3_mk_string_symbol(self.context.ctx, fallback_name.ptr),
            target_sort,
        );
    }

    fn coerceAstToSort(self: *Encoder, ast: z3.Z3_ast, target_sort: z3.Z3_sort) z3.Z3_ast {
        const src_sort = z3.Z3_get_sort(self.context.ctx, ast);
        if (src_sort == target_sort) return ast;

        const src_kind = z3.Z3_get_sort_kind(self.context.ctx, src_sort);
        const dst_kind = z3.Z3_get_sort_kind(self.context.ctx, target_sort);

        if (src_kind == z3.Z3_BOOL_SORT and dst_kind == z3.Z3_BV_SORT) {
            const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, target_sort);
            const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, target_sort);
            return z3.Z3_mk_ite(self.context.ctx, ast, one, zero);
        }

        if (src_kind == z3.Z3_BV_SORT and dst_kind == z3.Z3_BOOL_SORT) {
            const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, src_sort);
            return z3.Z3_mk_not(self.context.ctx, z3.Z3_mk_eq(self.context.ctx, ast, zero));
        }

        if (src_kind == z3.Z3_BV_SORT and dst_kind == z3.Z3_BV_SORT) {
            const src_width = z3.Z3_get_bv_sort_size(self.context.ctx, src_sort);
            const dst_width = z3.Z3_get_bv_sort_size(self.context.ctx, target_sort);
            if (src_width == dst_width) return ast;
            if (src_width < dst_width) {
                return self.degradeAstCoercion(target_sort, "bitvector widening requires explicit signedness-aware coercion");
            }
            if (self.tryParseBitVectorNumeral(ast)) |numeral| {
                const mask = self.bitMaskForWidth(dst_width);
                if ((numeral & ~mask) == 0) {
                    return self.encodeIntegerConstant(numeral, dst_width) catch
                        self.degradeAstCoercion(target_sort, "failed to encode exact narrowed bitvector numeral");
                }
            }
            return self.degradeAstCoercion(target_sort, "bitvector narrowing requires explicit width-fit proof");
        }

        return self.degradeAstCoercion(target_sort, "unsupported AST sort coercion");
    }

    fn findProductSortByZ3Sort(self: *Encoder, sort: z3.Z3_sort) ?ProductSort {
        var it = self.product_sorts.iterator();
        while (it.next()) |entry| {
            const product = entry.value_ptr.*;
            if (product.sort == sort) return product;
        }
        return null;
    }

    fn coerceProductAstToSort(
        self: *Encoder,
        value: z3.Z3_ast,
        value_type: mlir.MlirType,
        target_sort: z3.Z3_sort,
    ) EncodeError!?z3.Z3_ast {
        const value_sort = z3.Z3_get_sort(self.context.ctx, value);
        if (value_sort == target_sort) return value;

        const source_product = (self.getProductSort(value_type) catch |err| switch (err) {
            error.UnsupportedOperation => null,
            else => return err,
        }) orelse return null;
        if (value_sort != source_product.sort) return null;

        const target_product = self.findProductSortByZ3Sort(target_sort) orelse return null;
        if (source_product.fields.len != target_product.fields.len) return null;

        const args = try self.allocator.alloc(z3.Z3_ast, target_product.fields.len);
        defer self.allocator.free(args);

        for (target_product.fields, 0..) |target_field, index| {
            const source_field = source_product.findField(target_field.name) orelse
                source_product.fieldAt(index) orelse return null;
            if (source_field.sort != target_field.sort) return null;
            args[index] = z3.Z3_mk_app(self.context.ctx, source_field.projection, 1, &[_]z3.Z3_ast{value});
        }

        return z3.Z3_mk_app(self.context.ctx, target_product.ctor, @intCast(args.len), args.ptr);
    }

    fn encodeTensorExtractOp(self: *Encoder, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation) EncodeError!z3.Z3_ast {
        if (operands.len < 2) return error.InvalidOperandCount;

        var current = operands[0];
        for (operands[1..], 1..) |raw_index, operand_index| {
            const current_sort = z3.Z3_get_sort(self.context.ctx, current);
            if (!self.isArraySort(current_sort)) return error.UnsupportedOperation;
            const index_sort = z3.Z3_get_array_sort_domain(self.context.ctx, current_sort);
            const index_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, @intCast(operand_index)));
            const index = try self.coerceTypedAstToSortOrUndef(raw_index, index_type, index_sort, "tensor_extract_index", @intFromPtr(mlir_op.ptr));
            current = self.encodeSelect(current, index);
        }

        const num_results = mlir.oraOperationGetNumResults(mlir_op);
        if (num_results < 1) return current;
        const result_value = mlir.oraOperationGetResult(mlir_op, 0);
        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRTypeForSymbol(result_type);
        return try self.coerceTypedAstToSortOrUndef(current, result_type, result_sort, "tensor_extract_result", @intFromPtr(mlir_op.ptr));
    }

    fn shapedTypeAfterOneIndex(self: *Encoder, shaped_type: mlir.MlirType) EncodeError!mlir.MlirType {
        if (mlir.oraTypeIsNull(shaped_type) or !mlir.oraTypeIsAShaped(shaped_type)) {
            return mlir.MlirType{ .ptr = null };
        }

        const element_type = mlir.oraShapedTypeGetElementType(shaped_type);
        const rank = mlir.oraShapedTypeGetRank(shaped_type);
        if (rank <= 1) return element_type;

        const next_rank: usize = @intCast(rank - 1);
        const shape = try self.allocator.alloc(i64, next_rank);
        defer self.allocator.free(shape);
        for (shape, 0..) |*dim, index| {
            dim.* = mlir.oraShapedTypeGetDimSize(shaped_type, @intCast(index + 1));
        }

        return mlir.oraRankedTensorTypeCreate(
            mlir.mlirTypeGetContext(shaped_type),
            @intCast(next_rank),
            shape.ptr,
            element_type,
            mlir.MlirAttribute{ .ptr = null },
        );
    }

    fn encodeTensorInsertOp(self: *Encoder, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation) EncodeError!z3.Z3_ast {
        // tensor.insert %value into %tensor[%i, ...]
        // operands: value, tensor, idx0, idx1, ...
        if (operands.len < 3) return error.InvalidOperandCount;

        const value = operands[0];
        const tensor = operands[1];
        const indices = operands[2..];

        var containers = try self.allocator.alloc(z3.Z3_ast, indices.len);
        defer self.allocator.free(containers);
        var container_types = try self.allocator.alloc(mlir.MlirType, indices.len);
        defer self.allocator.free(container_types);
        var cast_indices = try self.allocator.alloc(z3.Z3_ast, indices.len);
        defer self.allocator.free(cast_indices);

        var cursor = tensor;
        var cursor_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 1));
        for (indices, 0..) |raw_index, i| {
            const container_sort = z3.Z3_get_sort(self.context.ctx, cursor);
            if (!self.isArraySort(container_sort)) return error.UnsupportedOperation;

            containers[i] = cursor;
            container_types[i] = cursor_type;
            const index_sort = z3.Z3_get_array_sort_domain(self.context.ctx, container_sort);
            const index_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, @intCast(i + 2)));
            cast_indices[i] = try self.coerceTypedAstToSortOrUndef(raw_index, index_type, index_sort, "tensor_insert_index", @intFromPtr(mlir_op.ptr));

            if (i + 1 < indices.len) {
                cursor = self.encodeSelect(cursor, cast_indices[i]);
                cursor_type = try self.shapedTypeAfterOneIndex(cursor_type);
            }
        }

        const leaf_container = containers[indices.len - 1];
        const leaf_sort = z3.Z3_get_sort(self.context.ctx, leaf_container);
        const leaf_range = z3.Z3_get_array_sort_range(self.context.ctx, leaf_sort);
        const value_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0));
        var updated = self.encodeStore(
            leaf_container,
            cast_indices[indices.len - 1],
            try self.coerceTypedAstToSortOrUndef(value, value_type, leaf_range, "tensor_insert_value", @intFromPtr(mlir_op.ptr)),
        );

        var depth = indices.len - 1;
        while (depth > 0) {
            depth -= 1;
            const parent = containers[depth];
            const parent_sort = z3.Z3_get_sort(self.context.ctx, parent);
            const parent_range = z3.Z3_get_array_sort_range(self.context.ctx, parent_sort);
            const parent_value_type = try self.shapedTypeAfterOneIndex(container_types[depth]);
            const parent_value = if (mlir.oraTypeIsNull(parent_value_type))
                try self.soundnessLossUndef(parent_range, "tensor_insert_parent", @intFromPtr(mlir_op.ptr), .missing_type_metadata, "missing tensor parent value type metadata")
            else
                try self.coerceTypedAstToSortOrUndef(
                    updated,
                    parent_value_type,
                    parent_range,
                    "tensor_insert_parent",
                    @intFromPtr(mlir_op.ptr),
                );
            updated = self.encodeStore(parent, cast_indices[depth], parent_value);
        }

        return updated;
    }

    const QuantifierKind = enum { forall, exists };

    const QuantifierPatterns = union(enum) {
        with_patterns: []const z3.Z3_pattern,
        no_patterns: struct { reason: []const u8 },
    };

    fn mkPattern(self: *Encoder, terms: []const z3.Z3_ast) EncodeError!z3.Z3_pattern {
        if (terms.len == 0) return error.InvalidOperandCount;
        return z3.Z3_mk_pattern(self.context.ctx, @intCast(terms.len), terms.ptr);
    }

    fn astContainsDeclKind(self: *Encoder, term: z3.Z3_ast, target_kind: c_uint) bool {
        if (z3.Z3_get_ast_kind(self.context.ctx, term) != z3.Z3_APP_AST) return false;
        const app = z3.Z3_to_app(self.context.ctx, term);
        const decl = z3.Z3_get_app_decl(self.context.ctx, app);
        if (z3.Z3_get_decl_kind(self.context.ctx, decl) == target_kind) return true;
        const arg_count = z3.Z3_get_app_num_args(self.context.ctx, app);
        var index: c_uint = 0;
        while (index < arg_count) : (index += 1) {
            if (self.astContainsDeclKind(z3.Z3_get_app_arg(self.context.ctx, app, index), target_kind)) return true;
        }
        return false;
    }

    fn astAllowedInQuantifierPattern(self: *Encoder, term: z3.Z3_ast) bool {
        return !self.astContainsDeclKind(term, z3.Z3_OP_ITE);
    }

    fn maybeMkPattern(self: *Encoder, terms: []const z3.Z3_ast) EncodeError!?z3.Z3_pattern {
        for (terms) |term| {
            if (!self.astAllowedInQuantifierPattern(term)) return null;
        }
        return try self.mkPattern(terms);
    }

    fn mkQuantifier(
        self: *Encoder,
        kind: QuantifierKind,
        bounds: []const z3.Z3_app,
        quantifier_patterns: QuantifierPatterns,
        body: z3.Z3_ast,
    ) EncodeError!z3.Z3_ast {
        if (bounds.len == 0) return error.InvalidOperandCount;

        const patterns = switch (quantifier_patterns) {
            .with_patterns => |items| blk: {
                if (items.len == 0) return error.InvalidOperandCount;
                break :blk items;
            },
            .no_patterns => |exception| blk: {
                if (exception.reason.len == 0) return error.InvalidOperandCount;
                break :blk &[_]z3.Z3_pattern{};
            },
        };
        const pattern_ptr = if (patterns.len == 0) null else patterns.ptr;
        return switch (kind) {
            .exists => z3.Z3_mk_exists_const(
                self.context.ctx,
                0,
                @intCast(bounds.len),
                bounds.ptr,
                @intCast(patterns.len),
                pattern_ptr,
                body,
            ),
            .forall => z3.Z3_mk_forall_const(
                self.context.ctx,
                0,
                @intCast(bounds.len),
                bounds.ptr,
                @intCast(patterns.len),
                pattern_ptr,
                body,
            ),
        };
    }

    /// Emit quantified frame condition for a single array store:
    /// forall k. k != index -> select(post, k) == select(pre, k)
    fn addArrayStoreFrameConstraint(self: *Encoder, pre: z3.Z3_ast, index: z3.Z3_ast, post: z3.Z3_ast, op_id: u64) EncodeError!void {
        const key_sort = z3.Z3_get_sort(self.context.ctx, index);
        const key_name = try std.fmt.allocPrint(self.allocator, "frame_k_{d}", .{op_id});
        defer self.allocator.free(key_name);
        const key = try self.mkVariable(key_name, key_sort);

        const neq_key = z3.Z3_mk_not(self.context.ctx, z3.Z3_mk_eq(self.context.ctx, key, index));
        const pre_val = z3.Z3_mk_select(self.context.ctx, pre, key);
        const post_val = z3.Z3_mk_select(self.context.ctx, post, key);
        const eq_val = z3.Z3_mk_eq(self.context.ctx, post_val, pre_val);
        const body = z3.Z3_mk_implies(self.context.ctx, neq_key, eq_val);

        var bounds = [_]z3.Z3_app{z3.Z3_to_app(self.context.ctx, key)};
        const pattern_terms = [_]z3.Z3_ast{pre_val};
        const frame = if (try self.maybeMkPattern(&pattern_terms)) |pattern| blk: {
            const patterns = [_]z3.Z3_pattern{pattern};
            break :blk try self.mkQuantifier(.forall, &bounds, .{ .with_patterns = &patterns }, body);
        } else try self.mkQuantifier(.forall, &bounds, .{ .no_patterns = .{ .reason = "array-store frame trigger contains conditional state" } }, body);
        self.addConstraintWithSource(frame, .frame, "frame condition");
    }

    fn isArraySort(self: *Encoder, sort: z3.Z3_sort) bool {
        return z3.Z3_get_sort_kind(self.context.ctx, sort) == z3.Z3_ARRAY_SORT;
    }

    // SENTINEL: end_of_mkQuantifier_helpers

    //===----------------------------------------------------------------------===//
    // mlir Operation Encoding
    //===----------------------------------------------------------------------===//

    const EncodeMode = enum { Current, Old };

    /// Encode an MLIR operation to Z3 AST
    /// This is the main entry point for encoding MLIR operations
    pub fn encodeOperation(self: *Encoder, mlir_op: mlir.MlirOperation) EncodeError!z3.Z3_ast {
        return self.encodeOperationWithMode(mlir_op, .Current);
    }

    pub fn materializeCallState(self: *Encoder, mlir_op: mlir.MlirOperation) EncodeError!void {
        if (try self.resolveCalleeName(mlir_op)) |callee| {
            defer self.allocator.free(callee);
            if (self.function_ops.get(callee)) |func_op| {
                if (try self.certifiedCallee(mlir_op) == null and !self.functionMayWriteTrackedState(func_op)) return;
            }
        }
        const operands = try self.encodeOperationOperandsWithMode(mlir_op, .Current);
        defer self.allocator.free(operands);
        try self.materializeCallSummaryCurrent(mlir_op, operands);
    }

    fn encodeOperationWithMode(self: *Encoder, mlir_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!z3.Z3_ast {
        // get operation name
        const op_name_ref = mlir.oraOperationGetName(mlir_op);
        defer @import("mlir_c_api").freeStringRef(op_name_ref);
        const op_name = if (op_name_ref.data == null or op_name_ref.length == 0)
            ""
        else
            op_name_ref.data[0..op_name_ref.length];

        // Quantified ops must establish bindings before encoding operands.
        if (std.mem.eql(u8, op_name, "ora.quantified")) {
            return try self.encodeQuantifiedOp(mlir_op, mode);
        }

        if (std.mem.eql(u8, op_name, "ora.external_call")) {
            return try self.encodeExternalCallResult(mlir_op, 0, mode);
        }

        if (std.mem.eql(u8, op_name, "ora.storage.range_erase")) {
            return try self.encodeComputedStorageRangeEraseOp(mlir_op, mode);
        }

        // This total identity needs no value summary; producer safety remains independent.
        if (std.mem.eql(u8, op_name, "arith.cmpi") and self.isUnsignedZeroLowerBound(mlir_op)) {
            return z3.Z3_mk_true(self.context.ctx);
        }

        // get number of operands
        const num_operands = mlir.oraOperationGetNumOperands(mlir_op);

        // encode operands recursively
        const num_ops: usize = @intCast(num_operands);
        var operands = try self.allocator.alloc(z3.Z3_ast, num_ops);
        defer self.allocator.free(operands);

        for (0..num_ops) |i| {
            const operand_value = mlir.oraOperationGetOperand(mlir_op, @intCast(i));
            operands[i] = try self.encodeValueWithMode(operand_value, mode);
        }

        // dispatch based on operation name
        return self.dispatchOperation(op_name, operands, mlir_op, mode) catch |err| {
            if (err == error.UnsupportedOperation and !self.isDegraded()) {
                self.noteSoundnessLossAtOp(.unsupported_operation, mlir_op, "unsupported SMT operation");
            }
            return err;
        };
    }

    fn isUnsignedZeroLowerBound(self: *Encoder, op: mlir.MlirOperation) bool {
        if (mlir.oraOperationGetNumOperands(op) != 2 or mlir.oraOperationGetNumResults(op) != 1) return false;
        const predicate = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate("predicate", 9));
        if (mlir.oraAttributeIsNull(predicate) or mlir.oraIntegerAttrGetValueSInt(predicate) != 9) return false;
        const lhs = mlir.oraOperationGetOperand(op, 0);
        const rhs = mlir.oraOperationGetOperand(op, 1);
        const ty = mlir.oraValueGetType(lhs);
        if (!mlir.oraTypeIsAInteger(ty) or !mlir.oraTypeEqual(ty, mlir.oraValueGetType(rhs))) return false;
        const width = mlir.oraIntegerTypeGetWidth(ty);
        if (width < 1 or width > 256) return false;
        const result_ty = mlir.oraValueGetType(mlir.oraOperationGetResult(op, 0));
        if (!mlir.oraTypeIsAInteger(result_ty) or mlir.oraIntegerTypeGetWidth(result_ty) != 1) return false;
        if (!mlir.oraValueIsAOpResult(rhs)) return false;
        const literal = mlir.oraOpResultGetOwner(rhs);
        if (!self.operationNameEq(literal, "arith.constant") or mlir.oraOperationGetNumOperands(literal) != 0) return false;
        const value = mlir.oraOperationGetAttributeByName(literal, mlir.oraStringRefCreate("value", 5));
        if (mlir.oraAttributeIsNull(value)) return false;
        const text = mlir.oraIntegerAttrGetValueString(value);
        defer if (text.data != null) @import("mlir_c_api").freeStringRef(text);
        return text.data != null and std.mem.eql(u8, text.data[0..text.length], "0");
    }

    /// Encode an MLIR value to Z3 AST (with caching)
    pub fn encodeValue(self: *Encoder, mlir_value: mlir.MlirValue) EncodeError!z3.Z3_ast {
        return self.encodeValueWithMode(mlir_value, .Current);
    }

    /// Encode an MLIR value to Z3 AST (with caching), using the provided mode.
    fn encodeValueWithMode(self: *Encoder, mlir_value: mlir.MlirValue, mode: EncodeMode) EncodeError!z3.Z3_ast {
        const value_id = @intFromPtr(mlir_value.ptr);
        if (self.value_bindings.get(value_id)) |bound| {
            return bound;
        }

        const cacheable = self.valueIsCacheable(mlir_value);

        // check cache first
        if (cacheable) {
            if (mode == .Current) {
                if (self.value_map.get(value_id)) |cached| {
                    return cached;
                }
            } else {
                if (self.value_map_old.get(value_id)) |cached| {
                    return cached;
                }
            }
        }

        if (mlir.oraValueIsAOpResult(mlir_value)) {
            const defining_op = mlir.oraOpResultGetOwner(mlir_value);
            if (!mlir.oraOperationIsNull(defining_op)) {
                const result_index = self.getResultIndex(defining_op, mlir_value) orelse {
                    self.recordSoundnessLoss(.internal_encoding_failure, "failed to resolve defining result index");
                    return error.UnsupportedOperation;
                };
                const encoded = try self.encodeOperationResultWithMode(defining_op, result_index, mode);
                if (cacheable) {
                    if (mode == .Current) {
                        try self.value_map.put(value_id, encoded);
                    } else {
                        try self.value_map_old.put(value_id, encoded);
                    }
                }
                return encoded;
            }
        }

        // if no defining operation, create a fresh variable
        const value_type = mlir.oraValueGetType(mlir_value);
        const sort = try self.encodeMLIRTypeForSymbol(value_type);
        const var_name = try self.resolveValueName(mlir_value);
        defer self.allocator.free(var_name);
        const encoded = try self.mkVariable(var_name, sort);
        try self.addBlockArgumentConstraints(mlir_value, encoded, mode);

        // cache the result
        // For block arguments, keep a single symbol shared across modes.
        try self.value_map.put(value_id, encoded);
        return encoded;
    }

    fn valueIsCacheable(self: *Encoder, mlir_value: mlir.MlirValue) bool {
        if (!mlir.oraValueIsAOpResult(mlir_value)) return true;
        const defining_op = mlir.oraOpResultGetOwner(mlir_value);
        if (mlir.oraOperationIsNull(defining_op)) return true;
        const op_name_ref = mlir.oraOperationGetName(defining_op);
        defer @import("mlir_c_api").freeStringRef(op_name_ref);
        const op_name = if (op_name_ref.data == null or op_name_ref.length == 0)
            ""
        else
            op_name_ref.data[0..op_name_ref.length];

        // These value-producing ops emit semantic side constraints while being
        // encoded. Reusing a cached AST without replaying those constraints can
        // make later verification queries unsound.
        return !std.mem.eql(u8, op_name, "ora.struct_instantiate") and
            !std.mem.eql(u8, op_name, "ora.old") and
            !self.valueTransitivelyDependsOnOld(mlir_value);
    }

    pub fn valueIsStableAcrossAnnotationRestore(self: *Encoder, mlir_value: mlir.MlirValue) bool {
        if (!mlir.oraValueIsAOpResult(mlir_value)) return true;
        const defining_op = mlir.oraOpResultGetOwner(mlir_value);
        if (mlir.oraOperationIsNull(defining_op)) return true;
        if (self.valueTransitivelyDependsOnOld(mlir_value)) return false;
        const op_name_ref = mlir.oraOperationGetName(defining_op);
        defer @import("mlir_c_api").freeStringRef(op_name_ref);
        const op_name = if (op_name_ref.data == null or op_name_ref.length == 0)
            ""
        else
            op_name_ref.data[0..op_name_ref.length];

        if (std.mem.eql(u8, op_name, "func.call") or std.mem.eql(u8, op_name, "call")) {
            const owned_callee = self.resolveCalleeName(defining_op) catch return false;
            defer if (owned_callee) |callee| self.allocator.free(callee);
            const callee = owned_callee orelse return false;
            const func_op = self.function_ops.get(callee) orelse return false;
            return !self.functionMayWriteTrackedState(func_op);
        }

        return !std.mem.eql(u8, op_name, "ora.sload") and
            !std.mem.eql(u8, op_name, "ora.tload") and
            !std.mem.eql(u8, op_name, "ora.map_get") and
            !std.mem.eql(u8, op_name, "memref.load") and
            !std.mem.eql(u8, op_name, "ora.old") and
            !std.mem.eql(u8, op_name, "ora.struct_instantiate");
    }

    fn valueTransitivelyDependsOnOld(self: *Encoder, value: mlir.MlirValue) bool {
        var visited = std.AutoHashMap(u64, void).init(self.allocator);
        defer visited.deinit();
        return self.valueTransitivelyDependsOnOldImpl(value, &visited);
    }

    fn valueTransitivelyDependsOnOldImpl(
        self: *Encoder,
        value: mlir.MlirValue,
        visited: *std.AutoHashMap(u64, void),
    ) bool {
        if (!mlir.oraValueIsAOpResult(value)) return false;

        const value_id = @intFromPtr(value.ptr);
        const entry = visited.getOrPut(value_id) catch return true;
        if (entry.found_existing) return false;
        entry.value_ptr.* = {};

        const defining_op = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(defining_op)) return false;

        const op_name_ref = mlir.oraOperationGetName(defining_op);
        defer @import("mlir_c_api").freeStringRef(op_name_ref);
        const op_name = if (op_name_ref.data == null or op_name_ref.length == 0)
            ""
        else
            op_name_ref.data[0..op_name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.old")) return true;

        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(defining_op));
        for (0..num_operands) |index| {
            const operand = mlir.oraOperationGetOperand(defining_op, @intCast(index));
            if (self.valueTransitivelyDependsOnOldImpl(operand, visited)) return true;
        }
        return false;
    }

    fn getResultIndex(_: *Encoder, op: mlir.MlirOperation, value: mlir.MlirValue) ?u32 {
        const num_results: u32 = @intCast(mlir.oraOperationGetNumResults(op));
        var i: u32 = 0;
        while (i < num_results) : (i += 1) {
            const candidate = mlir.oraOperationGetResult(op, @intCast(i));
            if (candidate.ptr == value.ptr) return i;
        }
        return null;
    }

    fn operationNameEq(_: *Encoder, op: mlir.MlirOperation, expected: []const u8) bool {
        if (mlir.oraOperationIsNull(op)) return false;
        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        if (name_ref.data == null or name_ref.length == 0) return false;
        const op_name = name_ref.data[0..name_ref.length];
        return std.mem.eql(u8, op_name, expected);
    }

    fn tryGetConstBoolValue(self: *Encoder, value: mlir.MlirValue) ?bool {
        if (!mlir.oraValueIsAOpResult(value)) return null;
        const value_type = mlir.oraValueGetType(value);
        if ((getTypeBitWidth(self, value_type) orelse 0) != 1) return null;
        const owner = mlir.oraOpResultGetOwner(value);
        if (!self.operationNameEq(owner, "arith.constant")) return null;
        const value_attr = mlir.oraOperationGetAttributeByName(owner, mlir.oraStringRefCreate("value", 5));
        if (self.parseConstAttrValue(value_attr, 1)) |parsed| {
            return parsed != 0;
        }
        const printed = mlir.oraOperationPrintToString(owner);
        defer if (printed.data != null) @import("mlir_c_api").freeStringRef(printed);
        if (printed.data != null and printed.length > 0) {
            const text = printed.data[0..printed.length];
            if (std.mem.indexOf(u8, text, " true") != null) return true;
            if (std.mem.indexOf(u8, text, " false") != null) return false;
        }
        return null;
    }

    fn tryGetConstIntValue(self: *Encoder, value: mlir.MlirValue) ?u256 {
        if (!mlir.oraValueIsAOpResult(value)) return null;
        const owner = mlir.oraOpResultGetOwner(value);
        if (!self.operationNameEq(owner, "arith.constant")) return null;
        const value_attr = mlir.oraOperationGetAttributeByName(owner, mlir.oraStringRefCreate("value", 5));
        const value_type = mlir.oraValueGetType(value);
        const width = getTypeBitWidth(self, value_type) orelse 256;
        return self.parseConstAttrValue(value_attr, width);
    }

    fn getStringAttrValue(_: *Encoder, attr: mlir.MlirAttribute) ?[]const u8 {
        if (mlir.oraAttributeIsNull(attr)) return null;
        const value = mlir.oraStringAttrGetValue(attr);
        if (value.data == null or value.length == 0) return null;
        return value.data[0..value.length];
    }

    fn opPrintContains(_: *Encoder, op: mlir.MlirOperation, needle: []const u8) bool {
        const printed = mlir.oraOperationPrintToString(op);
        defer if (printed.data != null) @import("mlir_c_api").freeStringRef(printed);
        if (printed.data == null or printed.length == 0) return false;
        return std.mem.indexOf(u8, printed.data[0..printed.length], needle) != null;
    }

    fn isI1ConstantValue(self: *Encoder, value: mlir.MlirValue) bool {
        if (!mlir.oraValueIsAOpResult(value)) return false;
        const owner = mlir.oraOpResultGetOwner(value);
        if (!self.operationNameEq(owner, "arith.constant")) return false;
        const value_type = mlir.oraValueGetType(value);
        return (getTypeBitWidth(self, value_type) orelse 0) == 1;
    }

    fn tryEncodeCheckedUnsignedMulAssert(self: *Encoder, condition_value: mlir.MlirValue, mode: EncodeMode) EncodeError!?z3.Z3_ast {
        if (!mlir.oraValueIsAOpResult(condition_value)) return null;
        const xori_op = mlir.oraOpResultGetOwner(condition_value);
        if (!self.operationNameEq(xori_op, "arith.xori")) return null;
        if (mlir.oraOperationGetNumOperands(xori_op) != 2) return null;

        var and_value: ?mlir.MlirValue = null;
        var found_bool_inversion = false;
        for (0..2) |i| {
            const operand = mlir.oraOperationGetOperand(xori_op, i);
            if (self.isI1ConstantValue(operand)) {
                found_bool_inversion = true;
            } else if (mlir.oraValueIsAOpResult(operand) and self.operationNameEq(mlir.oraOpResultGetOwner(operand), "arith.andi")) {
                and_value = operand;
            }
        }
        if (!found_bool_inversion or and_value == null) return null;

        const and_op = mlir.oraOpResultGetOwner(and_value.?);
        if (mlir.oraOperationGetNumOperands(and_op) != 2) return null;

        var overflow_cmp: ?mlir.MlirOperation = null;
        var rhs_non_zero_cmp: ?mlir.MlirOperation = null;
        for (0..2) |i| {
            const operand = mlir.oraOperationGetOperand(and_op, i);
            if (!mlir.oraValueIsAOpResult(operand)) return null;
            const owner = mlir.oraOpResultGetOwner(operand);
            if (!self.operationNameEq(owner, "arith.cmpi")) return null;

            const lhs = mlir.oraOperationGetOperand(owner, 0);
            const rhs = mlir.oraOperationGetOperand(owner, 1);
            if (self.tryGetConstBoolValue(lhs) != null or self.tryGetConstBoolValue(rhs) != null) return null;

            const lhs_const_zero = self.tryGetConstIntValue(lhs);
            const rhs_const_zero = self.tryGetConstIntValue(rhs);
            if ((lhs_const_zero != null and lhs_const_zero.? == 0) or (rhs_const_zero != null and rhs_const_zero.? == 0)) {
                rhs_non_zero_cmp = owner;
                continue;
            }

            var div_value: ?mlir.MlirValue = null;
            var base_value: ?mlir.MlirValue = null;
            if (mlir.oraValueIsAOpResult(lhs) and self.operationNameEq(mlir.oraOpResultGetOwner(lhs), "arith.divui")) {
                div_value = lhs;
                base_value = rhs;
            } else if (mlir.oraValueIsAOpResult(rhs) and self.operationNameEq(mlir.oraOpResultGetOwner(rhs), "arith.divui")) {
                div_value = rhs;
                base_value = lhs;
            }
            if (div_value == null or base_value == null) return null;
            overflow_cmp = owner;
            if (!mlir.mlirValueEqual(base_value.?, mlir.oraOperationGetOperand(mlir.oraOpResultGetOwner(div_value.?), 0)) and !mlir.mlirValueEqual(base_value.?, mlir.oraOperationGetOperand(mlir.oraOpResultGetOwner(div_value.?), 1))) {
                // Defer exact base/mul matching to the div inspection below.
            }
        }
        if (overflow_cmp == null or rhs_non_zero_cmp == null) return null;

        const rhs_non_zero_op = rhs_non_zero_cmp.?;
        const overflow_op = overflow_cmp.?;
        const nz_lhs = mlir.oraOperationGetOperand(rhs_non_zero_op, 0);
        const nz_rhs = mlir.oraOperationGetOperand(rhs_non_zero_op, 1);
        const lhs_is_zero = if (self.tryGetConstIntValue(nz_lhs)) |value| value == 0 else false;
        const rhs_is_zero = if (self.tryGetConstIntValue(nz_rhs)) |value| value == 0 else false;
        const rhs_value =
            if (lhs_is_zero and !rhs_is_zero)
                nz_rhs
            else if (rhs_is_zero and !lhs_is_zero)
                nz_lhs
            else
                return null;

        const ov_lhs = mlir.oraOperationGetOperand(overflow_op, 0);
        const ov_rhs = mlir.oraOperationGetOperand(overflow_op, 1);
        var div_value: ?mlir.MlirValue = null;
        var lhs_value: ?mlir.MlirValue = null;
        if (mlir.oraValueIsAOpResult(ov_lhs) and self.operationNameEq(mlir.oraOpResultGetOwner(ov_lhs), "arith.divui")) {
            div_value = ov_lhs;
            lhs_value = ov_rhs;
        } else if (mlir.oraValueIsAOpResult(ov_rhs) and self.operationNameEq(mlir.oraOpResultGetOwner(ov_rhs), "arith.divui")) {
            div_value = ov_rhs;
            lhs_value = ov_lhs;
        } else {
            return null;
        }

        const div_op = mlir.oraOpResultGetOwner(div_value.?);
        if (mlir.oraOperationGetNumOperands(div_op) != 2) return null;
        const mul_value = mlir.oraOperationGetOperand(div_op, 0);
        const div_rhs_value = mlir.oraOperationGetOperand(div_op, 1);
        if (!mlir.mlirValueEqual(div_rhs_value, rhs_value)) return null;
        if (!mlir.oraValueIsAOpResult(mul_value)) return null;

        const mul_op = mlir.oraOpResultGetOwner(mul_value);
        if (!self.operationNameEq(mul_op, "arith.muli")) return null;
        if (mlir.oraOperationGetNumOperands(mul_op) != 2) return null;
        const mul_lhs = mlir.oraOperationGetOperand(mul_op, 0);
        const mul_rhs = mlir.oraOperationGetOperand(mul_op, 1);

        var matched_lhs: ?mlir.MlirValue = null;
        if (mlir.mlirValueEqual(mul_lhs, lhs_value.?)) {
            if (!mlir.mlirValueEqual(mul_rhs, rhs_value)) return null;
            matched_lhs = mul_lhs;
        } else if (mlir.mlirValueEqual(mul_rhs, lhs_value.?)) {
            if (!mlir.mlirValueEqual(mul_lhs, rhs_value)) return null;
            matched_lhs = mul_rhs;
        } else {
            return null;
        }

        const lhs_ast = try self.encodeValueWithMode(matched_lhs.?, mode);
        const rhs_ast = try self.encodeValueWithMode(rhs_value, mode);
        const overflow = self.checkMulOverflow(lhs_ast, rhs_ast);
        return z3.Z3_mk_not(self.context.ctx, overflow);
    }

    fn tryEncodeCheckedAddAssert(self: *Encoder, condition_value: mlir.MlirValue, mode: EncodeMode) EncodeError!?z3.Z3_ast {
        if (!mlir.oraValueIsAOpResult(condition_value)) return null;
        const xori_op = mlir.oraOpResultGetOwner(condition_value);
        if (!self.operationNameEq(xori_op, "arith.xori")) return null;
        if (mlir.oraOperationGetNumOperands(xori_op) != 2) return null;

        var cmp_value: ?mlir.MlirValue = null;
        var found_bool_inversion = false;
        for (0..2) |i| {
            const operand = mlir.oraOperationGetOperand(xori_op, i);
            if (self.isI1ConstantValue(operand)) {
                found_bool_inversion = true;
            } else if (mlir.oraValueIsAOpResult(operand) and self.operationNameEq(mlir.oraOpResultGetOwner(operand), "arith.cmpi")) {
                cmp_value = operand;
            }
        }
        if (!found_bool_inversion or cmp_value == null) return null;

        const cmp_op = mlir.oraOpResultGetOwner(cmp_value.?);
        if (mlir.oraOperationGetNumOperands(cmp_op) != 2) return null;
        const predicate = self.getCmpPredicate(cmp_op) catch return null;
        if (predicate != 6) return null; // ult

        const cmp_lhs = mlir.oraOperationGetOperand(cmp_op, 0);
        const cmp_rhs = mlir.oraOperationGetOperand(cmp_op, 1);
        if (!mlir.oraValueIsAOpResult(cmp_lhs)) return null;
        const add_op = mlir.oraOpResultGetOwner(cmp_lhs);
        if (!self.operationNameEq(add_op, "arith.addi")) return null;
        if (mlir.oraOperationGetNumOperands(add_op) != 2) return null;
        const lhs_value = mlir.oraOperationGetOperand(add_op, 0);
        const rhs_value = mlir.oraOperationGetOperand(add_op, 1);
        if (!mlir.mlirValueEqual(cmp_rhs, lhs_value) and !mlir.mlirValueEqual(cmp_rhs, rhs_value)) return null;

        const lhs_ast = try self.encodeValueWithMode(lhs_value, mode);
        const rhs_ast = try self.encodeValueWithMode(rhs_value, mode);
        const overflow = self.checkAddOverflow(lhs_ast, rhs_ast);
        return z3.Z3_mk_not(self.context.ctx, overflow);
    }

    fn tryEncodeCheckedSubAssert(self: *Encoder, condition_value: mlir.MlirValue, mode: EncodeMode) EncodeError!?z3.Z3_ast {
        if (!mlir.oraValueIsAOpResult(condition_value)) return null;
        const xori_op = mlir.oraOpResultGetOwner(condition_value);
        if (!self.operationNameEq(xori_op, "arith.xori")) return null;
        if (mlir.oraOperationGetNumOperands(xori_op) != 2) return null;

        var cmp_value: ?mlir.MlirValue = null;
        var found_bool_inversion = false;
        for (0..2) |i| {
            const operand = mlir.oraOperationGetOperand(xori_op, i);
            if (self.isI1ConstantValue(operand)) {
                found_bool_inversion = true;
            } else if (mlir.oraValueIsAOpResult(operand) and self.operationNameEq(mlir.oraOpResultGetOwner(operand), "arith.cmpi")) {
                cmp_value = operand;
            }
        }
        if (!found_bool_inversion or cmp_value == null) return null;

        const cmp_op = mlir.oraOpResultGetOwner(cmp_value.?);
        if (mlir.oraOperationGetNumOperands(cmp_op) != 2) return null;
        const predicate = self.getCmpPredicate(cmp_op) catch return null;
        if (predicate != 6) return null; // ult

        const lhs_value = mlir.oraOperationGetOperand(cmp_op, 0);
        const rhs_value = mlir.oraOperationGetOperand(cmp_op, 1);

        const lhs_ast = try self.encodeValueWithMode(lhs_value, mode);
        const rhs_ast = try self.encodeValueWithMode(rhs_value, mode);
        const underflow = self.checkSubUnderflow(lhs_ast, rhs_ast);
        return z3.Z3_mk_not(self.context.ctx, underflow);
    }

    pub fn tryEncodeAssertCondition(self: *Encoder, assert_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!?z3.Z3_ast {
        if (!self.operationNameEq(assert_op, "ora.assert") and !self.operationNameEq(assert_op, "cf.assert")) return null;
        if (mlir.oraOperationGetNumOperands(assert_op) < 1) return null;
        const message_attr = mlir.oraOperationGetAttributeByName(assert_op, mlir.oraStringRefCreate("message", 7));
        const has_checked_mul_message =
            if (self.getStringAttrValue(message_attr)) |message|
                std.mem.eql(u8, message, "checked multiplication overflow")
            else
                self.opPrintContains(assert_op, "\"checked multiplication overflow\"");
        if (has_checked_mul_message) {
            const condition_value = mlir.oraOperationGetOperand(assert_op, 0);
            const specialized = try self.tryEncodeCheckedUnsignedMulAssert(condition_value, mode);
            if (specialized == null) {
                if (self.debug_assert_simplify) {
                    const printed = mlir.oraOperationPrintToString(assert_op);
                    defer if (printed.data != null) @import("mlir_c_api").freeStringRef(printed);
                    if (printed.data != null and printed.length > 0) {
                        std.debug.print("smt-debug: assert simplify miss: {s}\n", .{printed.data[0..printed.length]});
                    }
                }
            }
            return specialized;
        }

        const has_checked_add_message =
            if (self.getStringAttrValue(message_attr)) |message|
                std.mem.eql(u8, message, "checked addition overflow")
            else
                self.opPrintContains(assert_op, "\"checked addition overflow\"");
        if (has_checked_add_message) {
            const condition_value = mlir.oraOperationGetOperand(assert_op, 0);
            return try self.tryEncodeCheckedAddAssert(condition_value, mode);
        }

        const has_checked_sub_message =
            if (self.getStringAttrValue(message_attr)) |message|
                std.mem.eql(u8, message, "checked subtraction overflow")
            else
                self.opPrintContains(assert_op, "\"checked subtraction overflow\"");
        if (has_checked_sub_message) {
            const condition_value = mlir.oraOperationGetOperand(assert_op, 0);
            return try self.tryEncodeCheckedSubAssert(condition_value, mode);
        }
        return null;
    }

    /// Try to resolve a human-readable name for an MLIR value.
    /// For function parameters (block arguments of func ops), extracts the
    /// parameter name from the enclosing function's printed form.
    /// Falls back to a deterministic encounter ordinal.
    fn resolveValueName(self: *Encoder, value: mlir.MlirValue) ![]u8 {
        if (mlir.mlirValueIsABlockArgument(value)) {
            const owner_block = mlir.mlirBlockArgumentGetOwner(value);
            if (!mlir.oraBlockIsNull(owner_block)) {
                const parent_op = mlir.mlirBlockGetParentOperation(owner_block);
                if (!mlir.oraOperationIsNull(parent_op)) {
                    const op_name_ref = mlir.oraOperationGetName(parent_op);
                    if (op_name_ref.data != null and op_name_ref.length > 0) {
                        const op_name = op_name_ref.data[0..op_name_ref.length];
                        if (std.mem.eql(u8, op_name, "func.func") or std.mem.eql(u8, op_name, "ora.func_decl")) {
                            const arg_no = mlir.mlirBlockArgumentGetArgNumber(value);
                            // Try to read parameter name from printed function signature
                            if (self.extractFuncParamName(parent_op, @intCast(arg_no))) |name| {
                                return std.fmt.allocPrint(self.allocator, "{s}", .{name});
                            }
                            // Fallback: use positional name
                            return std.fmt.allocPrint(self.allocator, "arg{d}", .{arg_no});
                        }
                    }
                }
            }
        }
        return std.fmt.allocPrint(self.allocator, "v_{d}", .{try self.valueSymbolId(value)});
    }

    fn valueSymbolId(self: *Encoder, value: mlir.MlirValue) !u64 {
        const entry = try self.value_symbol_ids.getOrPut(@intFromPtr(value.ptr));
        if (!entry.found_existing) {
            entry.value_ptr.* = self.next_value_symbol_id;
            self.next_value_symbol_id += 1;
        }
        return entry.value_ptr.*;
    }

    /// Extract the parameter name at a given index from a func op's sym_name and
    /// printed representation. We look for the ora.param_names attribute first,
    /// then fall back to parsing the MLIR printed form.
    fn extractFuncParamName(self: *Encoder, func_op: mlir.MlirOperation, arg_index: u32) ?[]const u8 {
        _ = self;
        // Try ora.param_names array attribute (if present on the function)
        const param_names_attr = mlir.oraOperationGetAttributeByName(
            func_op,
            mlir.oraStringRefCreate("ora.param_names", 15),
        );
        if (!mlir.oraAttributeIsNull(param_names_attr)) {
            // It's an array attribute; extract the element at arg_index
            const num_elements: u32 = @intCast(mlir.oraArrayAttrGetNumElements(param_names_attr));
            if (arg_index < num_elements) {
                const elem = mlir.oraArrayAttrGetElement(param_names_attr, @intCast(arg_index));
                if (!mlir.oraAttributeIsNull(elem)) {
                    const str = mlir.oraStringAttrGetValue(elem);
                    if (str.data != null and str.length > 0) {
                        return str.data[0..str.length];
                    }
                }
            }
        }
        return null;
    }

    fn addBlockArgumentConstraints(self: *Encoder, value: mlir.MlirValue, ast: z3.Z3_ast, mode: EncodeMode) EncodeError!void {
        if (!mlir.mlirValueIsABlockArgument(value)) return;

        const owner_block = mlir.mlirBlockArgumentGetOwner(value);
        if (mlir.oraBlockIsNull(owner_block)) return;
        const parent_op = mlir.mlirBlockGetParentOperation(owner_block);
        if (mlir.oraOperationIsNull(parent_op)) return;

        const op_name_ref = mlir.oraOperationGetName(parent_op);
        defer @import("mlir_c_api").freeStringRef(op_name_ref);
        const op_name = if (op_name_ref.data == null or op_name_ref.length == 0)
            ""
        else
            op_name_ref.data[0..op_name_ref.length];

        // scf.for body arg0 is induction variable. Constrain it by loop bounds.
        if (std.mem.eql(u8, op_name, "scf.for")) {
            const arg_no = mlir.mlirBlockArgumentGetArgNumber(value);
            if (arg_no != 0) return;

            const num_operands = mlir.oraOperationGetNumOperands(parent_op);
            if (num_operands < 2) return;
            const lower_bound = mlir.oraOperationGetOperand(parent_op, 0);
            const upper_bound = mlir.oraOperationGetOperand(parent_op, 1);

            const lb_ast = try self.encodeValueWithMode(lower_bound, mode);
            const ub_ast = try self.encodeValueWithMode(upper_bound, mode);
            const unsigned_cmp = mlir_helpers.getScfForUnsignedCmp(parent_op) catch {
                self.noteSoundnessLossAtOp(.missing_control_flow_summary, parent_op, "scf.for missing unsignedCmp metadata");
                return error.UnsupportedOperation;
            };
            const lower_ok = if (unsigned_cmp)
                z3.Z3_mk_bvuge(self.context.ctx, ast, lb_ast)
            else
                z3.Z3_mk_bvsge(self.context.ctx, ast, lb_ast);
            const upper_ok = if (unsigned_cmp)
                z3.Z3_mk_bvult(self.context.ctx, ast, ub_ast)
            else
                z3.Z3_mk_bvslt(self.context.ctx, ast, ub_ast);
            self.addConstraintWithSource(lower_ok, .path_assume, "path assumption");
            self.addConstraintWithSource(upper_ok, .path_assume, "path assumption");
            return;
        }

        if (std.mem.eql(u8, op_name, "scf.while")) {
            const after_block = mlir.oraScfWhileOpGetAfterBlock(parent_op);
            if (mlir.oraBlockIsNull(after_block) or owner_block.ptr != after_block.ptr) return;

            const arg_no = mlir.mlirBlockArgumentGetArgNumber(value);
            const before_block = mlir.oraScfWhileOpGetBeforeBlock(parent_op);
            if (mlir.oraBlockIsNull(before_block)) return;

            var op = mlir.oraBlockGetFirstOperation(before_block);
            while (!mlir.oraOperationIsNull(op)) {
                const cond_name_ref = mlir.oraOperationGetName(op);
                defer @import("mlir_c_api").freeStringRef(cond_name_ref);
                const cond_name = if (cond_name_ref.data == null or cond_name_ref.length == 0)
                    ""
                else
                    cond_name_ref.data[0..cond_name_ref.length];

                if (std.mem.eql(u8, cond_name, "scf.condition")) {
                    const num_operands = mlir.oraOperationGetNumOperands(op);
                    if (num_operands < arg_no + 2) return;

                    const continue_value = mlir.oraOperationGetOperand(op, 0);
                    const carried_value = mlir.oraOperationGetOperand(op, @as(usize, @intCast(arg_no + 1)));
                    const continue_ast = try self.encodeValueWithMode(continue_value, mode);
                    const carried_ast = try self.encodeValueWithMode(carried_value, mode);

                    self.addConstraintWithSource(self.coerceBoolean(continue_ast), .path_assume, "path assumption");
                    self.addConstraintWithSource(
                        z3.Z3_mk_eq(self.context.ctx, ast, carried_ast),
                        .path_assume,
                        "path assumption",
                    );
                    return;
                }
                op = mlir.oraOperationGetNextInBlock(op);
            }
        }
    }

    fn encodeOperationResultWithMode(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!z3.Z3_ast {
        const op_name_ref = mlir.oraOperationGetName(mlir_op);
        defer @import("mlir_c_api").freeStringRef(op_name_ref);
        const op_name = if (op_name_ref.data == null or op_name_ref.length == 0)
            ""
        else
            op_name_ref.data[0..op_name_ref.length];

        if (std.mem.eql(u8, op_name, "scf.if")) {
            return self.encodeScfIfResult(mlir_op, result_index, mode) catch |err| {
                if (err == error.UnsupportedOperation and !self.isDegraded()) {
                    self.noteSoundnessLossAtOp(.unsupported_operation, mlir_op, "unsupported SMT operation result");
                }
                return err;
            };
        }

        if (std.mem.eql(u8, op_name, "ora.switch_expr") or std.mem.eql(u8, op_name, "ora.switch")) {
            return self.encodeOraSwitchExprResult(mlir_op, result_index, mode) catch |err| {
                if (err == error.UnsupportedOperation and !self.isDegraded()) {
                    self.noteSoundnessLossAtOp(.unsupported_operation, mlir_op, "unsupported SMT operation result");
                }
                return err;
            };
        }

        if (std.mem.eql(u8, op_name, "scf.while") or std.mem.eql(u8, op_name, "scf.for")) {
            if (try self.tryEncodeLoopResult(mlir_op, op_name, result_index, mode)) |encoded| {
                return encoded;
            }
            const operands = try self.encodeOperationOperandsWithMode(mlir_op, mode);
            defer self.allocator.free(operands);
            return try self.encodeStructuredControlResult(mlir_op, op_name, operands, result_index);
        }

        if (std.mem.eql(u8, op_name, "scf.execute_region")) {
            const result_value = mlir.oraOperationGetResult(mlir_op, @intCast(result_index));
            const result_sort = try self.encodeMLIRTypeForSymbol(mlir.oraValueGetType(result_value));
            const op_id = @intFromPtr(mlir_op.ptr);
            return (try self.extractRegionYield(mlir_op, 0, result_index, mode)) orelse
                try self.soundnessLossUndef(result_sort, "execute_region_result", op_id, .missing_control_flow_summary, "scf.execute_region result missing region yield");
        }

        if (std.mem.eql(u8, op_name, "ora.try_stmt")) {
            return try self.encodeTryStmtResultWithMode(mlir_op, result_index, mode);
        }

        if (std.mem.eql(u8, op_name, "ora.external_call")) {
            return try self.encodeExternalCallResult(mlir_op, result_index, mode);
        }

        if (std.mem.eql(u8, op_name, "func.call") or std.mem.eql(u8, op_name, "call")) {
            const operands = try self.encodeOperationOperandsWithMode(mlir_op, mode);
            defer self.allocator.free(operands);
            return self.encodeFuncCallResult(mlir_op, operands, result_index, mode) catch |err| {
                if (err == error.UnsupportedOperation and !self.isDegraded()) {
                    self.noteSoundnessLossAtOp(.unsupported_operation, mlir_op, "unsupported SMT operation result");
                }
                return err;
            };
        }

        if (result_index == 0) {
            return self.encodeOperationWithMode(mlir_op, mode) catch |err| {
                if (err == error.UnsupportedOperation and !self.isDegraded()) {
                    self.noteSoundnessLossAtOp(.unsupported_operation, mlir_op, "unsupported SMT operation result");
                }
                return err;
            };
        }

        const num_results: u32 = @intCast(mlir.oraOperationGetNumResults(mlir_op));
        if (result_index >= num_results) return error.UnsupportedOperation;
        const result_value = mlir.oraOperationGetResult(mlir_op, @intCast(result_index));
        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRTypeForSymbol(result_type);
        const op_id = @intFromPtr(mlir_op.ptr);
        const label = try std.fmt.allocPrint(self.allocator, "op_result_{d}", .{result_index});
        defer self.allocator.free(label);
        return try self.soundnessLossUndef(result_sort, label, op_id, .internal_encoding_failure, "failed to encode non-zero operation result precisely");
    }

    fn tryEncodeLoopResult(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        op_name: []const u8,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        if (std.mem.eql(u8, op_name, "scf.while")) {
            const result_value = mlir.oraOperationGetResult(mlir_op, @intCast(result_index));
            const result_sort = try self.encodeMLIRTypeForSymbol(mlir.oraValueGetType(result_value));
            const op_id = @intFromPtr(mlir_op.ptr);
            return (try self.tryExtractZeroIterationScfWhileResult(mlir_op, result_index, mode)) orelse
                (try self.tryExtractCanonicalUnsignedScfWhileResult(mlir_op, result_index, mode)) orelse
                (try self.tryExtractCanonicalSignedScfWhileResult(mlir_op, result_index, mode)) orelse
                (try self.tryExtractCanonicalIncrementScfWhileResult(mlir_op, result_index, mode)) orelse
                (try self.tryExtractCanonicalDecrementScfWhileResult(mlir_op, result_index, mode)) orelse
                (try self.tryExtractFiniteScfWhileResult(mlir_op, result_index, mode)) orelse
                try self.soundnessLossUndef(result_sort, "scf_while_result", op_id, .missing_control_flow_summary, "scf.while result requires loop summary");
        }

        if (std.mem.eql(u8, op_name, "scf.for")) {
            const result_value = mlir.oraOperationGetResult(mlir_op, @intCast(result_index));
            const result_sort = try self.encodeMLIRTypeForSymbol(mlir.oraValueGetType(result_value));
            const op_id = @intFromPtr(mlir_op.ptr);
            if (try self.tryExtractCanonicalScfForDerivedResult(mlir_op, result_index, mode)) |derived_result| {
                return derived_result;
            }
            if (try self.tryExtractCanonicalIncrementScfForResult(mlir_op, result_index, mode)) |increment_result| {
                return increment_result;
            }
            if (try self.tryExtractCanonicalDecrementScfForResult(mlir_op, result_index, mode)) |decrement_result| {
                return decrement_result;
            }
            if (try self.tryExtractGeometricScfForResult(mlir_op, result_index, mode)) |geometric_result| {
                return geometric_result;
            }
            if (try self.tryExtractIdentityScfForResult(mlir_op, result_index, mode)) |identity_result| {
                return identity_result;
            }
            return (try self.tryExtractFiniteScfForResult(mlir_op, result_index, mode)) orelse
                try self.soundnessLossUndef(result_sort, "scf_for_result", op_id, .missing_control_flow_summary, "scf.for result requires loop summary");
        }

        return null;
    }

    fn encodeScfIfResult(self: *Encoder, mlir_op: mlir.MlirOperation, result_index: u32, mode: EncodeMode) EncodeError!z3.Z3_ast {
        const num_operands = mlir.oraOperationGetNumOperands(mlir_op);
        if (num_operands < 1) return error.InvalidOperandCount;
        const condition_value = mlir.oraOperationGetOperand(mlir_op, 0);
        const condition = try self.encodeValueWithMode(condition_value, mode);
        const result_value = mlir.oraOperationGetResult(mlir_op, @intCast(result_index));
        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRTypeForSymbol(result_type);
        const op_id = @intFromPtr(mlir_op.ptr);
        const then_expr = try self.extractRegionYieldGuarded(mlir_op, 0, result_index, mode, condition);
        const else_expr = try self.extractRegionYieldGuarded(mlir_op, 1, result_index, mode, self.encodeNot(condition));
        if (then_expr == null or else_expr == null) {
            return try self.soundnessLossUndef(result_sort, "scf_if_result", op_id, .missing_control_flow_summary, "scf.if result missing branch yield");
        }
        return try self.encodeControlFlow("scf.if", condition, then_expr, else_expr);
    }

    fn encodeOraSwitchExprResult(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!z3.Z3_ast {
        const num_operands = mlir.oraOperationGetNumOperands(mlir_op);
        if (num_operands < 1) return error.InvalidOperandCount;

        const scrutinee_value = mlir.oraOperationGetOperand(mlir_op, 0);
        const scrutinee = try self.encodeValueWithMode(scrutinee_value, mode);

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(mlir_op));
        var metadata = try self.getSwitchCaseMetadata(mlir_op, num_regions);
        defer metadata.deinit(self.allocator);

        const result_value = mlir.oraOperationGetResult(mlir_op, @intCast(result_index));
        const result_sort = try self.encodeMLIRTypeForSymbol(mlir.oraValueGetType(result_value));
        const op_id = @intFromPtr(mlir_op.ptr);
        var branch_exprs = try self.allocator.alloc(z3.Z3_ast, num_regions);
        defer self.allocator.free(branch_exprs);
        var branch_predicates = try self.allocator.alloc(z3.Z3_ast, num_regions);
        defer self.allocator.free(branch_predicates);

        var remaining = self.encodeBoolConstant(true);
        var default_expr: ?z3.Z3_ast = null;
        if (metadata.default_case_index) |default_case_index| {
            if (default_case_index >= 0) {
                default_expr = try self.extractRegionYieldGuarded(
                    mlir_op,
                    @intCast(default_case_index),
                    result_index,
                    mode,
                    self.encodeBoolConstant(true),
                );
            }
        }

        var region_index = num_regions;
        while (region_index > 0) {
            region_index -= 1;
            const raw_predicate = try self.buildOraSwitchCasePredicate(
                scrutinee,
                metadata.case_kinds,
                metadata.case_values,
                metadata.range_starts,
                metadata.range_ends,
                region_index,
            );
            const effective_predicate = if (metadata.default_case_index != null and metadata.default_case_index.? == @as(i64, @intCast(region_index)))
                remaining
            else
                self.encodeAnd(&.{ remaining, raw_predicate });
            const branch_expr = (try self.extractRegionYieldGuarded(mlir_op, @intCast(region_index), result_index, mode, effective_predicate)) orelse default_expr orelse
                try self.soundnessLossUndef(result_sort, "switch_expr", op_id, .missing_control_flow_summary, "switch expression result initialized from unconstrained fallback");
            branch_exprs[region_index] = branch_expr;
            branch_predicates[region_index] = effective_predicate;

            if (metadata.default_case_index == null or metadata.default_case_index.? != @as(i64, @intCast(region_index))) {
                remaining = self.encodeAnd(&.{ remaining, self.encodeNot(raw_predicate) });
            }
        }

        const exhaustive_without_default = metadata.default_case_index == null and
            (self.switchCasesCoverI1Domain(scrutinee_value, metadata) or self.switchCasesCoverAdtTagDomain(scrutinee_value, metadata));

        var merged = blk: {
            if (default_expr) |expr| break :blk expr;
            if (exhaustive_without_default or self.astEquivalent(remaining, self.encodeBoolConstant(false))) {
                var chosen: ?z3.Z3_ast = null;
                var idx: usize = 0;
                while (idx < num_regions) : (idx += 1) {
                    if (!self.astEquivalent(branch_predicates[idx], self.encodeBoolConstant(false))) {
                        chosen = branch_exprs[idx];
                        break;
                    }
                }
                if (chosen) |expr| break :blk expr;
            }
            break :blk try self.soundnessLossUndef(result_sort, "switch_expr", op_id, .missing_control_flow_summary, "switch expression result initialized from unconstrained fallback");
        };

        region_index = num_regions;
        while (region_index > 0) {
            region_index -= 1;
            merged = self.encodeIte(branch_predicates[region_index], branch_exprs[region_index], merged);
        }

        return merged;
    }

    fn switchCasesCoverI1Domain(
        self: *Encoder,
        scrutinee_value: mlir.MlirValue,
        metadata: SwitchCaseMetadata,
    ) bool {
        const scrutinee_ty = mlir.oraValueGetType(scrutinee_value);
        if ((self.getTypeBitWidth(scrutinee_ty) orelse 0) != 1) return false;

        var saw_zero = false;
        var saw_one = false;
        for (metadata.case_kinds, metadata.case_values) |kind, value| {
            if (kind != 0) return false;
            if (value == 0) saw_zero = true;
            if (value == 1) saw_one = true;
        }
        return saw_zero and saw_one;
    }

    fn switchCasesCoverAdtTagDomain(
        self: *Encoder,
        scrutinee_value: mlir.MlirValue,
        metadata: SwitchCaseMetadata,
    ) bool {
        if (!mlir.oraValueIsAOpResult(scrutinee_value)) return false;
        const owner = mlir.oraOpResultGetOwner(scrutinee_value);
        if (!self.operationNameEq(owner, "ora.adt.tag")) return false;
        if (mlir.oraOperationGetNumOperands(owner) < 1) return false;

        const adt_value = mlir.oraOperationGetOperand(owner, 0);
        const adt_type = mlir.oraValueGetType(adt_value);
        if (!mlir.oraTypeIsAAdt(adt_type)) return false;

        const variant_count = mlir.oraAdtTypeGetNumVariants(adt_type);
        if (variant_count == 0) return false;

        const seen = self.allocator.alloc(bool, variant_count) catch return false;
        defer self.allocator.free(seen);
        @memset(seen, false);

        for (metadata.case_kinds, metadata.case_values) |kind, value| {
            if (kind != 0 or value < 0) return false;
            const index: usize = @intCast(value);
            if (index >= variant_count) return false;
            seen[index] = true;
        }

        for (seen) |covered| {
            if (!covered) return false;
        }
        return true;
    }

    fn encodeOperationOperandsWithMode(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        mode: EncodeMode,
    ) EncodeError![]z3.Z3_ast {
        const num_operands = mlir.oraOperationGetNumOperands(mlir_op);
        const operand_count: usize = @intCast(num_operands);
        var operands = try self.allocator.alloc(z3.Z3_ast, operand_count);
        errdefer self.allocator.free(operands);
        for (0..operand_count) |i| {
            const operand_value = mlir.oraOperationGetOperand(mlir_op, @intCast(i));
            operands[i] = try self.encodeValueWithMode(operand_value, mode);
        }
        return operands;
    }

    fn encodeStructuredControlResult(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        op_name: []const u8,
        operands: []const z3.Z3_ast,
        result_index: u32,
    ) EncodeError!z3.Z3_ast {
        self.recordSoundnessLoss(.missing_control_flow_summary, "structured control result encoded via opaque summary");
        const num_results: u32 = @intCast(mlir.oraOperationGetNumResults(mlir_op));
        if (num_results == 0) {
            return self.encodeBoolConstant(true);
        }
        if (result_index >= num_results) return error.InvalidOperandCount;
        const result_value = mlir.oraOperationGetResult(mlir_op, @intCast(result_index));
        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRTypeForSymbol(result_type);

        const op_id = @intFromPtr(mlir_op.ptr);
        const fn_name = try std.fmt.allocPrint(self.allocator, "{s}_summary_{d}_{d}", .{ op_name, op_id, result_index });
        defer self.allocator.free(fn_name);
        const symbol = try self.mkSymbol(fn_name);

        var domain = try self.allocator.alloc(z3.Z3_sort, operands.len);
        defer self.allocator.free(domain);
        for (operands, 0..) |opnd, i| {
            domain[i] = z3.Z3_get_sort(self.context.ctx, opnd);
        }
        const func_decl = z3.Z3_mk_func_decl(self.context.ctx, symbol, @intCast(operands.len), domain.ptr, result_sort);
        return z3.Z3_mk_app(self.context.ctx, func_decl, @intCast(operands.len), operands.ptr);
    }

    fn encodeOpaqueBoundaryResult(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        op_name: []const u8,
        operands: []const z3.Z3_ast,
        result_index: u32,
    ) EncodeError!z3.Z3_ast {
        const num_results: u32 = @intCast(mlir.oraOperationGetNumResults(mlir_op));
        if (num_results == 0) return self.encodeBoolConstant(true);
        if (result_index >= num_results) return error.InvalidOperandCount;

        const result_value = mlir.oraOperationGetResult(mlir_op, @intCast(result_index));
        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRTypeForSymbol(result_type);
        const op_id = @intFromPtr(mlir_op.ptr);
        const callee = try std.fmt.allocPrint(self.allocator, "{s}_boundary_{d}", .{ op_name, op_id });
        defer self.allocator.free(callee);
        return try self.encodeCallResultUFSymbol(callee, operands, &[_]CallSlotState{}, result_index, result_sort);
    }

    /// Encode MLIR type to Z3 sort
    pub fn encodeMLIRType(self: *Encoder, mlir_type: mlir.MlirType) EncodeError!z3.Z3_sort {
        return self.encodeMLIRTypeWithProductFallback(mlir_type, true);
    }

    fn encodeMLIRTypeForSymbol(self: *Encoder, mlir_type: mlir.MlirType) EncodeError!z3.Z3_sort {
        // Symbol declarations may need a sort before the defining product metadata
        // has been registered. This path is safe only for uninterpreted symbols that
        // will later be constrained through exact metadata-backed operations. Use
        // encodeMLIRType for operation/result encoding so missing product metadata
        // records degradation instead of silently proving over an opaque fallback.
        return self.encodeMLIRTypeWithProductFallback(mlir_type, false);
    }

    fn encodeMLIRTypeWithProductFallback(self: *Encoder, mlir_type: mlir.MlirType, record_product_degradation: bool) EncodeError!z3.Z3_sort {
        if (mlir.oraTypeIsNull(mlir_type)) return error.UnsupportedOperation;

        const refinement_base = mlir.oraRefinementTypeGetBaseType(mlir_type);
        if (!mlir.oraTypeIsNull(refinement_base)) {
            return self.encodeMLIRTypeWithProductFallback(refinement_base, record_product_degradation);
        }
        if (mlir.oraTypeIsAddressType(mlir_type)) {
            return self.mkBitVectorSort(160);
        }
        {
            const type_ctx = mlir.mlirTypeGetContext(mlir_type);
            const index_ty = mlir.oraIndexTypeCreate(type_ctx);
            if (!mlir.oraTypeIsNull(index_ty) and mlir.oraTypeEqual(mlir_type, index_ty)) {
                return self.mkBitVectorSort(256);
            }
        }
        {
            const type_ctx = mlir.mlirTypeGetContext(mlir_type);
            const string_ty = mlir.oraStringTypeGet(type_ctx);
            if (!mlir.oraTypeIsNull(string_ty) and mlir.oraTypeEqual(mlir_type, string_ty)) {
                return self.byteSequenceSort();
            }
            const bytes_ty = mlir.oraBytesTypeGet(type_ctx);
            if (!mlir.oraTypeIsNull(bytes_ty) and mlir.oraTypeEqual(mlir_type, bytes_ty)) {
                return self.byteSequenceSort();
            }
            const none_ty = mlir.oraNoneTypeCreate(type_ctx);
            if (!mlir.oraTypeIsNull(none_ty) and mlir.oraTypeEqual(mlir_type, none_ty)) {
                // Model `none` as a unit-like boolean carrier. The specific value is irrelevant;
                // it only needs to be stable for error-union success payload plumbing.
                return z3.Z3_mk_bool_sort(self.context.ctx);
            }
        }

        if (mlir.oraTypeIsAEnum(mlir_type)) {
            const enum_sort = (try self.getEnumSort(mlir_type)) orelse return error.UnsupportedOperation;
            return enum_sort.sort;
        }

        if (mlir.oraTypeIsAAdt(mlir_type)) {
            const adt_sort = try self.getAdtSort(mlir_type);
            return adt_sort.sort;
        }

        if (mlir.oraTypeIsIntegerType(mlir_type)) {
            const builtin = mlir.oraTypeToBuiltin(mlir_type);
            const width = mlir.oraIntegerTypeGetWidth(builtin);
            if (width == 1) {
                return z3.Z3_mk_bool_sort(self.context.ctx);
            }
            return self.mkBitVectorSort(@intCast(width));
        }

        // check if it's a builtin integer type
        if (mlir.oraTypeIsAInteger(mlir_type)) {
            const width = mlir.oraIntegerTypeGetWidth(mlir_type);
            if (width == 1) {
                return z3.Z3_mk_bool_sort(self.context.ctx);
            }
            return self.mkBitVectorSort(@intCast(width));
        }

        const success_type = mlir.oraErrorUnionTypeGetSuccessType(mlir_type);
        if (!mlir.oraTypeIsNull(success_type)) {
            const eu = try self.getErrorUnionSort(mlir_type, success_type);
            return eu.sort;
        }

        const map_value_type = mlir.oraMapTypeGetValueType(mlir_type);
        if (!mlir.oraTypeIsNull(map_value_type)) {
            const value_sort = try self.encodeMLIRTypeWithProductFallback(map_value_type, record_product_degradation);
            // Get the actual key type from the map (e.g., address is 160 bits, not 256)
            const map_key_type = mlir.oraMapTypeGetKeyType(mlir_type);
            const key_sort = if (!mlir.oraTypeIsNull(map_key_type))
                try self.encodeMLIRTypeWithProductFallback(map_key_type, record_product_degradation)
            else blk: {
                self.recordSoundnessLoss(.missing_type_metadata, "map type missing key type encoded via opaque bv256 fallback");
                break :blk self.mkBitVectorSort(256);
            };
            return self.mkArraySort(key_sort, value_sort);
        }

        if (mlir.oraTypeIsAShaped(mlir_type)) {
            const elem_type = mlir.oraShapedTypeGetElementType(mlir_type);
            if (mlir.oraTypeIsNull(elem_type)) {
                self.recordSoundnessLoss(.missing_type_metadata, "shaped type missing element type encoded via opaque bv256 fallback");
                return self.mkBitVectorSort(256);
            }

            var sort = try self.encodeMLIRTypeWithProductFallback(elem_type, record_product_degradation);
            const rank_i = mlir.oraShapedTypeGetRank(mlir_type);
            if (rank_i <= 0) return sort;

            const rank: usize = @intCast(rank_i);
            const index_sort = self.mkBitVectorSort(256);
            for (0..rank) |_| {
                sort = self.mkArraySort(index_sort, sort);
            }
            return sort;
        }

        const product = self.getProductSort(mlir_type) catch |err| switch (err) {
            error.UnsupportedOperation => null,
            else => return err,
        };
        if (product) |resolved| {
            return resolved.sort;
        }

        const printed_type = try self.printMlirTypeOwned(mlir_type);
        defer self.allocator.free(printed_type);
        const trimmed_type = std.mem.trim(u8, printed_type, " \t\n\r");
        if (std.mem.startsWith(u8, trimmed_type, "!ora.struct<") or
            std.mem.startsWith(u8, trimmed_type, "!ora.struct_anon<") or
            std.mem.startsWith(u8, trimmed_type, "!ora.tuple<"))
        {
            if (record_product_degradation) {
                self.recordSoundnessLoss(.missing_product_metadata, "product MLIR type missing exact metadata encoded via opaque bv256 fallback");
            }
            return self.mkBitVectorSort(256);
        }

        self.recordSoundnessLoss(.unsupported_operation, "unsupported MLIR type encoded via opaque bv256 fallback");
        return self.mkBitVectorSort(256);
    }

    /// Dispatch operation to appropriate encoder based on operation name
    fn dispatchOperation(self: *Encoder, op_name: []const u8, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!z3.Z3_ast {
        // comparison operations
        if (std.mem.eql(u8, op_name, "arith.cmpi")) {
            // get predicate from attributes
            const predicate = try self.getCmpPredicate(mlir_op);
            const operand_types = [_]mlir.MlirType{
                mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0)),
                mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 1)),
            };
            return try self.encodeTypedCmpOp(predicate, operands, &operand_types, @intFromPtr(mlir_op.ptr));
        }

        if (std.mem.eql(u8, op_name, "ora.cmp")) {
            if (operands.len < 2) return error.InvalidOperandCount;
            const predicate = self.getStringAttr(mlir_op, "predicate") orelse {
                self.recordSoundnessLoss(.unsupported_operation, "ora.cmp missing predicate");
                return error.UnsupportedOperation;
            };
            const lhs_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0));
            const rhs_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 1));
            const op_id = @intFromPtr(mlir_op.ptr);
            if (std.mem.eql(u8, predicate, "eq")) return try self.encodeTypedComparisonOp(.Eq, operands[0], lhs_type, operands[1], rhs_type, op_id);
            if (std.mem.eql(u8, predicate, "ne")) return try self.encodeTypedComparisonOp(.Ne, operands[0], lhs_type, operands[1], rhs_type, op_id);
            if (std.mem.eql(u8, predicate, "lt") or std.mem.eql(u8, predicate, "ult")) return try self.encodeTypedComparisonOp(.Lt, operands[0], lhs_type, operands[1], rhs_type, op_id);
            if (std.mem.eql(u8, predicate, "le") or std.mem.eql(u8, predicate, "ule")) return try self.encodeTypedComparisonOp(.Le, operands[0], lhs_type, operands[1], rhs_type, op_id);
            if (std.mem.eql(u8, predicate, "gt") or std.mem.eql(u8, predicate, "ugt")) return try self.encodeTypedComparisonOp(.Gt, operands[0], lhs_type, operands[1], rhs_type, op_id);
            if (std.mem.eql(u8, predicate, "ge") or std.mem.eql(u8, predicate, "uge")) return try self.encodeTypedComparisonOp(.Ge, operands[0], lhs_type, operands[1], rhs_type, op_id);
            if (std.mem.eql(u8, predicate, "slt")) {
                const coerced = try self.coerceTypedComparisonOperands(operands[0], lhs_type, operands[1], rhs_type, true, op_id);
                return z3.Z3_mk_bvslt(self.context.ctx, coerced.lhs, coerced.rhs);
            }
            if (std.mem.eql(u8, predicate, "sle")) {
                const coerced = try self.coerceTypedComparisonOperands(operands[0], lhs_type, operands[1], rhs_type, true, op_id);
                return z3.Z3_mk_bvsle(self.context.ctx, coerced.lhs, coerced.rhs);
            }
            if (std.mem.eql(u8, predicate, "sgt")) {
                const coerced = try self.coerceTypedComparisonOperands(operands[0], lhs_type, operands[1], rhs_type, true, op_id);
                return z3.Z3_mk_bvsgt(self.context.ctx, coerced.lhs, coerced.rhs);
            }
            if (std.mem.eql(u8, predicate, "sge")) {
                const coerced = try self.coerceTypedComparisonOperands(operands[0], lhs_type, operands[1], rhs_type, true, op_id);
                return z3.Z3_mk_bvsge(self.context.ctx, coerced.lhs, coerced.rhs);
            }
            return error.UnsupportedPredicate;
        }

        // constant operations
        if (std.mem.eql(u8, op_name, "arith.constant")) {
            if (self.getStringAttr(mlir_op, "ora.bound_variable")) |bound_var_name| {
                const num_results = mlir.oraOperationGetNumResults(mlir_op);
                if (num_results < 1) return error.UnsupportedOperation;
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_type = mlir.oraValueGetType(result_value);
                const sort = try self.encodeMLIRType(result_type);
                if (self.lookupQuantifiedBinding(bound_var_name, sort)) |bound| {
                    return bound;
                }
                return try self.mkVariable(bound_var_name, sort);
            }
            const value_attr = mlir.oraOperationGetAttributeByName(mlir_op, mlir.oraStringRefCreate("value", 5));
            const value_type = mlir.oraOperationGetResult(mlir_op, 0);
            const mlir_type = mlir.oraValueGetType(value_type);
            const is_addr = mlir.oraTypeIsAddressType(mlir_type);
            const width: u32 = if (is_addr)
                160
            else if (mlir.oraTypeIsAInteger(mlir_type))
                @intCast(mlir.oraIntegerTypeGetWidth(mlir_type))
            else
                256;
            const value = self.parseConstAttrValue(value_attr, width) orelse blk: {
                self.recordSoundnessLoss(.internal_encoding_failure, "failed to parse MLIR constant attribute");
                break :blk if (is_addr) 0 else self.getConstantValue(mlir_op, width);
            };
            return try self.encodeConstantOp(value, width);
        }

        if (std.mem.eql(u8, op_name, "ora.const")) {
            const value_attr = mlir.oraOperationGetAttributeByName(mlir_op, mlir.oraStringRefCreate("value", 5));
            const value_type = mlir.oraOperationGetResult(mlir_op, 0);
            const mlir_type = mlir.oraValueGetType(value_type);
            const width: u32 = if (mlir.oraTypeIsAInteger(mlir_type))
                @intCast(mlir.oraIntegerTypeGetWidth(mlir_type))
            else if (mlir.oraTypeIsAddressType(mlir_type))
                160
            else
                256;
            const value = self.parseConstAttrValue(value_attr, width) orelse return error.UnsupportedOperation;
            return try self.encodeConstantOp(value, width);
        }

        if (std.mem.eql(u8, op_name, "ora.string.constant")) {
            const value = self.getStringAttr(mlir_op, "value") orelse return error.UnsupportedOperation;
            return try self.encodeByteSequence(value);
        }

        if (std.mem.eql(u8, op_name, "ora.bytes.constant")) {
            const value = self.getStringAttr(mlir_op, "value") orelse return error.UnsupportedOperation;
            const bytes = try self.decodeBytesHexLiteral(value);
            defer self.allocator.free(bytes);
            return try self.encodeByteSequence(bytes);
        }

        if (std.mem.eql(u8, op_name, "ora.length")) {
            if (operands.len < 1) return error.InvalidOperandCount;
            const num_results = mlir.oraOperationGetNumResults(mlir_op);
            if (num_results < 1) return z3.Z3_mk_seq_length(self.context.ctx, operands[0]);
            const result_value = mlir.oraOperationGetResult(mlir_op, 0);
            const result_type = mlir.oraValueGetType(result_value);
            const result_sort = try self.encodeMLIRType(mlir.oraValueGetType(result_value));
            const result_kind = z3.Z3_get_sort_kind(self.context.ctx, result_sort);
            if (result_kind == z3.Z3_BV_SORT) {
                const width = z3.Z3_get_bv_sort_size(self.context.ctx, result_sort);
                if (width == 256) {
                    if (try self.tryGetConstantByteSequenceLength(mlir.oraOperationGetOperand(mlir_op, 0))) |constant_len| {
                        return try self.encodeIntegerConstant(@intCast(constant_len), width);
                    }
                    return self.encodeByteSequenceLengthBv(operands[0]);
                }
                return self.degradeAstCoercion(result_sort, "sequence length to narrow bitvector requires explicit bound proof");
            }
            const length_int = z3.Z3_mk_seq_length(self.context.ctx, operands[0]);
            return try self.coerceTypedAstToSortOrUndef(length_int, result_type, result_sort, "sequence_length_result", @intFromPtr(mlir_op.ptr));
        }

        if (std.mem.eql(u8, op_name, "ora.byte_at")) {
            if (operands.len < 2) return error.InvalidOperandCount;
            const index_value = mlir.oraOperationGetOperand(mlir_op, 1);
            const index_type = mlir.oraValueGetType(index_value);
            const seq_index = self.coerceAstToSeqIndexInt(operands[1], self.isSignedMlirIntegerType(index_type));
            const byte_bv = z3.Z3_mk_seq_nth(self.context.ctx, operands[0], seq_index);
            const num_results = mlir.oraOperationGetNumResults(mlir_op);
            if (num_results < 1) return byte_bv;
            const result_value = mlir.oraOperationGetResult(mlir_op, 0);
            const result_type = mlir.oraValueGetType(result_value);
            const result_sort = try self.encodeMLIRType(mlir.oraValueGetType(result_value));
            const result_kind = z3.Z3_get_sort_kind(self.context.ctx, result_sort);
            if (result_kind == z3.Z3_BV_SORT) {
                const result_width = z3.Z3_get_bv_sort_size(self.context.ctx, result_sort);
                if (result_width == 8) return byte_bv;
                if (result_width > 8) {
                    return z3.Z3_mk_zero_ext(self.context.ctx, result_width - 8, byte_bv);
                }
                return self.degradeAstCoercion(result_sort, "byte extraction to narrow bitvector requires explicit truncation semantics");
            }
            return try self.coerceTypedAstToSortOrUndef(byte_bv, result_type, result_sort, "byte_at_result", @intFromPtr(mlir_op.ptr));
        }

        if (std.mem.eql(u8, op_name, "ora.concat")) {
            if (operands.len < 2) return error.InvalidOperandCount;
            return try self.encodeByteSequenceConcat(operands[0], operands[1]);
        }

        if (std.mem.eql(u8, op_name, "ora.slice")) {
            if (operands.len < 3) return error.InvalidOperandCount;
            return try self.encodeByteSequenceSlice(operands[0], operands[1], operands[2]);
        }

        if (std.mem.eql(u8, op_name, "ora.keccak256")) {
            return try self.encodeKeccak256Op(operands, mlir_op);
        }

        if (std.mem.eql(u8, op_name, "ora.storage.derive")) {
            return try self.encodeComputedStorageDeriveOp(operands, mlir_op);
        }

        if (std.mem.eql(u8, op_name, "ora.storage.word_load")) {
            return try self.encodeComputedStorageWordLoad(operands, mlir_op, mode);
        }

        if (std.mem.eql(u8, op_name, "ora.storage.word_store")) {
            return try self.encodeComputedStorageWordStore(operands, mlir_op, mode);
        }

        if (precompileEntryForOp(op_name)) |precompile_entry| {
            return try self.encodePrecompileOp(mlir_op, precompile_entry, operands);
        }

        if (std.mem.eql(u8, op_name, "ora.abi_encode") or
            std.mem.eql(u8, op_name, "ora.abi_encode_with_selector") or
            std.mem.eql(u8, op_name, "ora.abi_decode"))
        {
            return try self.encodeOpaqueBoundaryResult(mlir_op, op_name, operands, 0);
        }

        if (std.mem.eql(u8, op_name, "ora.old")) {
            const num_operands = mlir.oraOperationGetNumOperands(mlir_op);
            if (num_operands < 1) return error.InvalidOperandCount;
            const operand_value = mlir.oraOperationGetOperand(mlir_op, 0);
            return self.encodeValueWithMode(operand_value, .Old);
        }

        if (std.mem.eql(u8, op_name, "ora.quantified")) {
            return try self.encodeQuantifiedOp(mlir_op, mode);
        }

        if (std.mem.eql(u8, op_name, "ora.variable_placeholder")) {
            const num_results = mlir.oraOperationGetNumResults(mlir_op);
            if (num_results < 1) return error.UnsupportedOperation;
            const result_value = mlir.oraOperationGetResult(mlir_op, 0);
            const result_type = mlir.oraValueGetType(result_value);
            const sort = try self.encodeMLIRTypeForSymbol(result_type);
            const name = self.getStringAttr(mlir_op, "name") orelse "placeholder";
            if (self.lookupQuantifiedBinding(name, sort)) |bound| {
                return bound;
            }
            return try self.mkVariable(name, sort);
        }

        if (std.mem.eql(u8, op_name, "arith.andi") or std.mem.eql(u8, op_name, "arith.ori") or std.mem.eql(u8, op_name, "arith.xori")) {
            if (operands.len < 2) return error.InvalidOperandCount;
            const bw_op = if (std.mem.eql(u8, op_name, "arith.andi"))
                BitwiseOp.And
            else if (std.mem.eql(u8, op_name, "arith.ori"))
                BitwiseOp.Or
            else
                BitwiseOp.Xor;
            return try self.encodeBitwiseOp(bw_op, operands[0], operands[1]);
        }

        if (std.mem.eql(u8, op_name, "arith.shli") or std.mem.eql(u8, op_name, "arith.shrsi") or std.mem.eql(u8, op_name, "arith.shrui")) {
            if (operands.len < 2) return error.InvalidOperandCount;
            const shift_op = if (std.mem.eql(u8, op_name, "arith.shli"))
                ShiftOp.Shl
            else if (std.mem.eql(u8, op_name, "arith.shrsi"))
                ShiftOp.ShrSigned
            else
                ShiftOp.ShrUnsigned;
            const rhs_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 1));
            return try self.encodeShiftOp(shift_op, operands[0], operands[1], rhs_type, @intFromPtr(mlir_op.ptr));
        }

        if (std.mem.eql(u8, op_name, "arith.bitcast")) {
            if (operands.len < 1) return error.InvalidOperandCount;
            return operands[0];
        }

        if (std.mem.eql(u8, op_name, "arith.extui") or
            std.mem.eql(u8, op_name, "arith.extsi") or
            std.mem.eql(u8, op_name, "arith.trunci") or
            std.mem.eql(u8, op_name, "arith.index_cast") or
            std.mem.eql(u8, op_name, "arith.index_castui") or
            std.mem.eql(u8, op_name, "arith.index_castsi"))
        {
            return try self.encodeUnaryIntCast(mlir_op, op_name, operands);
        }

        // arithmetic operations
        if (std.mem.startsWith(u8, op_name, "arith.")) {
            return try self.encodeArithOp(op_name, operands, mlir_op);
        }

        if (std.mem.eql(u8, op_name, "ora.add_wrapping") or
            std.mem.eql(u8, op_name, "ora.sub_wrapping") or
            std.mem.eql(u8, op_name, "ora.mul_wrapping"))
        {
            if (operands.len < 2) return error.InvalidOperandCount;
            const arith_op = if (std.mem.eql(u8, op_name, "ora.add_wrapping"))
                ArithmeticOp.Add
            else if (std.mem.eql(u8, op_name, "ora.sub_wrapping"))
                ArithmeticOp.Sub
            else
                ArithmeticOp.Mul;
            return self.encodeArithmeticOp(arith_op, operands[0], operands[1]);
        }

        if (std.mem.eql(u8, op_name, "ora.shl_wrapping") or
            std.mem.eql(u8, op_name, "ora.shr_wrapping"))
        {
            if (operands.len < 2) return error.InvalidOperandCount;
            const lhs_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0));
            const rhs_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 1));
            const shift_op: ShiftOp = if (std.mem.eql(u8, op_name, "ora.shl_wrapping"))
                .Shl
            else blk: {
                const signed_attr = mlir.oraOperationGetAttributeByName(
                    mlir_op,
                    mlir.oraStringRefCreate("ora.integer_signed".ptr, "ora.integer_signed".len),
                );
                if (!mlir.oraAttributeIsNull(signed_attr)) {
                    break :blk if (mlir.oraBoolAttrGetValue(signed_attr)) .ShrSigned else .ShrUnsigned;
                }
                if (mlir.oraTypeIsIntegerType(lhs_type)) {
                    break :blk if (self.isSignedBitPatternType(lhs_type)) .ShrSigned else .ShrUnsigned;
                }
                return try self.soundnessLossUndef(
                    z3.Z3_get_sort(self.context.ctx, operands[0]),
                    "shr_wrapping_signedness",
                    @intFromPtr(mlir_op.ptr),
                    .missing_type_metadata,
                    "ora.shr_wrapping on a builtin integer carrier has no compiler-owned signedness metadata",
                );
            };
            return try self.encodeWrappingShiftOp(shift_op, operands[0], operands[1], rhs_type, @intFromPtr(mlir_op.ptr));
        }

        if (std.mem.eql(u8, op_name, "ora.power")) {
            if (operands.len < 2) return error.InvalidOperandCount;
            return try self.encodePowerOp(
                operands[0],
                mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0)),
                operands[1],
                mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 1)),
                @intFromPtr(mlir_op.ptr),
            );
        }

        // storage operations
        if (std.mem.eql(u8, op_name, "ora.sload")) {
            const global_name = self.getStringAttr(mlir_op, "global") orelse return error.UnsupportedOperation;
            const num_results = mlir.oraOperationGetNumResults(mlir_op);
            if (num_results < 1) return error.UnsupportedOperation;
            const result_value = mlir.oraOperationGetResult(mlir_op, 0);
            const result_type = mlir.oraValueGetType(result_value);
            const result_sort = try self.encodeMLIRType(result_type);
            if (!self.verify_state) {
                const op_id = @intFromPtr(mlir_op.ptr);
                return try self.soundnessLossUndef(result_sort, "sload", op_id, .user_disabled_state_verification, "state verification is disabled; storage loads are unknown");
            }
            if (mode == .Old) {
                return try self.getOrCreateOldGlobal(global_name, result_sort);
            }
            return try self.getOrCreateGlobal(global_name, result_sort);
        }

        if (std.mem.eql(u8, op_name, "ora.sstore")) {
            if (operands.len < 1) return error.InvalidOperandCount;
            if (!self.verify_state) {
                self.recordSoundnessLoss(.user_disabled_state_verification, "state verification is disabled; storage stores are not modeled");
                return operands[0];
            }
            const global_name = self.getStringAttr(mlir_op, "global") orelse return error.UnsupportedOperation;
            const operand_value = mlir.oraOperationGetOperand(mlir_op, 0);
            const operand_type = mlir.oraValueGetType(operand_value);
            const operand_sort = try self.encodeMLIRType(operand_type);
            if (mode == .Old) {
                _ = try self.getOrCreateOldGlobal(global_name, operand_sort);
            } else {
                _ = try self.getOrCreateGlobal(global_name, operand_sort);
                if (self.global_map.getPtr(global_name)) |existing| {
                    existing.* = operands[0];
                    try self.markGlobalSlotWritten(global_name);
                } else {
                    const key = try self.allocator.dupe(u8, global_name);
                    try self.global_map.put(key, operands[0]);
                    try self.markGlobalSlotWritten(global_name);
                }
            }
            return operands[0];
        }

        if (std.mem.eql(u8, op_name, "ora.map_get")) {
            if (operands.len >= 2) {
                if (!self.verify_state) {
                    const num_results = mlir.oraOperationGetNumResults(mlir_op);
                    if (num_results < 1) return error.UnsupportedOperation;
                    const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                    const result_type = mlir.oraValueGetType(result_value);
                    const result_sort = try self.encodeMLIRType(result_type);
                    const op_id = @intFromPtr(mlir_op.ptr);
                    return try self.soundnessLossUndef(result_sort, "map_get", op_id, .user_disabled_state_verification, "state verification is disabled; map loads are unknown");
                }
                const map_sort = z3.Z3_get_sort(self.context.ctx, operands[0]);
                if (!self.isArraySort(map_sort)) return error.UnsupportedOperation;
                const key_sort = z3.Z3_get_array_sort_domain(self.context.ctx, map_sort);
                const key = try self.coerceTypedAstToSortOrUndef(
                    operands[1],
                    mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 1)),
                    key_sort,
                    "map_get_key",
                    @intFromPtr(mlir_op.ptr),
                );
                return self.encodeSelect(operands[0], key);
            }
        }

        if (std.mem.eql(u8, op_name, "ora.map_store")) {
            if (operands.len >= 3) {
                if (!self.verify_state) {
                    self.recordSoundnessLoss(.user_disabled_state_verification, "state verification is disabled; map stores are not modeled");
                    const num_results = mlir.oraOperationGetNumResults(mlir_op);
                    if (num_results > 0) return operands[2];
                    return self.encodeBoolConstant(true);
                }
                const map_sort = z3.Z3_get_sort(self.context.ctx, operands[0]);
                if (!self.isArraySort(map_sort)) return error.UnsupportedOperation;
                const key_sort = z3.Z3_get_array_sort_domain(self.context.ctx, map_sort);
                const value_sort = z3.Z3_get_array_sort_range(self.context.ctx, map_sort);
                const key = try self.coerceTypedAstToSortOrUndef(
                    operands[1],
                    mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 1)),
                    key_sort,
                    "map_store_key",
                    @intFromPtr(mlir_op.ptr),
                );
                const value = try self.coerceTypedAstToSortOrUndef(
                    operands[2],
                    mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 2)),
                    value_sort,
                    "map_store_value",
                    @intFromPtr(mlir_op.ptr),
                );
                const stored = self.encodeStore(operands[0], key, value);
                // A concrete array store already carries its own frame semantics
                // through Z3's array theory. Emitting an additional quantified
                // frame axiom here is redundant and can make unrelated safety
                // obligation vacuity checks inconclusive.
                if (mode == .Current) {
                    const map_operand = mlir.oraOperationGetOperand(mlir_op, 0);
                    const map_operand_id = @intFromPtr(map_operand.ptr);
                    try self.value_bindings.put(map_operand_id, stored);
                    try self.value_map.put(map_operand_id, stored);
                    if (self.mapOperandUsesNestedGet(map_operand)) {
                        try self.tryUpdateNestedGlobalMapStore(map_operand, stored, mode);
                    } else if (self.resolveGlobalNameFromMapOperand(map_operand)) |global_name| {
                        _ = try self.getOrCreateGlobal(global_name, map_sort);
                        if (self.global_map.getPtr(global_name)) |existing| {
                            existing.* = stored;
                            try self.markGlobalSlotWritten(global_name);
                        } else {
                            const global_key = try self.allocator.dupe(u8, global_name);
                            try self.global_map.put(global_key, stored);
                            try self.markGlobalSlotWritten(global_name);
                        }
                    } else {
                        // Nested map write (e.g., root[a][b] = v) may target a map_get
                        // result. Rebuild and thread the root global map update so later
                        // reads observe the inner write.
                        try self.tryUpdateNestedGlobalMapStore(map_operand, stored, mode);
                    }
                }
                const num_results = mlir.oraOperationGetNumResults(mlir_op);
                if (num_results > 0) return stored;
                return self.encodeBoolConstant(true);
            }
        }

        if (std.mem.eql(u8, op_name, "ora.create")) {
            return try self.encodeResourceBoundaryOp(mlir_op, operands, mode, true);
        }

        if (std.mem.eql(u8, op_name, "ora.destroy")) {
            return try self.encodeResourceBoundaryOp(mlir_op, operands, mode, false);
        }

        if (std.mem.eql(u8, op_name, "ora.move")) {
            return try self.encodeResourceMoveOp(mlir_op, operands, mode);
        }

        if (std.mem.eql(u8, op_name, "ora.tuple_create")) {
            const num_results = mlir.oraOperationGetNumResults(mlir_op);
            if (num_results < 1) return error.UnsupportedOperation;
            const result_value = mlir.oraOperationGetResult(mlir_op, 0);
            const product = (try self.getProductSort(mlir.oraValueGetType(result_value))) orelse return error.UnsupportedOperation;
            if (operands.len != product.fields.len) return error.InvalidOperandCount;
            return z3.Z3_mk_app(self.context.ctx, product.ctor, @intCast(operands.len), operands.ptr);
        }

        if (std.mem.eql(u8, op_name, "ora.tuple_extract")) {
            const tuple_operand = mlir.oraOperationGetOperand(mlir_op, 0);
            const index_attr = mlir.oraOperationGetAttributeByName(mlir_op, .{ .data = "index".ptr, .length = 5 });
            if (mlir.oraAttributeIsNull(index_attr)) return error.UnsupportedOperation;
            const index: usize = @intCast(mlir.oraIntegerAttrGetValueSInt(index_attr));

            if (try self.getProductSort(mlir.oraValueGetType(tuple_operand))) |product| {
                if (z3.Z3_get_sort(self.context.ctx, operands[0]) == product.sort) {
                    const field = product.fieldAt(index) orelse return error.UnsupportedOperation;
                    return z3.Z3_mk_app(self.context.ctx, field.projection, 1, &[_]z3.Z3_ast{operands[0]});
                }
            }

            const result_value = mlir.oraOperationGetResult(mlir_op, 0);
            const result_sort = try self.encodeMLIRType(mlir.oraValueGetType(result_value));
            self.recordSoundnessLoss(.missing_product_metadata, "tuple_extract requires exact product metadata");
            return try self.soundnessLossUndef(result_sort, "tuple_extract_result", @intFromPtr(mlir_op.ptr), .missing_product_metadata, "tuple_extract requires exact product metadata");
        }

        if (std.mem.eql(u8, op_name, "ora.refinement_to_base")) {
            if (operands.len >= 1) {
                const operand_value = mlir.oraOperationGetOperand(mlir_op, 0);
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_sort = try self.encodeMLIRType(mlir.oraValueGetType(result_value));
                return try self.coerceTypedAstToSortOrUndef(
                    operands[0],
                    mlir.oraValueGetType(operand_value),
                    result_sort,
                    "refinement_to_base",
                    @intFromPtr(mlir_op.ptr),
                );
            }
        }

        if (std.mem.eql(u8, op_name, "builtin.unrealized_conversion_cast")) {
            if (operands.len >= 1) {
                const operand_value = mlir.oraOperationGetOperand(mlir_op, 0);
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_sort = try self.encodeMLIRType(mlir.oraValueGetType(result_value));
                return try self.coerceTypedAstToSortOrUndef(
                    operands[0],
                    mlir.oraValueGetType(operand_value),
                    result_sort,
                    "unrealized_conversion_cast",
                    @intFromPtr(mlir_op.ptr),
                );
            }
        }

        if (std.mem.eql(u8, op_name, "ora.base_to_refinement")) {
            if (operands.len >= 1) {
                const operand_value = mlir.oraOperationGetOperand(mlir_op, 0);
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_sort = try self.encodeMLIRType(mlir.oraValueGetType(result_value));
                return try self.coerceTypedAstToSortOrUndef(
                    operands[0],
                    mlir.oraValueGetType(operand_value),
                    result_sort,
                    "base_to_refinement",
                    @intFromPtr(mlir_op.ptr),
                );
            }
        }

        // ---- ora.assert: encode condition as a verification obligation ----
        // Handles checked-arithmetic overflow assertions and runtime guards.
        //
        // Note: cf.assert is handled in verification extraction where tagged
        // requires/ensures are interpreted with their dedicated semantics.
        if (std.mem.eql(u8, op_name, "ora.assert")) {
            if (operands.len >= 1) {
                const condition = if (try self.tryEncodeAssertCondition(mlir_op, .Current)) |specialized|
                    specialized
                else
                    self.coerceToBool(operands[0]);
                self.addObligation(condition);
                return condition;
            }
        }

        // ---- ora.assume: encode condition as a known-true assumption ----
        // Handles bitfield read bounds, control-flow-derived facts, etc.
        if (std.mem.eql(u8, op_name, "ora.assume")) {
            if (operands.len >= 1) {
                const condition = self.coerceToBool(operands[0]);
                self.addConstraintWithSource(condition, .assume, "assume");
                return condition;
            }
        }

        // ---- ora.struct_instantiate: model as a constrained constructor ----
        // Uses struct declaration field order to tie field extracts to operands.
        if (std.mem.eql(u8, op_name, "ora.struct_instantiate")) {
            if (mlir.oraOperationGetNumResults(mlir_op) >= 1) {
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_type = mlir.oraValueGetType(result_value);
                const product = self.getProductSort(result_type) catch |err| switch (err) {
                    error.UnsupportedOperation => null,
                    else => return err,
                };
                if (product) |resolved| {
                    if (operands.len != resolved.fields.len) return error.InvalidOperandCount;
                    return z3.Z3_mk_app(self.context.ctx, resolved.ctor, @intCast(operands.len), operands.ptr);
                }

                var field_names_str = self.getStringAttr(mlir_op, "ora.field_names");
                var field_names_owned: ?[]u8 = null;
                defer if (field_names_owned) |owned| self.allocator.free(owned);
                if (field_names_str == null) {
                    const names_attr = mlir.oraOperationGetAttributeByName(mlir_op, mlir.oraStringRefCreate("ora.field_names", 15));
                    field_names_owned = try self.buildFieldNamesCsvFromAttr(names_attr);
                    field_names_str = field_names_owned;
                }
                if (field_names_str == null) {
                    if (self.getStringAttr(mlir_op, "struct_name")) |struct_name| {
                        field_names_str = self.struct_field_names_csv.get(struct_name);
                    }
                }
                if (field_names_str == null) {
                    field_names_owned = try self.lookupStructFieldNamesInScope(mlir_op, result_type);
                    field_names_str = field_names_owned;
                }
                if (field_names_str) |csv| {
                    var it = std.mem.splitScalar(u8, csv, ',');
                    var names = std.ArrayList([]const u8).empty;
                    defer names.deinit(self.allocator);
                    var types = std.ArrayList(mlir.MlirType).empty;
                    defer types.deinit(self.allocator);
                    var index: usize = 0;
                    while (it.next()) |part| : (index += 1) {
                        const trimmed = std.mem.trim(u8, part, " \t\n\r");
                        if (trimmed.len == 0) continue;
                        if (index >= operands.len) break;
                        try names.append(self.allocator, trimmed);
                        try types.append(self.allocator, mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, @intCast(index))));
                    }
                    if (names.items.len == operands.len) {
                        if (try self.ensureNamedStructProductSortFromFieldInfo(result_type, names.items, types.items)) |resolved| {
                            return z3.Z3_mk_app(self.context.ctx, resolved.ctor, @intCast(operands.len), operands.ptr);
                        }
                    }
                }

                const result_sort = try self.encodeMLIRType(result_type);
                self.recordSoundnessLoss(.missing_product_metadata, "ora.struct_instantiate requires exact product metadata");
                return try self.soundnessLossUndef(result_sort, "struct_instantiate_result", @intFromPtr(mlir_op.ptr), .missing_product_metadata, "ora.struct_instantiate requires exact product metadata");
            }
        }

        // ---- ora.struct_init: model as an uninterpreted constructor ----
        // Used by @addWithOverflow etc. to return (value, overflow) tuples.
        if (std.mem.eql(u8, op_name, "ora.struct_init")) {
            if (mlir.oraOperationGetNumResults(mlir_op) >= 1) {
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_type = mlir.oraValueGetType(result_value);
                const product = self.getProductSort(result_type) catch |err| switch (err) {
                    error.UnsupportedOperation => null,
                    else => return err,
                };
                if (product) |resolved| {
                    if (operands.len != resolved.fields.len) return error.InvalidOperandCount;
                    return z3.Z3_mk_app(self.context.ctx, resolved.ctor, @intCast(operands.len), operands.ptr);
                }
                var field_names_str = self.getStringAttr(mlir_op, "ora.field_names");
                var field_names_owned: ?[]u8 = null;
                defer if (field_names_owned) |owned| self.allocator.free(owned);
                if (field_names_str == null) {
                    const names_attr = mlir.oraOperationGetAttributeByName(mlir_op, mlir.oraStringRefCreate("ora.field_names", 15));
                    field_names_owned = try self.buildFieldNamesCsvFromAttr(names_attr);
                    field_names_str = field_names_owned;
                }
                if (field_names_str == null) {
                    field_names_owned = try self.lookupStructFieldNamesInScope(mlir_op, result_type);
                    field_names_str = field_names_owned;
                }
                if (field_names_str) |csv| {
                    var it = std.mem.splitScalar(u8, csv, ',');
                    var names = std.ArrayList([]const u8).empty;
                    defer names.deinit(self.allocator);
                    var types = std.ArrayList(mlir.MlirType).empty;
                    defer types.deinit(self.allocator);
                    var index: usize = 0;
                    while (it.next()) |part| : (index += 1) {
                        const trimmed = std.mem.trim(u8, part, " \t\n\r");
                        if (trimmed.len == 0) continue;
                        if (index >= operands.len) break;
                        try names.append(self.allocator, trimmed);
                        try types.append(self.allocator, mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, @intCast(index))));
                    }
                    if (names.items.len == operands.len) {
                        if (try self.ensureNamedStructProductSortFromFieldInfo(result_type, names.items, types.items)) |resolved| {
                            return z3.Z3_mk_app(self.context.ctx, resolved.ctor, @intCast(operands.len), operands.ptr);
                        }
                    }
                }
                const result_sort = try self.encodeMLIRType(result_type);
                self.recordSoundnessLoss(.missing_product_metadata, "ora.struct_init requires exact product metadata");
                return try self.soundnessLossUndef(result_sort, "struct_init_result", @intFromPtr(mlir_op.ptr), .missing_product_metadata, "ora.struct_init requires exact product metadata");
            }
        }

        if (std.mem.eql(u8, op_name, "func.call") or std.mem.eql(u8, op_name, "call")) {
            return try self.encodeFuncCall(mlir_op, operands, mode);
        }

        if (std.mem.eql(u8, op_name, "ora.error.return")) {
            return try self.encodeErrorReturnOp(operands, mlir_op);
        }

        if (std.mem.eql(u8, op_name, "ora.error.unwrap") or
            std.mem.eql(u8, op_name, "ora.error.ok") or
            std.mem.eql(u8, op_name, "ora.error.err") or
            std.mem.eql(u8, op_name, "ora.error.is_error") or
            std.mem.eql(u8, op_name, "ora.error.get_error"))
        {
            return try self.encodeErrorUnionOp(op_name, operands, mlir_op);
        }

        if (std.mem.eql(u8, op_name, "ora.enum_constant")) {
            const enum_name = self.getStringAttr(mlir_op, "enum_name") orelse return error.UnsupportedOperation;
            const variant_name = self.getStringAttr(mlir_op, "variant_name") orelse return error.UnsupportedOperation;
            const result_value = mlir.oraOperationGetResult(mlir_op, 0);
            const result_type = mlir.oraValueGetType(result_value);
            if (!mlir.oraTypeIsAEnum(result_type)) {
                const result_sort = try self.encodeMLIRType(result_type);
                const result_kind = z3.Z3_get_sort_kind(self.context.ctx, result_sort);
                if (result_kind == z3.Z3_BV_SORT) {
                    const ordinal_attr = mlir.oraOperationGetAttributeByName(mlir_op, mlir.oraStringRefCreate("ora.enum_ordinal", 16));
                    if (mlir.oraAttributeIsNull(ordinal_attr)) return error.UnsupportedOperation;
                    const ordinal = self.parseConstAttrValue(ordinal_attr, 256) orelse return error.UnsupportedOperation;
                    const width = z3.Z3_get_bv_sort_size(self.context.ctx, result_sort);
                    return try self.encodeIntegerConstant(ordinal, width);
                }
                if (result_kind == z3.Z3_BOOL_SORT) {
                    const ordinal_attr = mlir.oraOperationGetAttributeByName(mlir_op, mlir.oraStringRefCreate("ora.enum_ordinal", 16));
                    if (mlir.oraAttributeIsNull(ordinal_attr)) return error.UnsupportedOperation;
                    const ordinal = self.parseConstAttrValue(ordinal_attr, 256) orelse return error.UnsupportedOperation;
                    return if (ordinal != 0) z3.Z3_mk_true(self.context.ctx) else z3.Z3_mk_false(self.context.ctx);
                }
                if (result_kind == z3.Z3_SEQ_SORT) {
                    const string_attr = mlir.oraOperationGetAttributeByName(mlir_op, mlir.oraStringRefCreate("ora.enum_string_value", 21));
                    if (!mlir.oraAttributeIsNull(string_attr)) {
                        const value = mlir.oraStringAttrGetValue(string_attr);
                        return try self.encodeByteSequence(value.data[0..value.length]);
                    }
                    const bytes_attr = mlir.oraOperationGetAttributeByName(mlir_op, mlir.oraStringRefCreate("ora.enum_bytes_value", 20));
                    if (!mlir.oraAttributeIsNull(bytes_attr)) {
                        const value = mlir.oraStringAttrGetValue(bytes_attr);
                        const bytes = try self.decodeBytesHexLiteral(value.data[0..value.length]);
                        defer self.allocator.free(bytes);
                        return try self.encodeByteSequence(bytes);
                    }
                    const token = try std.fmt.allocPrint(self.allocator, "{s}.{s}", .{ enum_name, variant_name });
                    defer self.allocator.free(token);
                    return try self.encodeByteSequence(token);
                }
                return try self.soundnessLossUndef(result_sort, "enum_constant", @intFromPtr(mlir_op.ptr), .unsupported_operation, "unsupported enum constant result sort");
            }
            const enum_sort = try self.getEnumSortByName(enum_name);
            const variant = enum_sort.findVariant(variant_name) orelse return error.UnsupportedOperation;
            return z3.Z3_mk_app(self.context.ctx, variant.ctor, 0, null);
        }

        if (std.mem.eql(u8, op_name, "ora.adt.construct")) {
            if (mlir.oraOperationGetNumResults(mlir_op) < 1) return error.UnsupportedOperation;
            const variant_name = self.getStringAttr(mlir_op, "variant_name") orelse return error.UnsupportedOperation;
            const result_type = mlir.oraValueGetType(mlir.oraOperationGetResult(mlir_op, 0));
            const adt_sort = try self.getAdtSort(result_type);
            const variant = adt_sort.findVariant(variant_name) orelse return error.UnsupportedOperation;
            if (variant.payload_is_unit) {
                if (operands.len != 0) return error.InvalidOperandCount;
                return z3.Z3_mk_app(self.context.ctx, variant.ctor, 0, null);
            }
            if (operands.len != 1) return error.InvalidOperandCount;
            return z3.Z3_mk_app(self.context.ctx, variant.ctor, 1, &[_]z3.Z3_ast{operands[0]});
        }

        if (std.mem.eql(u8, op_name, "ora.adt.tag")) {
            if (operands.len != 1 or mlir.oraOperationGetNumResults(mlir_op) < 1) return error.InvalidOperandCount;
            const value_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0));
            const result_type = mlir.oraValueGetType(mlir.oraOperationGetResult(mlir_op, 0));
            const result_sort = try self.encodeMLIRType(result_type);
            if (z3.Z3_get_sort_kind(self.context.ctx, result_sort) != z3.Z3_BV_SORT) {
                return try self.soundnessLossUndef(result_sort, "adt_tag", @intFromPtr(mlir_op.ptr), .unsupported_operation, "adt.tag result must be a bitvector integer");
            }
            const width = z3.Z3_get_bv_sort_size(self.context.ctx, result_sort);
            const adt_sort = try self.getAdtSort(value_type);
            var result: ?z3.Z3_ast = null;
            for (adt_sort.variants, 0..) |variant, index| {
                const index_ast = try self.encodeIntegerConstant(index, width);
                if (result) |current| {
                    const is_variant = z3.Z3_mk_app(self.context.ctx, variant.tester, 1, &[_]z3.Z3_ast{operands[0]});
                    result = z3.Z3_mk_ite(self.context.ctx, is_variant, index_ast, current);
                } else {
                    result = index_ast;
                }
            }
            return result orelse error.UnsupportedOperation;
        }

        if (std.mem.eql(u8, op_name, "ora.adt.payload")) {
            if (operands.len != 1) return error.InvalidOperandCount;
            const variant_name = self.getStringAttr(mlir_op, "variant_name") orelse return error.UnsupportedOperation;
            const value_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0));
            const adt_sort = try self.getAdtSort(value_type);
            const variant = adt_sort.findVariant(variant_name) orelse return error.UnsupportedOperation;
            if (variant.payload_is_unit) return error.UnsupportedOperation;
            return z3.Z3_mk_app(self.context.ctx, variant.projection, 1, &[_]z3.Z3_ast{operands[0]});
        }

        if (std.mem.eql(u8, op_name, "ora.adt.match_arm")) {
            self.noteSoundnessLossAtOp(.unsupported_operation, mlir_op, "ora.adt.match_arm must be lowered before SMT encoding");
            return error.UnsupportedOperation;
        }

        if (std.mem.eql(u8, op_name, "ora.i160.to.addr")) {
            if (operands.len >= 1) {
                return operands[0];
            }
        }

        if (std.mem.eql(u8, op_name, "ora.addr.to.i160")) {
            if (operands.len >= 1) {
                return z3.Z3_mk_extract(self.context.ctx, 159, 0, operands[0]);
            }
        }

        if (std.mem.eql(u8, op_name, "ora.struct_field_extract")) {
            if (operands.len >= 1) {
                const field_name = self.getStringAttr(mlir_op, "field_name") orelse {
                    self.recordSoundnessLoss(.missing_product_metadata, "struct_field_extract missing field_name");
                    return error.UnsupportedOperation;
                };
                const struct_operand = mlir.oraOperationGetOperand(mlir_op, 0);
                var product = self.getProductSort(mlir.oraValueGetType(struct_operand)) catch |err| switch (err) {
                    error.UnsupportedOperation => null,
                    else => return err,
                };
                if (product == null) {
                    product = self.recoverProductSortFromStructMetadata(
                        mlir_op,
                        mlir.oraValueGetType(struct_operand),
                        struct_operand,
                        null,
                        null,
                    ) catch |err| switch (err) {
                        error.UnsupportedOperation => null,
                        else => return err,
                    };
                }
                if (product) |resolved| {
                    if (z3.Z3_get_sort(self.context.ctx, operands[0]) == resolved.sort) {
                        const field = resolved.findField(field_name) orelse return error.UnsupportedOperation;
                        return z3.Z3_mk_app(self.context.ctx, field.projection, 1, &[_]z3.Z3_ast{operands[0]});
                    }
                }
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_type = mlir.oraValueGetType(result_value);
                const result_sort = try self.encodeMLIRType(result_type);
                self.recordSoundnessLoss(.missing_product_metadata, "struct_field_extract requires exact product metadata");
                return try self.soundnessLossUndef(result_sort, "struct_field_extract_result", @intFromPtr(mlir_op.ptr), .missing_product_metadata, "struct_field_extract requires exact product metadata");
            }
        }

        if (std.mem.eql(u8, op_name, "ora.struct_field_update")) {
            if (operands.len >= 2 and mlir.oraOperationGetNumResults(mlir_op) >= 1) {
                const source_value = mlir.oraOperationGetOperand(mlir_op, 0);
                const field_name = self.getStringAttr(mlir_op, "field_name") orelse {
                    self.recordSoundnessLoss(.missing_product_metadata, "struct_field_update missing field_name");
                    return error.UnsupportedOperation;
                };
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_type = mlir.oraValueGetType(result_value);
                var product = self.getProductSort(result_type) catch |err| switch (err) {
                    error.UnsupportedOperation => null,
                    else => return err,
                };
                if (product == null) {
                    product = self.recoverProductSortFromStructMetadata(
                        mlir_op,
                        result_type,
                        source_value,
                        "missing struct declaration metadata for struct update",
                        "missing struct field type metadata for struct update",
                    ) catch |err| switch (err) {
                        error.UnsupportedOperation => null,
                        else => return err,
                    };
                }
                if (product) |resolved| {
                    if (z3.Z3_get_sort(self.context.ctx, operands[0]) == resolved.sort) {
                        var args = try self.allocator.alloc(z3.Z3_ast, resolved.fields.len);
                        defer self.allocator.free(args);
                        for (resolved.fields, 0..) |field, index| {
                            args[index] = if (std.mem.eql(u8, field.name, field_name))
                                operands[1]
                            else
                                z3.Z3_mk_app(self.context.ctx, field.projection, 1, &[_]z3.Z3_ast{operands[0]});
                        }
                        return z3.Z3_mk_app(self.context.ctx, resolved.ctor, @intCast(args.len), args.ptr);
                    }
                }
                const result_sort = try self.encodeMLIRType(result_type);
                self.recordSoundnessLoss(.missing_product_metadata, "struct_field_update requires exact product metadata");
                return try self.soundnessLossUndef(result_sort, "struct_field_update_result", @intFromPtr(mlir_op.ptr), .missing_product_metadata, "struct_field_update requires exact product metadata");
            }
        }

        // control flow
        if (std.mem.eql(u8, op_name, "scf.if")) {
            if (operands.len >= 1) {
                const condition = operands[0];
                const then_expr = try self.extractRegionYield(mlir_op, 0, 0, mode);
                const else_expr = try self.extractRegionYield(mlir_op, 1, 0, mode);
                return try self.encodeControlFlow(op_name, condition, then_expr, else_expr);
            }
        }

        if (std.mem.eql(u8, op_name, "scf.while") or std.mem.eql(u8, op_name, "scf.for")) {
            if (try self.tryEncodeLoopResult(mlir_op, op_name, 0, mode)) |encoded| {
                return encoded;
            }
            return try self.encodeStructuredControlResult(mlir_op, op_name, operands, 0);
        }

        if (std.mem.eql(u8, op_name, "scf.execute_region")) {
            const result_value = mlir.oraOperationGetResult(mlir_op, 0);
            const result_sort = try self.encodeMLIRType(mlir.oraValueGetType(result_value));
            const op_id = @intFromPtr(mlir_op.ptr);
            return (try self.extractRegionYield(mlir_op, 0, 0, mode)) orelse
                try self.soundnessLossUndef(result_sort, "execute_region_result", op_id, .missing_control_flow_summary, "scf.execute_region result missing region yield");
        }

        if (std.mem.eql(u8, op_name, "ora.try_stmt")) {
            return try self.encodeTryStmtResultWithMode(mlir_op, 0, mode);
        }

        if (std.mem.eql(u8, op_name, "memref.alloca")) {
            const num_results = mlir.oraOperationGetNumResults(mlir_op);
            if (num_results >= 1) {
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_type = mlir.oraValueGetType(result_value);
                const result_sort = try self.encodeMLIRType(result_type);
                const op_id = @intFromPtr(mlir_op.ptr);
                return try self.freshSymbol(result_sort, "memref_alloca", op_id);
            }
        }

        if (std.mem.eql(u8, op_name, "memref.store")) {
            // Track scalar local memref state (rank-0 alloca pattern used by lowered locals).
            if (operands.len < 2) return error.InvalidOperandCount;
            const num_operands = mlir.oraOperationGetNumOperands(mlir_op);
            if (num_operands == 2) {
                const stored_value = mlir.oraOperationGetOperand(mlir_op, 0);
                try self.preserveComputedStorageModelForValue(stored_value, operands[0]);
                const memref_value = mlir.oraOperationGetOperand(mlir_op, 1);
                const memref_id = @intFromPtr(memref_value.ptr);
                const tracked = TrackedMemrefState{
                    .value = operands[0],
                    .initialized = self.boolTrue(),
                };
                if (mode == .Old) {
                    try self.memref_old_map.put(memref_id, tracked);
                } else {
                    try self.memref_map.put(memref_id, tracked);
                }
            } else if (num_operands > 2) {
                const memref_value = mlir.oraOperationGetOperand(mlir_op, 1);
                const memref_id = @intFromPtr(memref_value.ptr);
                const map = if (mode == .Old) &self.memref_old_map else &self.memref_map;
                const existing_memref = map.get(memref_id);
                const base = if (existing_memref) |tracked|
                    tracked.value
                else
                    operands[1];
                const value_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0));
                var index_types = try self.allocator.alloc(mlir.MlirType, operands.len - 2);
                defer self.allocator.free(index_types);
                for (0..index_types.len) |i| {
                    index_types[i] = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, @intCast(i + 2)));
                }
                const updated = try self.encodeShapedWriteToBase(base, operands[0], operands[2..], index_types, value_type);
                var storage_range = if (existing_memref) |tracked| tracked.storage_range else null;
                if (operands.len == 3) {
                    if (self.constIndexValue(mlir.oraOperationGetOperand(mlir_op, 2))) |index| {
                        switch (index) {
                            0 => {
                                const stored_value = mlir.oraOperationGetOperand(mlir_op, 0);
                                try self.preserveComputedStorageModelForValue(stored_value, operands[0]);
                                var range = storage_range orelse TrackedStorageRangeState{};
                                range.slot = operands[0];
                                storage_range = range;
                            },
                            1 => {
                                var range = storage_range orelse TrackedStorageRangeState{};
                                range.len = operands[0];
                                storage_range = range;
                            },
                            else => {},
                        }
                    }
                }
                try map.put(memref_id, .{
                    .value = updated,
                    .initialized = self.boolTrue(),
                    .storage_range = storage_range,
                });
                if (mode == .Current) {
                    if (self.mapOperandUsesNestedGet(memref_value)) {
                        try self.tryUpdateNestedGlobalMapStore(memref_value, updated, mode);
                    } else if (self.resolveGlobalNameFromMapOperand(memref_value)) |global_name| {
                        const global_sort = z3.Z3_get_sort(self.context.ctx, updated);
                        _ = try self.getOrCreateGlobal(global_name, global_sort);
                        if (self.global_map.getPtr(global_name)) |existing| {
                            existing.* = updated;
                        } else {
                            const global_key = try self.allocator.dupe(u8, global_name);
                            try self.global_map.put(global_key, updated);
                        }
                        try self.markGlobalSlotWritten(global_name);
                    }
                }
            }
            return operands[0];
        }

        if (std.mem.eql(u8, op_name, "memref.load")) {
            const num_results = mlir.oraOperationGetNumResults(mlir_op);
            if (num_results >= 1) {
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_type = mlir.oraValueGetType(result_value);
                const result_sort = try self.encodeMLIRType(result_type);

                // Scalar memref load: read from tracked local state if present.
                const num_operands = mlir.oraOperationGetNumOperands(mlir_op);
                if (num_operands == 1) {
                    const memref_value = mlir.oraOperationGetOperand(mlir_op, 0);
                    const memref_id = @intFromPtr(memref_value.ptr);
                    const map = if (mode == .Old) &self.memref_old_map else &self.memref_map;
                    if (map.get(memref_id)) |stored| {
                        if (self.isBoolConst(stored.initialized, true) or self.activeReturnPathImplies(stored.initialized)) {
                            try self.preserveComputedStorageModelForValue(result_value, stored.value);
                            return stored.value;
                        }
                        if (self.isBoolConst(stored.initialized, false)) {
                            if (try self.tryRecoverDominatingScalarMemrefState(mlir_op, memref_value, mode)) |recovered| {
                                try map.put(memref_id, recovered);
                                return recovered.value;
                            }
                        }
                        const op_id_unknown_conditional = @intFromPtr(mlir_op.ptr);
                        const fresh_conditional = try self.soundnessLossUndef(
                            result_sort,
                            "memref_load",
                            op_id_unknown_conditional,
                            .inexact_state_summary,
                            self.formatDegradationAtOp(mlir_op, "memref.load read from conditionally initialized tracked local state"),
                        );
                        try map.put(memref_id, .{
                            .value = fresh_conditional,
                            .initialized = stored.initialized,
                        });
                        return fresh_conditional;
                    }

                    if (try self.tryRecoverDominatingScalarMemrefState(mlir_op, memref_value, mode)) |recovered| {
                        try map.put(memref_id, recovered);
                        return recovered.value;
                    }

                    const op_id_unknown = @intFromPtr(mlir_op.ptr);
                    const fresh = try self.soundnessLossUndef(
                        result_sort,
                        "memref_load",
                        op_id_unknown,
                        .inexact_state_summary,
                        self.formatDegradationAtOp(mlir_op, "memref.load read from uninitialized tracked local state"),
                    );
                    try map.put(memref_id, .{
                        .value = fresh,
                        .initialized = self.boolFalse(),
                    });
                    return fresh;
                }

                if (num_operands > 1) {
                    const memref_value = mlir.oraOperationGetOperand(mlir_op, 0);
                    const memref_id = @intFromPtr(memref_value.ptr);
                    const map = if (mode == .Old) &self.memref_old_map else &self.memref_map;
                    if (map.get(memref_id)) |stored| {
                        if (self.isBoolConst(stored.initialized, true) or self.activeReturnPathImplies(stored.initialized)) {
                            if (operands.len == 2) {
                                if (self.constIndexValue(mlir.oraOperationGetOperand(mlir_op, 1))) |index| {
                                    if (stored.storage_range) |range| {
                                        switch (index) {
                                            0 => if (range.slot) |slot| {
                                                try self.preserveComputedStorageModelForValue(result_value, slot);
                                                return slot;
                                            },
                                            1 => if (range.len) |len| return len,
                                            else => {},
                                        }
                                    }
                                }
                            }
                            var index_types = try self.allocator.alloc(mlir.MlirType, operands.len - 1);
                            defer self.allocator.free(index_types);
                            for (0..index_types.len) |i| {
                                index_types[i] = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, @intCast(i + 1)));
                            }
                            return try self.encodeShapedReadFromBase(stored.value, operands[1..], index_types, result_type, result_sort);
                        }
                    }
                    return try self.encodeTensorExtractOp(operands, mlir_op);
                }

                const op_id = @intFromPtr(mlir_op.ptr);
                const shape_reason = try std.fmt.allocPrint(
                    self.allocator,
                    "memref.load with unsupported operand shape (operands={d})",
                    .{num_operands},
                );
                defer self.allocator.free(shape_reason);
                return try self.soundnessLossUndef(
                    result_sort,
                    "memref_load",
                    op_id,
                    .unsupported_operation,
                    self.formatDegradationAtOp(mlir_op, shape_reason),
                );
            }
        }

        if (std.mem.eql(u8, op_name, "tensor.dim") or std.mem.eql(u8, op_name, "memref.dim")) {
            return try self.encodeShapedDimOp(mlir_op, mode);
        }

        if (std.mem.eql(u8, op_name, "tensor.insert")) {
            return try self.encodeTensorInsertOp(operands, mlir_op);
        }

        if (std.mem.eql(u8, op_name, "tensor.extract")) {
            return try self.encodeTensorExtractOp(operands, mlir_op);
        }

        if (envEntryForEvmOp(op_name)) |env_entry| {
            return try self.encodeEvmEnvOp(mlir_op, env_entry);
        }

        if (std.mem.eql(u8, op_name, "ora.tload")) {
            const num_results = mlir.oraOperationGetNumResults(mlir_op);
            if (num_results >= 1) {
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_type = mlir.oraValueGetType(result_value);
                const result_sort = try self.encodeMLIRType(result_type);
                const key = self.getStringAttr(mlir_op, "key") orelse return error.UnsupportedOperation;
                const transient_name = try self.transientSlotName(key);
                defer self.allocator.free(transient_name);
                if (mode == .Old) {
                    return try self.getOrCreateOldGlobal(transient_name, result_sort);
                }
                return try self.getOrCreateGlobal(transient_name, result_sort);
            }
        }

        if (std.mem.eql(u8, op_name, "ora.tstore")) {
            if (operands.len < 1) return error.InvalidOperandCount;
            const key = self.getStringAttr(mlir_op, "key") orelse return error.UnsupportedOperation;
            const transient_name = try self.transientSlotName(key);
            defer self.allocator.free(transient_name);

            const operand_value = mlir.oraOperationGetOperand(mlir_op, 0);
            const operand_type = mlir.oraValueGetType(operand_value);
            const operand_sort = try self.encodeMLIRType(operand_type);
            if (mode == .Old) {
                _ = try self.getOrCreateOldGlobal(transient_name, operand_sort);
            } else {
                _ = try self.getOrCreateGlobal(transient_name, operand_sort);
                if (self.global_map.getPtr(transient_name)) |existing| {
                    existing.* = operands[0];
                    try self.markGlobalSlotWritten(transient_name);
                } else {
                    try self.global_map.put(try self.allocator.dupe(u8, transient_name), operands[0]);
                    try self.markGlobalSlotWritten(transient_name);
                }
            }
            return operands[0];
        }

        // Unsupported operations still fail closed, but the surrounding encoder
        // and verification paths now attach op/location context before surfacing
        // the error to callers.
        return error.UnsupportedOperation;
    }

    const ErrorVariantSort = struct {
        ctor: z3.Z3_func_decl,
        tester: z3.Z3_func_decl,
        projection: z3.Z3_func_decl,
        payload_sort: z3.Z3_sort,
        payload_type: mlir.MlirType,
    };

    const ErrorUnionSort = struct {
        sort: z3.Z3_sort,
        ok_ctor: z3.Z3_func_decl,
        err_ctor: z3.Z3_func_decl,
        is_ok: z3.Z3_func_decl,
        proj_ok: z3.Z3_func_decl,
        proj_err: z3.Z3_func_decl,
        ok_sort: z3.Z3_sort,
        err_sort: z3.Z3_sort,
        error_variants: []const ErrorVariantSort,
    };

    fn getErrorUnionSort(self: *Encoder, error_union_type: mlir.MlirType, success_type: mlir.MlirType) EncodeError!ErrorUnionSort {
        const ok_sort = try self.encodeMLIRType(success_type);
        const printed_key = try self.printMlirTypeOwned(error_union_type);
        defer self.allocator.free(printed_key);
        const key = std.mem.trim(u8, printed_key, " \t\n\r");
        if (self.error_union_sorts.get(key)) |cached| {
            return cached;
        }
        const stored_key = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(stored_key);

        const error_count = mlir.oraErrorUnionTypeGetNumErrorTypes(error_union_type);
        const datatype_hash = std.hash.Wyhash.hash(0, key);
        const datatype_name = try std.fmt.allocPrint(self.allocator, "ora.error_union.{x}", .{datatype_hash});
        defer self.allocator.free(datatype_name);
        const datatype_symbol = try self.mkSymbol(datatype_name);

        var ok_field_names = [_]z3.Z3_symbol{try self.mkSymbol("ok")};
        var ok_field_sorts = [_]z3.Z3_sort{ok_sort};
        var ok_sort_refs = [_]c_uint{0};
        const ok_ctor_name = try std.fmt.allocPrint(self.allocator, "{s}.Ok", .{datatype_name});
        defer self.allocator.free(ok_ctor_name);
        const ok_tester_name = try std.fmt.allocPrint(self.allocator, "{s}.is_Ok", .{datatype_name});
        defer self.allocator.free(ok_tester_name);

        const ok_constructor = z3.Z3_mk_constructor(
            self.context.ctx,
            try self.mkSymbol(ok_ctor_name),
            try self.mkSymbol(ok_tester_name),
            1,
            ok_field_names[0..].ptr,
            ok_field_sorts[0..].ptr,
            ok_sort_refs[0..].ptr,
        );
        defer z3.Z3_del_constructor(self.context.ctx, ok_constructor);

        const effective_error_count: usize = if (error_count == 0) 1 else error_count;
        var constructors = try self.allocator.alloc(z3.Z3_constructor, effective_error_count + 1);
        defer self.allocator.free(constructors);
        constructors[0] = ok_constructor;

        const variant_payload_types = try self.allocator.alloc(mlir.MlirType, effective_error_count);
        defer self.allocator.free(variant_payload_types);
        const variant_payload_sorts = try self.allocator.alloc(z3.Z3_sort, effective_error_count);
        defer self.allocator.free(variant_payload_sorts);

        for (0..effective_error_count) |index| {
            const error_type = if (error_count == 0) mlir.MlirType{ .ptr = null } else mlir.oraErrorUnionTypeGetErrorType(error_union_type, index);
            if (error_count != 0 and mlir.oraTypeIsNull(error_type)) return error.UnsupportedOperation;
            const payload_sort = if (error_count == 0) self.mkBitVectorSort(256) else try self.errorVariantPayloadSort(error_type);
            variant_payload_types[index] = error_type;
            variant_payload_sorts[index] = payload_sort;

            var err_field_names = [_]z3.Z3_symbol{try self.mkSymbol("err")};
            var err_field_sorts = [_]z3.Z3_sort{payload_sort};
            var err_sort_refs = [_]c_uint{0};
            const err_ctor_name = try std.fmt.allocPrint(self.allocator, "{s}.Err{d}", .{ datatype_name, index });
            defer self.allocator.free(err_ctor_name);
            const err_tester_name = try std.fmt.allocPrint(self.allocator, "{s}.is_Err{d}", .{ datatype_name, index });
            defer self.allocator.free(err_tester_name);
            constructors[index + 1] = z3.Z3_mk_constructor(
                self.context.ctx,
                try self.mkSymbol(err_ctor_name),
                try self.mkSymbol(err_tester_name),
                1,
                err_field_names[0..].ptr,
                err_field_sorts[0..].ptr,
                err_sort_refs[0..].ptr,
            );
        }
        defer {
            for (constructors[1..]) |constructor| z3.Z3_del_constructor(self.context.ctx, constructor);
        }

        const sort = z3.Z3_mk_datatype(self.context.ctx, datatype_symbol, @intCast(constructors.len), constructors.ptr);

        var ok_ctor: z3.Z3_func_decl = undefined;
        var is_ok: z3.Z3_func_decl = undefined;
        var ok_accessors: [1]z3.Z3_func_decl = undefined;
        z3.Z3_query_constructor(self.context.ctx, ok_constructor, 1, &ok_ctor, &is_ok, &ok_accessors);

        var err_ctor: z3.Z3_func_decl = undefined;
        var proj_err: z3.Z3_func_decl = undefined;
        var err_sort = self.mkBitVectorSort(256);
        var error_variants = try self.allocator.alloc(ErrorVariantSort, effective_error_count);
        errdefer self.allocator.free(error_variants);
        for (0..effective_error_count) |index| {
            var ctor: z3.Z3_func_decl = undefined;
            var tester: z3.Z3_func_decl = undefined;
            var accessors: [1]z3.Z3_func_decl = undefined;
            z3.Z3_query_constructor(self.context.ctx, constructors[index + 1], 1, &ctor, &tester, &accessors);
            error_variants[index] = .{
                .ctor = ctor,
                .tester = tester,
                .projection = accessors[0],
                .payload_sort = variant_payload_sorts[index],
                .payload_type = variant_payload_types[index],
            };
            if (index == 0) {
                err_ctor = ctor;
                proj_err = accessors[0];
                err_sort = variant_payload_sorts[index];
            }
        }

        const eu = ErrorUnionSort{
            .sort = sort,
            .ok_ctor = ok_ctor,
            .err_ctor = err_ctor,
            .is_ok = is_ok,
            .proj_ok = ok_accessors[0],
            .proj_err = proj_err,
            .ok_sort = ok_sort,
            .err_sort = err_sort,
            .error_variants = error_variants,
        };
        try self.error_union_sorts.put(stored_key, eu);
        return eu;
    }

    fn errorUnionIsErr(self: *Encoder, eu: ErrorUnionSort, value: z3.Z3_ast) EncodeError!z3.Z3_ast {
        const is_ok = z3.Z3_mk_app(self.context.ctx, eu.is_ok, 1, &[_]z3.Z3_ast{value});
        return z3.Z3_mk_not(self.context.ctx, is_ok);
    }

    fn legacyErrorVariant(eu: ErrorUnionSort) ?ErrorVariantSort {
        if (eu.error_variants.len == 1 and mlir.oraTypeIsNull(eu.error_variants[0].payload_type)) return eu.error_variants[0];
        return null;
    }

    fn findErrorVariantForType(eu: ErrorUnionSort, payload_type: mlir.MlirType) ?ErrorVariantSort {
        if (legacyErrorVariant(eu)) |variant| return variant;
        for (eu.error_variants) |variant| {
            if (!mlir.oraTypeIsNull(variant.payload_type) and mlir.oraTypeEqual(payload_type, variant.payload_type)) return variant;
        }
        return null;
    }

    fn findErrorVariantForSymbol(_: *Encoder, eu: ErrorUnionSort, sym_name: []const u8) ?ErrorVariantSort {
        for (eu.error_variants) |variant| {
            if (mlir.oraTypeIsNull(variant.payload_type)) continue;
            const struct_name_ref = mlir.oraStructTypeGetName(variant.payload_type);
            const struct_name = if (struct_name_ref.data == null or struct_name_ref.length == 0)
                ""
            else
                struct_name_ref.data[0..struct_name_ref.length];
            if (struct_name.len == 0) continue;
            if (std.mem.eql(u8, struct_name, sym_name)) return variant;
            if (std.mem.endsWith(u8, sym_name, struct_name) and sym_name.len > struct_name.len and sym_name[sym_name.len - struct_name.len - 1] == '.') return variant;
        }
        return null;
    }

    fn errorUnionTypeContainsSymbol(_: *Encoder, error_union_type: mlir.MlirType, sym_name: []const u8) bool {
        const error_count = mlir.oraErrorUnionTypeGetNumErrorTypes(error_union_type);
        for (0..error_count) |index| {
            const error_type = mlir.oraErrorUnionTypeGetErrorType(error_union_type, index);
            if (mlir.oraTypeIsNull(error_type)) continue;
            const struct_name_ref = mlir.oraStructTypeGetName(error_type);
            const struct_name = if (struct_name_ref.data == null or struct_name_ref.length == 0)
                ""
            else
                struct_name_ref.data[0..struct_name_ref.length];
            if (struct_name.len == 0) continue;
            if (std.mem.eql(u8, struct_name, sym_name)) return true;
            if (std.mem.endsWith(u8, sym_name, struct_name) and sym_name.len > struct_name.len and sym_name[sym_name.len - struct_name.len - 1] == '.') return true;
        }
        return false;
    }

    fn errorPayloadFieldCount(self: *Encoder, error_type: mlir.MlirType) !?usize {
        const type_text = try self.printMlirTypeOwned(error_type);
        defer self.allocator.free(type_text);
        const trimmed_type = std.mem.trim(u8, type_text, " \t\n\r");

        const struct_decl = blk: {
            if (self.struct_decl_ops.get(trimmed_type)) |direct| break :blk direct;
            const parsed_name = parseStructTypeName(trimmed_type) orelse return null;
            const struct_name = self.resolveRegisteredStructName(parsed_name) orelse parsed_name;
            break :blk self.struct_decl_ops.get(struct_name) orelse return null;
        };

        var fields_attr = mlir.oraOperationGetAttributeByName(struct_decl, mlir.oraStringRefCreate("ora.param_names", 15));
        if (mlir.oraAttributeIsNull(fields_attr)) {
            fields_attr = mlir.oraOperationGetAttributeByName(struct_decl, mlir.oraStringRefCreate("ora.field_names", 15));
        }
        if (!mlir.oraAttributeIsNull(fields_attr)) {
            return @intCast(mlir.oraArrayAttrGetNumElements(fields_attr));
        }

        if (self.struct_field_names_csv.get(trimmed_type)) |field_names| {
            if (field_names.len == 0) return 0;
            return std.mem.count(u8, field_names, ",") + 1;
        }
        const parsed_name = parseStructTypeName(trimmed_type) orelse return null;
        const struct_name = self.resolveRegisteredStructName(parsed_name) orelse parsed_name;
        if (self.struct_field_names_csv.get(struct_name)) |field_names| {
            if (field_names.len == 0) return 0;
            return std.mem.count(u8, field_names, ",") + 1;
        }
        return null;
    }

    fn errorVariantPayloadSort(self: *Encoder, error_type: mlir.MlirType) EncodeError!z3.Z3_sort {
        if (mlir.oraTypeIsNull(error_type)) return self.mkBitVectorSort(256);

        const maybe_product = self.getProductSort(error_type) catch |err| switch (err) {
            error.UnsupportedOperation => null,
            else => return err,
        };
        if (maybe_product) |product| return product.sort;

        const payload_field_count = (try self.errorPayloadFieldCount(error_type)) orelse return try self.encodeMLIRType(error_type);
        if (payload_field_count == 0) {
            return self.mkBitVectorSort(256);
        }

        return try self.encodeMLIRType(error_type);
    }

    fn sourceErrorUnionTypeForDiscriminant(_: *Encoder, value: mlir.MlirValue) ?mlir.MlirType {
        if (mlir.oraValueIsNull(value) or !mlir.oraValueIsAOpResult(value)) return null;
        const owner = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(owner)) return null;
        const name_ref = mlir.oraOperationGetName(owner);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];
        if (!std.mem.eql(u8, op_name, "ora.error.get_error")) return null;
        if (mlir.oraOperationGetNumOperands(owner) < 1) return null;
        const source_value = mlir.oraOperationGetOperand(owner, 0);
        const source_type = mlir.oraValueGetType(source_value);
        if (mlir.oraTypeIsNull(mlir.oraErrorUnionTypeGetSuccessType(source_type))) return null;
        return source_type;
    }

    fn errorVariantSymbolName(variant: ErrorVariantSort) ?[]const u8 {
        if (mlir.oraTypeIsNull(variant.payload_type)) return null;
        const struct_name_ref = mlir.oraStructTypeGetName(variant.payload_type);
        if (struct_name_ref.data == null or struct_name_ref.length == 0) return null;
        return struct_name_ref.data[0..struct_name_ref.length];
    }

    fn encodeErrorUnionDiscriminant(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        eu: ErrorUnionSort,
        value: z3.Z3_ast,
        target_sort: z3.Z3_sort,
        op_id: usize,
    ) EncodeError!?z3.Z3_ast {
        if (z3.Z3_get_sort_kind(self.context.ctx, target_sort) != z3.Z3_BV_SORT) return null;
        if (eu.error_variants.len == 1 and mlir.oraTypeIsNull(eu.error_variants[0].payload_type)) return null;

        const width = z3.Z3_get_bv_sort_size(self.context.ctx, target_sort);
        var result: ?z3.Z3_ast = null;
        for (eu.error_variants) |variant| {
            const sym_name = errorVariantSymbolName(variant) orelse
                return try self.soundnessLossUndef(target_sort, "error_get_error", op_id, .unsupported_error_encoding, "missing error variant symbol name");
            const error_id = self.lookupErrorDeclId(mlir_op, sym_name) orelse
                return try self.soundnessLossUndef(target_sort, "error_get_error", op_id, .unsupported_error_encoding, "failed to resolve error declaration id");
            const id_ast = try self.encodeIntegerConstant(error_id, width);
            if (result) |current| {
                const is_variant = z3.Z3_mk_app(self.context.ctx, variant.tester, 1, &[_]z3.Z3_ast{value});
                result = z3.Z3_mk_ite(self.context.ctx, is_variant, id_ast, current);
            } else {
                result = id_ast;
            }
        }
        return result;
    }

    fn encodeErrorUnionFromDiscriminant(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        eu: ErrorUnionSort,
        discriminant: z3.Z3_ast,
        source_error_union_type: ?mlir.MlirType,
        op_id: usize,
    ) EncodeError!?z3.Z3_ast {
        const discriminant_sort = z3.Z3_get_sort(self.context.ctx, discriminant);
        if (z3.Z3_get_sort_kind(self.context.ctx, discriminant_sort) != z3.Z3_BV_SORT) return null;
        if (eu.error_variants.len == 1 and mlir.oraTypeIsNull(eu.error_variants[0].payload_type)) return null;

        const width = z3.Z3_get_bv_sort_size(self.context.ctx, discriminant_sort);
        var result: ?z3.Z3_ast = null;
        for (eu.error_variants) |variant| {
            const sym_name = errorVariantSymbolName(variant) orelse
                return try self.soundnessLossUndef(eu.sort, "error_err", op_id, .unsupported_error_encoding, "missing error variant symbol name");
            if (source_error_union_type) |source_type| {
                if (!self.errorUnionTypeContainsSymbol(source_type, sym_name)) continue;
            }
            const error_id = self.lookupErrorDeclId(mlir_op, sym_name) orelse
                return try self.soundnessLossUndef(eu.sort, "error_err", op_id, .unsupported_error_encoding, "failed to resolve error declaration id");
            const id_ast = try self.encodeIntegerConstant(error_id, width);
            const is_variant = z3.Z3_mk_eq(self.context.ctx, discriminant, id_ast);
            const payload = try self.encodeErrorIdValueForSymbol(mlir_op, sym_name, variant.payload_sort, op_id);
            const wrapped = z3.Z3_mk_app(self.context.ctx, variant.ctor, 1, &[_]z3.Z3_ast{payload});
            if (result) |current| {
                result = z3.Z3_mk_ite(self.context.ctx, is_variant, wrapped, current);
            } else {
                result = wrapped;
            }
        }
        return result;
    }

    fn encodeErrorUnionOp(self: *Encoder, op_name: []const u8, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation) EncodeError!z3.Z3_ast {
        if (operands.len < 1) return error.InvalidOperandCount;
        const op_id = @intFromPtr(mlir_op.ptr);

        if (std.mem.eql(u8, op_name, "ora.error.ok")) {
            const result_value = mlir.oraOperationGetResult(mlir_op, 0);
            const result_type = mlir.oraValueGetType(result_value);
            const success_type = mlir.oraErrorUnionTypeGetSuccessType(result_type);
            if (mlir.oraTypeIsNull(success_type)) return error.UnsupportedOperation;
            const eu = try self.getErrorUnionSort(result_type, success_type);
            const payload_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0));
            const ok_val = try self.coerceTypedAstToSortOrUndef(operands[0], payload_type, eu.ok_sort, "error_ok", op_id);
            return z3.Z3_mk_app(self.context.ctx, eu.ok_ctor, 1, &[_]z3.Z3_ast{ok_val});
        }

        if (std.mem.eql(u8, op_name, "ora.error.err")) {
            const result_value = mlir.oraOperationGetResult(mlir_op, 0);
            const result_type = mlir.oraValueGetType(result_value);
            const success_type = mlir.oraErrorUnionTypeGetSuccessType(result_type);
            if (mlir.oraTypeIsNull(success_type)) return error.UnsupportedOperation;
            const eu = try self.getErrorUnionSort(result_type, success_type);
            const payload_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0));
            if (findErrorVariantForType(eu, payload_type)) |variant| {
                const err_val = try self.coerceTypedAstToSortOrUndef(operands[0], payload_type, variant.payload_sort, "error_err", op_id);
                return z3.Z3_mk_app(self.context.ctx, variant.ctor, 1, &[_]z3.Z3_ast{err_val});
            }
            const source_error_union_type = self.sourceErrorUnionTypeForDiscriminant(mlir.oraOperationGetOperand(mlir_op, 0));
            if (try self.encodeErrorUnionFromDiscriminant(mlir_op, eu, operands[0], source_error_union_type, op_id)) |wrapped| {
                return wrapped;
            }
            return try self.soundnessLossUndef(eu.sort, "error_err", op_id, .unsupported_error_encoding, "error payload type not in error_union error set");
        }

        const operand_value = mlir.oraOperationGetOperand(mlir_op, 0);
        const operand_type = mlir.oraValueGetType(operand_value);
        const success_type = mlir.oraErrorUnionTypeGetSuccessType(operand_type);
        if (mlir.oraTypeIsNull(success_type)) return error.UnsupportedOperation;
        const eu = try self.getErrorUnionSort(operand_type, success_type);

        const is_err = try self.errorUnionIsErr(eu, operands[0]);

        if (std.mem.eql(u8, op_name, "ora.error.is_error")) {
            return is_err;
        }

        if (std.mem.eql(u8, op_name, "ora.error.unwrap")) {
            const ok_val = z3.Z3_mk_app(self.context.ctx, eu.proj_ok, 1, &[_]z3.Z3_ast{operands[0]});
            self.addConstraintWithSource(
                z3.Z3_mk_not(self.context.ctx, is_err),
                .assume,
                "ora.error.unwrap precondition",
            );
            return ok_val;
        }

        if (std.mem.eql(u8, op_name, "ora.error.get_error")) {
            self.addConstraintWithSource(
                is_err,
                .assume,
                "ora.error.get_error precondition",
            );
            if (mlir.oraOperationGetNumResults(mlir_op) >= 1) {
                const result_value = mlir.oraOperationGetResult(mlir_op, 0);
                const result_type = mlir.oraValueGetType(result_value);
                if (findErrorVariantForType(eu, result_type)) |variant| {
                    return z3.Z3_mk_app(self.context.ctx, variant.projection, 1, &[_]z3.Z3_ast{operands[0]});
                }
                const result_sort = try self.encodeMLIRType(result_type);
                if (try self.encodeErrorUnionDiscriminant(mlir_op, eu, operands[0], result_sort, op_id)) |discriminant| {
                    return discriminant;
                }
                if (try self.getProductSort(result_type)) |_| {
                    for (eu.error_variants) |variant| {
                        if (mlir.oraTypeIsNull(variant.payload_type)) continue;
                        const projected = z3.Z3_mk_app(self.context.ctx, variant.projection, 1, &[_]z3.Z3_ast{operands[0]});
                        if (try self.coerceProductAstToSort(projected, variant.payload_type, result_sort)) |coerced| {
                            return coerced;
                        }
                    }
                }
                if (eu.error_variants.len != 1 or !mlir.oraTypeIsNull(eu.error_variants[0].payload_type)) {
                    return try self.soundnessLossUndef(result_sort, "error_get_error", op_id, .unsupported_error_encoding, "error get_error result type not in error_union error set");
                }
            }
            return z3.Z3_mk_app(self.context.ctx, eu.proj_err, 1, &[_]z3.Z3_ast{operands[0]});
        }

        return error.UnsupportedOperation;
    }

    fn encodeErrorReturnOp(self: *Encoder, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation) EncodeError!z3.Z3_ast {
        const num_results = mlir.oraOperationGetNumResults(mlir_op);
        if (num_results < 1) return error.UnsupportedOperation;

        const result_value = mlir.oraOperationGetResult(mlir_op, 0);
        const result_type = mlir.oraValueGetType(result_value);
        const success_type = mlir.oraErrorUnionTypeGetSuccessType(result_type);
        const op_id = @intFromPtr(mlir_op.ptr);

        if (!mlir.oraTypeIsNull(success_type)) {
            const eu = try self.getErrorUnionSort(result_type, success_type);
            const payload_type = if (operands.len >= 1)
                mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0))
            else
                mlir.MlirType{ .ptr = null };
            const variant = if (self.getStringAttr(mlir_op, "sym_name")) |sym_name|
                findErrorVariantForSymbol(self, eu, sym_name) orelse
                    legacyErrorVariant(eu) orelse
                    return try self.soundnessLossUndef(eu.sort, "error_return", op_id, .unsupported_error_encoding, "error symbol not in error_union error set")
            else if (operands.len >= 1)
                findErrorVariantForType(eu, payload_type) orelse
                    return try self.soundnessLossUndef(eu.sort, "error_return", op_id, .unsupported_error_encoding, "error payload type not in error_union error set")
            else blk: {
                const sym_name = self.getStringAttr(mlir_op, "sym_name") orelse
                    return try self.soundnessLossUndef(eu.sort, "error_return", op_id, .unsupported_error_encoding, "missing error symbol name");
                break :blk findErrorVariantForSymbol(self, eu, sym_name) orelse
                    legacyErrorVariant(eu) orelse
                    return try self.soundnessLossUndef(eu.sort, "error_return", op_id, .unsupported_error_encoding, "error symbol not in error_union error set");
            };
            const err_val = if (operands.len >= 1) blk: {
                if (!mlir.oraTypeIsNull(variant.payload_type)) {
                    const maybe_product = self.getProductSort(variant.payload_type) catch |err| switch (err) {
                        error.UnsupportedOperation => null,
                        else => return err,
                    };
                    if (maybe_product) |product| {
                        if (operands.len != product.fields.len) {
                            return try self.soundnessLossUndef(eu.sort, "error_return", op_id, .unsupported_error_encoding, "error payload constructor operand count mismatch");
                        }
                        const args = try self.allocator.alloc(z3.Z3_ast, operands.len);
                        defer self.allocator.free(args);
                        for (operands, 0..) |operand, index| {
                            const operand_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, @intCast(index)));
                            args[index] = try self.coerceTypedAstToSortOrUndef(
                                operand,
                                operand_type,
                                product.fields[index].sort,
                                "error_return",
                                op_id,
                            );
                        }
                        break :blk z3.Z3_mk_app(self.context.ctx, product.ctor, @intCast(args.len), args.ptr);
                    }
                }
                break :blk try self.coerceTypedAstToSortOrUndef(
                    operands[0],
                    payload_type,
                    variant.payload_sort,
                    "error_return",
                    op_id,
                );
            } else try self.encodeErrorIdValue(mlir_op, variant.payload_sort, op_id);
            return z3.Z3_mk_app(self.context.ctx, variant.ctor, 1, &[_]z3.Z3_ast{err_val});
        }

        const result_sort = try self.errorVariantPayloadSort(result_type);
        const maybe_product = self.getProductSort(result_type) catch |err| switch (err) {
            error.UnsupportedOperation => null,
            else => return err,
        };
        if (maybe_product) |product| {
            if (operands.len != product.fields.len) {
                return try self.soundnessLossUndef(result_sort, "error_return", op_id, .unsupported_error_encoding, "error payload constructor operand count mismatch");
            }
            const args = try self.allocator.alloc(z3.Z3_ast, operands.len);
            defer self.allocator.free(args);
            for (operands, 0..) |operand, index| {
                const operand_type = mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, @intCast(index)));
                args[index] = try self.coerceTypedAstToSortOrUndef(
                    operand,
                    operand_type,
                    product.fields[index].sort,
                    "error_return",
                    op_id,
                );
            }
            return z3.Z3_mk_app(self.context.ctx, product.ctor, @intCast(args.len), args.ptr);
        }
        if (operands.len >= 1) {
            return try self.coerceTypedAstToSortOrUndef(
                operands[0],
                mlir.oraValueGetType(mlir.oraOperationGetOperand(mlir_op, 0)),
                result_sort,
                "error_return",
                op_id,
            );
        }
        return try self.encodeErrorIdValue(mlir_op, result_sort, op_id);
    }

    fn coerceAstToSortOrUndef(self: *Encoder, value: z3.Z3_ast, target_sort: z3.Z3_sort, prefix: []const u8, op_id: usize) EncodeError!z3.Z3_ast {
        const value_sort = z3.Z3_get_sort(self.context.ctx, value);
        if (value_sort == target_sort) return value;
        const coerced = self.coerceAstToSort(value, target_sort);
        if (z3.Z3_get_sort(self.context.ctx, coerced) == target_sort) return coerced;
        return try self.soundnessLossUndef(target_sort, prefix, op_id, .unsupported_sort_coercion, "failed to coerce AST to target sort");
    }

    fn coerceTypedAstToSortOrUndef(
        self: *Encoder,
        value: z3.Z3_ast,
        value_type: mlir.MlirType,
        target_sort: z3.Z3_sort,
        prefix: []const u8,
        op_id: usize,
    ) EncodeError!z3.Z3_ast {
        const value_sort = z3.Z3_get_sort(self.context.ctx, value);
        if (value_sort == target_sort) return value;

        if (try self.coerceProductAstToSort(value, value_type, target_sort)) |coerced| {
            return coerced;
        }

        const src_kind = z3.Z3_get_sort_kind(self.context.ctx, value_sort);
        const dst_kind = z3.Z3_get_sort_kind(self.context.ctx, target_sort);
        if (src_kind == z3.Z3_BV_SORT and dst_kind == z3.Z3_BV_SORT) {
            const src_width = z3.Z3_get_bv_sort_size(self.context.ctx, value_sort);
            const dst_width = z3.Z3_get_bv_sort_size(self.context.ctx, target_sort);
            if (src_width == dst_width) return value;
            if (src_width < dst_width) {
                const extend = dst_width - src_width;
                const signed = self.isSignedBitPatternType(value_type);
                return if (signed)
                    z3.Z3_mk_sign_ext(self.context.ctx, extend, value)
                else
                    z3.Z3_mk_zero_ext(self.context.ctx, extend, value);
            }
            if (self.tryParseBitVectorNumeral(value)) |numeral| {
                const mask = self.bitMaskForWidth(dst_width);
                if ((numeral & ~mask) == 0) {
                    return self.encodeIntegerConstant(numeral, dst_width) catch
                        try self.soundnessLossUndef(target_sort, prefix, op_id, .unsupported_sort_coercion, "failed to encode exact narrowed typed bitvector numeral");
                }
            }
            return try self.soundnessLossUndef(target_sort, prefix, op_id, .unsupported_sort_coercion, "failed to coerce typed AST to target sort");
        }

        return try self.coerceAstToSortOrUndef(value, target_sort, prefix, op_id);
    }

    fn encodeErrorIdValue(self: *Encoder, mlir_op: mlir.MlirOperation, target_sort: z3.Z3_sort, op_id: usize) EncodeError!z3.Z3_ast {
        const sym_name = self.getStringAttr(mlir_op, "sym_name") orelse return try self.soundnessLossUndef(target_sort, "error_id", op_id, .unsupported_error_encoding, "missing error symbol name");
        return try self.encodeErrorIdValueForSymbol(mlir_op, sym_name, target_sort, op_id);
    }

    fn encodeErrorIdValueForSymbol(self: *Encoder, mlir_op: mlir.MlirOperation, sym_name: []const u8, target_sort: z3.Z3_sort, op_id: usize) EncodeError!z3.Z3_ast {
        const error_id = self.lookupErrorDeclId(mlir_op, sym_name) orelse return try self.soundnessLossUndef(target_sort, "error_id", op_id, .unsupported_error_encoding, "failed to resolve error declaration id");
        if (z3.Z3_get_sort_kind(self.context.ctx, target_sort) == z3.Z3_BV_SORT) {
            const width = z3.Z3_get_bv_sort_size(self.context.ctx, target_sort);
            return try self.encodeIntegerConstant(error_id, width);
        }
        return try self.soundnessLossUndef(target_sort, "error_id", op_id, .unsupported_error_encoding, "unsupported error id target sort");
    }

    fn lookupErrorDeclId(self: *Encoder, op: mlir.MlirOperation, sym_name: []const u8) ?u256 {
        var current_block = mlir.mlirOperationGetBlock(op);
        while (!mlir.oraBlockIsNull(current_block)) {
            const parent_op = mlir.mlirBlockGetParentOperation(current_block);
            if (mlir.oraOperationIsNull(parent_op)) break;
            if (self.findErrorDeclIdInOperation(parent_op, sym_name)) |id| return id;
            current_block = mlir.mlirOperationGetBlock(parent_op);
        }

        if (!mlir.oraBlockIsNull(current_block)) {
            var current = mlir.oraBlockGetFirstOperation(current_block);
            while (!mlir.oraOperationIsNull(current)) {
                if (self.findErrorDeclIdInOperation(current, sym_name)) |id| return id;
                current = mlir.oraOperationGetNextInBlock(current);
            }
        }
        return null;
    }

    fn findErrorDeclIdInOperation(self: *Encoder, op: mlir.MlirOperation, sym_name: []const u8) ?u256 {
        const name_ref = self.getOperationName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.error.decl")) {
            const candidate_name = self.getStringAttr(op, "sym_name") orelse "";
            if (std.mem.eql(u8, candidate_name, sym_name)) {
                const attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate("ora.error_id".ptr, "ora.error_id".len));
                if (!mlir.oraAttributeIsNull(attr)) {
                    return @intCast(mlir.oraIntegerAttrGetValueSInt(attr));
                }
            }
        }

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            const region = mlir.oraOperationGetRegion(op, @intCast(region_idx));
            if (mlir.oraRegionIsNull(region)) continue;
            var block = mlir.oraRegionGetFirstBlock(region);
            while (!mlir.oraBlockIsNull(block)) {
                var nested = mlir.oraBlockGetFirstOperation(block);
                while (!mlir.oraOperationIsNull(nested)) {
                    if (self.findErrorDeclIdInOperation(nested, sym_name)) |id| return id;
                    nested = mlir.oraOperationGetNextInBlock(nested);
                }
                block = mlir.oraBlockGetNextInRegion(block);
            }
        }

        return null;
    }

    fn encodeFuncCall(self: *Encoder, mlir_op: mlir.MlirOperation, operands: []const z3.Z3_ast, mode: EncodeMode) EncodeError!z3.Z3_ast {
        const num_results: u32 = @intCast(mlir.oraOperationGetNumResults(mlir_op));
        if (num_results == 0) {
            if (mode == .Current and self.verify_calls) {
                try self.materializeCallSummaryCurrent(mlir_op, operands);
            }
            return self.encodeBoolConstant(true);
        }
        return self.encodeFuncCallResult(mlir_op, operands, 0, mode);
    }

    fn encodeExternalCallResult(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!z3.Z3_ast {
        const num_results: u32 = @intCast(mlir.oraOperationGetNumResults(mlir_op));
        if (num_results < 1 or result_index >= num_results) return error.UnsupportedOperation;

        var empty_operands = [_]z3.Z3_ast{};
        var owned_operands: ?[]z3.Z3_ast = null;
        defer if (owned_operands) |ops| self.allocator.free(ops);
        const operands: []const z3.Z3_ast = blk: {
            const encoded = self.encodeOperationOperandsWithMode(mlir_op, mode) catch |err| {
                if (err == error.UnsupportedOperation) {
                    self.noteSoundnessLossAtOp(.unsupported_operation, mlir_op, "unsupported external-call operand encoding");
                    break :blk empty_operands[0..];
                }
                return err;
            };
            owned_operands = encoded;
            break :blk encoded;
        };

        const result_value = mlir.oraOperationGetResult(mlir_op, @intCast(result_index));
        const result_id = @intFromPtr(result_value.ptr);
        if (mode == .Current) {
            if (self.value_map.get(result_id)) |cached| return cached;
            if (self.verify_calls) {
                try self.materializeCallSummaryCurrent(mlir_op, operands);
                if (self.value_map.get(result_id)) |cached_after| return cached_after;
            }
        }

        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRTypeForSymbol(result_type);
        if (!self.verify_calls) {
            const op_id = @intFromPtr(mlir_op.ptr);
            const label = try std.fmt.allocPrint(self.allocator, "external_call_r{d}", .{result_index});
            defer self.allocator.free(label);
            return try self.soundnessLossUndef(result_sort, label, op_id, .user_disabled_call_verification, "call verification is disabled; external calls are unknown");
        }

        const callee = try self.getOpaqueCalleeKey(mlir_op);
        defer self.allocator.free(callee);
        return try self.encodeCallResultUFSymbol(callee, operands, &[_]CallSlotState{}, result_index, result_sort);
    }

    fn encodeFuncCallResult(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        operands: []const z3.Z3_ast,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!z3.Z3_ast {
        const num_results: u32 = @intCast(mlir.oraOperationGetNumResults(mlir_op));
        if (num_results < 1 or result_index >= num_results) return error.UnsupportedOperation;

        const result_value = mlir.oraOperationGetResult(mlir_op, @intCast(result_index));
        const result_id = @intFromPtr(result_value.ptr);
        const callee = try self.getOpaqueCalleeKey(mlir_op);
        defer self.allocator.free(callee);

        if (std.mem.eql(u8, callee, "std.bytes.eq") and result_index == 0 and operands.len == 2) {
            const eq = z3.Z3_mk_eq(self.context.ctx, operands[0], operands[1]);
            if (mode == .Current) {
                try self.value_map.put(result_id, eq);
            }
            return eq;
        }

        if (mode == .Current) {
            if (self.value_map.get(result_id)) |cached| {
                return cached;
            }
            if (try self.certifiedCallee(mlir_op) != null) {
                try self.materializeCallSummaryCurrent(mlir_op, operands);
                return self.value_map.get(result_id) orelse error.UnsupportedOperation;
            }
            if (self.function_ops.get(callee)) |func_op| {
                if (try self.tryInlinePureCallResult(mlir_op, callee, func_op, operands, result_index, mode)) |inlined| {
                    try self.value_map.put(result_id, inlined);
                    return inlined;
                }
            }
            if (self.verify_calls) {
                try self.materializeCallSummaryCurrent(mlir_op, operands);
                if (self.value_map.get(result_id)) |cached_after| {
                    return cached_after;
                }
            }
        }

        const result_type = mlir.oraValueGetType(result_value);
        const result_sort = try self.encodeMLIRTypeForSymbol(result_type);
        if (!self.verify_calls) {
            const op_id = @intFromPtr(mlir_op.ptr);
            const label = try std.fmt.allocPrint(self.allocator, "call_r{d}", .{result_index});
            defer self.allocator.free(label);
            return try self.soundnessLossUndef(result_sort, label, op_id, .user_disabled_call_verification, "call verification is disabled; call summaries are unknown");
        }

        if (mode == .Old) {
            if (self.function_ops.get(callee)) |func_op| {
                if (try self.tryInlinePureCallResult(mlir_op, callee, func_op, operands, result_index, mode)) |inlined| {
                    return inlined;
                }
                self.recordCalleeResultDegradation(mlir_op, callee, "failed to encode known pure callee result exactly");
            }
        }
        return try self.encodeCallResultUFSymbol(callee, operands, &[_]CallSlotState{}, result_index, result_sort);
    }

    fn encodeCallResultUFSymbol(
        self: *Encoder,
        callee: []const u8,
        operands: []const z3.Z3_ast,
        slots: []const CallSlotState,
        result_index: u32,
        result_sort: z3.Z3_sort,
    ) EncodeError!z3.Z3_ast {
        var hasher = std.hash.Wyhash.init(0);
        hasher.update(callee);
        var idx_copy = result_index;
        hasher.update(std.mem.asBytes(&idx_copy));
        const result_sort_id = @intFromPtr(result_sort);
        hasher.update(std.mem.asBytes(&result_sort_id));

        for (operands) |opnd| {
            const sort_ptr = @intFromPtr(z3.Z3_get_sort(self.context.ctx, opnd));
            hasher.update(std.mem.asBytes(&sort_ptr));
        }
        for (slots) |slot| {
            hasher.update(slot.name);
            const slot_sort_ptr = @intFromPtr(slot.sort);
            hasher.update(std.mem.asBytes(&slot_sort_ptr));
        }
        const signature_hash = hasher.final();

        const fn_name = try std.fmt.allocPrint(self.allocator, "{s}_{x}_r{d}", .{ callee, signature_hash, result_index });
        defer self.allocator.free(fn_name);
        const symbol = try self.mkSymbol(fn_name);

        const domain_len = operands.len + slots.len;
        var domain = try self.allocator.alloc(z3.Z3_sort, domain_len);
        defer self.allocator.free(domain);
        var args = try self.allocator.alloc(z3.Z3_ast, domain_len);
        defer self.allocator.free(args);

        var cursor: usize = 0;
        for (operands) |opnd| {
            domain[cursor] = z3.Z3_get_sort(self.context.ctx, opnd);
            args[cursor] = opnd;
            cursor += 1;
        }
        for (slots) |slot| {
            domain[cursor] = slot.sort;
            args[cursor] = slot.pre;
            cursor += 1;
        }

        const func_decl = z3.Z3_mk_func_decl(self.context.ctx, symbol, @intCast(domain_len), domain.ptr, result_sort);
        return z3.Z3_mk_app(self.context.ctx, func_decl, @intCast(domain_len), args.ptr);
    }

    fn getOpaqueCalleeKey(self: *Encoder, mlir_op: mlir.MlirOperation) ![]u8 {
        if (self.operationNameEq(mlir_op, "ora.external_call")) {
            const call_kind = self.getStringAttr(mlir_op, "call_kind") orelse "external";
            const trait_name = self.getStringAttr(mlir_op, "trait_name") orelse "unknown_trait";
            const method_name = self.getStringAttr(mlir_op, "method_name") orelse "unknown_method";
            return try std.fmt.allocPrint(
                self.allocator,
                "external:{s}:{s}:{s}",
                .{ call_kind, trait_name, method_name },
            );
        }
        if (try self.resolveCalleeName(mlir_op)) |callee| {
            return callee;
        }
        return try std.fmt.allocPrint(self.allocator, "call_site_{d}", .{@intFromPtr(mlir_op.ptr)});
    }

    fn isNoWriteExternalCall(self: *Encoder, mlir_op: mlir.MlirOperation) bool {
        if (!self.operationNameEq(mlir_op, "ora.external_call")) return false;
        const call_kind = self.getStringAttr(mlir_op, "call_kind") orelse return false;
        return std.mem.eql(u8, call_kind, "staticcall");
    }

    fn isTrustedExternCallerStorageFrame(self: *Encoder, mlir_op: mlir.MlirOperation) bool {
        if (!self.operationNameEq(mlir_op, "ora.external_call")) return false;
        const frame = self.getStringAttr(mlir_op, "ora.trusted_extern_frame") orelse return false;
        return std.mem.eql(u8, frame, "caller_storage");
    }

    fn hasActiveLockedCallFrame(self: *Encoder, mlir_op: mlir.MlirOperation) bool {
        if (!self.operationNameEq(mlir_op, "ora.external_call")) return false;
        if (self.isNoWriteExternalCall(mlir_op)) return false;
        return self.active_lock_frames.items.len != 0;
    }

    fn addLockedCallFrameConstraint(
        self: *Encoder,
        frame: ActiveLockFrame,
        slot: CallSlotState,
        post: z3.Z3_ast,
        call_id: u64,
    ) EncodeError!void {
        const root = lockFrameRoot(frame.path);
        if (!std.mem.eql(u8, root, slot.name)) return;

        if (frame.key_ast) |raw_key| {
            const slot_sort = z3.Z3_get_sort(self.context.ctx, post);
            if (!self.isArraySort(slot_sort)) {
                self.recordSoundnessLoss(.inexact_call_summary, "locked indexed call frame targeted a non-array storage slot");
                return;
            }
            const key_sort = z3.Z3_get_array_sort_domain(self.context.ctx, slot_sort);
            const key_type = frame.key_type orelse {
                self.recordSoundnessLoss(.inexact_call_summary, "locked indexed call frame missing key type");
                return;
            };
            const key = try self.coerceTypedAstToSortOrUndef(
                raw_key,
                key_type,
                key_sort,
                "locked_call_frame_key",
                call_id,
            );
            const pre_value = self.encodeSelect(slot.pre, key);
            const post_value = self.encodeSelect(post, key);
            self.addGlobalConstraintWithSource(
                z3.Z3_mk_eq(self.context.ctx, post_value, pre_value),
                .frame,
                "locked-call frame condition",
            );
            return;
        }

        self.addGlobalConstraintWithSource(
            z3.Z3_mk_eq(self.context.ctx, post, slot.pre),
            .frame,
            "locked-call frame condition",
        );
    }

    fn encodeCallStateTransitionUFSymbol(
        self: *Encoder,
        callee: []const u8,
        slot: CallSlotState,
        operands: []const z3.Z3_ast,
        slots: []const CallSlotState,
    ) EncodeError!z3.Z3_ast {
        var hasher = std.hash.Wyhash.init(0);
        hasher.update(callee);
        hasher.update(slot.name);
        const range_sort_ptr = @intFromPtr(slot.sort);
        hasher.update(std.mem.asBytes(&range_sort_ptr));
        for (operands) |opnd| {
            const sort_ptr = @intFromPtr(z3.Z3_get_sort(self.context.ctx, opnd));
            hasher.update(std.mem.asBytes(&sort_ptr));
        }
        for (slots) |state_slot| {
            hasher.update(state_slot.name);
            const slot_sort_ptr = @intFromPtr(state_slot.sort);
            hasher.update(std.mem.asBytes(&slot_sort_ptr));
        }
        const signature_hash = hasher.final();

        const fn_name = try std.fmt.allocPrint(self.allocator, "{s}_state_{s}_{x}", .{ callee, slot.name, signature_hash });
        defer self.allocator.free(fn_name);
        const symbol = try self.mkSymbol(fn_name);

        const domain_len = operands.len + slots.len;
        var domain = try self.allocator.alloc(z3.Z3_sort, domain_len);
        defer self.allocator.free(domain);
        var args = try self.allocator.alloc(z3.Z3_ast, domain_len);
        defer self.allocator.free(args);

        var cursor: usize = 0;
        for (operands) |opnd| {
            domain[cursor] = z3.Z3_get_sort(self.context.ctx, opnd);
            args[cursor] = opnd;
            cursor += 1;
        }
        for (slots) |state_slot| {
            domain[cursor] = state_slot.sort;
            args[cursor] = state_slot.pre;
            cursor += 1;
        }

        const decl = z3.Z3_mk_func_decl(self.context.ctx, symbol, @intCast(domain_len), domain.ptr, slot.sort);
        return z3.Z3_mk_app(self.context.ctx, decl, @intCast(domain_len), args.ptr);
    }

    fn encodeCallPathLeafUFSymbol(
        self: *Encoder,
        callee: []const u8,
        slot: CallSlotState,
        path_kind: []const u8,
        keys: []const []const u8,
        leaf_sort: z3.Z3_sort,
        operands: []const z3.Z3_ast,
        slots: []const CallSlotState,
    ) EncodeError!z3.Z3_ast {
        // This UF names one opaque leaf written by one summary instance. The
        // path, operand sorts, and slot state sorts define the function symbol;
        // actual operands and pre-state slots are arguments, so repeated calls
        // after a state update produce distinct applications.
        var hasher = std.hash.Wyhash.init(0);
        hasher.update(callee);
        hasher.update(slot.name);
        hasher.update(path_kind);
        for (keys) |key| hasher.update(key);
        const leaf_sort_ptr = @intFromPtr(leaf_sort);
        hasher.update(std.mem.asBytes(&leaf_sort_ptr));
        for (operands) |opnd| {
            const sort_ptr = @intFromPtr(z3.Z3_get_sort(self.context.ctx, opnd));
            hasher.update(std.mem.asBytes(&sort_ptr));
        }
        for (slots) |state_slot| {
            hasher.update(state_slot.name);
            const slot_sort_ptr = @intFromPtr(state_slot.sort);
            hasher.update(std.mem.asBytes(&slot_sort_ptr));
        }
        const signature_hash = hasher.final();

        const fn_name = try std.fmt.allocPrint(self.allocator, "{s}_state_{s}_path_{x}", .{ callee, slot.name, signature_hash });
        defer self.allocator.free(fn_name);
        const symbol = try self.mkSymbol(fn_name);

        const domain_len = operands.len + slots.len;
        var domain = try self.allocator.alloc(z3.Z3_sort, domain_len);
        defer self.allocator.free(domain);
        var args = try self.allocator.alloc(z3.Z3_ast, domain_len);
        defer self.allocator.free(args);

        var cursor: usize = 0;
        for (operands) |opnd| {
            domain[cursor] = z3.Z3_get_sort(self.context.ctx, opnd);
            args[cursor] = opnd;
            cursor += 1;
        }
        for (slots) |state_slot| {
            domain[cursor] = state_slot.sort;
            args[cursor] = state_slot.pre;
            cursor += 1;
        }

        const decl = z3.Z3_mk_func_decl(self.context.ctx, symbol, @intCast(domain_len), domain.ptr, leaf_sort);
        return z3.Z3_mk_app(self.context.ctx, decl, @intCast(domain_len), args.ptr);
    }

    fn encodeEffectPathKeySegment(
        self: *Encoder,
        segment: []const u8,
        key_sort: z3.Z3_sort,
        operands: []const z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        if (std.mem.startsWith(u8, segment, "param#")) {
            const index = std.fmt.parseUnsigned(usize, segment["param#".len..], 10) catch return null;
            if (index >= operands.len) return null;
            return self.coerceAstToSort(operands[index], key_sort);
        }

        if (std.mem.eql(u8, segment, "msg.sender")) {
            return try self.getOrCreateEnv("evm_caller", key_sort);
        }
        if (std.mem.eql(u8, segment, "tx.origin")) {
            return try self.getOrCreateEnv("evm_origin", key_sort);
        }
        if (std.mem.eql(u8, segment, "?")) return null;

        if (z3.Z3_get_sort_kind(self.context.ctx, key_sort) != z3.Z3_BV_SORT) return null;
        const value = std.fmt.parseUnsigned(u256, segment, 0) catch return null;
        const width: u32 = @intCast(z3.Z3_get_bv_sort_size(self.context.ctx, key_sort));
        return try self.encodeIntegerConstant(value, width);
    }

    fn encodeOpaqueIndexedPathStore(
        self: *Encoder,
        callee: []const u8,
        slot: CallSlotState,
        keys: []const []const u8,
        base: z3.Z3_ast,
        operands: []const z3.Z3_ast,
        slots: []const CallSlotState,
        frame_constraint_seed: u64,
    ) EncodeError!?z3.Z3_ast {
        if (keys.len == 0) return null;

        var containers = std.ArrayList(z3.Z3_ast).empty;
        defer containers.deinit(self.allocator);
        var coerced_keys = std.ArrayList(z3.Z3_ast).empty;
        defer coerced_keys.deinit(self.allocator);

        var cursor = base;
        for (keys) |segment| {
            const cursor_sort = z3.Z3_get_sort(self.context.ctx, cursor);
            if (!self.isArraySort(cursor_sort)) return null;
            const key_sort = z3.Z3_get_array_sort_domain(self.context.ctx, cursor_sort);
            const key = (try self.encodeEffectPathKeySegment(segment, key_sort, operands)) orelse return null;
            try containers.append(self.allocator, cursor);
            try coerced_keys.append(self.allocator, key);
            cursor = self.encodeSelect(cursor, key);
        }

        var updated = try self.encodeCallPathLeafUFSymbol(
            callee,
            slot,
            "indexed",
            keys,
            z3.Z3_get_sort(self.context.ctx, cursor),
            operands,
            slots,
        );

        var index = keys.len;
        while (index > 0) {
            index -= 1;
            const container = containers.items[index];
            const key = coerced_keys.items[index];
            updated = self.encodeStore(container, key, updated);
            const frame_id = frame_constraint_seed +% @as(u64, @intCast(index + 1));
            self.addArrayStoreFrameConstraint(container, key, updated, frame_id) catch {
                self.recordSoundnessLoss(.inexact_call_summary, "failed to encode opaque modifies path frame constraint");
            };
        }

        return updated;
    }

    // SENTINEL: end_of_encodeOpaqueIndexedPathStore

    fn encodeOpaqueStructFieldPathStore(
        self: *Encoder,
        callee: []const u8,
        slot: CallSlotState,
        fields: []const []const u8,
        base: z3.Z3_ast,
        operands: []const z3.Z3_ast,
        slots: []const CallSlotState,
    ) EncodeError!?z3.Z3_ast {
        if (fields.len == 0) return null;

        const product = self.findProductSortByZ3Sort(z3.Z3_get_sort(self.context.ctx, base)) orelse return null;
        const target_field = product.findField(fields[0]) orelse return null;

        const replacement = if (fields.len == 1)
            try self.encodeCallPathLeafUFSymbol(
                callee,
                slot,
                "field",
                fields,
                target_field.sort,
                operands,
                slots,
            )
        else blk: {
            const current_child = z3.Z3_mk_app(self.context.ctx, target_field.projection, 1, &[_]z3.Z3_ast{base});
            break :blk (try self.encodeOpaqueStructFieldPathStore(
                callee,
                slot,
                fields[1..],
                current_child,
                operands,
                slots,
            )) orelse return null;
        };

        var args = try self.allocator.alloc(z3.Z3_ast, product.fields.len);
        defer self.allocator.free(args);
        for (product.fields, 0..) |field, index| {
            args[index] = if (std.mem.eql(u8, field.name, fields[0]))
                replacement
            else
                z3.Z3_mk_app(self.context.ctx, field.projection, 1, &[_]z3.Z3_ast{base});
        }

        return z3.Z3_mk_app(self.context.ctx, product.ctor, @intCast(args.len), args.ptr);
    }

    fn encodeOpaqueModifiesPathPost(
        self: *Encoder,
        callee: []const u8,
        slot: CallSlotState,
        operands: []const z3.Z3_ast,
        slots: []const CallSlotState,
        declared_paths: []const []u8,
        frame_constraint_seed: u64,
    ) EncodeError!?z3.Z3_ast {
        var post = slot.pre;
        var used_path = false;

        for (declared_paths, 0..) |path, path_index| {
            if (!std.mem.eql(u8, effectSlotPathRoot(path), slot.name)) continue;
            if (std.mem.eql(u8, path, slot.name)) return null;
            if (std.mem.indexOfScalar(u8, path, '[') != null) {
                const parsed = (try self.parseIndexedEffectSlotPath(path)) orelse return null;
                defer parsed.deinit(self.allocator);
                if (parsed.keys.len == 0) return null;
                post = (try self.encodeOpaqueIndexedPathStore(
                    callee,
                    slot,
                    parsed.keys,
                    post,
                    operands,
                    slots,
                    // This seed names quantified frame variables only; opaque leaf
                    // UF identity comes from the callee/path/state arguments.
                    // Reserve the low 16 bits for nested-key frame constraints.
                    // A single call summary with more than 65k declared paths would
                    // wrap here; that is outside any practical contract surface.
                    frame_constraint_seed +% (@as(u64, @intCast(path_index + 1)) << 16),
                )) orelse return null;
            } else if (std.mem.indexOfScalar(u8, path, '.') != null) {
                const parsed = (try self.parseFieldEffectSlotPath(path)) orelse return null;
                defer parsed.deinit(self.allocator);
                if (parsed.keys.len == 0) return null;
                post = (try self.encodeOpaqueStructFieldPathStore(
                    callee,
                    slot,
                    parsed.keys,
                    post,
                    operands,
                    slots,
                )) orelse return null;
            } else {
                return null;
            }
            used_path = true;
        }

        return if (used_path) post else null;
    }

    fn collectFunctionWriteInfo(
        self: *Encoder,
        func_op: mlir.MlirOperation,
        write_slots: *std.ArrayList([]u8),
        writes_unknown: *bool,
    ) EncodeError!void {
        writes_unknown.* = false;
        var visited_funcs = std.AutoHashMap(u64, void).init(self.allocator);
        defer visited_funcs.deinit();
        try self.collectFunctionWriteInfoRecursive(func_op, write_slots, writes_unknown, &visited_funcs);
    }

    fn collectDeclaredModifiesPaths(
        self: *Encoder,
        func_op: mlir.MlirOperation,
        paths: *std.ArrayList([]u8),
    ) EncodeError!void {
        const modifies_attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate("ora.modifies_slots", 18));
        if (mlir.oraAttributeIsNull(modifies_attr)) return;

        const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(modifies_attr));
        for (0..count) |i| {
            const elem = mlir.oraArrayAttrGetElement(modifies_attr, i);
            if (mlir.oraAttributeIsNull(elem)) continue;
            const slot_ref = mlir.oraStringAttrGetValue(elem);
            if (slot_ref.data == null or slot_ref.length == 0) continue;
            try paths.append(self.allocator, try self.allocator.dupe(u8, slot_ref.data[0..slot_ref.length]));
        }
    }

    fn collectFunctionReadInfo(
        self: *Encoder,
        func_op: mlir.MlirOperation,
        read_slots: *std.ArrayList([]u8),
        reads_unknown: *bool,
    ) EncodeError!void {
        reads_unknown.* = false;
        var visited_funcs = std.AutoHashMap(u64, void).init(self.allocator);
        defer visited_funcs.deinit();
        try self.collectFunctionReadInfoRecursive(func_op, read_slots, reads_unknown, &visited_funcs);
    }

    fn appendWriteSlotUnique(self: *Encoder, write_slots: *std.ArrayList([]u8), slot_name: []const u8) EncodeError!void {
        for (write_slots.items) |existing| {
            if (std.mem.eql(u8, existing, slot_name)) return;
        }
        try write_slots.append(self.allocator, try self.allocator.dupe(u8, slot_name));
    }

    fn appendReadSlotUnique(self: *Encoder, read_slots: *std.ArrayList([]u8), slot_name: []const u8) EncodeError!void {
        for (read_slots.items) |existing| {
            if (std.mem.eql(u8, existing, slot_name)) return;
        }
        try read_slots.append(self.allocator, try self.allocator.dupe(u8, slot_name));
    }

    fn slotListContains(slots: []const []u8, slot_name: []const u8) bool {
        const slot_root = effectSlotPathRoot(slot_name);
        for (slots) |existing| {
            if (std.mem.eql(u8, existing, slot_name)) return true;
            if (std.mem.eql(u8, effectSlotPathRoot(existing), slot_root)) return true;
        }
        return false;
    }

    // Keep this parser aligned with sema.model.effectSlotPathRoot. The encoder
    // is also compiled as a standalone z3 module, so importing sema here would
    // cross module boundaries in encoder-only tests.
    fn effectSlotPathRoot(path: []const u8) []const u8 {
        for (path, 0..) |byte, idx| {
            if (byte == '.' or byte == '[') return path[0..idx];
        }
        return path;
    }

    fn declaredModifiesCoversRoot(paths: []const []u8, root: []const u8) bool {
        for (paths) |path| {
            if (std.mem.eql(u8, effectSlotPathRoot(path), root)) return true;
        }
        return false;
    }

    fn declaredModifiesHasPathPreciseShapeForRoot(paths: []const []u8, root: []const u8) bool {
        return declaredModifiesPathPrecisePathForRoot(paths, root) != null;
    }

    fn declaredModifiesPathPrecisePathForRoot(paths: []const []u8, root: []const u8) ?[]const u8 {
        for (paths) |path| {
            if (!std.mem.eql(u8, effectSlotPathRoot(path), root)) continue;
            if (std.mem.indexOfScalar(u8, path, '[') != null or
                std.mem.indexOfScalar(u8, path, '.') != null)
            {
                return path;
            }
        }
        return null;
    }

    fn parseFieldEffectSlotPath(self: *Encoder, path: []const u8) EncodeError!?EffectPathSegments {
        if (std.mem.indexOfScalar(u8, path, '[') != null) return null;
        const root = effectSlotPathRoot(path);
        if (root.len == path.len) {
            return .{
                .root = root,
                .keys = try self.allocator.alloc([]const u8, 0),
            };
        }
        if (root.len >= path.len or path[root.len] != '.') return null;

        var fields = std.ArrayList([]const u8).empty;
        var fields_owned = false;
        defer if (!fields_owned) fields.deinit(self.allocator);

        var it = std.mem.splitScalar(u8, path[root.len + 1 ..], '.');
        while (it.next()) |field| {
            if (field.len == 0) return null;
            try fields.append(self.allocator, field);
        }
        if (fields.items.len == 0) return null;

        return .{
            .root = root,
            .keys = blk: {
                const owned = try fields.toOwnedSlice(self.allocator);
                fields_owned = true;
                break :blk owned;
            },
        };
    }

    fn parseIndexedEffectSlotPath(self: *Encoder, path: []const u8) EncodeError!?EffectPathSegments {
        const root = effectSlotPathRoot(path);
        if (root.len == path.len) {
            return .{
                .root = root,
                .keys = try self.allocator.alloc([]const u8, 0),
            };
        }
        if (root.len >= path.len or path[root.len] != '[') return null;

        var keys = std.ArrayList([]const u8).empty;
        var keys_owned = false;
        defer if (!keys_owned) keys.deinit(self.allocator);

        var cursor = root.len;
        while (cursor < path.len) {
            if (path[cursor] != '[') return null;
            const key_start = cursor + 1;
            const rel_end = std.mem.indexOfScalar(u8, path[key_start..], ']') orelse return null;
            const key_end = key_start + rel_end;
            if (key_end == key_start) return null;
            try keys.append(self.allocator, path[key_start..key_end]);
            cursor = key_end + 1;
        }

        return .{
            .root = root,
            .keys = blk: {
                const owned = try keys.toOwnedSlice(self.allocator);
                keys_owned = true;
                break :blk owned;
            },
        };
    }

    fn seedDeclaredGlobalSlotsForUnresolvedCall(
        self: *Encoder,
        call_op: mlir.MlirOperation,
        write_slots: *std.ArrayList([]u8),
    ) EncodeError!void {
        var root = call_op;
        while (true) {
            const parent = mlir.mlirOperationGetParentOperation(root);
            if (mlir.oraOperationIsNull(parent)) break;
            root = parent;
        }
        try self.collectDeclaredGlobalSlotsRecursive(root, write_slots);
    }

    fn collectDeclaredGlobalSlotsRecursive(
        self: *Encoder,
        op: mlir.MlirOperation,
        write_slots: *std.ArrayList([]u8),
    ) EncodeError!void {
        if (mlir.oraOperationIsNull(op)) return;
        if (self.operationNameEq(op, "ora.global")) {
            if (self.getStringAttr(op, "sym_name")) |slot_name| {
                const slot_type = mlir.oraGlobalOpGetType(op);
                if (!mlir.oraTypeIsNull(slot_type)) {
                    const sort = try self.encodeMLIRType(slot_type);
                    _ = try self.getOrCreateGlobal(slot_name, sort);
                    try self.appendWriteSlotUnique(write_slots, slot_name);
                }
            }
        }

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            const region = mlir.oraOperationGetRegion(op, region_idx);
            if (mlir.oraRegionIsNull(region)) continue;
            var block = mlir.oraRegionGetFirstBlock(region);
            while (!mlir.oraBlockIsNull(block)) {
                var nested = mlir.oraBlockGetFirstOperation(block);
                while (!mlir.oraOperationIsNull(nested)) {
                    try self.collectDeclaredGlobalSlotsRecursive(nested, write_slots);
                    nested = mlir.oraOperationGetNextInBlock(nested);
                }
                block = mlir.oraBlockGetNextInRegion(block);
            }
        }
    }

    fn transientSlotName(self: *Encoder, key: []const u8) EncodeError![]u8 {
        return try std.fmt.allocPrint(self.allocator, "transient:{s}", .{key});
    }

    fn resolveResourceRootNameFromPlaceOperand(self: *Encoder, value: mlir.MlirValue) EncodeError!?ResourceRootName {
        if (mlir.mlirValueIsABlockArgument(value)) {
            const init_operand = self.tryResolveBlockArgInitOperand(value) orelse return null;
            return try self.resolveResourceRootNameFromPlaceOperand(init_operand);
        }
        if (!mlir.oraValueIsAOpResult(value)) return null;

        const owner = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(owner)) return null;

        const name_ref = mlir.oraOperationGetName(owner);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.sload")) {
            const name = self.getStringAttr(owner, "global") orelse return null;
            return .{ .name = name };
        }

        if (std.mem.eql(u8, op_name, "ora.tload")) {
            const key = self.getStringAttr(owner, "key") orelse return null;
            return .{ .name = try self.transientSlotName(key), .owned = true };
        }

        if (std.mem.eql(u8, op_name, "ora.struct_field_extract")) {
            const num_operands = mlir.oraOperationGetNumOperands(owner);
            if (num_operands < 1) return null;
            return try self.resolveResourceRootNameFromPlaceOperand(mlir.oraOperationGetOperand(owner, 0));
        }

        if (std.mem.eql(u8, op_name, "ora.map_get")) {
            const num_operands = mlir.oraOperationGetNumOperands(owner);
            if (num_operands < 1) return null;
            return try self.resolveResourceRootNameFromPlaceOperand(mlir.oraOperationGetOperand(owner, 0));
        }

        if (std.mem.eql(u8, op_name, "ora.refinement_to_base") or
            std.mem.eql(u8, op_name, "ora.base_to_refinement") or
            std.mem.eql(u8, op_name, "arith.bitcast") or
            std.mem.eql(u8, op_name, "arith.extui") or
            std.mem.eql(u8, op_name, "arith.extsi") or
            std.mem.eql(u8, op_name, "arith.trunci") or
            std.mem.eql(u8, op_name, "arith.index_cast") or
            std.mem.eql(u8, op_name, "arith.index_castui") or
            std.mem.eql(u8, op_name, "arith.index_castsi") or
            std.mem.eql(u8, op_name, "builtin.unrealized_conversion_cast") or
            std.mem.eql(u8, op_name, "tensor.cast"))
        {
            const num_operands = mlir.oraOperationGetNumOperands(owner);
            if (num_operands < 1) return null;
            return try self.resolveResourceRootNameFromPlaceOperand(mlir.oraOperationGetOperand(owner, 0));
        }

        return null;
    }

    fn appendResourceRootWriteSlotUnique(self: *Encoder, slots: *std.ArrayList([]u8), value: mlir.MlirValue) EncodeError!bool {
        const root = (try self.resolveResourceRootNameFromPlaceOperand(value)) orelse return false;
        defer if (root.owned) self.allocator.free(root.name);
        try self.appendWriteSlotUnique(slots, root.name);
        return true;
    }

    fn appendResourceRootReadSlotUnique(self: *Encoder, slots: *std.ArrayList([]u8), value: mlir.MlirValue) EncodeError!bool {
        const root = (try self.resolveResourceRootNameFromPlaceOperand(value)) orelse return false;
        defer if (root.owned) self.allocator.free(root.name);
        try self.appendReadSlotUnique(slots, root.name);
        return true;
    }

    fn functionHasWriteEffect(self: *Encoder, func_op: mlir.MlirOperation) bool {
        _ = self;
        const effect_attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate("ora.effect", 10));
        if (mlir.oraAttributeIsNull(effect_attr)) return false;
        const effect_ref = mlir.oraStringAttrGetValue(effect_attr);
        if (effect_ref.data == null or effect_ref.length == 0) return false;
        const effect = effect_ref.data[0..effect_ref.length];
        return std.mem.eql(u8, effect, "writes") or std.mem.eql(u8, effect, "readwrites");
    }

    fn functionHasReadEffect(self: *Encoder, func_op: mlir.MlirOperation) bool {
        _ = self;
        const effect_attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate("ora.effect", 10));
        if (mlir.oraAttributeIsNull(effect_attr)) return false;
        const effect_ref = mlir.oraStringAttrGetValue(effect_attr);
        if (effect_ref.data == null or effect_ref.length == 0) return false;
        const effect = effect_ref.data[0..effect_ref.length];
        return std.mem.eql(u8, effect, "reads") or std.mem.eql(u8, effect, "readwrites");
    }

    fn functionHasTrackedEffectMetadata(self: *Encoder, func_op: mlir.MlirOperation) bool {
        _ = self;
        const effect_attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate("ora.effect", 10));
        if (mlir.oraAttributeIsNull(effect_attr)) return false;
        const effect_ref = mlir.oraStringAttrGetValue(effect_attr);
        if (effect_ref.data == null or effect_ref.length == 0) return false;
        const effect = effect_ref.data[0..effect_ref.length];
        return std.mem.eql(u8, effect, "reads") or
            std.mem.eql(u8, effect, "writes") or
            std.mem.eql(u8, effect, "readwrites");
    }

    fn functionHasDeclaredModifiesMetadata(self: *Encoder, func_op: mlir.MlirOperation) bool {
        _ = self;
        // User-declared function `modifies` metadata is emitted only after sema
        // validates the clause and proves the compiler-derived body write set is
        // a subset of the declaration. It is therefore a checked caller-side
        // frame summary for known internal callees, not a trusted extern fact.
        const attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate("ora.modifies_slots", 18));
        return !mlir.oraAttributeIsNull(attr);
    }

    fn functionDeclaredModifiesMayWrite(self: *Encoder, func_op: mlir.MlirOperation) bool {
        _ = self;
        const attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate("ora.modifies_slots", 18));
        if (mlir.oraAttributeIsNull(attr)) return false;
        return mlir.oraArrayAttrGetNumElements(attr) != 0;
    }

    fn functionMayWriteTrackedState(self: *Encoder, func_op: mlir.MlirOperation) bool {
        if (self.functionHasDeclaredModifiesMetadata(func_op)) {
            if (self.functionDeclaredModifiesMayWrite(func_op)) return true;
            return self.operationMayWriteTrackedState(func_op) catch true;
        }
        if (self.functionHasTrackedEffectMetadata(func_op)) return self.functionHasWriteEffect(func_op);
        if (self.functionHasWriteEffect(func_op)) return true;
        return self.operationMayWriteTrackedState(func_op) catch true;
    }

    fn collectFunctionWriteInfoRecursive(
        self: *Encoder,
        func_op: mlir.MlirOperation,
        write_slots: *std.ArrayList([]u8),
        writes_unknown: *bool,
        visited_funcs: *std.AutoHashMap(u64, void),
    ) EncodeError!void {
        const func_id = @intFromPtr(func_op.ptr);
        if (visited_funcs.contains(func_id)) return;
        try visited_funcs.put(func_id, {});

        const slots_before = write_slots.items.len;
        const has_write_effect = self.functionHasWriteEffect(func_op);

        const modifies_attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate("ora.modifies_slots", 18));
        if (!mlir.oraAttributeIsNull(modifies_attr)) {
            const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(modifies_attr));
            for (0..count) |i| {
                const elem = mlir.oraArrayAttrGetElement(modifies_attr, i);
                if (mlir.oraAttributeIsNull(elem)) continue;
                const slot_ref = mlir.oraStringAttrGetValue(elem);
                if (slot_ref.data == null or slot_ref.length == 0) continue;
                const slot_path = slot_ref.data[0..slot_ref.length];
                try self.appendWriteSlotUnique(write_slots, effectSlotPathRoot(slot_path));
            }

            var body_write_slots = std.ArrayList([]u8).empty;
            defer {
                for (body_write_slots.items) |slot_name| self.allocator.free(slot_name);
                body_write_slots.deinit(self.allocator);
            }
            var body_writes_unknown = false;
            try self.collectWriteInfoFromOperation(func_op, &body_write_slots, &body_writes_unknown, visited_funcs);
            for (body_write_slots.items) |slot_name| {
                if (!slotListContains(write_slots.items, slot_name)) {
                    // Sema should have rejected this before HIR lowering. If it
                    // reaches the encoder, treat it as a defensive soundness
                    // loss instead of trusting the stale frame.
                    self.recordSoundnessLoss(.inexact_call_summary, "ora.modifies_slots metadata omitted a body write");
                    try self.appendWriteSlotUnique(write_slots, slot_name);
                }
            }
            if (body_writes_unknown) {
                self.recordSoundnessLoss(.inexact_call_summary, "ora.modifies_slots metadata could not be fully cross-validated");
                writes_unknown.* = true;
            }
            return;
        }

        // Prefer explicit metadata when available.
        var has_slot_metadata_attr = false;
        const slots_attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate("ora.write_slots", 15));
        if (!mlir.oraAttributeIsNull(slots_attr)) {
            has_slot_metadata_attr = true;
            const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(slots_attr));
            for (0..count) |i| {
                const elem = mlir.oraArrayAttrGetElement(slots_attr, i);
                if (mlir.oraAttributeIsNull(elem)) continue;
                const slot_ref = mlir.oraStringAttrGetValue(elem);
                if (slot_ref.data == null or slot_ref.length == 0) continue;
                const slot_name = slot_ref.data[0..slot_ref.length];
                try self.appendWriteSlotUnique(write_slots, slot_name);
            }
        }

        // Compiler-emitted slot metadata is the sema summary for tracked state.
        // Cross-check it against an independent body walk before trusting it.
        if (has_slot_metadata_attr) {
            var body_write_slots = std.ArrayList([]u8).empty;
            defer {
                for (body_write_slots.items) |slot_name| self.allocator.free(slot_name);
                body_write_slots.deinit(self.allocator);
            }
            var body_writes_unknown = false;
            try self.collectWriteInfoFromOperation(func_op, &body_write_slots, &body_writes_unknown, visited_funcs);
            for (body_write_slots.items) |slot_name| {
                if (!slotListContains(write_slots.items, slot_name)) {
                    self.recordSoundnessLoss(.inexact_call_summary, "ora.write_slots metadata omitted a body write");
                    try self.appendWriteSlotUnique(write_slots, slot_name);
                }
            }
            if (body_writes_unknown) {
                self.recordSoundnessLoss(.inexact_call_summary, "ora.write_slots metadata could not be fully cross-validated");
                writes_unknown.* = true;
            }
            return;
        }

        // Also scan function body and transitive callees to recover missing metadata.
        try self.collectWriteInfoFromOperation(func_op, write_slots, writes_unknown, visited_funcs);

        // If function is marked as writing but we still couldn't recover any slots,
        // conservatively model as unknown write set.
        if (has_write_effect and !has_slot_metadata_attr and write_slots.items.len == slots_before) {
            writes_unknown.* = true;
        }
    }

    fn collectWriteInfoFromOperation(
        self: *Encoder,
        op: mlir.MlirOperation,
        write_slots: *std.ArrayList([]u8),
        writes_unknown: *bool,
        visited_funcs: *std.AutoHashMap(u64, void),
    ) EncodeError!void {
        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.sstore")) {
            const global_name = self.getStringAttr(op, "global") orelse {
                writes_unknown.* = true;
                return;
            };
            try self.appendWriteSlotUnique(write_slots, global_name);
        } else if (std.mem.eql(u8, op_name, "ora.tstore")) {
            const key = self.getStringAttr(op, "key") orelse {
                writes_unknown.* = true;
                return;
            };
            const transient_name = try self.transientSlotName(key);
            defer self.allocator.free(transient_name);
            try self.appendWriteSlotUnique(write_slots, transient_name);
        } else if (std.mem.eql(u8, op_name, "ora.map_store")) {
            const num_operands = mlir.oraOperationGetNumOperands(op);
            if (num_operands < 1) {
                writes_unknown.* = true;
            } else {
                const map_operand = mlir.oraOperationGetOperand(op, 0);
                if (self.resolveGlobalNameFromMapOperand(map_operand)) |global_name| {
                    try self.appendWriteSlotUnique(write_slots, global_name);
                } else {
                    // Could be a non-global map or unresolved storage origin.
                    writes_unknown.* = true;
                }
            }
        } else if (std.mem.eql(u8, op_name, "ora.create") or
            std.mem.eql(u8, op_name, "ora.destroy") or
            std.mem.eql(u8, op_name, "ora.move"))
        {
            const num_operands = mlir.oraOperationGetNumOperands(op);
            if (num_operands < 1) {
                writes_unknown.* = true;
            } else {
                const root_operand = mlir.oraOperationGetOperand(op, 0);
                if (!try self.appendResourceRootWriteSlotUnique(write_slots, root_operand)) {
                    writes_unknown.* = true;
                }
                if (std.mem.eql(u8, op_name, "ora.move")) {
                    const source_len = self.getOperandSegmentSize(op, 0) orelse {
                        writes_unknown.* = true;
                        return;
                    };
                    const dest_len = self.getOperandSegmentSize(op, 1) orelse {
                        writes_unknown.* = true;
                        return;
                    };
                    if (source_len + dest_len >= num_operands) {
                        writes_unknown.* = true;
                        return;
                    }
                    const dest_root_operand = mlir.oraOperationGetOperand(op, @intCast(source_len));
                    if (!try self.appendResourceRootWriteSlotUnique(write_slots, dest_root_operand)) {
                        writes_unknown.* = true;
                    }
                }
            }
        } else if (std.mem.eql(u8, op_name, "ora.storage.word_store") or
            std.mem.eql(u8, op_name, "ora.storage.range_erase"))
        {
            try self.appendWriteSlotUnique(write_slots, computed_storage_effect_root);
        } else if (std.mem.eql(u8, op_name, "ora.external_call")) {
            if (!self.isNoWriteExternalCall(op) and !self.isTrustedExternCallerStorageFrame(op)) {
                self.recordSoundnessLoss(.unresolved_callee, "external call in known callee body has no sound state summary");
                writes_unknown.* = true;
            }
        } else if (self.verify_calls and
            (std.mem.eql(u8, op_name, "func.call") or std.mem.eql(u8, op_name, "call")))
        {
            const owned_callee = try self.resolveCalleeName(op);
            defer if (owned_callee) |name| self.allocator.free(name);
            if (owned_callee) |callee| {
                if (self.function_ops.get(callee)) |callee_op| {
                    try self.collectFunctionWriteInfoRecursive(callee_op, write_slots, writes_unknown, visited_funcs);
                } else {
                    // Unknown callee target: conservatively treat as unknown state write.
                    writes_unknown.* = true;
                }
            } else {
                writes_unknown.* = true;
            }
        }

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            const region = mlir.oraOperationGetRegion(op, region_idx);
            if (mlir.oraRegionIsNull(region)) continue;
            var block = mlir.oraRegionGetFirstBlock(region);
            while (!mlir.oraBlockIsNull(block)) {
                var nested = mlir.oraBlockGetFirstOperation(block);
                while (!mlir.oraOperationIsNull(nested)) {
                    try self.collectWriteInfoFromOperation(nested, write_slots, writes_unknown, visited_funcs);
                    nested = mlir.oraOperationGetNextInBlock(nested);
                }
                block = mlir.oraBlockGetNextInRegion(block);
            }
        }
    }

    fn collectWriteInfoFromBlock(
        self: *Encoder,
        block: mlir.MlirBlock,
        write_slots: *std.ArrayList([]u8),
        writes_unknown: *bool,
        visited_funcs: *std.AutoHashMap(u64, void),
    ) EncodeError!void {
        if (mlir.oraBlockIsNull(block)) return;
        var nested = mlir.oraBlockGetFirstOperation(block);
        while (!mlir.oraOperationIsNull(nested)) : (nested = mlir.oraOperationGetNextInBlock(nested)) {
            try self.collectWriteInfoFromOperation(nested, write_slots, writes_unknown, visited_funcs);
        }
    }

    fn collectFunctionReadInfoRecursive(
        self: *Encoder,
        func_op: mlir.MlirOperation,
        read_slots: *std.ArrayList([]u8),
        reads_unknown: *bool,
        visited_funcs: *std.AutoHashMap(u64, void),
    ) EncodeError!void {
        const func_id = @intFromPtr(func_op.ptr);
        if (visited_funcs.contains(func_id)) return;
        try visited_funcs.put(func_id, {});

        const slots_before = read_slots.items.len;
        const has_read_effect = self.functionHasReadEffect(func_op);

        var has_slot_metadata_attr = false;
        const slots_attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate("ora.read_slots", 14));
        if (!mlir.oraAttributeIsNull(slots_attr)) {
            has_slot_metadata_attr = true;
            const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(slots_attr));
            for (0..count) |i| {
                const elem = mlir.oraArrayAttrGetElement(slots_attr, i);
                if (mlir.oraAttributeIsNull(elem)) continue;
                const slot_ref = mlir.oraStringAttrGetValue(elem);
                if (slot_ref.data == null or slot_ref.length == 0) continue;
                const slot_name = slot_ref.data[0..slot_ref.length];
                try self.appendReadSlotUnique(read_slots, slot_name);
            }
        }

        if (has_slot_metadata_attr) {
            var body_read_slots = std.ArrayList([]u8).empty;
            defer {
                for (body_read_slots.items) |slot_name| self.allocator.free(slot_name);
                body_read_slots.deinit(self.allocator);
            }
            var body_reads_unknown = false;
            try self.collectReadInfoFromOperation(func_op, &body_read_slots, &body_reads_unknown, visited_funcs);
            for (body_read_slots.items) |slot_name| {
                if (!slotListContains(read_slots.items, slot_name)) {
                    self.recordSoundnessLoss(.inexact_call_summary, "ora.read_slots metadata omitted a body read");
                    try self.appendReadSlotUnique(read_slots, slot_name);
                }
            }
            if (body_reads_unknown) {
                self.recordSoundnessLoss(.inexact_call_summary, "ora.read_slots metadata could not be fully cross-validated");
                reads_unknown.* = true;
            }
            return;
        }

        try self.collectReadInfoFromOperation(func_op, read_slots, reads_unknown, visited_funcs);

        if (has_read_effect and !has_slot_metadata_attr and read_slots.items.len == slots_before) {
            reads_unknown.* = true;
        }
    }

    fn collectReadInfoFromOperation(
        self: *Encoder,
        op: mlir.MlirOperation,
        read_slots: *std.ArrayList([]u8),
        reads_unknown: *bool,
        visited_funcs: *std.AutoHashMap(u64, void),
    ) EncodeError!void {
        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.sload")) {
            const global_name = self.getStringAttr(op, "global") orelse {
                reads_unknown.* = true;
                return;
            };
            try self.appendReadSlotUnique(read_slots, global_name);
        } else if (std.mem.eql(u8, op_name, "ora.tload")) {
            const key = self.getStringAttr(op, "key") orelse {
                reads_unknown.* = true;
                return;
            };
            const transient_name = try self.transientSlotName(key);
            defer self.allocator.free(transient_name);
            try self.appendReadSlotUnique(read_slots, transient_name);
        } else if (std.mem.eql(u8, op_name, "ora.map_get")) {
            const num_operands = mlir.oraOperationGetNumOperands(op);
            if (num_operands < 1) {
                reads_unknown.* = true;
            } else {
                const map_operand = mlir.oraOperationGetOperand(op, 0);
                if (self.resolveGlobalNameFromMapOperand(map_operand)) |global_name| {
                    try self.appendReadSlotUnique(read_slots, global_name);
                } else {
                    reads_unknown.* = true;
                }
            }
        } else if (std.mem.eql(u8, op_name, "ora.create") or
            std.mem.eql(u8, op_name, "ora.destroy") or
            std.mem.eql(u8, op_name, "ora.move"))
        {
            const num_operands = mlir.oraOperationGetNumOperands(op);
            if (num_operands < 1) {
                reads_unknown.* = true;
            } else {
                const root_operand = mlir.oraOperationGetOperand(op, 0);
                if (!try self.appendResourceRootReadSlotUnique(read_slots, root_operand)) {
                    reads_unknown.* = true;
                }
                if (std.mem.eql(u8, op_name, "ora.move")) {
                    const source_len = self.getOperandSegmentSize(op, 0) orelse {
                        reads_unknown.* = true;
                        return;
                    };
                    const dest_len = self.getOperandSegmentSize(op, 1) orelse {
                        reads_unknown.* = true;
                        return;
                    };
                    if (source_len + dest_len >= num_operands) {
                        reads_unknown.* = true;
                        return;
                    }
                    const dest_root_operand = mlir.oraOperationGetOperand(op, @intCast(source_len));
                    if (!try self.appendResourceRootReadSlotUnique(read_slots, dest_root_operand)) {
                        reads_unknown.* = true;
                    }
                }
            }
        } else if (std.mem.eql(u8, op_name, "ora.storage.word_load")) {
            try self.appendReadSlotUnique(read_slots, computed_storage_effect_root);
        } else if (self.verify_calls and
            (std.mem.eql(u8, op_name, "func.call") or std.mem.eql(u8, op_name, "call")))
        {
            const owned_callee = try self.resolveCalleeName(op);
            defer if (owned_callee) |name| self.allocator.free(name);
            if (owned_callee) |callee| {
                if (self.function_ops.get(callee)) |callee_op| {
                    try self.collectFunctionReadInfoRecursive(callee_op, read_slots, reads_unknown, visited_funcs);
                } else {
                    reads_unknown.* = true;
                }
            } else {
                reads_unknown.* = true;
            }
        }

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            const region = mlir.oraOperationGetRegion(op, region_idx);
            if (mlir.oraRegionIsNull(region)) continue;
            var block = mlir.oraRegionGetFirstBlock(region);
            while (!mlir.oraBlockIsNull(block)) {
                var nested = mlir.oraBlockGetFirstOperation(block);
                while (!mlir.oraOperationIsNull(nested)) {
                    try self.collectReadInfoFromOperation(nested, read_slots, reads_unknown, visited_funcs);
                    nested = mlir.oraOperationGetNextInBlock(nested);
                }
                block = mlir.oraBlockGetNextInRegion(block);
            }
        }
    }

    pub fn operationMayWriteTrackedState(self: *Encoder, op: mlir.MlirOperation) EncodeError!bool {
        var write_slots = std.ArrayList([]u8).empty;
        defer {
            for (write_slots.items) |slot_name| self.allocator.free(slot_name);
            write_slots.deinit(self.allocator);
        }
        var writes_unknown = false;
        var visited_funcs = std.AutoHashMap(u64, void).init(self.allocator);
        defer visited_funcs.deinit();
        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "scf.while")) {
            try self.collectWriteInfoFromBlock(mlir.oraScfWhileOpGetBeforeBlock(op), &write_slots, &writes_unknown, &visited_funcs);
            try self.collectWriteInfoFromBlock(mlir.oraScfWhileOpGetAfterBlock(op), &write_slots, &writes_unknown, &visited_funcs);
        } else {
            try self.collectWriteInfoFromOperation(op, &write_slots, &writes_unknown, &visited_funcs);
        }
        return writes_unknown or write_slots.items.len > 0;
    }

    fn operationMayWriteLocalMemrefState(self: *Encoder, op: mlir.MlirOperation) bool {
        if (mlir.oraOperationIsNull(op)) return false;
        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        if (name_ref.data != null and name_ref.length > 0) {
            const op_name = name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, op_name, "memref.store")) return true;
        }

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            const region = mlir.oraOperationGetRegion(op, @intCast(region_idx));
            if (mlir.oraRegionIsNull(region)) continue;
            var block = mlir.oraRegionGetFirstBlock(region);
            while (!mlir.oraBlockIsNull(block)) {
                var nested = mlir.oraBlockGetFirstOperation(block);
                while (!mlir.oraOperationIsNull(nested)) {
                    if (self.operationMayWriteLocalMemrefState(nested)) return true;
                    nested = mlir.oraOperationGetNextInBlock(nested);
                }
                block = mlir.oraBlockGetNextInRegion(block);
            }
        }
        return false;
    }

    fn inferGlobalSortFromFunction(self: *Encoder, func_op: mlir.MlirOperation, slot_name: []const u8) ?z3.Z3_sort {
        var visited_funcs = std.AutoHashMap(u64, void).init(self.allocator);
        defer visited_funcs.deinit();

        var found: ?z3.Z3_sort = null;
        self.findGlobalSortInFunctionRecursive(func_op, slot_name, &found, &visited_funcs) catch return null;
        return found;
    }

    fn findGlobalSortInFunctionRecursive(
        self: *Encoder,
        func_op: mlir.MlirOperation,
        slot_name: []const u8,
        out: *?z3.Z3_sort,
        visited_funcs: *std.AutoHashMap(u64, void),
    ) EncodeError!void {
        if (out.* != null) return;

        const func_id = @intFromPtr(func_op.ptr);
        if (visited_funcs.contains(func_id)) return;
        try visited_funcs.put(func_id, {});

        try self.findGlobalSortInOperationRecursive(func_op, slot_name, out, visited_funcs);
    }

    fn findGlobalSortInOperationRecursive(
        self: *Encoder,
        op: mlir.MlirOperation,
        slot_name: []const u8,
        out: *?z3.Z3_sort,
        visited_funcs: *std.AutoHashMap(u64, void),
    ) EncodeError!void {
        if (out.* != null) return;

        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        if (name_ref.data != null and name_ref.length > 0) {
            const op_name = name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, op_name, "ora.sload") or std.mem.eql(u8, op_name, "ora.sstore")) {
                const global_attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate("global", 6));
                if (!mlir.oraAttributeIsNull(global_attr)) {
                    const global_ref = mlir.oraStringAttrGetValue(global_attr);
                    if (global_ref.data != null and global_ref.length > 0) {
                        const global_name = global_ref.data[0..global_ref.length];
                        if (std.mem.eql(u8, global_name, slot_name)) {
                            if (std.mem.eql(u8, op_name, "ora.sload")) {
                                const num_results = mlir.oraOperationGetNumResults(op);
                                if (num_results >= 1) {
                                    const result_value = mlir.oraOperationGetResult(op, 0);
                                    out.* = self.encodeMLIRType(mlir.oraValueGetType(result_value)) catch null;
                                    if (out.* != null) return;
                                }
                            } else {
                                const num_operands = mlir.oraOperationGetNumOperands(op);
                                if (num_operands >= 1) {
                                    const value = mlir.oraOperationGetOperand(op, 0);
                                    out.* = self.encodeMLIRType(mlir.oraValueGetType(value)) catch null;
                                    if (out.* != null) return;
                                }
                            }
                        }
                    }
                }
            }
            if (std.mem.eql(u8, op_name, "ora.tload") or std.mem.eql(u8, op_name, "ora.tstore")) {
                const key_attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate("key", 3));
                if (!mlir.oraAttributeIsNull(key_attr)) {
                    const key_ref = mlir.oraStringAttrGetValue(key_attr);
                    if (key_ref.data != null and key_ref.length > 0 and std.mem.startsWith(u8, slot_name, "transient:")) {
                        const key_name = key_ref.data[0..key_ref.length];
                        const transient_name = slot_name["transient:".len..];
                        if (std.mem.eql(u8, key_name, transient_name)) {
                            if (std.mem.eql(u8, op_name, "ora.tload")) {
                                const num_results = mlir.oraOperationGetNumResults(op);
                                if (num_results >= 1) {
                                    const result_value = mlir.oraOperationGetResult(op, 0);
                                    out.* = self.encodeMLIRType(mlir.oraValueGetType(result_value)) catch null;
                                    if (out.* != null) return;
                                }
                            } else {
                                const num_operands = mlir.oraOperationGetNumOperands(op);
                                if (num_operands >= 1) {
                                    const value = mlir.oraOperationGetOperand(op, 0);
                                    out.* = self.encodeMLIRType(mlir.oraValueGetType(value)) catch null;
                                    if (out.* != null) return;
                                }
                            }
                        }
                    }
                }
            }
            if (self.verify_calls and
                (std.mem.eql(u8, op_name, "func.call") or std.mem.eql(u8, op_name, "call")))
            {
                const owned_callee = try self.resolveCalleeName(op);
                defer if (owned_callee) |name| self.allocator.free(name);
                if (owned_callee) |callee| {
                    if (self.function_ops.get(callee)) |callee_op| {
                        try self.findGlobalSortInFunctionRecursive(callee_op, slot_name, out, visited_funcs);
                        if (out.* != null) return;
                    }
                }
            }
        }

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            const region = mlir.oraOperationGetRegion(op, region_idx);
            if (mlir.oraRegionIsNull(region)) continue;
            var block = mlir.oraRegionGetFirstBlock(region);
            while (!mlir.oraBlockIsNull(block)) {
                var nested = mlir.oraBlockGetFirstOperation(block);
                while (!mlir.oraOperationIsNull(nested)) {
                    try self.findGlobalSortInOperationRecursive(nested, slot_name, out, visited_funcs);
                    if (out.* != null) return;
                    nested = mlir.oraOperationGetNextInBlock(nested);
                }
                block = mlir.oraBlockGetNextInRegion(block);
            }
        }
    }

    fn findFunctionReturnOp(self: *Encoder, func_op: mlir.MlirOperation) ?mlir.MlirOperation {
        var state = ReturnSearchState{};
        self.findUniqueReturnInOperation(func_op, &state);
        if (state.multiple or mlir.oraOperationIsNull(state.first)) return null;
        return state.first;
    }

    const ReturnSearchState = struct {
        first: mlir.MlirOperation = .{ .ptr = null },
        multiple: bool = false,
    };

    fn findUniqueReturnInOperation(self: *Encoder, op: mlir.MlirOperation, state: *ReturnSearchState) void {
        if (state.multiple) return;

        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        if (name_ref.data != null and name_ref.length > 0) {
            const op_name = name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, op_name, "ora.return") or std.mem.eql(u8, op_name, "func.return")) {
                if (mlir.oraOperationIsNull(state.first)) {
                    state.first = op;
                } else {
                    state.multiple = true;
                }
                return;
            }
        }

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            const region = mlir.oraOperationGetRegion(op, region_idx);
            if (mlir.oraRegionIsNull(region)) continue;
            var block = mlir.oraRegionGetFirstBlock(region);
            while (!mlir.oraBlockIsNull(block)) {
                var nested = mlir.oraBlockGetFirstOperation(block);
                while (!mlir.oraOperationIsNull(nested)) {
                    self.findUniqueReturnInOperation(nested, state);
                    if (state.multiple) return;
                    nested = mlir.oraOperationGetNextInBlock(nested);
                }
                block = mlir.oraBlockGetNextInRegion(block);
            }
        }
    }

    fn appendSlotState(
        self: *Encoder,
        slots: *std.ArrayList(CallSlotState),
        name: []const u8,
        is_write: bool,
        func_op: ?mlir.MlirOperation,
    ) EncodeError!void {
        const state_name = effectSlotPathRoot(name);
        for (slots.items) |*existing| {
            if (std.mem.eql(u8, existing.name, state_name)) {
                existing.is_write = existing.is_write or is_write;
                return;
            }
        }

        const slot_name = try self.allocator.dupe(u8, state_name);
        var pre: z3.Z3_ast = undefined;
        var sort: z3.Z3_sort = undefined;
        if (self.global_map.get(slot_name)) |existing| {
            pre = existing;
            sort = z3.Z3_get_sort(self.context.ctx, existing);
        } else {
            const inferred_sort = if (func_op) |fop|
                self.inferGlobalSortFromFunction(fop, slot_name)
            else
                null;
            sort = inferred_sort orelse blk: {
                const message = std.fmt.allocPrint(self.allocator, "failed to infer global sort for call summary slot '{s}'", .{slot_name}) catch null;
                if (message) |owned| {
                    defer self.allocator.free(owned);
                    const persistent = self.allocPersistentMessage(owned) catch null;
                    self.recordSoundnessLoss(.inexact_call_summary, persistent orelse "failed to infer global sort for call summary slot");
                } else {
                    self.recordSoundnessLoss(.inexact_call_summary, "failed to infer global sort for call summary slot");
                }
                break :blk self.mkBitVectorSort(256);
            };
            pre = try self.getOrCreateGlobal(slot_name, sort);
        }

        try slots.append(self.allocator, .{
            .name = slot_name,
            .pre = pre,
            .sort = sort,
            .is_write = is_write,
            .post = null,
        });
    }

    fn sortSlotStates(_: *Encoder, slots: []CallSlotState) void {
        const Ctx = struct {};
        std.mem.sort(CallSlotState, slots, Ctx{}, struct {
            fn lessThan(_: Ctx, lhs: CallSlotState, rhs: CallSlotState) bool {
                return std.mem.lessThan(u8, lhs.name, rhs.name);
            }
        }.lessThan);
    }

    fn freeSlotStates(self: *Encoder, slots: []CallSlotState) void {
        for (slots) |slot| {
            self.allocator.free(slot.name);
        }
    }

    fn tryInlinePureCallResult(
        self: *Encoder,
        call_op: mlir.MlirOperation,
        callee: []const u8,
        func_op: mlir.MlirOperation,
        operands: []const z3.Z3_ast,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        // Old-mode fallbacks should not mutate caller state. Inline only pure callees.
        const force_opaque_imported_summary = self.shouldForceOpaqueImportedSummary(call_op, func_op);
        const should_fallback =
            force_opaque_imported_summary or
            self.inlineStackContains(callee) or
            self.inline_function_stack.items.len >= self.max_summary_inline_depth;
        if (self.functionMayWriteTrackedState(func_op)) return null;

        var summary_encoder = Encoder.init(self.context, self.allocator);
        defer summary_encoder.deinit();
        summary_encoder.setVerifyCalls(self.verify_calls);
        summary_encoder.setVerifyState(self.verify_state);
        summary_encoder.max_summary_inline_depth = self.max_summary_inline_depth;
        summary_encoder.setSummaryOnlyImportedCalls(self.summary_only_imported_calls);
        summary_encoder.setSeparateFunctionBodyVerification(self.separate_function_body_verification);
        try summary_encoder.copyFunctionRegistryFrom(self);
        try summary_encoder.copyStructRegistryFrom(self);
        try summary_encoder.copyEnumRegistryFrom(self);
        try summary_encoder.copyInlineStackFrom(self);
        try summary_encoder.copyEnvMapFrom(self);
        try summary_encoder.copyReturnPathAssumptionsFrom(self);
        try summary_encoder.copyComputedStorageModelsFrom(self);
        try summary_encoder.seedCallSiteGlobalSnapshotFrom(self, mode == .Old);
        try summary_encoder.copyGlobalEntryMapFrom(self);
        try summary_encoder.pushInlineFunction(callee);

        const body_region = mlir.oraOperationGetRegion(func_op, 0);
        if (mlir.oraRegionIsNull(body_region)) return null;
        const entry_block = mlir.oraRegionGetFirstBlock(body_region);
        if (mlir.oraBlockIsNull(entry_block)) return null;

        const arg_count = mlir.oraBlockGetNumArguments(entry_block);
        const bind_count = @min(arg_count, operands.len);
        for (0..bind_count) |i| {
            const arg_value = mlir.oraBlockGetArgument(entry_block, i);
            try summary_encoder.bindValueWithComputedStorageModel(arg_value, operands[i]);
            try summary_encoder.copyComputedStorageValueModelForValueFrom(
                arg_value,
                operands[i],
                self,
                mlir.oraOperationGetOperand(call_op, @intCast(i)),
            );
        }

        var callee_requires = std.ArrayList(z3.Z3_ast).empty;
        defer callee_requires.deinit(self.allocator);
        var callee_require_source_fact_ids = std.ArrayList(?u32).empty;
        defer callee_require_source_fact_ids.deinit(self.allocator);
        try summary_encoder.collectRequiresForSummary(func_op, &callee_requires, &callee_require_source_fact_ids);
        self.addCalleePreconditions(callee_requires.items, callee_require_source_fact_ids.items, callee);
        if (should_fallback) {
            try self.replayCalleeSummarySideEffects(&summary_encoder, func_op, callee, callee_requires.items, true);
            try self.copyComputedStorageModelsFrom(&summary_encoder);
            if (summary_encoder.isDegraded()) {
                self.recordCalleeResultDegradation(
                    call_op,
                    callee,
                    summary_encoder.degradationReason() orelse "summary encoder degraded while collecting fallback preconditions",
                );
            }
            return null;
        }

        const call_result = mlir.oraOperationGetResult(call_op, @intCast(result_index));
        const call_result_type = mlir.oraValueGetType(call_result);
        if (mlir.oraTypeIsAMemRef(call_result_type)) {
            summary_encoder.encodeStateEffectsInOperation(func_op);
        }

        const encoded = try summary_encoder.extractFunctionReturnExpr(func_op, result_index, mode) orelse return null;
        if (try summary_encoder.extractFunctionReturnValue(func_op, result_index)) |returned_value| {
            try self.copyComputedStorageValueModelForValueFrom(call_result, encoded, &summary_encoder, returned_value);
            try self.copyTrackedMemrefStateForValueFrom(call_result, &summary_encoder, returned_value);
        }
        if (!self.functionIsExternallyVerified(func_op)) {
            try summary_encoder.collectEnsuresForSummary(func_op, callee);
        }
        if (summary_encoder.isDegraded()) {
            self.recordCalleeResultDegradation(
                call_op,
                callee,
                summary_encoder.degradationReason() orelse "summary encoder degraded while inlining pure call result",
            );
        }
        try self.copyProductSortRegistryFrom(&summary_encoder);
        try self.copyErrorUnionRegistryFrom(&summary_encoder);
        try self.copyAdtSortRegistryFrom(&summary_encoder);
        try self.copyComputedStorageModelsFrom(&summary_encoder);

        try self.replayCalleeSummarySideEffects(&summary_encoder, func_op, callee, callee_requires.items, true);

        return encoded;
    }

    fn replayCalleeSummarySideEffects(
        self: *Encoder,
        summary_encoder: *Encoder,
        func_op: mlir.MlirOperation,
        callee: []const u8,
        callee_requires: []const z3.Z3_ast,
        add_obligations: bool,
    ) EncodeError!void {
        const extra_constraints = try summary_encoder.takeConstraintRecords(self.allocator);
        defer if (extra_constraints.len > 0) self.allocator.free(extra_constraints);
        for (extra_constraints) |record| try self.replayPendingConstraintRecord(record);

        const extra_obligations = try summary_encoder.takeObligationRecords(self.allocator);
        defer if (extra_obligations.len > 0) self.allocator.free(extra_obligations);
        if (add_obligations and !self.functionIsExternallyVerified(func_op)) {
            self.addSummaryObligations(
                extra_obligations,
                callee,
                callee_requires,
                summary_encoder.return_path_assumptions.items,
            );
        }
    }

    fn extractFunctionReturnExpr(
        self: *Encoder,
        func_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const body_region = mlir.oraOperationGetRegion(func_op, 0);
        if (mlir.oraRegionIsNull(body_region)) return null;
        const entry_block = mlir.oraRegionGetFirstBlock(body_region);
        if (mlir.oraBlockIsNull(entry_block)) return null;
        return try self.extractReturnedExprFromBlock(entry_block, result_index, mode);
    }

    fn extractFunctionReturnValue(
        self: *Encoder,
        func_op: mlir.MlirOperation,
        result_index: u32,
    ) EncodeError!?mlir.MlirValue {
        const body_region = mlir.oraOperationGetRegion(func_op, 0);
        if (mlir.oraRegionIsNull(body_region)) return null;
        const entry_block = mlir.oraRegionGetFirstBlock(body_region);
        if (mlir.oraBlockIsNull(entry_block)) return null;
        return try self.extractReturnedValueFromBlock(entry_block, result_index);
    }

    fn extractReturnedValueFromBlock(
        self: *Encoder,
        block: mlir.MlirBlock,
        result_index: u32,
    ) EncodeError!?mlir.MlirValue {
        if (mlir.oraBlockIsNull(block)) return null;
        return try self.extractReturnedValueFromSequence(
            mlir.oraBlockGetFirstOperation(block),
            result_index,
        );
    }

    fn extractReturnedValueFromSequence(
        self: *Encoder,
        start_op: mlir.MlirOperation,
        result_index: u32,
    ) EncodeError!?mlir.MlirValue {
        _ = self;
        var current = start_op;
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = mlir.oraOperationGetName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "ora.return") or std.mem.eql(u8, name, "func.return")) {
                const num_operands: u32 = @intCast(mlir.oraOperationGetNumOperands(current));
                if (result_index >= num_operands) return null;
                return mlir.oraOperationGetOperand(current, result_index);
            }

            current = mlir.oraOperationGetNextInBlock(current);
        }
        return null;
    }

    fn tryLookupStructFieldNamesFromFunctionReturn(
        self: *Encoder,
        func_op: mlir.MlirOperation,
        result_index: u32,
    ) EncodeError!?[]u8 {
        const body_region = mlir.oraOperationGetRegion(func_op, 0);
        if (mlir.oraRegionIsNull(body_region)) return null;
        return try self.tryLookupStructFieldNamesFromReturnBlock(
            mlir.oraRegionGetFirstBlock(body_region),
            result_index,
        );
    }

    fn extractScfForYieldValue(self: *Encoder, for_op: mlir.MlirOperation, result_index: u32) ?mlir.MlirValue {
        _ = self;
        const body = mlir.oraScfForOpGetBodyBlock(for_op);
        if (mlir.oraBlockIsNull(body)) return null;
        var current = mlir.oraBlockGetFirstOperation(body);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = mlir.oraOperationGetName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, name, "scf.yield")) {
                const num_operands: u32 = @intCast(mlir.oraOperationGetNumOperands(current));
                if (result_index >= num_operands) return null;
                return mlir.oraOperationGetOperand(current, result_index);
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }
        return null;
    }

    fn extractScfWhileYieldValue(self: *Encoder, while_op: mlir.MlirOperation, result_index: u32) ?mlir.MlirValue {
        _ = self;
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(after_block)) return null;
        var current = mlir.oraBlockGetFirstOperation(after_block);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = mlir.oraOperationGetName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, name, "scf.yield")) {
                const num_operands: u32 = @intCast(mlir.oraOperationGetNumOperands(current));
                if (result_index >= num_operands) return null;
                return mlir.oraOperationGetOperand(current, result_index);
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }
        return null;
    }

    fn tryLookupStructFieldNamesFromReturnBlock(
        self: *Encoder,
        block: mlir.MlirBlock,
        result_index: u32,
    ) EncodeError!?[]u8 {
        if (mlir.oraBlockIsNull(block)) return null;
        return try self.tryLookupStructFieldNamesFromReturnSequence(
            mlir.oraBlockGetFirstOperation(block),
            result_index,
        );
    }

    fn tryLookupStructFieldNamesFromReturnSequence(
        self: *Encoder,
        start_op: mlir.MlirOperation,
        result_index: u32,
    ) EncodeError!?[]u8 {
        var current = start_op;
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            const next = mlir.oraOperationGetNextInBlock(current);

            if (std.mem.eql(u8, name, "ora.return") or std.mem.eql(u8, name, "func.return")) {
                const num_operands: u32 = @intCast(mlir.oraOperationGetNumOperands(current));
                if (result_index >= num_operands) return null;
                return try self.tryLookupStructFieldNamesFromValue(mlir.oraOperationGetOperand(current, result_index));
            }

            if (std.mem.eql(u8, name, "scf.if")) {
                const fallthrough = try self.tryLookupStructFieldNamesFromReturnSequence(next, result_index);
                var then_csv = try self.tryLookupStructFieldNamesFromReturnBlock(mlir.oraScfIfOpGetThenBlock(current), result_index);
                var else_csv = try self.tryLookupStructFieldNamesFromReturnBlock(mlir.oraScfIfOpGetElseBlock(current), result_index);
                if (then_csv == null) then_csv = fallthrough;
                if (else_csv == null) else_csv = fallthrough;
                return try self.mergeRecoveredFieldNames(then_csv, else_csv);
            }

            if (std.mem.eql(u8, name, "ora.conditional_return")) {
                const fallthrough = try self.tryLookupStructFieldNamesFromReturnSequence(next, result_index);
                var then_csv = try self.tryLookupStructFieldNamesFromReturnBlock(mlir.oraConditionalReturnOpGetThenBlock(current), result_index);
                var else_csv = try self.tryLookupStructFieldNamesFromReturnBlock(mlir.oraConditionalReturnOpGetElseBlock(current), result_index);
                if (then_csv == null) then_csv = fallthrough;
                if (else_csv == null) else_csv = fallthrough;
                return try self.mergeRecoveredFieldNames(then_csv, else_csv);
            }

            if (std.mem.eql(u8, name, "ora.switch") or std.mem.eql(u8, name, "ora.switch_expr")) {
                const fallthrough = try self.tryLookupStructFieldNamesFromReturnSequence(next, result_index);
                const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(current));
                var recovered = fallthrough;
                for (0..num_regions) |region_index| {
                    const region = mlir.oraOperationGetRegion(current, @intCast(region_index));
                    const branch_block = mlir.oraRegionGetFirstBlock(region);
                    const branch_csv = try self.tryLookupStructFieldNamesFromReturnBlock(branch_block, result_index);
                    recovered = try self.mergeRecoveredFieldNames(recovered, if (branch_csv != null) branch_csv else fallthrough);
                }
                return recovered;
            }

            if (std.mem.eql(u8, name, "scf.execute_region")) {
                const region = mlir.oraOperationGetRegion(current, 0);
                if (!mlir.oraRegionIsNull(region)) {
                    const nested = try self.tryLookupStructFieldNamesFromReturnBlock(mlir.oraRegionGetFirstBlock(region), result_index);
                    if (nested != null) return nested;
                }
            }

            current = next;
        }
        return null;
    }

    fn tryLookupStructFieldTypeFromFunctionReturn(
        self: *Encoder,
        func_op: mlir.MlirOperation,
        result_index: u32,
        index: usize,
    ) EncodeError!mlir.MlirType {
        const body_region = mlir.oraOperationGetRegion(func_op, 0);
        if (mlir.oraRegionIsNull(body_region)) return .{ .ptr = null };
        return try self.tryLookupStructFieldTypeFromReturnBlock(
            mlir.oraRegionGetFirstBlock(body_region),
            result_index,
            index,
        );
    }

    fn tryLookupStructFieldTypeFromReturnBlock(
        self: *Encoder,
        block: mlir.MlirBlock,
        result_index: u32,
        index: usize,
    ) EncodeError!mlir.MlirType {
        if (mlir.oraBlockIsNull(block)) return .{ .ptr = null };
        return try self.tryLookupStructFieldTypeFromReturnSequence(
            mlir.oraBlockGetFirstOperation(block),
            result_index,
            index,
        );
    }

    fn tryLookupStructFieldTypeFromReturnSequence(
        self: *Encoder,
        start_op: mlir.MlirOperation,
        result_index: u32,
        index: usize,
    ) EncodeError!mlir.MlirType {
        var current = start_op;
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            const next = mlir.oraOperationGetNextInBlock(current);

            if (std.mem.eql(u8, name, "ora.return") or std.mem.eql(u8, name, "func.return")) {
                const num_operands: u32 = @intCast(mlir.oraOperationGetNumOperands(current));
                if (result_index >= num_operands) return .{ .ptr = null };
                return try self.tryLookupStructFieldTypeFromValue(mlir.oraOperationGetOperand(current, result_index), index);
            }

            if (std.mem.eql(u8, name, "scf.if")) {
                const fallthrough = try self.tryLookupStructFieldTypeFromReturnSequence(next, result_index, index);
                var then_ty = try self.tryLookupStructFieldTypeFromReturnBlock(mlir.oraScfIfOpGetThenBlock(current), result_index, index);
                var else_ty = try self.tryLookupStructFieldTypeFromReturnBlock(mlir.oraScfIfOpGetElseBlock(current), result_index, index);
                if (mlir.oraTypeIsNull(then_ty)) then_ty = fallthrough;
                if (mlir.oraTypeIsNull(else_ty)) else_ty = fallthrough;
                return self.mergeRecoveredFieldTypes(then_ty, else_ty);
            }

            if (std.mem.eql(u8, name, "ora.conditional_return")) {
                const fallthrough = try self.tryLookupStructFieldTypeFromReturnSequence(next, result_index, index);
                var then_ty = try self.tryLookupStructFieldTypeFromReturnBlock(mlir.oraConditionalReturnOpGetThenBlock(current), result_index, index);
                var else_ty = try self.tryLookupStructFieldTypeFromReturnBlock(mlir.oraConditionalReturnOpGetElseBlock(current), result_index, index);
                if (mlir.oraTypeIsNull(then_ty)) then_ty = fallthrough;
                if (mlir.oraTypeIsNull(else_ty)) else_ty = fallthrough;
                return self.mergeRecoveredFieldTypes(then_ty, else_ty);
            }

            if (std.mem.eql(u8, name, "ora.switch") or std.mem.eql(u8, name, "ora.switch_expr")) {
                const fallthrough = try self.tryLookupStructFieldTypeFromReturnSequence(next, result_index, index);
                const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(current));
                var recovered = fallthrough;
                for (0..num_regions) |region_index| {
                    const region = mlir.oraOperationGetRegion(current, @intCast(region_index));
                    const branch_block = mlir.oraRegionGetFirstBlock(region);
                    const branch_ty = try self.tryLookupStructFieldTypeFromReturnBlock(branch_block, result_index, index);
                    recovered = self.mergeRecoveredFieldTypes(recovered, if (!mlir.oraTypeIsNull(branch_ty)) branch_ty else fallthrough);
                }
                return recovered;
            }

            if (std.mem.eql(u8, name, "scf.execute_region")) {
                const region = mlir.oraOperationGetRegion(current, 0);
                if (!mlir.oraRegionIsNull(region)) {
                    const nested = try self.tryLookupStructFieldTypeFromReturnBlock(mlir.oraRegionGetFirstBlock(region), result_index, index);
                    if (!mlir.oraTypeIsNull(nested)) return nested;
                }
            }

            current = next;
        }
        return .{ .ptr = null };
    }

    fn extractReturnedExprFromBlock(
        self: *Encoder,
        block: mlir.MlirBlock,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        if (mlir.oraBlockIsNull(block)) return null;
        return try self.extractReturnedExprFromSequence(
            mlir.oraBlockGetFirstOperation(block),
            result_index,
            mode,
        );
    }

    fn extractReturnedExprFromSequence(
        self: *Encoder,
        start_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        var current = start_op;
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "scf.for")) {
                const next_op = mlir.oraOperationGetNextInBlock(current);
                if (mlir.oraOperationIsNull(next_op)) {
                    if (try self.tryExtractGuaranteedFirstIterationScfForReturnedExpr(current, result_index, mode)) |loop_returned_expr| {
                        return loop_returned_expr;
                    }
                }
            }

            if (std.mem.eql(u8, name, "scf.while")) {
                const next_op = mlir.oraOperationGetNextInBlock(current);
                if (mlir.oraOperationIsNull(next_op)) {
                    if (try self.tryExtractGuaranteedFirstIterationScfWhileReturnedExpr(current, result_index, mode)) |loop_returned_expr| {
                        return loop_returned_expr;
                    }
                    const nested_expr = (try self.tryExtractZeroIterationScfWhileResult(current, result_index, mode)) orelse
                        (try self.tryExtractCanonicalUnsignedScfWhileResult(current, result_index, mode)) orelse
                        (try self.tryExtractCanonicalSignedScfWhileResult(current, result_index, mode)) orelse
                        (try self.tryExtractCanonicalIncrementScfWhileResult(current, result_index, mode)) orelse
                        (try self.tryExtractCanonicalDecrementScfWhileResult(current, result_index, mode)) orelse
                        (try self.tryExtractFiniteScfWhileResult(current, result_index, mode));
                    if (nested_expr != null) return nested_expr;
                }
            }

            self.applyLocalReturnExtractionStateEffect(current, name, mode) catch |err| switch (err) {
                error.UnsupportedOperation,
                error.InvalidOperandCount,
                error.InvalidControlFlow,
                error.UnsupportedPredicate,
                => self.recordSoundnessLoss(.inexact_call_summary, "failed to replay local state effect during pure return extraction"),
                error.OutOfMemory => return error.OutOfMemory,
            };

            if (std.mem.eql(u8, name, "ora.return") or std.mem.eql(u8, name, "func.return")) {
                const num_operands: u32 = @intCast(mlir.oraOperationGetNumOperands(current));
                if (result_index >= num_operands) return null;
                const ret_value = mlir.oraOperationGetOperand(current, result_index);
                return try self.encodeValueWithMode(ret_value, mode);
            }

            if (std.mem.eql(u8, name, "scf.if")) {
                const next_op = mlir.oraOperationGetNextInBlock(current);
                const fallthrough_expr = try self.extractReturnedExprFromSequence(next_op, result_index, mode);
                const branch_expr = try self.extractScfIfReturnedExpr(current, result_index, mode, fallthrough_expr);
                if (branch_expr != null) return branch_expr;
            }

            if (std.mem.eql(u8, name, "ora.conditional_return")) {
                const next_op = mlir.oraOperationGetNextInBlock(current);
                var fallthrough_expr: ?z3.Z3_ast = null;
                if (!mlir.oraOperationIsNull(next_op) and mlir.oraOperationGetNumOperands(current) >= 1) {
                    const condition_value = mlir.oraOperationGetOperand(current, 0);
                    const condition = try self.encodeValueWithMode(condition_value, mode);
                    const saved_len = self.return_path_assumptions.items.len;
                    defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
                    try self.return_path_assumptions.append(
                        self.allocator,
                        z3.Z3_mk_not(self.context.ctx, self.coerceToBool(condition)),
                    );
                    fallthrough_expr = try self.extractReturnedExprFromSequence(next_op, result_index, mode);
                } else {
                    fallthrough_expr = try self.extractReturnedExprFromSequence(next_op, result_index, mode);
                }
                const branch_expr = try self.extractConditionalReturnExpr(current, result_index, mode, fallthrough_expr);
                if (branch_expr != null) return branch_expr;
            }

            if (std.mem.eql(u8, name, "ora.switch")) {
                const next_op = mlir.oraOperationGetNextInBlock(current);
                const fallthrough_expr = try self.extractReturnedExprFromSequence(next_op, result_index, mode);
                const branch_expr = try self.extractSwitchReturnedExpr(current, result_index, mode, fallthrough_expr);
                if (branch_expr != null) return branch_expr;
            }

            if (std.mem.eql(u8, name, "scf.execute_region")) {
                const next_op = mlir.oraOperationGetNextInBlock(current);
                if (mlir.oraOperationIsNull(next_op)) {
                    const region = mlir.oraOperationGetRegion(current, 0);
                    if (!mlir.oraRegionIsNull(region)) {
                        const block = mlir.oraRegionGetFirstBlock(region);
                        const nested_expr = try self.extractReturnedExprFromBlock(block, result_index, mode);
                        if (nested_expr != null) return nested_expr;
                    }
                }
            }

            if (std.mem.eql(u8, name, "scf.for")) {
                const next_op = mlir.oraOperationGetNextInBlock(current);
                if (mlir.oraOperationIsNull(next_op)) {
                    const nested_expr = (try self.tryExtractCanonicalScfForDerivedResult(current, result_index, mode)) orelse
                        (try self.tryExtractCanonicalIncrementScfForResult(current, result_index, mode)) orelse
                        (try self.tryExtractCanonicalDecrementScfForResult(current, result_index, mode)) orelse
                        (try self.tryExtractIdentityScfForResult(current, result_index, mode)) orelse
                        (try self.tryExtractFiniteScfForResult(current, result_index, mode));
                    if (nested_expr != null) return nested_expr;
                }
            }

            if (std.mem.eql(u8, name, "ora.try_stmt")) {
                const next_op = mlir.oraOperationGetNextInBlock(current);
                if (mlir.oraOperationIsNull(next_op)) {
                    if ((self.tryStmtAlwaysEntersCatch(current, mode) catch false)) {
                        const catch_region = mlir.oraOperationGetRegion(current, 1);
                        if (!mlir.oraRegionIsNull(catch_region)) {
                            const catch_block = mlir.oraRegionGetFirstBlock(catch_region);
                            const nested_expr = try self.extractReturnedExprFromBlock(catch_block, result_index, mode);
                            if (nested_expr != null) return nested_expr;
                        }
                    } else if (!self.tryStmtMayEnterCatch(current)) {
                        const try_block = mlir.oraTryStmtOpGetTryBlock(current);
                        const nested_expr = try self.extractReturnedExprFromBlock(try_block, result_index, mode);
                        if (nested_expr != null) return nested_expr;
                    } else {
                        // May enter catch: try to extract from both regions and combine.
                        const try_block = mlir.oraTryStmtOpGetTryBlock(current);
                        const try_expr = try self.extractReturnedExprFromBlock(try_block, result_index, mode);
                        const catch_region = mlir.oraOperationGetRegion(current, 1);
                        const catch_expr = if (!mlir.oraRegionIsNull(catch_region))
                            try self.extractReturnedExprFromBlock(mlir.oraRegionGetFirstBlock(catch_region), result_index, mode)
                        else
                            null;

                        if (try_expr != null and catch_expr != null) {
                            // Both branches have extractable returns.
                            if (self.astEquivalent(try_expr.?, catch_expr.?)) {
                                return try_expr;
                            }
                            if (try self.tryExtractTryRegionCatchPredicate(current, mode)) |catch_pred| {
                                return try self.encodeControlFlow("scf.if", catch_pred, catch_expr.?, try_expr.?);
                            }
                        }
                    }
                }
            }

            current = mlir.oraOperationGetNextInBlock(current);
        }
        return null;
    }

    fn applyLocalReturnExtractionStateEffect(
        self: *Encoder,
        op: mlir.MlirOperation,
        op_name: []const u8,
        mode: EncodeMode,
    ) EncodeError!void {
        _ = mode;

        if (std.mem.eql(u8, op_name, "memref.store") or
            std.mem.eql(u8, op_name, "ora.sstore") or
            std.mem.eql(u8, op_name, "ora.map_store") or
            std.mem.eql(u8, op_name, "ora.tstore") or
            std.mem.eql(u8, op_name, "ora.create") or
            std.mem.eql(u8, op_name, "ora.destroy") or
            std.mem.eql(u8, op_name, "ora.move") or
            std.mem.eql(u8, op_name, "ora.storage.word_store") or
            std.mem.eql(u8, op_name, "ora.storage.range_erase"))
        {
            _ = try self.encodeOperation(op);
            return;
        }

        if (std.mem.eql(u8, op_name, "ora.assert")) {
            _ = try self.encodeOperation(op);
            return;
        }

        if (std.mem.eql(u8, op_name, "scf.if") or
            std.mem.eql(u8, op_name, "ora.conditional_return") or
            std.mem.eql(u8, op_name, "ora.switch") or
            std.mem.eql(u8, op_name, "ora.switch_expr") or
            std.mem.eql(u8, op_name, "scf.execute_region") or
            std.mem.eql(u8, op_name, "scf.for") or
            std.mem.eql(u8, op_name, "scf.while") or
            std.mem.eql(u8, op_name, "ora.try_stmt"))
        {
            self.encodeStateEffectsInOperation(op);
            return;
        }
    }

    fn tryExtractGuaranteedFirstIterationScfForReturnedExpr(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(for_op));
        if (num_operands < 3) return null;

        const lb_const = self.tryGetConstIntValue(mlir.oraOperationGetOperand(for_op, 0)) orelse return null;
        const ub_const = self.tryGetConstIntValue(mlir.oraOperationGetOperand(for_op, 1)) orelse return null;
        const step_const = self.tryGetConstIntValue(mlir.oraOperationGetOperand(for_op, 2)) orelse return null;
        if (step_const <= 0 or lb_const >= ub_const) return null;

        const body = mlir.oraScfForOpGetBodyBlock(for_op);
        if (mlir.oraBlockIsNull(body)) return null;
        return try self.extractReturnedExprFromBlock(body, result_index, mode);
    }

    fn tryExtractGuaranteedFirstIterationScfWhileReturnedExpr(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const before_bind_count = try self.bindScfWhileBeforeArgs(while_op, mode);
        defer self.unbindScfWhileBeforeArgs(while_op, before_bind_count);

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(before_block) or mlir.oraBlockIsNull(after_block)) return null;

        self.invalidateBlockValueCaches(before_block);
        self.invalidateBlockValueCaches(after_block);

        const condition_op = self.findScfConditionOp(while_op) orelse return null;
        if (mlir.oraOperationGetNumOperands(condition_op) < 1) return null;
        const condition_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(condition_op, 0), mode);
        if (!self.isBoolConst(condition_ast, true)) return null;

        const after_bind_count = try self.bindScfWhileAfterArgsFromCondition(while_op, condition_op, mode);
        defer self.unbindScfWhileAfterArgs(while_op, after_bind_count);
        return try self.extractReturnedExprFromBlock(after_block, result_index, mode);
    }

    fn regionMayEnterCatch(self: *Encoder, region: mlir.MlirRegion) bool {
        if (mlir.oraRegionIsNull(region)) return false;
        var block = mlir.oraRegionGetFirstBlock(region);
        while (!mlir.oraBlockIsNull(block)) {
            var nested = mlir.oraBlockGetFirstOperation(block);
            while (!mlir.oraOperationIsNull(nested)) {
                if (self.operationMayEnterCatch(nested)) return true;
                nested = mlir.oraOperationGetNextInBlock(nested);
            }
            block = mlir.oraBlockGetNextInRegion(block);
        }
        return false;
    }

    fn valueIsStaticallyErrorUnionError(
        self: *Encoder,
        value: mlir.MlirValue,
        mode: EncodeMode,
    ) EncodeError!?bool {
        const value_type = mlir.oraValueGetType(value);
        const success_type = mlir.oraErrorUnionTypeGetSuccessType(value_type);
        if (mlir.oraTypeIsNull(success_type)) return null;

        const encoded = try self.encodeValueWithMode(value, mode);
        const eu = try self.getErrorUnionSort(value_type, success_type);
        const is_err = try self.errorUnionIsErr(eu, encoded);
        return self.astSimplifiesToBool(is_err);
    }

    fn regionAlwaysEntersCatch(
        self: *Encoder,
        region: mlir.MlirRegion,
        mode: EncodeMode,
    ) EncodeError!bool {
        if (mlir.oraRegionIsNull(region)) return false;

        var block = mlir.oraRegionGetFirstBlock(region);
        while (!mlir.oraBlockIsNull(block)) {
            var op = mlir.oraBlockGetFirstOperation(block);
            while (!mlir.oraOperationIsNull(op)) {
                if (try self.operationAlwaysEntersCatch(op, mode)) return true;

                const name_ref = mlir.oraOperationGetName(op);
                defer @import("mlir_c_api").freeStringRef(name_ref);
                const op_name = if (name_ref.data == null or name_ref.length == 0)
                    ""
                else
                    name_ref.data[0..name_ref.length];

                if (std.mem.eql(u8, op_name, "ora.return") or
                    std.mem.eql(u8, op_name, "func.return") or
                    std.mem.eql(u8, op_name, "ora.yield") or
                    std.mem.eql(u8, op_name, "scf.yield"))
                {
                    return false;
                }

                op = mlir.oraOperationGetNextInBlock(op);
            }
            block = mlir.oraBlockGetNextInRegion(block);
        }

        return false;
    }

    fn operationAlwaysEntersCatch(
        self: *Encoder,
        op: mlir.MlirOperation,
        mode: EncodeMode,
    ) EncodeError!bool {
        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.error.unwrap")) {
            if (mlir.oraOperationGetNumOperands(op) < 1) return false;
            const operand = mlir.oraOperationGetOperand(op, 0);
            return (try self.valueIsStaticallyErrorUnionError(operand, mode)) == true;
        }

        if (std.mem.eql(u8, op_name, "ora.try_stmt")) {
            const catch_region = mlir.oraOperationGetRegion(op, 1);
            if (!self.regionMayEnterCatch(catch_region)) return false;
            return try self.tryStmtAlwaysEntersCatch(op, mode);
        }

        if (std.mem.eql(u8, op_name, "scf.execute_region")) {
            return try self.regionAlwaysEntersCatch(mlir.oraOperationGetRegion(op, 0), mode);
        }

        if (std.mem.eql(u8, op_name, "scf.if")) {
            if (mlir.oraOperationGetNumOperands(op) < 1) return false;
            const condition = try self.encodeValueWithMode(mlir.oraOperationGetOperand(op, 0), mode);
            const selected_region: u32 = if ((self.astSimplifiesToBool(condition) orelse return false)) 0 else 1;
            return try self.regionAlwaysEntersCatch(mlir.oraOperationGetRegion(op, selected_region), mode);
        }

        if (std.mem.eql(u8, op_name, "ora.conditional_return")) {
            if (mlir.oraOperationGetNumOperands(op) < 1) return false;
            const condition = try self.encodeValueWithMode(mlir.oraOperationGetOperand(op, 0), mode);
            const selected_region: u32 = if ((self.astSimplifiesToBool(condition) orelse return false)) 0 else 1;
            return try self.regionAlwaysEntersCatch(mlir.oraOperationGetRegion(op, selected_region), mode);
        }

        if (std.mem.eql(u8, op_name, "ora.switch")) {
            const case_index = self.getSelectedOraSwitchCaseIndex(op) orelse return false;
            return try self.regionAlwaysEntersCatch(mlir.oraOperationGetRegion(op, @intCast(case_index)), mode);
        }

        return false;
    }

    fn operationMayEnterCatch(self: *Encoder, op: mlir.MlirOperation) bool {
        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.error.unwrap") or
            std.mem.eql(u8, op_name, "ora.try_catch"))
        {
            return true;
        }

        if (std.mem.eql(u8, op_name, "ora.try_stmt")) {
            const catch_region = mlir.oraOperationGetRegion(op, 1);
            if (!self.regionMayEnterCatch(catch_region)) return false;
            return self.tryStmtMayEnterCatch(op);
        }

        if (std.mem.eql(u8, op_name, "scf.if")) {
            if (mlir.oraOperationGetNumOperands(op) >= 1) {
                const condition_value = mlir.oraOperationGetOperand(op, 0);
                if (self.getValueConstUnsigned(condition_value, 1)) |cond| {
                    return self.regionMayEnterCatch(mlir.oraOperationGetRegion(op, if (cond != 0) 0 else 1));
                }
            }
            return self.regionMayEnterCatch(mlir.oraOperationGetRegion(op, 0)) or
                self.regionMayEnterCatch(mlir.oraOperationGetRegion(op, 1));
        }

        if (std.mem.eql(u8, op_name, "ora.conditional_return")) {
            if (mlir.oraOperationGetNumOperands(op) >= 1) {
                const condition_value = mlir.oraOperationGetOperand(op, 0);
                if (self.getValueConstUnsigned(condition_value, 1)) |cond| {
                    return self.regionMayEnterCatch(mlir.oraOperationGetRegion(op, if (cond != 0) 0 else 1));
                }
            }
            return self.regionMayEnterCatch(mlir.oraOperationGetRegion(op, 0)) or
                self.regionMayEnterCatch(mlir.oraOperationGetRegion(op, 1));
        }

        if (std.mem.eql(u8, op_name, "ora.switch")) {
            if (self.getSelectedOraSwitchCaseIndex(op)) |case_index| {
                return self.regionMayEnterCatch(mlir.oraOperationGetRegion(op, @intCast(case_index)));
            }

            const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
            for (0..num_regions) |region_idx| {
                if (self.regionMayEnterCatch(mlir.oraOperationGetRegion(op, @intCast(region_idx)))) return true;
            }
            return false;
        }

        if (std.mem.eql(u8, op_name, "scf.for")) {
            if (self.isZeroIterationScfFor(op)) return false;
        }

        if (std.mem.eql(u8, op_name, "scf.while")) {
            if ((self.isStaticallyFalseScfWhile(op, .Current) catch false)) return false;
        }

        if (std.mem.eql(u8, op_name, "func.call") or std.mem.eql(u8, op_name, "call")) {
            const num_results = mlir.oraOperationGetNumResults(op);
            var idx: usize = 0;
            while (idx < num_results) : (idx += 1) {
                const result_ty = mlir.oraValueGetType(mlir.oraOperationGetResult(op, @intCast(idx)));
                if (!mlir.oraTypeIsNull(mlir.oraErrorUnionTypeGetSuccessType(result_ty))) return true;
            }
        }

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            if (self.regionMayEnterCatch(mlir.oraOperationGetRegion(op, region_idx))) return true;
        }

        return false;
    }

    fn getSelectedOraSwitchCaseIndex(self: *Encoder, op: mlir.MlirOperation) ?usize {
        if (mlir.oraOperationGetNumOperands(op) < 1) return null;

        const scrutinee_value = mlir.oraOperationGetOperand(op, 0);
        const scrutinee_ty = mlir.oraValueGetType(scrutinee_value);
        const bit_width = self.getTypeBitWidth(scrutinee_ty) orelse return null;
        const scrutinee_const = self.getValueConstUnsigned(scrutinee_value, bit_width) orelse return null;

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        if (num_regions == 0) return null;

        var metadata = self.getSwitchCaseMetadata(op, num_regions) catch return null;
        defer metadata.deinit(self.allocator);

        for (0..num_regions) |case_index| {
            switch (metadata.case_kinds[case_index]) {
                0 => {
                    const case_value = std.math.cast(u64, metadata.case_values[case_index]) orelse continue;
                    if (scrutinee_const == case_value) return case_index;
                },
                1 => {
                    const start_value = std.math.cast(u64, metadata.range_starts[case_index]) orelse continue;
                    const end_value = std.math.cast(u64, metadata.range_ends[case_index]) orelse continue;
                    if (scrutinee_const >= start_value and scrutinee_const <= end_value) return case_index;
                },
                2 => {},
                else => {},
            }
        }

        if (metadata.default_case_index) |default_case_index| {
            return std.math.cast(usize, default_case_index);
        }

        return null;
    }

    fn tryStmtMayEnterCatch(self: *Encoder, try_stmt: mlir.MlirOperation) bool {
        const try_region = mlir.oraOperationGetRegion(try_stmt, 0);
        if (mlir.oraRegionIsNull(try_region)) return false;
        var block = mlir.oraRegionGetFirstBlock(try_region);
        while (!mlir.oraBlockIsNull(block)) {
            var op = mlir.oraBlockGetFirstOperation(block);
            while (!mlir.oraOperationIsNull(op)) {
                if (self.operationMayEnterCatch(op)) return true;
                op = mlir.oraOperationGetNextInBlock(op);
            }
            block = mlir.oraBlockGetNextInRegion(block);
        }
        return false;
    }

    fn tryStmtAlwaysEntersCatch(
        self: *Encoder,
        try_stmt: mlir.MlirOperation,
        mode: EncodeMode,
    ) EncodeError!bool {
        const try_region = mlir.oraOperationGetRegion(try_stmt, 0);
        return try self.regionAlwaysEntersCatch(try_region, mode);
    }

    fn isZeroIterationScfFor(self: *Encoder, op: mlir.MlirOperation) bool {
        if (mlir.oraOperationGetNumOperands(op) < 3) return false;

        const lb_value = mlir.oraOperationGetOperand(op, 0);
        const ub_value = mlir.oraOperationGetOperand(op, 1);
        const step_value = mlir.oraOperationGetOperand(op, 2);
        const lb = self.getValueConstUnsigned(lb_value, 64) orelse return false;
        const ub = self.getValueConstUnsigned(ub_value, 64) orelse return false;
        const step = self.getValueConstUnsigned(step_value, 64) orelse return false;
        if (step == 0) return false;
        return lb >= ub;
    }

    const FiniteScfForContext = struct {
        body: mlir.MlirBlock,
        num_body_args: usize,
        lower_bound: u64,
        step: u64,
        trip_count: usize,
    };

    fn getFiniteScfForContext(self: *Encoder, op: mlir.MlirOperation) ?FiniteScfForContext {
        if (mlir.oraOperationGetNumOperands(op) < 3) return null;

        const lb_value = mlir.oraOperationGetOperand(op, 0);
        const ub_value = mlir.oraOperationGetOperand(op, 1);
        const step_value = mlir.oraOperationGetOperand(op, 2);
        const lb_u256 = self.getValueConstUnsigned(lb_value, 64) orelse return null;
        const ub_u256 = self.getValueConstUnsigned(ub_value, 64) orelse return null;
        const step_u256 = self.getValueConstUnsigned(step_value, 64) orelse return null;
        const lb = std.math.cast(u64, lb_u256) orelse return null;
        const ub = std.math.cast(u64, ub_u256) orelse return null;
        const step = std.math.cast(u64, step_u256) orelse return null;
        if (step == 0) return null;

        var trip_count: usize = 0;
        var iter = lb;
        while (iter < ub) : (iter += step) {
            trip_count += 1;
            if (trip_count > finite_scf_for_unroll_limit) return null;
            if (iter > std.math.maxInt(u64) - step) break;
        }

        const body = mlir.oraScfForOpGetBodyBlock(op);
        if (mlir.oraBlockIsNull(body)) return null;
        const num_body_args: usize = @intCast(mlir.oraBlockGetNumArguments(body));
        if (num_body_args < 1) return null;

        return .{
            .body = body,
            .num_body_args = num_body_args,
            .lower_bound = lb,
            .step = step,
            .trip_count = trip_count,
        };
    }

    fn bindFiniteScfForLoopArgs(
        self: *Encoder,
        loop_ctx: FiniteScfForContext,
        iv_value: u64,
        carried_values: []const z3.Z3_ast,
    ) EncodeError!void {
        const iv = mlir.oraBlockGetArgument(loop_ctx.body, 0);
        try self.bindValueWithComputedStorageModel(iv, try self.encodeIntegerConstant(@intCast(iv_value), 256));

        var arg_index: usize = 1;
        while (arg_index < loop_ctx.num_body_args) : (arg_index += 1) {
            const body_arg = mlir.oraBlockGetArgument(loop_ctx.body, @intCast(arg_index));
            if (arg_index - 1 >= carried_values.len) return error.InvalidOperandCount;
            try self.bindValueWithComputedStorageModel(body_arg, carried_values[arg_index - 1]);
        }
    }

    fn unbindFiniteScfForLoopArgs(self: *Encoder, loop_ctx: FiniteScfForContext) void {
        var arg_index: usize = 0;
        while (arg_index < loop_ctx.num_body_args) : (arg_index += 1) {
            const body_arg = mlir.oraBlockGetArgument(loop_ctx.body, @intCast(arg_index));
            _ = self.value_bindings.remove(@intFromPtr(body_arg.ptr));
        }
    }

    fn getScfForInitCarriedValues(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        mode: EncodeMode,
    ) EncodeError![]z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(for_op));
        if (num_operands < 3) return self.allocator.alloc(z3.Z3_ast, 0);
        const num_iter_args = num_operands - 3;
        var values = try self.allocator.alloc(z3.Z3_ast, num_iter_args);
        for (0..num_iter_args) |index| {
            values[index] = try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, @intCast(index + 3)), mode);
        }
        return values;
    }

    fn extractScfForYieldValues(
        self: *Encoder,
        loop_ctx: FiniteScfForContext,
        mode: EncodeMode,
    ) EncodeError!?[]z3.Z3_ast {
        var current = mlir.oraBlockGetFirstOperation(loop_ctx.body);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, name, "scf.yield")) {
                const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(current));
                var values = try self.allocator.alloc(z3.Z3_ast, num_operands);
                errdefer self.allocator.free(values);
                for (0..num_operands) |index| {
                    values[index] = try self.encodeValueWithMode(mlir.oraOperationGetOperand(current, @intCast(index)), mode);
                }
                return values;
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }
        return null;
    }

    fn invalidateOperationResultCaches(self: *Encoder, op: mlir.MlirOperation) void {
        var result_index: u32 = 0;
        const num_results: u32 = @intCast(mlir.oraOperationGetNumResults(op));
        while (result_index < num_results) : (result_index += 1) {
            const result = mlir.oraOperationGetResult(op, @intCast(result_index));
            const result_id = @intFromPtr(result.ptr);
            _ = self.value_map.remove(result_id);
            _ = self.value_map_old.remove(result_id);
        }

        var region_index: u32 = 0;
        const num_regions: u32 = @intCast(mlir.oraOperationGetNumRegions(op));
        while (region_index < num_regions) : (region_index += 1) {
            self.invalidateRegionValueCaches(mlir.oraOperationGetRegion(op, @intCast(region_index)));
        }
    }

    fn invalidateRegionValueCaches(self: *Encoder, region: mlir.MlirRegion) void {
        if (mlir.oraRegionIsNull(region)) return;
        var block = mlir.oraRegionGetFirstBlock(region);
        while (!mlir.oraBlockIsNull(block)) {
            self.invalidateBlockValueCaches(block);
            block = mlir.oraBlockGetNextInRegion(block);
        }
    }

    fn invalidateBlockValueCaches(self: *Encoder, block: mlir.MlirBlock) void {
        if (mlir.oraBlockIsNull(block)) return;
        var current = mlir.oraBlockGetFirstOperation(block);
        while (!mlir.oraOperationIsNull(current)) {
            self.invalidateOperationResultCaches(current);
            current = mlir.oraOperationGetNextInBlock(current);
        }
    }

    fn tryExtractFiniteScfForResult(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const loop_ctx = self.getFiniteScfForContext(for_op) orelse return null;
        var carried = try self.getScfForInitCarriedValues(for_op, mode);
        defer self.allocator.free(carried);

        if (loop_ctx.trip_count == 0) {
            if (result_index >= carried.len) return null;
            return carried[result_index];
        }

        for (0..loop_ctx.trip_count) |iter_index| {
            try self.bindFiniteScfForLoopArgs(loop_ctx, loop_ctx.lower_bound + iter_index * loop_ctx.step, carried);
            self.invalidateBlockValueCaches(loop_ctx.body);
            if (try self.extractReturnedExprFromBlock(loop_ctx.body, result_index, mode)) |returned_expr| {
                self.unbindFiniteScfForLoopArgs(loop_ctx);
                return returned_expr;
            }
            const yielded = (try self.extractScfForYieldValues(loop_ctx, mode)) orelse {
                self.unbindFiniteScfForLoopArgs(loop_ctx);
                return null;
            };
            self.unbindFiniteScfForLoopArgs(loop_ctx);
            self.allocator.free(carried);
            carried = yielded;
        }

        if (result_index >= carried.len) return null;
        return carried[result_index];
    }

    fn tryExtractCanonicalIncrementScfForResult(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(for_op));
        if (num_operands < 4) return null;
        const num_iter_args = num_operands - 3;
        if (num_iter_args != 1 or result_index != 0) return null;

        const lb_value = mlir.oraOperationGetOperand(for_op, 0);
        const step_value = mlir.oraOperationGetOperand(for_op, 2);
        const step_const = self.tryGetConstIntValue(step_value);
        if (step_const == null or step_const.? == 0) return null;
        const step_u64 = std.math.cast(u64, step_const.?) orelse return null;

        const body = mlir.oraScfForOpGetBodyBlock(for_op);
        if (mlir.oraBlockIsNull(body)) return null;
        if (mlir.oraBlockGetNumArguments(body) != 2) return null;
        const carried_arg = mlir.oraBlockGetArgument(body, 1);

        var current = mlir.oraBlockGetFirstOperation(body);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "ora.return")) return null;
            if (std.mem.eql(u8, name, "scf.yield")) {
                if (mlir.oraOperationGetNumOperands(current) != 1) return null;
                const yielded = mlir.oraOperationGetOperand(current, 0);
                if (!mlir.oraValueIsAOpResult(yielded)) return null;
                const yield_owner = mlir.oraOpResultGetOwner(yielded);
                if (!self.operationNameEq(yield_owner, "arith.addi")) return null;
                if (mlir.oraOperationGetNumOperands(yield_owner) != 2) return null;

                const add_lhs = mlir.oraOperationGetOperand(yield_owner, 0);
                const add_rhs = mlir.oraOperationGetOperand(yield_owner, 1);
                const lhs_const = self.tryGetConstIntValue(add_lhs);
                const rhs_const = self.tryGetConstIntValue(add_rhs);
                const delta_value =
                    if (lhs_const != null and lhs_const.? != 0 and mlir.mlirValueEqual(add_rhs, carried_arg))
                        add_lhs
                    else if (rhs_const != null and rhs_const.? != 0 and mlir.mlirValueEqual(add_lhs, carried_arg))
                        add_rhs
                    else
                        return null;

                const init_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, 3), mode);
                const lb_ast = try self.encodeValueWithMode(lb_value, mode);
                const ub_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, 1), mode);
                const trip_count_ast = try self.encodeCanonicalPositiveStepScfForTripCount(lb_ast, ub_ast, step_u64);
                const delta_ast = try self.encodeValueWithMode(delta_value, mode);
                const delta_total_ast = try self.encodeArithmeticOp(.Mul, trip_count_ast, delta_ast);
                return try self.encodeArithmeticOp(.Add, init_ast, delta_total_ast);
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }

        return null;
    }

    fn tryExtractCanonicalScfForDerivedResult(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(for_op));
        if (num_operands < 4) return null;
        const num_iter_args = num_operands - 3;
        if (num_iter_args == 0 or result_index >= num_iter_args) return null;

        const lb_value = mlir.oraOperationGetOperand(for_op, 0);
        const ub_value = mlir.oraOperationGetOperand(for_op, 1);
        const step_value = mlir.oraOperationGetOperand(for_op, 2);
        const step_const = self.tryGetConstIntValue(step_value);
        if (step_const == null or step_const.? == 0) return null;
        const step_u64 = std.math.cast(u64, step_const.?) orelse return null;

        const body = mlir.oraScfForOpGetBodyBlock(for_op);
        if (mlir.oraBlockIsNull(body)) return null;
        if (mlir.oraBlockGetNumArguments(body) != num_iter_args + 1) return null;

        var current = mlir.oraBlockGetFirstOperation(body);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "ora.return")) return null;
            if (std.mem.eql(u8, name, "scf.yield")) {
                if (mlir.oraOperationGetNumOperands(current) != num_iter_args) return null;

                const target_after_arg = mlir.oraBlockGetArgument(body, result_index + 1);
                const target_yield = mlir.oraOperationGetOperand(current, result_index);
                const target_update = self.classifyCanonicalWhileCarriedUpdate(target_yield, target_after_arg) orelse return null;

                const init_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, result_index + 3), mode);
                const lb_ast = try self.encodeValueWithMode(lb_value, mode);
                const ub_ast = try self.encodeValueWithMode(ub_value, mode);
                const trip_count_ast = try self.encodeCanonicalPositiveStepScfForTripCount(lb_ast, ub_ast, step_u64);

                return switch (target_update) {
                    .identity => init_ast,
                    .add_const => |delta| blk: {
                        const sort = z3.Z3_get_sort(self.context.ctx, init_ast);
                        const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, sort);
                        const total_delta = try self.encodeArithmeticOp(.Mul, trip_count_ast, delta_ast);
                        break :blk try self.encodeArithmeticOp(.Add, init_ast, total_delta);
                    },
                    .sub_const => |delta| blk: {
                        const sort = z3.Z3_get_sort(self.context.ctx, init_ast);
                        const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, sort);
                        const total_delta = try self.encodeArithmeticOp(.Mul, trip_count_ast, delta_ast);
                        break :blk try self.encodeArithmeticOp(.Sub, init_ast, total_delta);
                    },
                };
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }

        return null;
    }

    fn tryExtractCanonicalDecrementScfForResult(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(for_op));
        if (num_operands < 4) return null;
        const num_iter_args = num_operands - 3;
        if (num_iter_args != 1 or result_index != 0) return null;

        const lb_value = mlir.oraOperationGetOperand(for_op, 0);
        const step_value = mlir.oraOperationGetOperand(for_op, 2);
        const step_const = self.tryGetConstIntValue(step_value);
        if (step_const == null or step_const.? == 0) return null;
        const step_u64 = std.math.cast(u64, step_const.?) orelse return null;

        const body = mlir.oraScfForOpGetBodyBlock(for_op);
        if (mlir.oraBlockIsNull(body)) return null;
        if (mlir.oraBlockGetNumArguments(body) != 2) return null;
        const carried_arg = mlir.oraBlockGetArgument(body, 1);

        var current = mlir.oraBlockGetFirstOperation(body);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "ora.return")) return null;
            if (std.mem.eql(u8, name, "scf.yield")) {
                if (mlir.oraOperationGetNumOperands(current) != 1) return null;
                const yielded = mlir.oraOperationGetOperand(current, 0);
                if (!mlir.oraValueIsAOpResult(yielded)) return null;
                const yield_owner = mlir.oraOpResultGetOwner(yielded);
                if (!self.operationNameEq(yield_owner, "arith.subi")) return null;
                if (mlir.oraOperationGetNumOperands(yield_owner) != 2) return null;

                const sub_lhs = mlir.oraOperationGetOperand(yield_owner, 0);
                const sub_rhs = mlir.oraOperationGetOperand(yield_owner, 1);
                const rhs_const = self.tryGetConstIntValue(sub_rhs);
                if (!mlir.mlirValueEqual(sub_lhs, carried_arg) or rhs_const == null or rhs_const.? == 0) return null;

                const init_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, 3), mode);
                const lb_ast = try self.encodeValueWithMode(lb_value, mode);
                const ub_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, 1), mode);
                const trip_count_ast = try self.encodeCanonicalPositiveStepScfForTripCount(lb_ast, ub_ast, step_u64);
                const delta_ast = try self.encodeValueWithMode(sub_rhs, mode);
                const delta_total_ast = try self.encodeArithmeticOp(.Mul, trip_count_ast, delta_ast);
                return try self.encodeArithmeticOp(.Sub, init_ast, delta_total_ast);
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }

        return null;
    }

    fn tryExtractGeometricScfForResult(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(for_op));
        if (num_operands < 4) return null;
        const num_iter_args = num_operands - 3;
        if (num_iter_args != 1 or result_index != 0) return null;

        const lb_value = mlir.oraOperationGetOperand(for_op, 0);
        const ub_value = mlir.oraOperationGetOperand(for_op, 1);
        const step_value = mlir.oraOperationGetOperand(for_op, 2);
        const step_const = self.tryGetConstIntValue(step_value);
        if (step_const == null or step_const.? == 0) return null;
        const step_u64 = std.math.cast(u64, step_const.?) orelse return null;

        const body = mlir.oraScfForOpGetBodyBlock(for_op);
        if (mlir.oraBlockIsNull(body)) return null;
        if (mlir.oraBlockGetNumArguments(body) != 2) return null;
        const carried_arg = mlir.oraBlockGetArgument(body, 1);

        var current = mlir.oraBlockGetFirstOperation(body);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "ora.return")) return null;
            if (std.mem.eql(u8, name, "scf.yield")) {
                if (mlir.oraOperationGetNumOperands(current) != 1) return null;
                const yielded = mlir.oraOperationGetOperand(current, 0);
                if (!mlir.oraValueIsAOpResult(yielded)) return null;
                const yield_owner = mlir.oraOpResultGetOwner(yielded);
                if (!self.operationNameEq(yield_owner, "arith.muli")) return null;
                if (mlir.oraOperationGetNumOperands(yield_owner) != 2) return null;

                const mul_lhs = mlir.oraOperationGetOperand(yield_owner, 0);
                const mul_rhs = mlir.oraOperationGetOperand(yield_owner, 1);
                const multiplier_value =
                    if (mlir.mlirValueEqual(mul_lhs, carried_arg) and self.tryGetConstIntValue(mul_rhs) != null)
                        mul_rhs
                    else if (mlir.mlirValueEqual(mul_rhs, carried_arg) and self.tryGetConstIntValue(mul_lhs) != null)
                        mul_lhs
                    else
                        return null;

                const init_value = mlir.oraOperationGetOperand(for_op, 3);
                const init_ast = try self.encodeValueWithMode(init_value, mode);
                const lb_ast = try self.encodeValueWithMode(lb_value, mode);
                const ub_ast = try self.encodeValueWithMode(ub_value, mode);
                const trip_count_ast = try self.encodeCanonicalPositiveStepScfForTripCount(lb_ast, ub_ast, step_u64);
                const multiplier_ast = try self.encodeValueWithMode(multiplier_value, mode);
                const multiplier_type = mlir.oraValueGetType(multiplier_value);
                const exponent_type = mlir.oraValueGetType(ub_value);
                const factor = try self.encodePowerOp(
                    multiplier_ast,
                    multiplier_type,
                    trip_count_ast,
                    exponent_type,
                    @intFromPtr(for_op.ptr),
                );
                return try self.encodeArithmeticOp(.Mul, init_ast, factor);
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }

        return null;
    }

    fn encodeCanonicalPositiveStepScfForTripCount(
        self: *Encoder,
        lb_ast: z3.Z3_ast,
        ub_ast: z3.Z3_ast,
        step: u64,
    ) EncodeError!z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, ub_ast);
        if (z3.Z3_get_sort_kind(self.context.ctx, sort) != z3.Z3_BV_SORT) return error.UnsupportedOperation;

        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        const ub_le_lb = z3.Z3_mk_bvule(self.context.ctx, ub_ast, lb_ast);
        if (step == 1) {
            const distance = z3.Z3_mk_bv_sub(self.context.ctx, ub_ast, lb_ast);
            return z3.Z3_mk_ite(self.context.ctx, ub_le_lb, zero, distance);
        }

        const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, sort);
        const step_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, step, sort);
        const distance = z3.Z3_mk_bv_sub(self.context.ctx, ub_ast, lb_ast);
        const adjusted_distance = z3.Z3_mk_bv_sub(self.context.ctx, distance, one);
        const quotient = z3.Z3_mk_bv_udiv(self.context.ctx, adjusted_distance, step_ast);
        const rounded = z3.Z3_mk_bv_add(self.context.ctx, quotient, one);
        return z3.Z3_mk_ite(self.context.ctx, ub_le_lb, zero, rounded);
    }

    fn tryExtractIdentityScfForResult(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(for_op));
        if (num_operands < 3) return null;
        const num_iter_args = num_operands - 3;
        if (result_index >= num_iter_args) return null;

        const body = mlir.oraScfForOpGetBodyBlock(for_op);
        if (mlir.oraBlockIsNull(body)) return null;
        const num_body_args: usize = @intCast(mlir.oraBlockGetNumArguments(body));
        if (num_body_args != num_iter_args + 1) return null;

        var current = mlir.oraBlockGetFirstOperation(body);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "ora.return")) return null;
            if (std.mem.eql(u8, name, "scf.yield")) {
                const num_yield_operands: usize = @intCast(mlir.oraOperationGetNumOperands(current));
                if (result_index >= num_yield_operands) return null;
                const yielded = mlir.oraOperationGetOperand(current, result_index);
                const carried_arg = mlir.oraBlockGetArgument(body, result_index + 1);
                if (!mlir.mlirValueEqual(yielded, carried_arg)) return null;
                return try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, result_index + 3), mode);
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }

        return null;
    }

    fn tryEncodeFiniteScfForStateEffects(self: *Encoder, op: mlir.MlirOperation) bool {
        const loop_ctx = self.getFiniteScfForContext(op) orelse return false;
        var carried = self.getScfForInitCarriedValues(op, .Current) catch return false;
        defer self.allocator.free(carried);

        for (0..loop_ctx.trip_count) |iter_index| {
            self.bindFiniteScfForLoopArgs(loop_ctx, loop_ctx.lower_bound + iter_index * loop_ctx.step, carried) catch return false;
            self.invalidateBlockValueCaches(loop_ctx.body);

            var current = mlir.oraBlockGetFirstOperation(loop_ctx.body);
            while (!mlir.oraOperationIsNull(current)) {
                const next = mlir.oraOperationGetNextInBlock(current);
                const name_ref = mlir.oraOperationGetName(current);
                defer @import("mlir_c_api").freeStringRef(name_ref);
                const op_name = if (name_ref.data == null or name_ref.length == 0)
                    ""
                else
                    name_ref.data[0..name_ref.length];
                if (std.mem.eql(u8, op_name, "scf.yield")) break;
                self.encodeStateEffectsInOperation(current);
                current = next;
            }
            if (self.isDegraded()) {
                self.unbindFiniteScfForLoopArgs(loop_ctx);
                return false;
            }

            const yielded = self.extractScfForYieldValues(loop_ctx, .Current) catch {
                self.unbindFiniteScfForLoopArgs(loop_ctx);
                return false;
            } orelse {
                self.unbindFiniteScfForLoopArgs(loop_ctx);
                return false;
            };
            self.unbindFiniteScfForLoopArgs(loop_ctx);
            self.allocator.free(carried);
            carried = yielded;
        }

        return true;
    }

    fn tryExtractZeroIterationScfWhileResult(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        if (mlir.oraBlockIsNull(before_block)) return null;
        const bind_count = try self.bindScfWhileBeforeArgs(while_op, mode);
        defer self.unbindScfWhileBeforeArgs(while_op, bind_count);

        var current = mlir.oraBlockGetFirstOperation(before_block);
        while (!mlir.oraOperationIsNull(current)) {
            const next = mlir.oraOperationGetNextInBlock(current);
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "scf.condition")) {
                const num_operands = mlir.oraOperationGetNumOperands(current);
                if (num_operands < 1) return null;

                const condition_value = mlir.oraOperationGetOperand(current, 0);
                const condition_ast = try self.encodeValueWithMode(condition_value, mode);
                const false_ast = self.encodeBoolConstant(false);
                if (!self.astEquivalent(condition_ast, false_ast)) return null;

                const value_operand_index: u32 = result_index + 1;
                if (value_operand_index >= num_operands) return null;
                return try self.encodeValueWithMode(mlir.oraOperationGetOperand(current, value_operand_index), mode);
            }

            current = next;
        }

        return null;
    }

    fn bindScfWhileBeforeArgs(self: *Encoder, while_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!usize {
        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        if (mlir.oraBlockIsNull(before_block)) return 0;

        const num_args: usize = @intCast(mlir.oraBlockGetNumArguments(before_block));
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(while_op));
        const bind_count = @min(num_args, num_operands);
        for (0..bind_count) |index| {
            const arg = mlir.oraBlockGetArgument(before_block, @intCast(index));
            const init_value = mlir.oraOperationGetOperand(while_op, @intCast(index));
            const init_ast = try self.encodeValueWithMode(init_value, mode);
            try self.bindValueWithComputedStorageModel(arg, init_ast);
            try self.copyComputedStorageValueModelForValueFrom(arg, init_ast, self, init_value);
            try self.copyTrackedMemrefStateForValueFrom(arg, self, init_value);
        }
        return bind_count;
    }

    fn getScfWhileInitValues(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        mode: EncodeMode,
    ) EncodeError![]z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(while_op));
        var values = try self.allocator.alloc(z3.Z3_ast, num_operands);
        errdefer self.allocator.free(values);
        for (0..num_operands) |index| {
            values[index] = try self.encodeValueWithMode(mlir.oraOperationGetOperand(while_op, @intCast(index)), mode);
        }
        return values;
    }

    fn unbindScfWhileBeforeArgs(self: *Encoder, while_op: mlir.MlirOperation, bind_count: usize) void {
        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        if (mlir.oraBlockIsNull(before_block)) return;
        for (0..bind_count) |index| {
            const arg = mlir.oraBlockGetArgument(before_block, @intCast(index));
            _ = self.value_bindings.remove(@intFromPtr(arg.ptr));
        }
    }

    fn findScfConditionOp(self: *Encoder, while_op: mlir.MlirOperation) ?mlir.MlirOperation {
        _ = self;
        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        if (mlir.oraBlockIsNull(before_block)) return null;

        var current = mlir.oraBlockGetFirstOperation(before_block);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = mlir.oraOperationGetName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, name, "scf.condition")) return current;
            current = mlir.oraOperationGetNextInBlock(current);
        }

        return null;
    }

    fn bindScfWhileAfterArgsFromCondition(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        condition_op: mlir.MlirOperation,
        mode: EncodeMode,
    ) EncodeError!usize {
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(after_block)) return 0;

        const num_args: usize = @intCast(mlir.oraBlockGetNumArguments(after_block));
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(condition_op));
        const bind_count = @min(num_args, if (num_operands > 0) num_operands - 1 else 0);
        for (0..bind_count) |index| {
            const arg = mlir.oraBlockGetArgument(after_block, @intCast(index));
            const value = mlir.oraOperationGetOperand(condition_op, @intCast(index + 1));
            const value_ast = try self.encodeValueWithMode(value, mode);
            try self.bindValueWithComputedStorageModel(arg, value_ast);
            try self.copyComputedStorageValueModelForValueFrom(arg, value_ast, self, value);
            try self.copyTrackedMemrefStateForValueFrom(arg, self, value);
        }
        return bind_count;
    }

    fn unbindScfWhileAfterArgs(self: *Encoder, while_op: mlir.MlirOperation, bind_count: usize) void {
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(after_block)) return;
        for (0..bind_count) |index| {
            const arg = mlir.oraBlockGetArgument(after_block, @intCast(index));
            _ = self.value_bindings.remove(@intFromPtr(arg.ptr));
        }
    }

    fn extractScfWhileYieldValues(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        mode: EncodeMode,
    ) EncodeError!?[]z3.Z3_ast {
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(after_block)) return null;

        var current = mlir.oraBlockGetFirstOperation(after_block);
        while (!mlir.oraOperationIsNull(current)) {
            const next = mlir.oraOperationGetNextInBlock(current);
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, name, "scf.yield")) {
                const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(current));
                var values = try self.allocator.alloc(z3.Z3_ast, num_operands);
                errdefer self.allocator.free(values);
                for (0..num_operands) |index| {
                    values[index] = try self.encodeValueWithMode(mlir.oraOperationGetOperand(current, @intCast(index)), mode);
                }
                return values;
            }
            current = next;
        }

        return null;
    }

    fn extractScfWhileYieldMlirValues(
        self: *Encoder,
        while_op: mlir.MlirOperation,
    ) EncodeError!?[]mlir.MlirValue {
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(after_block)) return null;

        var current = mlir.oraBlockGetFirstOperation(after_block);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = mlir.oraOperationGetName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, name, "scf.yield")) {
                const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(current));
                var values = try self.allocator.alloc(mlir.MlirValue, num_operands);
                errdefer self.allocator.free(values);
                for (0..num_operands) |index| {
                    values[index] = mlir.oraOperationGetOperand(current, @intCast(index));
                }
                return values;
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }

        return null;
    }

    fn getScfWhileInitValueOperands(self: *Encoder, while_op: mlir.MlirOperation) EncodeError![]mlir.MlirValue {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(while_op));
        var values = try self.allocator.alloc(mlir.MlirValue, num_operands);
        errdefer self.allocator.free(values);
        for (0..num_operands) |index| {
            values[index] = mlir.oraOperationGetOperand(while_op, @intCast(index));
        }
        return values;
    }

    fn bindScfWhileBeforeArgsFromYielded(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        yielded: []const z3.Z3_ast,
    ) EncodeError!usize {
        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        if (mlir.oraBlockIsNull(before_block)) return 0;

        const num_args: usize = @intCast(mlir.oraBlockGetNumArguments(before_block));
        const bind_count = @min(num_args, yielded.len);
        for (0..bind_count) |index| {
            const arg = mlir.oraBlockGetArgument(before_block, @intCast(index));
            try self.bindValueWithComputedStorageModel(arg, yielded[index]);
        }
        return bind_count;
    }

    fn bindScfWhileBeforeArgsFromValues(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        values: []const z3.Z3_ast,
    ) EncodeError!usize {
        return try self.bindScfWhileBeforeArgsFromValuesAndSources(while_op, values, null);
    }

    fn bindScfWhileBeforeArgsFromValuesAndSources(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        values: []const z3.Z3_ast,
        sources: ?[]const mlir.MlirValue,
    ) EncodeError!usize {
        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        if (mlir.oraBlockIsNull(before_block)) return 0;

        const num_args: usize = @intCast(mlir.oraBlockGetNumArguments(before_block));
        const bind_count = @min(num_args, values.len);
        for (0..bind_count) |index| {
            const arg = mlir.oraBlockGetArgument(before_block, @intCast(index));
            try self.bindValueWithComputedStorageModel(arg, values[index]);
            if (sources) |source_values| {
                if (index < source_values.len) {
                    try self.copyComputedStorageValueModelForValueFrom(arg, values[index], self, source_values[index]);
                    try self.copyTrackedMemrefStateForValueFrom(arg, self, source_values[index]);
                }
            }
        }
        return bind_count;
    }

    fn copyScfWhileConditionMemrefStatesToResults(self: *Encoder, while_op: mlir.MlirOperation, condition_op: mlir.MlirOperation) EncodeError!void {
        const result_count: usize = @intCast(mlir.oraOperationGetNumResults(while_op));
        const condition_operands: usize = @intCast(mlir.oraOperationGetNumOperands(condition_op));
        const copy_count = @min(result_count, if (condition_operands > 0) condition_operands - 1 else 0);
        for (0..copy_count) |index| {
            const result = mlir.oraOperationGetResult(while_op, @intCast(index));
            const source = mlir.oraOperationGetOperand(condition_op, @intCast(index + 1));
            try self.copyTrackedMemrefStateForValueFrom(result, self, source);
        }
    }

    fn tryExtractFiniteScfWhileResult(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const condition_op = self.findScfConditionOp(while_op) orelse return null;

        var carried = try self.getScfWhileInitValues(while_op, mode);
        defer self.allocator.free(carried);

        var iteration_count: usize = 0;
        while (iteration_count < finite_scf_while_unroll_limit) : (iteration_count += 1) {
            const before_bind_count = try self.bindScfWhileBeforeArgsFromValues(while_op, carried);
            self.invalidateBlockValueCaches(mlir.oraScfWhileOpGetBeforeBlock(while_op));
            self.invalidateBlockValueCaches(mlir.oraScfWhileOpGetAfterBlock(while_op));
            const condition_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(condition_op, 0), mode);
            if (self.astSimplifiesToBool(condition_ast)) |condition_const| {
                if (!condition_const) {
                    const num_operands = mlir.oraOperationGetNumOperands(condition_op);
                    const value_operand_index: u32 = result_index + 1;
                    if (value_operand_index >= num_operands) {
                        self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                        return null;
                    }
                    const result = try self.encodeValueWithMode(mlir.oraOperationGetOperand(condition_op, value_operand_index), mode);
                    self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                    return result;
                }
            }
            if ((self.astSimplifiesToBool(condition_ast) orelse return null) != true) {
                self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                return null;
            }

            const after_bind_count = try self.bindScfWhileAfterArgsFromCondition(while_op, condition_op, mode);
            const yielded = (try self.extractScfWhileYieldValues(while_op, mode)) orelse {
                self.unbindScfWhileAfterArgs(while_op, after_bind_count);
                self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                return null;
            };

            self.unbindScfWhileAfterArgs(while_op, after_bind_count);
            self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            self.allocator.free(carried);
            carried = yielded;
        }

        return null;
    }

    const CanonicalWhileCarriedUpdate = union(enum) {
        identity,
        add_const: u64,
        sub_const: u64,
    };

    fn tryEncodeCanonicalWhileAffineCarriedResult(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        after_block: mlir.MlirBlock,
        yield_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
        step_count: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const target_after_arg = mlir.oraBlockGetArgument(after_block, result_index);
        const target_yield = mlir.oraOperationGetOperand(yield_op, result_index);
        if (!mlir.oraValueIsAOpResult(target_yield)) return null;

        const owner = mlir.oraOpResultGetOwner(target_yield);
        const op_name_ref = mlir.oraOperationGetName(owner);
        defer @import("mlir_c_api").freeStringRef(op_name_ref);
        const op_name = if (op_name_ref.data == null or op_name_ref.length == 0)
            ""
        else
            op_name_ref.data[0..op_name_ref.length];
        if (!std.mem.eql(u8, op_name, "arith.addi") and !std.mem.eql(u8, op_name, "arith.subi")) return null;
        if (mlir.oraOperationGetNumOperands(owner) != 2) return null;

        const lhs = mlir.oraOperationGetOperand(owner, 0);
        const rhs = mlir.oraOperationGetOperand(owner, 1);
        var other_index_opt: ?u32 = null;
        var is_add = false;
        var is_sub = false;

        const num_results: u32 = @intCast(mlir.oraOperationGetNumResults(while_op));
        if (std.mem.eql(u8, op_name, "arith.addi")) {
            if (mlir.mlirValueEqual(lhs, target_after_arg)) {
                var idx: u32 = 0;
                while (idx < num_results) : (idx += 1) {
                    if (idx == result_index) continue;
                    if (mlir.mlirValueEqual(rhs, mlir.oraBlockGetArgument(after_block, idx))) {
                        other_index_opt = idx;
                        is_add = true;
                        break;
                    }
                }
            } else if (mlir.mlirValueEqual(rhs, target_after_arg)) {
                var idx: u32 = 0;
                while (idx < num_results) : (idx += 1) {
                    if (idx == result_index) continue;
                    if (mlir.mlirValueEqual(lhs, mlir.oraBlockGetArgument(after_block, idx))) {
                        other_index_opt = idx;
                        is_add = true;
                        break;
                    }
                }
            }
        } else if (std.mem.eql(u8, op_name, "arith.subi")) {
            if (mlir.mlirValueEqual(lhs, target_after_arg)) {
                var idx: u32 = 0;
                while (idx < num_results) : (idx += 1) {
                    if (idx == result_index) continue;
                    if (mlir.mlirValueEqual(rhs, mlir.oraBlockGetArgument(after_block, idx))) {
                        other_index_opt = idx;
                        is_sub = true;
                        break;
                    }
                }
            }
        }

        const other_index = other_index_opt orelse return null;
        const other_yield = mlir.oraOperationGetOperand(yield_op, other_index);
        const other_after_arg = mlir.oraBlockGetArgument(after_block, other_index);
        const other_update = self.classifyCanonicalWhileCarriedUpdate(other_yield, other_after_arg) orelse return null;
        if (other_update != .identity) return null;

        const target_init_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(while_op, result_index), mode);
        const other_init_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(while_op, other_index), mode);
        const total_delta = try self.encodeArithmeticOp(.Mul, step_count, other_init_ast);

        if (is_add) return try self.encodeArithmeticOp(.Add, target_init_ast, total_delta);
        if (is_sub) return try self.encodeArithmeticOp(.Sub, target_init_ast, total_delta);
        return null;
    }

    fn classifyCanonicalWhileCarriedUpdate(
        self: *Encoder,
        yielded_value: mlir.MlirValue,
        after_arg: mlir.MlirValue,
    ) ?CanonicalWhileCarriedUpdate {
        if (mlir.mlirValueEqual(yielded_value, after_arg)) return .identity;
        if (!mlir.oraValueIsAOpResult(yielded_value)) return null;

        const owner = mlir.oraOpResultGetOwner(yielded_value);
        if (self.operationNameEq(owner, "arith.addi")) {
            if (mlir.oraOperationGetNumOperands(owner) != 2) return null;
            const lhs = mlir.oraOperationGetOperand(owner, 0);
            const rhs = mlir.oraOperationGetOperand(owner, 1);
            const lhs_const = self.tryGetConstIntValue(lhs);
            const rhs_const = self.tryGetConstIntValue(rhs);
            if (lhs_const != null and lhs_const.? != 0 and mlir.mlirValueEqual(rhs, after_arg)) {
                const delta = std.math.cast(u64, lhs_const.?) orelse return null;
                return .{ .add_const = delta };
            }
            if (rhs_const != null and rhs_const.? != 0 and mlir.mlirValueEqual(lhs, after_arg)) {
                const delta = std.math.cast(u64, rhs_const.?) orelse return null;
                return .{ .add_const = delta };
            }
            return null;
        }

        if (self.operationNameEq(owner, "arith.subi")) {
            if (mlir.oraOperationGetNumOperands(owner) != 2) return null;
            const lhs = mlir.oraOperationGetOperand(owner, 0);
            const rhs = mlir.oraOperationGetOperand(owner, 1);
            const rhs_const = self.tryGetConstIntValue(rhs);
            if (!mlir.mlirValueEqual(lhs, after_arg) or rhs_const == null or rhs_const.? == 0) return null;
            const delta = std.math.cast(u64, rhs_const.?) orelse return null;
            return .{ .sub_const = delta };
        }

        return null;
    }

    fn tryExtractCanonicalUnsignedScfWhileResult(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(while_op));
        if (num_operands == 0 or result_index >= num_operands) return null;

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(before_block) or mlir.oraBlockIsNull(after_block)) return null;
        if (mlir.oraBlockGetNumArguments(before_block) != num_operands or mlir.oraBlockGetNumArguments(after_block) != num_operands) return null;

        const condition_op = self.findScfConditionOp(while_op) orelse return null;
        if (mlir.oraOperationGetNumOperands(condition_op) != num_operands + 1) return null;

        const condition_value = mlir.oraOperationGetOperand(condition_op, 0);
        if (!mlir.oraValueIsAOpResult(condition_value)) return null;
        const cmp_op = mlir.oraOpResultGetOwner(condition_value);
        if (!self.operationNameEq(cmp_op, "arith.cmpi")) return null;
        const predicate = try self.getCmpPredicate(cmp_op);
        if (predicate != 6 and predicate != 7 and predicate != 8 and predicate != 9) return null; // ult / ule / ugt / uge
        if (mlir.oraOperationGetNumOperands(cmp_op) != 2) return null;

        const cmp_lhs = mlir.oraOperationGetOperand(cmp_op, 0);
        const cmp_rhs = mlir.oraOperationGetOperand(cmp_op, 1);
        var control_index_opt: ?usize = null;
        var bound_value: ?mlir.MlirValue = null;
        var control_predicate: ?u64 = null;
        for (0..num_operands) |idx| {
            const before_arg = mlir.oraBlockGetArgument(before_block, @intCast(idx));
            if (mlir.mlirValueEqual(cmp_lhs, before_arg) and !mlir.mlirValueEqual(cmp_rhs, before_arg)) {
                control_index_opt = idx;
                bound_value = cmp_rhs;
                control_predicate = predicate;
                break;
            }
            if (mlir.mlirValueEqual(cmp_rhs, before_arg) and !mlir.mlirValueEqual(cmp_lhs, before_arg)) {
                control_index_opt = idx;
                bound_value = cmp_lhs;
                control_predicate = switch (predicate) {
                    6 => 8, // bound < control => control > bound
                    7 => 9, // bound <= control => control >= bound
                    8 => 6, // bound > control => control < bound
                    9 => 7, // bound >= control => control <= bound
                    else => null,
                };
                break;
            }
        }
        const control_index = control_index_opt orelse return null;
        const normalized_predicate = control_predicate orelse return null;

        for (0..num_operands) |idx| {
            const false_value = mlir.oraOperationGetOperand(condition_op, @intCast(idx + 1));
            const before_arg = mlir.oraBlockGetArgument(before_block, @intCast(idx));
            if (!mlir.mlirValueEqual(false_value, before_arg)) return null;
        }

        const yield_op = self.findScfYieldOp(after_block) orelse return null;
        if (mlir.oraOperationGetNumOperands(yield_op) != num_operands) return null;

        const control_after_arg = mlir.oraBlockGetArgument(after_block, @intCast(control_index));
        const control_yield = mlir.oraOperationGetOperand(yield_op, @intCast(control_index));
        const control_update = self.classifyCanonicalWhileCarriedUpdate(control_yield, control_after_arg) orelse return null;

        const init_control_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(while_op, @intCast(control_index)), mode);
        const bound_ast = try self.encodeValueWithMode(bound_value.?, mode);

        // For inclusive predicates (ule/uge), convert to exclusive bound.
        // while (i <= bound) is equivalent to while (i < bound + 1).
        // When bound == MAX_UINT, bound + 1 wraps to 0 and distance becomes 0,
        // which encodes as zero iterations. This is sound: the real loop would be
        // non-terminating, so post-loop obligations are unreachable dead code.
        const bound_sort = z3.Z3_get_sort(self.context.ctx, bound_ast);
        const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, bound_sort);
        const step_count = switch (control_update) {
            .add_const => |delta| blk: {
                if (normalized_predicate == 6) {
                    break :blk try self.encodeUnsignedPositiveStepCount(
                        try self.encodeUnsignedPositiveDistance(init_control_ast, bound_ast),
                        delta,
                    );
                }
                if (normalized_predicate == 7) {
                    const exclusive_bound = z3.Z3_mk_bv_add(self.context.ctx, bound_ast, one);
                    break :blk try self.encodeUnsignedPositiveStepCount(
                        try self.encodeUnsignedPositiveDistance(init_control_ast, exclusive_bound),
                        delta,
                    );
                }
                return null;
            },
            .sub_const => |delta| blk: {
                if (normalized_predicate == 8) {
                    break :blk try self.encodeUnsignedPositiveStepCount(
                        try self.encodeUnsignedPositiveDistance(bound_ast, init_control_ast),
                        delta,
                    );
                }
                if (normalized_predicate == 9) {
                    const exclusive_bound = z3.Z3_mk_bv_sub(self.context.ctx, bound_ast, one);
                    break :blk try self.encodeUnsignedPositiveStepCount(
                        try self.encodeUnsignedPositiveDistance(exclusive_bound, init_control_ast),
                        delta,
                    );
                }
                return null;
            },
            .identity => return null,
        };

        const target_init_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(while_op, result_index), mode);
        const target_after_arg = mlir.oraBlockGetArgument(after_block, result_index);
        const target_yield = mlir.oraOperationGetOperand(yield_op, result_index);
        if (self.classifyCanonicalWhileCarriedUpdate(target_yield, target_after_arg)) |target_update| {
            return switch (target_update) {
                .identity => target_init_ast,
                .add_const => |delta| blk: {
                    const target_sort = z3.Z3_get_sort(self.context.ctx, target_init_ast);
                    const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, target_sort);
                    const total_delta = try self.encodeArithmeticOp(.Mul, step_count, delta_ast);
                    break :blk try self.encodeArithmeticOp(.Add, target_init_ast, total_delta);
                },
                .sub_const => |delta| blk: {
                    const target_sort = z3.Z3_get_sort(self.context.ctx, target_init_ast);
                    const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, target_sort);
                    const total_delta = try self.encodeArithmeticOp(.Mul, step_count, delta_ast);
                    break :blk try self.encodeArithmeticOp(.Sub, target_init_ast, total_delta);
                },
            };
        }

        return try self.tryEncodeCanonicalWhileAffineCarriedResult(
            while_op,
            after_block,
            yield_op,
            result_index,
            mode,
            step_count,
        );
    }

    fn tryExtractCanonicalSignedScfWhileResult(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(while_op));
        if (num_operands == 0 or result_index >= num_operands) return null;

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(before_block) or mlir.oraBlockIsNull(after_block)) return null;
        if (mlir.oraBlockGetNumArguments(before_block) != num_operands or mlir.oraBlockGetNumArguments(after_block) != num_operands) return null;

        const condition_op = self.findScfConditionOp(while_op) orelse return null;
        if (mlir.oraOperationGetNumOperands(condition_op) != num_operands + 1) return null;

        const condition_value = mlir.oraOperationGetOperand(condition_op, 0);
        if (!mlir.oraValueIsAOpResult(condition_value)) return null;
        const cmp_op = mlir.oraOpResultGetOwner(condition_value);
        if (!self.operationNameEq(cmp_op, "arith.cmpi")) return null;
        const predicate = try self.getCmpPredicate(cmp_op);
        if (predicate != 2 and predicate != 3 and predicate != 4 and predicate != 5) return null; // slt / sle / sgt / sge
        if (mlir.oraOperationGetNumOperands(cmp_op) != 2) return null;

        const cmp_lhs = mlir.oraOperationGetOperand(cmp_op, 0);
        const cmp_rhs = mlir.oraOperationGetOperand(cmp_op, 1);
        var control_index_opt: ?usize = null;
        var bound_value: ?mlir.MlirValue = null;
        var control_predicate: ?u64 = null;
        for (0..num_operands) |idx| {
            const before_arg = mlir.oraBlockGetArgument(before_block, @intCast(idx));
            if (mlir.mlirValueEqual(cmp_lhs, before_arg) and !mlir.mlirValueEqual(cmp_rhs, before_arg)) {
                control_index_opt = idx;
                bound_value = cmp_rhs;
                control_predicate = predicate;
                break;
            }
            if (mlir.mlirValueEqual(cmp_rhs, before_arg) and !mlir.mlirValueEqual(cmp_lhs, before_arg)) {
                control_index_opt = idx;
                bound_value = cmp_lhs;
                control_predicate = switch (predicate) {
                    2 => 4, // bound < control => control > bound
                    3 => 5, // bound <= control => control >= bound
                    4 => 2, // bound > control => control < bound
                    5 => 3, // bound >= control => control <= bound
                    else => null,
                };
                break;
            }
        }
        const control_index = control_index_opt orelse return null;
        const normalized_predicate = control_predicate orelse return null;

        for (0..num_operands) |idx| {
            const false_value = mlir.oraOperationGetOperand(condition_op, @intCast(idx + 1));
            const before_arg = mlir.oraBlockGetArgument(before_block, @intCast(idx));
            if (!mlir.mlirValueEqual(false_value, before_arg)) return null;
        }

        const yield_op = self.findScfYieldOp(after_block) orelse return null;
        if (mlir.oraOperationGetNumOperands(yield_op) != num_operands) return null;

        const control_after_arg = mlir.oraBlockGetArgument(after_block, @intCast(control_index));
        const control_yield = mlir.oraOperationGetOperand(yield_op, @intCast(control_index));
        const control_update = self.classifyCanonicalWhileCarriedUpdate(control_yield, control_after_arg) orelse return null;

        if (num_operands == 1 and result_index == 0) {
            switch (control_update) {
                .add_const => |delta| if ((predicate == 2 or predicate == 3) and delta == 1) return null,
                .sub_const => |delta| if ((predicate == 4 or predicate == 5) and delta == 1) return null,
                .identity => return null,
            }
        }

        const init_control_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(while_op, @intCast(control_index)), mode);
        const bound_ast = try self.encodeValueWithMode(bound_value.?, mode);

        // For inclusive predicates (sle/sge), convert to exclusive bound.
        // Same soundness argument as unsigned: when bound == SMAX/SMIN,
        // bound+1/bound-1 wraps and distance becomes 0 (zero iterations),
        // which is sound because the real loop would be non-terminating.
        const sort = z3.Z3_get_sort(self.context.ctx, bound_ast);
        const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, sort);
        const step_count = switch (control_update) {
            .add_const => |delta| blk: {
                if (normalized_predicate == 2) {
                    break :blk try self.encodeUnsignedPositiveStepCount(
                        try self.encodeSignedPositiveDistance(init_control_ast, bound_ast),
                        delta,
                    );
                }
                if (normalized_predicate == 3) {
                    const exclusive_bound = z3.Z3_mk_bv_add(self.context.ctx, bound_ast, one);
                    break :blk try self.encodeUnsignedPositiveStepCount(
                        try self.encodeSignedPositiveDistance(init_control_ast, exclusive_bound),
                        delta,
                    );
                }
                return null;
            },
            .sub_const => |delta| blk: {
                if (normalized_predicate == 4) {
                    break :blk try self.encodeUnsignedPositiveStepCount(
                        try self.encodeSignedPositiveDistance(bound_ast, init_control_ast),
                        delta,
                    );
                }
                if (normalized_predicate == 5) {
                    const exclusive_bound = z3.Z3_mk_bv_sub(self.context.ctx, bound_ast, one);
                    break :blk try self.encodeUnsignedPositiveStepCount(
                        try self.encodeSignedPositiveDistance(exclusive_bound, init_control_ast),
                        delta,
                    );
                }
                return null;
            },
            .identity => return null,
        };

        const target_init_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(while_op, result_index), mode);
        const target_after_arg = mlir.oraBlockGetArgument(after_block, result_index);
        const target_yield = mlir.oraOperationGetOperand(yield_op, result_index);
        if (self.classifyCanonicalWhileCarriedUpdate(target_yield, target_after_arg)) |target_update| {
            return switch (target_update) {
                .identity => target_init_ast,
                .add_const => |delta| blk: {
                    const target_sort = z3.Z3_get_sort(self.context.ctx, target_init_ast);
                    const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, target_sort);
                    const total_delta = try self.encodeArithmeticOp(.Mul, step_count, delta_ast);
                    break :blk try self.encodeArithmeticOp(.Add, target_init_ast, total_delta);
                },
                .sub_const => |delta| blk: {
                    const target_sort = z3.Z3_get_sort(self.context.ctx, target_init_ast);
                    const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, target_sort);
                    const total_delta = try self.encodeArithmeticOp(.Mul, step_count, delta_ast);
                    break :blk try self.encodeArithmeticOp(.Sub, target_init_ast, total_delta);
                },
            };
        }

        return try self.tryEncodeCanonicalWhileAffineCarriedResult(
            while_op,
            after_block,
            yield_op,
            result_index,
            mode,
            step_count,
        );
    }

    fn tryExtractCanonicalIncrementScfWhileResult(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        if (result_index != 0) return null;
        if (mlir.oraOperationGetNumOperands(while_op) != 1) return null;

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(before_block) or mlir.oraBlockIsNull(after_block)) return null;
        if (mlir.oraBlockGetNumArguments(before_block) != 1 or mlir.oraBlockGetNumArguments(after_block) != 1) return null;

        const condition_op = self.findScfConditionOp(while_op) orelse return null;
        if (mlir.oraOperationGetNumOperands(condition_op) != 2) return null;

        const before_arg = mlir.oraBlockGetArgument(before_block, 0);
        const condition_value = mlir.oraOperationGetOperand(condition_op, 0);
        if (!mlir.oraValueIsAOpResult(condition_value)) return null;
        const cmp_op = mlir.oraOpResultGetOwner(condition_value);
        if (!self.operationNameEq(cmp_op, "arith.cmpi")) return null;
        const predicate = try self.getCmpPredicate(cmp_op);
        if (predicate != 2 and predicate != 3 and predicate != 6 and predicate != 7) return null; // slt / sle / ult / ule
        if (mlir.oraOperationGetNumOperands(cmp_op) != 2) return null;

        const cmp_lhs = mlir.oraOperationGetOperand(cmp_op, 0);
        const cmp_rhs = mlir.oraOperationGetOperand(cmp_op, 1);
        const bound_value, const normalized_predicate = blk: {
            if (mlir.mlirValueEqual(cmp_lhs, before_arg) and !mlir.mlirValueEqual(cmp_rhs, before_arg)) {
                break :blk .{ cmp_rhs, predicate };
            }
            if (mlir.mlirValueEqual(cmp_rhs, before_arg) and !mlir.mlirValueEqual(cmp_lhs, before_arg)) {
                break :blk .{ cmp_lhs, switch (predicate) {
                    2 => @as(u64, 4),
                    3 => @as(u64, 5),
                    6 => @as(u64, 8),
                    7 => @as(u64, 9),
                    else => return null,
                } };
            }
            return null;
        };

        const false_value = mlir.oraOperationGetOperand(condition_op, 1);
        if (!mlir.mlirValueEqual(false_value, before_arg)) return null;

        const after_arg = mlir.oraBlockGetArgument(after_block, 0);
        const yield_op = self.findScfYieldOp(after_block) orelse return null;
        if (mlir.oraOperationGetNumOperands(yield_op) != 1) return null;
        const yield_value = mlir.oraOperationGetOperand(yield_op, 0);
        const yield_owner = if (mlir.oraValueIsAOpResult(yield_value))
            mlir.oraOpResultGetOwner(yield_value)
        else
            mlir.MlirOperation{ .ptr = null };
        if (mlir.oraOperationIsNull(yield_owner) or !self.operationNameEq(yield_owner, "arith.addi")) return null;
        if (mlir.oraOperationGetNumOperands(yield_owner) != 2) return null;
        const add_lhs = mlir.oraOperationGetOperand(yield_owner, 0);
        const add_rhs = mlir.oraOperationGetOperand(yield_owner, 1);
        const one_from_lhs = self.tryGetConstIntValue(add_lhs);
        const one_from_rhs = self.tryGetConstIntValue(add_rhs);
        const delta_value =
            if (one_from_lhs != null and one_from_lhs.? != 0 and mlir.mlirValueEqual(add_rhs, after_arg))
                add_lhs
            else if (one_from_rhs != null and one_from_rhs.? != 0 and mlir.mlirValueEqual(add_lhs, after_arg))
                add_rhs
            else
                return null;
        const delta_const = self.tryGetConstIntValue(delta_value) orelse return null;
        const delta_u64 = std.math.cast(u64, delta_const) orelse return null;

        const init_value = mlir.oraOperationGetOperand(while_op, 0);
        const init_ast = try self.encodeValueWithMode(init_value, mode);
        const bound_ast = try self.encodeValueWithMode(bound_value, mode);

        // For inclusive predicates, convert to exclusive bound for the closed-form encoders.
        if (normalized_predicate == 7) {
            const bv_sort = z3.Z3_get_sort(self.context.ctx, bound_ast);
            const bv_one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, bv_sort);
            const exclusive_bound = z3.Z3_mk_bv_add(self.context.ctx, bound_ast, bv_one);
            return try self.encodeUnsignedCanonicalWhileIncrementResult(init_ast, exclusive_bound, delta_u64);
        }
        if (normalized_predicate == 6) {
            return try self.encodeUnsignedCanonicalWhileIncrementResult(init_ast, bound_ast, delta_u64);
        }

        if (normalized_predicate == 3) {
            const bv_sort = z3.Z3_get_sort(self.context.ctx, bound_ast);
            const bv_one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, bv_sort);
            const exclusive_bound = z3.Z3_mk_bv_add(self.context.ctx, bound_ast, bv_one);
            if (delta_u64 != 1) {
                return try self.encodeSignedCanonicalWhileIncrementResult(init_ast, exclusive_bound, delta_u64);
            }
            const before_bind_count = try self.bindScfWhileBeforeArgsFromValues(while_op, &[_]z3.Z3_ast{init_ast});
            defer self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            self.invalidateBlockValueCaches(before_block);
            self.invalidateBlockValueCaches(after_block);
            const initial_condition = try self.encodeValueWithMode(condition_value, mode);
            return try self.encodeControlFlow("scf.if", initial_condition, exclusive_bound, init_ast);
        }

        if (delta_u64 != 1) {
            return try self.encodeSignedCanonicalWhileIncrementResult(init_ast, bound_ast, delta_u64);
        }
        const before_bind_count = try self.bindScfWhileBeforeArgsFromValues(while_op, &[_]z3.Z3_ast{init_ast});
        defer self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
        self.invalidateBlockValueCaches(before_block);
        self.invalidateBlockValueCaches(after_block);

        const initial_condition = try self.encodeValueWithMode(condition_value, mode);
        return try self.encodeControlFlow("scf.if", initial_condition, bound_ast, init_ast);
    }

    fn tryExtractCanonicalDecrementScfWhileResult(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        if (result_index != 0) return null;
        if (mlir.oraOperationGetNumOperands(while_op) != 1) return null;

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(before_block) or mlir.oraBlockIsNull(after_block)) return null;
        if (mlir.oraBlockGetNumArguments(before_block) != 1 or mlir.oraBlockGetNumArguments(after_block) != 1) return null;

        const condition_op = self.findScfConditionOp(while_op) orelse return null;
        if (mlir.oraOperationGetNumOperands(condition_op) != 2) return null;

        const before_arg = mlir.oraBlockGetArgument(before_block, 0);
        const condition_value = mlir.oraOperationGetOperand(condition_op, 0);
        if (!mlir.oraValueIsAOpResult(condition_value)) return null;
        const cmp_op = mlir.oraOpResultGetOwner(condition_value);
        if (!self.operationNameEq(cmp_op, "arith.cmpi")) return null;
        const predicate = try self.getCmpPredicate(cmp_op);
        if (predicate != 4 and predicate != 5 and predicate != 8 and predicate != 9) return null; // sgt / sge / ugt / uge
        if (mlir.oraOperationGetNumOperands(cmp_op) != 2) return null;

        const cmp_lhs = mlir.oraOperationGetOperand(cmp_op, 0);
        const cmp_rhs = mlir.oraOperationGetOperand(cmp_op, 1);
        const bound_value, const normalized_predicate = blk: {
            if (mlir.mlirValueEqual(cmp_lhs, before_arg) and !mlir.mlirValueEqual(cmp_rhs, before_arg)) {
                break :blk .{ cmp_rhs, predicate };
            }
            if (mlir.mlirValueEqual(cmp_rhs, before_arg) and !mlir.mlirValueEqual(cmp_lhs, before_arg)) {
                break :blk .{ cmp_lhs, switch (predicate) {
                    4 => @as(u64, 2),
                    5 => @as(u64, 3),
                    8 => @as(u64, 6),
                    9 => @as(u64, 7),
                    else => return null,
                } };
            }
            return null;
        };

        const false_value = mlir.oraOperationGetOperand(condition_op, 1);
        if (!mlir.mlirValueEqual(false_value, before_arg)) return null;

        const after_arg = mlir.oraBlockGetArgument(after_block, 0);
        const yield_op = self.findScfYieldOp(after_block) orelse return null;
        if (mlir.oraOperationGetNumOperands(yield_op) != 1) return null;
        const yield_value = mlir.oraOperationGetOperand(yield_op, 0);
        const yield_owner = if (mlir.oraValueIsAOpResult(yield_value))
            mlir.oraOpResultGetOwner(yield_value)
        else
            mlir.MlirOperation{ .ptr = null };
        if (mlir.oraOperationIsNull(yield_owner) or !self.operationNameEq(yield_owner, "arith.subi")) return null;
        if (mlir.oraOperationGetNumOperands(yield_owner) != 2) return null;
        const sub_lhs = mlir.oraOperationGetOperand(yield_owner, 0);
        const sub_rhs = mlir.oraOperationGetOperand(yield_owner, 1);
        const rhs_const = self.tryGetConstIntValue(sub_rhs);
        if (!mlir.mlirValueEqual(sub_lhs, after_arg) or rhs_const == null or rhs_const.? == 0) return null;
        const delta_u64 = std.math.cast(u64, rhs_const.?) orelse return null;

        const init_value = mlir.oraOperationGetOperand(while_op, 0);
        const init_ast = try self.encodeValueWithMode(init_value, mode);
        const bound_ast = try self.encodeValueWithMode(bound_value, mode);

        // For inclusive predicates, convert to exclusive bound.
        if (normalized_predicate == 9) {
            const bv_sort = z3.Z3_get_sort(self.context.ctx, bound_ast);
            const bv_one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, bv_sort);
            const exclusive_bound = z3.Z3_mk_bv_sub(self.context.ctx, bound_ast, bv_one);
            return try self.encodeUnsignedCanonicalWhileDecrementResult(init_ast, exclusive_bound, delta_u64);
        }
        if (normalized_predicate == 8) {
            return try self.encodeUnsignedCanonicalWhileDecrementResult(init_ast, bound_ast, delta_u64);
        }

        // Swapped-compare forms normalize to slt/sle/ult/ule. Those are not valid
        // decrement closed forms because the control variable moves away from
        // the bound, so we must fail closed instead of routing them through the
        // signed decrement path.
        if (normalized_predicate != 4 and normalized_predicate != 5) return null;

        if (normalized_predicate == 5) {
            const bv_sort = z3.Z3_get_sort(self.context.ctx, bound_ast);
            const bv_one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, bv_sort);
            const exclusive_bound = z3.Z3_mk_bv_sub(self.context.ctx, bound_ast, bv_one);
            if (delta_u64 != 1) {
                return try self.encodeSignedCanonicalWhileDecrementResult(init_ast, exclusive_bound, delta_u64);
            }
            const before_bind_count = try self.bindScfWhileBeforeArgsFromValues(while_op, &[_]z3.Z3_ast{init_ast});
            defer self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            self.invalidateBlockValueCaches(before_block);
            self.invalidateBlockValueCaches(after_block);
            const initial_condition = try self.encodeValueWithMode(condition_value, mode);
            return try self.encodeControlFlow("scf.if", initial_condition, exclusive_bound, init_ast);
        }

        if (delta_u64 != 1) {
            return try self.encodeSignedCanonicalWhileDecrementResult(init_ast, bound_ast, delta_u64);
        }
        const before_bind_count = try self.bindScfWhileBeforeArgsFromValues(while_op, &[_]z3.Z3_ast{init_ast});
        defer self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
        self.invalidateBlockValueCaches(before_block);
        self.invalidateBlockValueCaches(after_block);

        const initial_condition = try self.encodeValueWithMode(condition_value, mode);
        return try self.encodeControlFlow("scf.if", initial_condition, bound_ast, init_ast);
    }

    fn encodeUnsignedCanonicalWhileIncrementResult(
        self: *Encoder,
        init_ast: z3.Z3_ast,
        bound_ast: z3.Z3_ast,
        delta: u64,
    ) EncodeError!z3.Z3_ast {
        const distance = try self.encodeUnsignedPositiveDistance(init_ast, bound_ast);
        const step_count = try self.encodeUnsignedPositiveStepCount(distance, delta);
        const delta_sort = z3.Z3_get_sort(self.context.ctx, init_ast);
        const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, delta_sort);
        const total_delta = try self.encodeArithmeticOp(.Mul, step_count, delta_ast);
        return try self.encodeArithmeticOp(.Add, init_ast, total_delta);
    }

    fn encodeUnsignedCanonicalWhileDecrementResult(
        self: *Encoder,
        init_ast: z3.Z3_ast,
        bound_ast: z3.Z3_ast,
        delta: u64,
    ) EncodeError!z3.Z3_ast {
        const distance = try self.encodeUnsignedPositiveDistance(bound_ast, init_ast);
        const step_count = try self.encodeUnsignedPositiveStepCount(distance, delta);
        const delta_sort = z3.Z3_get_sort(self.context.ctx, init_ast);
        const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, delta_sort);
        const total_delta = try self.encodeArithmeticOp(.Mul, step_count, delta_ast);
        return try self.encodeArithmeticOp(.Sub, init_ast, total_delta);
    }

    fn encodeSignedCanonicalWhileIncrementResult(
        self: *Encoder,
        init_ast: z3.Z3_ast,
        bound_ast: z3.Z3_ast,
        delta: u64,
    ) EncodeError!z3.Z3_ast {
        const distance = try self.encodeSignedPositiveDistance(init_ast, bound_ast);
        const step_count = try self.encodeUnsignedPositiveStepCount(distance, delta);
        const delta_sort = z3.Z3_get_sort(self.context.ctx, init_ast);
        const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, delta_sort);
        const total_delta = try self.encodeArithmeticOp(.Mul, step_count, delta_ast);
        return try self.encodeArithmeticOp(.Add, init_ast, total_delta);
    }

    fn encodeSignedCanonicalWhileDecrementResult(
        self: *Encoder,
        init_ast: z3.Z3_ast,
        bound_ast: z3.Z3_ast,
        delta: u64,
    ) EncodeError!z3.Z3_ast {
        const distance = try self.encodeSignedPositiveDistance(bound_ast, init_ast);
        const step_count = try self.encodeUnsignedPositiveStepCount(distance, delta);
        const delta_sort = z3.Z3_get_sort(self.context.ctx, init_ast);
        const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, delta_sort);
        const total_delta = try self.encodeArithmeticOp(.Mul, step_count, delta_ast);
        return try self.encodeArithmeticOp(.Sub, init_ast, total_delta);
    }

    fn encodeUnsignedPositiveDistance(
        self: *Encoder,
        lower_ast: z3.Z3_ast,
        upper_ast: z3.Z3_ast,
    ) EncodeError!z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, upper_ast);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        const upper_le_lower = z3.Z3_mk_bvule(self.context.ctx, upper_ast, lower_ast);
        const raw_distance = z3.Z3_mk_bv_sub(self.context.ctx, upper_ast, lower_ast);
        return z3.Z3_mk_ite(self.context.ctx, upper_le_lower, zero, raw_distance);
    }

    fn encodeSignedPositiveDistance(
        self: *Encoder,
        lower_ast: z3.Z3_ast,
        upper_ast: z3.Z3_ast,
    ) EncodeError!z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, upper_ast);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        const upper_le_lower = z3.Z3_mk_bvsle(self.context.ctx, upper_ast, lower_ast);
        const raw_distance = z3.Z3_mk_bv_sub(self.context.ctx, upper_ast, lower_ast);
        return z3.Z3_mk_ite(self.context.ctx, upper_le_lower, zero, raw_distance);
    }

    fn encodeUnsignedPositiveStepCount(
        self: *Encoder,
        distance_ast: z3.Z3_ast,
        delta: u64,
    ) EncodeError!z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, distance_ast);
        const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
        if (delta == 1) return distance_ast;

        const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, sort);
        const delta_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, delta, sort);
        const distance_is_zero = z3.Z3_mk_eq(self.context.ctx, distance_ast, zero);
        const adjusted_distance = z3.Z3_mk_bv_sub(self.context.ctx, distance_ast, one);
        const quotient = z3.Z3_mk_bv_udiv(self.context.ctx, adjusted_distance, delta_ast);
        const rounded = z3.Z3_mk_bv_add(self.context.ctx, quotient, one);
        return z3.Z3_mk_ite(self.context.ctx, distance_is_zero, zero, rounded);
    }

    fn isCanonicalIncrementScfWhile(self: *Encoder, while_op: mlir.MlirOperation) bool {
        if (mlir.oraOperationGetNumOperands(while_op) != 1) return false;

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(before_block) or mlir.oraBlockIsNull(after_block)) return false;
        if (mlir.oraBlockGetNumArguments(before_block) != 1 or mlir.oraBlockGetNumArguments(after_block) != 1) return false;

        const condition_op = self.findScfConditionOp(while_op) orelse return false;
        if (mlir.oraOperationGetNumOperands(condition_op) != 2) return false;

        const before_arg = mlir.oraBlockGetArgument(before_block, 0);
        const condition_value = mlir.oraOperationGetOperand(condition_op, 0);
        if (!mlir.oraValueIsAOpResult(condition_value)) return false;
        const cmp_op = mlir.oraOpResultGetOwner(condition_value);
        if (!self.operationNameEq(cmp_op, "arith.cmpi")) return false;
        const predicate = self.getCmpPredicate(cmp_op) catch return false;
        if (predicate != 2 and predicate != 3 and predicate != 6 and predicate != 7) return false; // slt / sle / ult / ule
        if (mlir.oraOperationGetNumOperands(cmp_op) != 2) return false;

        const cmp_lhs = mlir.oraOperationGetOperand(cmp_op, 0);
        const cmp_rhs = mlir.oraOperationGetOperand(cmp_op, 1);
        if (!((mlir.mlirValueEqual(cmp_lhs, before_arg) and !mlir.mlirValueEqual(cmp_rhs, before_arg)) or
            (mlir.mlirValueEqual(cmp_rhs, before_arg) and !mlir.mlirValueEqual(cmp_lhs, before_arg)))) return false;
        if (!mlir.mlirValueEqual(mlir.oraOperationGetOperand(condition_op, 1), before_arg)) return false;

        const after_arg = mlir.oraBlockGetArgument(after_block, 0);
        const yield_op = self.findScfYieldOp(after_block) orelse return false;
        if (mlir.oraOperationGetNumOperands(yield_op) != 1) return false;
        const yield_value = mlir.oraOperationGetOperand(yield_op, 0);
        if (!mlir.oraValueIsAOpResult(yield_value)) return false;
        const yield_owner = mlir.oraOpResultGetOwner(yield_value);
        if (!self.operationNameEq(yield_owner, "arith.addi")) return false;
        if (mlir.oraOperationGetNumOperands(yield_owner) != 2) return false;

        const add_lhs = mlir.oraOperationGetOperand(yield_owner, 0);
        const add_rhs = mlir.oraOperationGetOperand(yield_owner, 1);
        const lhs_const = self.tryGetConstIntValue(add_lhs);
        const rhs_const = self.tryGetConstIntValue(add_rhs);
        return (lhs_const != null and lhs_const.? != 0 and mlir.mlirValueEqual(add_rhs, after_arg)) or
            (rhs_const != null and rhs_const.? != 0 and mlir.mlirValueEqual(add_lhs, after_arg));
    }

    fn isCanonicalDecrementScfWhile(self: *Encoder, while_op: mlir.MlirOperation) bool {
        if (mlir.oraOperationGetNumOperands(while_op) != 1) return false;

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(before_block) or mlir.oraBlockIsNull(after_block)) return false;
        if (mlir.oraBlockGetNumArguments(before_block) != 1 or mlir.oraBlockGetNumArguments(after_block) != 1) return false;

        const condition_op = self.findScfConditionOp(while_op) orelse return false;
        if (mlir.oraOperationGetNumOperands(condition_op) != 2) return false;

        const before_arg = mlir.oraBlockGetArgument(before_block, 0);
        const condition_value = mlir.oraOperationGetOperand(condition_op, 0);
        if (!mlir.oraValueIsAOpResult(condition_value)) return false;
        const cmp_op = mlir.oraOpResultGetOwner(condition_value);
        if (!self.operationNameEq(cmp_op, "arith.cmpi")) return false;
        const predicate = self.getCmpPredicate(cmp_op) catch return false;
        if (predicate != 4 and predicate != 5 and predicate != 8 and predicate != 9) return false; // sgt / sge / ugt / uge
        if (mlir.oraOperationGetNumOperands(cmp_op) != 2) return false;

        const cmp_lhs = mlir.oraOperationGetOperand(cmp_op, 0);
        const cmp_rhs = mlir.oraOperationGetOperand(cmp_op, 1);
        if (!((mlir.mlirValueEqual(cmp_lhs, before_arg) and !mlir.mlirValueEqual(cmp_rhs, before_arg)) or
            (mlir.mlirValueEqual(cmp_rhs, before_arg) and !mlir.mlirValueEqual(cmp_lhs, before_arg)))) return false;
        if (!mlir.mlirValueEqual(mlir.oraOperationGetOperand(condition_op, 1), before_arg)) return false;

        const after_arg = mlir.oraBlockGetArgument(after_block, 0);
        const yield_op = self.findScfYieldOp(after_block) orelse return false;
        if (mlir.oraOperationGetNumOperands(yield_op) != 1) return false;
        const yield_value = mlir.oraOperationGetOperand(yield_op, 0);
        if (!mlir.oraValueIsAOpResult(yield_value)) return false;
        const yield_owner = mlir.oraOpResultGetOwner(yield_value);
        if (!self.operationNameEq(yield_owner, "arith.subi")) return false;
        if (mlir.oraOperationGetNumOperands(yield_owner) != 2) return false;

        const sub_lhs = mlir.oraOperationGetOperand(yield_owner, 0);
        const sub_rhs = mlir.oraOperationGetOperand(yield_owner, 1);
        const rhs_const = self.tryGetConstIntValue(sub_rhs);
        return mlir.mlirValueEqual(sub_lhs, after_arg) and rhs_const != null and rhs_const.? != 0;
    }

    fn allScfWhileResultsEncodeExactly(self: *Encoder, while_op: mlir.MlirOperation, mode: EncodeMode) bool {
        const num_results: u32 = @intCast(mlir.oraOperationGetNumResults(while_op));
        // A zero-result while contributes no value summary. For no-write state
        // summaries, that is already exact on the returning path.
        if (num_results == 0) return true;
        var result_idx: u32 = 0;
        while (result_idx < num_results) : (result_idx += 1) {
            const exact =
                (self.tryExtractZeroIterationScfWhileResult(while_op, result_idx, mode) catch null) orelse
                (self.tryExtractCanonicalUnsignedScfWhileResult(while_op, result_idx, mode) catch null) orelse
                (self.tryExtractCanonicalSignedScfWhileResult(while_op, result_idx, mode) catch null) orelse
                (self.tryExtractCanonicalIncrementScfWhileResult(while_op, result_idx, mode) catch null) orelse
                (self.tryExtractCanonicalDecrementScfWhileResult(while_op, result_idx, mode) catch null) orelse
                (self.tryExtractFiniteScfWhileResult(while_op, result_idx, mode) catch null);
            if (exact == null) return false;
        }
        return true;
    }

    fn findScfYieldOp(self: *Encoder, block: mlir.MlirBlock) ?mlir.MlirOperation {
        _ = self;
        if (mlir.oraBlockIsNull(block)) return null;
        var current = mlir.oraBlockGetFirstOperation(block);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = mlir.oraOperationGetName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0) "" else name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, name, "scf.yield")) return current;
            current = mlir.oraOperationGetNextInBlock(current);
        }
        return null;
    }

    fn tryEncodeFiniteScfWhileStateEffects(self: *Encoder, while_op: mlir.MlirOperation) bool {
        const condition_op = self.findScfConditionOp(while_op) orelse return false;
        var carried = self.getScfWhileInitValues(while_op, .Current) catch return false;
        defer self.allocator.free(carried);
        var carried_sources = self.getScfWhileInitValueOperands(while_op) catch return false;
        defer self.allocator.free(carried_sources);

        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(after_block)) return false;

        var iteration_count: usize = 0;
        while (iteration_count < finite_scf_while_unroll_limit) : (iteration_count += 1) {
            const before_bind_count = self.bindScfWhileBeforeArgsFromValuesAndSources(while_op, carried, carried_sources) catch return false;
            self.invalidateBlockValueCaches(mlir.oraScfWhileOpGetBeforeBlock(while_op));
            self.invalidateBlockValueCaches(mlir.oraScfWhileOpGetAfterBlock(while_op));
            const condition_ast = self.encodeValueWithMode(mlir.oraOperationGetOperand(condition_op, 0), .Current) catch {
                self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                return false;
            };
            if (self.astSimplifiesToBool(condition_ast)) |condition_const| {
                if (!condition_const) {
                    self.copyScfWhileConditionMemrefStatesToResults(while_op, condition_op) catch {
                        self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                        return false;
                    };
                    self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                    return true;
                }
            }
            if ((self.astSimplifiesToBool(condition_ast) orelse return false) != true) {
                self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                return false;
            }

            const after_bind_count = self.bindScfWhileAfterArgsFromCondition(while_op, condition_op, .Current) catch {
                self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                return false;
            };

            var current = mlir.oraBlockGetFirstOperation(after_block);
            while (!mlir.oraOperationIsNull(current)) {
                const next = mlir.oraOperationGetNextInBlock(current);
                const name_ref = mlir.oraOperationGetName(current);
                defer @import("mlir_c_api").freeStringRef(name_ref);
                const op_name = if (name_ref.data == null or name_ref.length == 0)
                    ""
                else
                    name_ref.data[0..name_ref.length];
                if (std.mem.eql(u8, op_name, "scf.yield")) break;
                self.encodeStateEffectsInOperation(current);
                current = next;
            }
            if (self.isDegraded()) {
                self.unbindScfWhileAfterArgs(while_op, after_bind_count);
                self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                return false;
            }

            const yielded = (self.extractScfWhileYieldValues(while_op, .Current) catch {
                self.unbindScfWhileAfterArgs(while_op, after_bind_count);
                self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                return false;
            }) orelse {
                self.unbindScfWhileAfterArgs(while_op, after_bind_count);
                self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                return false;
            };
            const yielded_sources = (self.extractScfWhileYieldMlirValues(while_op) catch {
                self.allocator.free(yielded);
                self.unbindScfWhileAfterArgs(while_op, after_bind_count);
                self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                return false;
            }) orelse {
                self.allocator.free(yielded);
                self.unbindScfWhileAfterArgs(while_op, after_bind_count);
                self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
                return false;
            };

            self.unbindScfWhileAfterArgs(while_op, after_bind_count);
            self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            self.allocator.free(carried);
            self.allocator.free(carried_sources);
            carried = yielded;
            carried_sources = yielded_sources;
        }

        return false;
    }

    fn isStaticallyFalseScfWhile(self: *Encoder, while_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!bool {
        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        if (mlir.oraBlockIsNull(before_block)) return false;
        const bind_count = try self.bindScfWhileBeforeArgs(while_op, mode);
        defer self.unbindScfWhileBeforeArgs(while_op, bind_count);

        var current = mlir.oraBlockGetFirstOperation(before_block);
        while (!mlir.oraOperationIsNull(current)) {
            const next = mlir.oraOperationGetNextInBlock(current);
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "scf.condition")) {
                const num_operands = mlir.oraOperationGetNumOperands(current);
                if (num_operands < 1) return false;

                const condition_value = mlir.oraOperationGetOperand(current, 0);
                const condition_ast = try self.encodeValueWithMode(condition_value, mode);
                return self.astEquivalent(condition_ast, self.encodeBoolConstant(false));
            }

            current = next;
        }

        return false;
    }

    fn tryExtractEquivalentTryStmtResult(
        self: *Encoder,
        try_stmt: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(try_stmt));
        if (num_regions < 2) return null;

        const try_expr = (try self.extractRegionYield(try_stmt, 0, result_index, mode)) orelse return null;
        const catch_expr = (try self.extractRegionYield(try_stmt, 1, result_index, mode)) orelse return null;
        if (!self.astEquivalent(try_expr, catch_expr)) return null;
        return try_expr;
    }

    fn encodeTryStmtResultWithMode(
        self: *Encoder,
        try_stmt: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!z3.Z3_ast {
        const result_value = mlir.oraOperationGetResult(try_stmt, @intCast(result_index));
        const result_sort = try self.encodeMLIRTypeForSymbol(mlir.oraValueGetType(result_value));
        const op_id = @intFromPtr(try_stmt.ptr);

        if (try self.tryStmtAlwaysEntersCatch(try_stmt, mode)) {
            return (try self.extractRegionYield(try_stmt, 1, result_index, mode)) orelse
                try self.soundnessLossUndef(result_sort, "try_stmt_result", op_id, .missing_control_flow_summary, "ora.try_stmt result missing catch-region yield");
        }

        if (!self.tryStmtMayEnterCatch(try_stmt)) {
            return (try self.extractRegionYield(try_stmt, 0, result_index, mode)) orelse
                try self.soundnessLossUndef(result_sort, "try_stmt_result", op_id, .missing_control_flow_summary, "ora.try_stmt result missing try-region yield");
        }

        if (try self.tryExtractTryRegionCatchPredicate(try_stmt, mode)) |catch_pred| {
            if (try self.extractRegionYieldValue(try_stmt, 0, result_index)) |yield_value| {
                if (try self.trySummarizeTryValue(yield_value, mode)) |summary| {
                    if (try self.extractRegionYield(try_stmt, 1, result_index, mode)) |catch_expr| {
                        return try self.encodeControlFlow("scf.if", catch_pred, catch_expr, summary.ok_expr);
                    }
                }
            }
        }

        if (try self.tryExtractDirectErrorUnwrapTryStmtResult(try_stmt, result_index, mode)) |encoded| {
            return encoded;
        }

        return (try self.tryExtractEquivalentTryStmtResult(try_stmt, result_index, mode)) orelse
            try self.soundnessLossUndef(result_sort, "try_stmt_result", op_id, .missing_control_flow_summary, "ora.try_stmt result requires exact catch summary");
    }

    const DirectTryUnwrapInfo = struct {
        is_err: z3.Z3_ast,
        ok_expr: z3.Z3_ast,
    };

    fn trySummarizeTryValue(
        self: *Encoder,
        value: mlir.MlirValue,
        mode: EncodeMode,
    ) EncodeError!?DirectTryUnwrapInfo {
        if (!mlir.oraValueIsAOpResult(value)) {
            return .{
                .is_err = self.encodeBoolConstant(false),
                .ok_expr = try self.encodeValueWithMode(value, mode),
            };
        }

        const owner = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(owner)) return null;

        if (self.operationNameEq(owner, "ora.error.unwrap")) {
            const unwrap_operand = mlir.oraOperationGetOperand(owner, 0);
            const operand_type = mlir.oraValueGetType(unwrap_operand);
            const success_type = mlir.oraErrorUnionTypeGetSuccessType(operand_type);
            if (mlir.oraTypeIsNull(success_type)) return null;

            const operand_expr = try self.encodeValueWithMode(unwrap_operand, mode);
            const eu = try self.getErrorUnionSort(operand_type, success_type);
            const is_err = try self.errorUnionIsErr(eu, operand_expr);
            const ok_expr = z3.Z3_mk_app(self.context.ctx, eu.proj_ok, 1, &[_]z3.Z3_ast{operand_expr});
            return .{ .is_err = is_err, .ok_expr = ok_expr };
        }

        if (self.operationNameEq(owner, "scf.if")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            if (mlir.oraOperationGetNumOperands(owner) < 1) return null;

            const condition_value = mlir.oraOperationGetOperand(owner, 0);
            const condition = try self.encodeValueWithMode(condition_value, mode);
            const then_value = try self.extractRegionYieldValue(owner, 0, result_index) orelse return null;
            const else_value = try self.extractRegionYieldValue(owner, 1, result_index) orelse return null;
            const then_summary = (try self.trySummarizeTryValue(then_value, mode)) orelse return null;
            const else_summary = (try self.trySummarizeTryValue(else_value, mode)) orelse return null;

            const catch_pred = self.encodeOr(&.{
                self.encodeAnd(&.{ condition, then_summary.is_err }),
                self.encodeAnd(&.{ self.encodeNot(condition), else_summary.is_err }),
            });
            const ok_expr = self.encodeIte(condition, then_summary.ok_expr, else_summary.ok_expr);
            return .{ .is_err = catch_pred, .ok_expr = ok_expr };
        }

        if (self.operationNameEq(owner, "scf.execute_region")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            const yielded_value = (try self.extractRegionYieldValue(owner, 0, result_index)) orelse return null;
            return (try self.trySummarizeTryValue(yielded_value, mode)) orelse null;
        }

        if (self.operationNameEq(owner, "scf.for")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            const exact =
                (try self.tryExtractFiniteScfForResult(owner, result_index, mode)) orelse
                (try self.tryExtractCanonicalIncrementScfForResult(owner, result_index, mode)) orelse
                (try self.tryExtractCanonicalScfForDerivedResult(owner, result_index, mode));
            if (exact) |ok_expr| {
                return .{ .is_err = self.encodeBoolConstant(false), .ok_expr = ok_expr };
            }
        }

        if (self.operationNameEq(owner, "scf.while")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            const exact =
                (try self.tryExtractZeroIterationScfWhileResult(owner, result_index, mode)) orelse
                (try self.tryExtractCanonicalUnsignedScfWhileResult(owner, result_index, mode)) orelse
                (try self.tryExtractCanonicalSignedScfWhileResult(owner, result_index, mode)) orelse
                (try self.tryExtractCanonicalIncrementScfWhileResult(owner, result_index, mode)) orelse
                (try self.tryExtractCanonicalDecrementScfWhileResult(owner, result_index, mode)) orelse
                (try self.tryExtractFiniteScfWhileResult(owner, result_index, mode));
            if (exact) |ok_expr| {
                return .{ .is_err = self.encodeBoolConstant(false), .ok_expr = ok_expr };
            }
        }

        if (self.operationNameEq(owner, "ora.try_stmt")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            if (try self.tryExtractTryRegionCatchPredicate(owner, mode)) |catch_pred| {
                const try_value = (try self.extractRegionYieldValue(owner, 0, result_index)) orelse return null;
                const try_summary = (try self.trySummarizeTryValue(try_value, mode)) orelse return null;
                const effective_catch_pred = self.encodeOr(&.{ catch_pred, try_summary.is_err });

                if (try self.extractRegionYieldValue(owner, 1, result_index)) |catch_value| {
                    const catch_summary = (try self.trySummarizeTryValue(catch_value, mode)) orelse return null;
                    return .{
                        .is_err = self.encodeAnd(&.{ effective_catch_pred, catch_summary.is_err }),
                        .ok_expr = self.encodeIte(effective_catch_pred, catch_summary.ok_expr, try_summary.ok_expr),
                    };
                }

                const catch_region = mlir.oraOperationGetRegion(owner, 1);
                if (self.regionMayEnterCatch(catch_region)) {
                    return .{
                        .is_err = effective_catch_pred,
                        .ok_expr = try_summary.ok_expr,
                    };
                }
            }

            const catch_region = mlir.oraOperationGetRegion(owner, 1);
            if (!self.regionMayEnterCatch(catch_region)) {
                return .{
                    .is_err = self.encodeBoolConstant(false),
                    .ok_expr = try self.encodeValueWithMode(value, mode),
                };
            }
        }

        if (self.operationNameEq(owner, "ora.switch_expr") or self.operationNameEq(owner, "ora.switch")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            if (mlir.oraOperationGetNumOperands(owner) < 1) return null;

            const scrutinee_value = mlir.oraOperationGetOperand(owner, 0);
            const scrutinee = try self.encodeValueWithMode(scrutinee_value, mode);
            const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(owner));
            var metadata = try self.getSwitchCaseMetadata(owner, num_regions);
            defer metadata.deinit(self.allocator);

            var branch_ok_exprs = try self.allocator.alloc(z3.Z3_ast, num_regions);
            defer self.allocator.free(branch_ok_exprs);
            var branch_err_preds = try self.allocator.alloc(z3.Z3_ast, num_regions);
            defer self.allocator.free(branch_err_preds);
            var branch_predicates = try self.allocator.alloc(z3.Z3_ast, num_regions);
            defer self.allocator.free(branch_predicates);

            var default_summary: ?DirectTryUnwrapInfo = null;
            if (metadata.default_case_index) |default_case_index| {
                if (default_case_index >= 0) {
                    const default_value = (try self.extractRegionYieldValue(owner, @intCast(default_case_index), result_index)) orelse return null;
                    default_summary = (try self.trySummarizeTryValue(default_value, mode)) orelse return null;
                }
            }

            var remaining = self.encodeBoolConstant(true);
            var region_index = num_regions;
            while (region_index > 0) {
                region_index -= 1;

                const branch_summary = blk: {
                    if (try self.extractRegionYieldValue(owner, @intCast(region_index), result_index)) |branch_value| {
                        if (try self.trySummarizeTryValue(branch_value, mode)) |summary| break :blk summary;
                    }
                    if (default_summary) |summary| break :blk summary;
                    return null;
                };

                const raw_predicate = try self.buildOraSwitchCasePredicate(
                    scrutinee,
                    metadata.case_kinds,
                    metadata.case_values,
                    metadata.range_starts,
                    metadata.range_ends,
                    region_index,
                );
                const effective_predicate = if (metadata.default_case_index != null and metadata.default_case_index.? == @as(i64, @intCast(region_index)))
                    remaining
                else
                    self.encodeAnd(&.{ remaining, raw_predicate });

                branch_ok_exprs[region_index] = branch_summary.ok_expr;
                branch_err_preds[region_index] = branch_summary.is_err;
                branch_predicates[region_index] = effective_predicate;

                if (metadata.default_case_index == null or metadata.default_case_index.? != @as(i64, @intCast(region_index))) {
                    remaining = self.encodeAnd(&.{ remaining, self.encodeNot(raw_predicate) });
                }
            }

            var catch_pred = self.encodeBoolConstant(false);
            var merged_ok_expr = blk: {
                if (default_summary) |summary| break :blk summary.ok_expr;
                if (metadata.default_case_index == null and self.switchCasesCoverI1Domain(scrutinee_value, metadata)) {
                    var idx: usize = 0;
                    while (idx < num_regions) : (idx += 1) {
                        if (!self.astEquivalent(branch_predicates[idx], self.encodeBoolConstant(false))) {
                            break :blk branch_ok_exprs[idx];
                        }
                    }
                }
                return null;
            };

            region_index = num_regions;
            while (region_index > 0) {
                region_index -= 1;
                catch_pred = self.encodeOr(&.{ catch_pred, self.encodeAnd(&.{ branch_predicates[region_index], branch_err_preds[region_index] }) });
                merged_ok_expr = self.encodeIte(branch_predicates[region_index], branch_ok_exprs[region_index], merged_ok_expr);
            }

            return .{ .is_err = catch_pred, .ok_expr = merged_ok_expr };
        }

        return .{
            .is_err = self.encodeBoolConstant(false),
            .ok_expr = try self.encodeValueWithMode(value, mode),
        };
    }

    fn tryExtractCatchPredicateFromBlock(
        self: *Encoder,
        block: mlir.MlirBlock,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        if (mlir.oraBlockIsNull(block)) return continuation;
        return try self.tryExtractCatchPredicateFromSequence(
            mlir.oraBlockGetFirstOperation(block),
            mode,
            continuation,
        );
    }

    fn tryExtractCatchPredicateFromSequence(
        self: *Encoder,
        start_op: mlir.MlirOperation,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        if (mlir.oraOperationIsNull(start_op)) return continuation;

        const name_ref = self.getOperationName(start_op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        const next = mlir.oraOperationGetNextInBlock(start_op);

        if (std.mem.eql(u8, name, "ora.yield") or std.mem.eql(u8, name, "scf.yield")) {
            return continuation;
        }

        if (std.mem.eql(u8, name, "ora.return") or std.mem.eql(u8, name, "func.return")) {
            return self.encodeBoolConstant(false);
        }

        if (std.mem.eql(u8, name, "ora.error.unwrap")) {
            if (mlir.oraOperationGetNumOperands(start_op) < 1) return null;
            const operand = mlir.oraOperationGetOperand(start_op, 0);
            const operand_type = mlir.oraValueGetType(operand);
            const success_type = mlir.oraErrorUnionTypeGetSuccessType(operand_type);
            if (mlir.oraTypeIsNull(success_type)) return null;

            const operand_expr = try self.encodeValueWithMode(operand, mode);
            const eu = try self.getErrorUnionSort(operand_type, success_type);
            const is_err = try self.errorUnionIsErr(eu, operand_expr);
            const rest = (try self.tryExtractCatchPredicateFromSequence(next, mode, continuation)) orelse return null;
            return self.encodeOr(&.{ is_err, self.encodeAnd(&.{ self.encodeNot(is_err), rest }) });
        }

        if (std.mem.eql(u8, name, "scf.if")) {
            if (mlir.oraOperationGetNumOperands(start_op) < 1) return null;
            const condition = try self.encodeValueWithMode(mlir.oraOperationGetOperand(start_op, 0), mode);
            const rest = (try self.tryExtractCatchPredicateFromSequence(next, mode, continuation)) orelse return null;
            const then_pred = (try self.tryExtractCatchPredicateFromBlock(mlir.oraScfIfOpGetThenBlock(start_op), mode, rest)) orelse return null;
            const else_pred = (try self.tryExtractCatchPredicateFromBlock(mlir.oraScfIfOpGetElseBlock(start_op), mode, rest)) orelse return null;
            return self.encodeOr(&.{
                self.encodeAnd(&.{ condition, then_pred }),
                self.encodeAnd(&.{ self.encodeNot(condition), else_pred }),
            });
        }

        if (std.mem.eql(u8, name, "ora.conditional_return")) {
            if (mlir.oraOperationGetNumOperands(start_op) < 1) return null;
            const condition = try self.encodeValueWithMode(mlir.oraOperationGetOperand(start_op, 0), mode);
            const rest = (try self.tryExtractCatchPredicateFromSequence(next, mode, continuation)) orelse return null;
            const then_pred = (try self.tryExtractCatchPredicateFromBlock(mlir.oraConditionalReturnOpGetThenBlock(start_op), mode, rest)) orelse return null;
            const else_pred = (try self.tryExtractCatchPredicateFromBlock(mlir.oraConditionalReturnOpGetElseBlock(start_op), mode, rest)) orelse return null;
            return self.encodeOr(&.{
                self.encodeAnd(&.{ condition, then_pred }),
                self.encodeAnd(&.{ self.encodeNot(condition), else_pred }),
            });
        }

        if (std.mem.eql(u8, name, "ora.switch")) {
            if (mlir.oraOperationGetNumOperands(start_op) < 1) return null;
            const scrutinee = try self.encodeValueWithMode(mlir.oraOperationGetOperand(start_op, 0), mode);
            const rest = (try self.tryExtractCatchPredicateFromSequence(next, mode, continuation)) orelse return null;
            const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(start_op));
            if (num_regions == 0) return rest;

            var metadata = try self.getSwitchCaseMetadata(start_op, num_regions);
            defer metadata.deinit(self.allocator);

            var remaining = self.encodeBoolConstant(true);
            var combined = self.encodeBoolConstant(false);
            for (0..num_regions) |region_index| {
                const raw_predicate = try self.buildOraSwitchCasePredicate(
                    scrutinee,
                    metadata.case_kinds,
                    metadata.case_values,
                    metadata.range_starts,
                    metadata.range_ends,
                    region_index,
                );
                const branch_condition = if (metadata.default_case_index != null and metadata.default_case_index.? == @as(i64, @intCast(region_index)))
                    remaining
                else
                    self.encodeAnd(&.{ remaining, raw_predicate });
                const region = mlir.oraOperationGetRegion(start_op, @intCast(region_index));
                const branch_pred = (try self.tryExtractCatchPredicateFromBlock(mlir.oraRegionGetFirstBlock(region), mode, rest)) orelse return null;
                combined = self.encodeOr(&.{ combined, self.encodeAnd(&.{ branch_condition, branch_pred }) });
                if (metadata.default_case_index == null or metadata.default_case_index.? != @as(i64, @intCast(region_index))) {
                    remaining = self.encodeAnd(&.{ remaining, self.encodeNot(raw_predicate) });
                }
            }
            return combined;
        }

        if (std.mem.eql(u8, name, "ora.switch_expr")) {
            if (mlir.oraOperationGetNumOperands(start_op) < 1) return null;
            if (mlir.oraOperationGetNumResults(start_op) < 1) return null;

            const scrutinee_value = mlir.oraOperationGetOperand(start_op, 0);
            const scrutinee = try self.encodeValueWithMode(scrutinee_value, mode);
            const rest = (try self.tryExtractCatchPredicateFromSequence(next, mode, continuation)) orelse return null;
            const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(start_op));
            if (num_regions == 0) return rest;

            var metadata = try self.getSwitchCaseMetadata(start_op, num_regions);
            defer metadata.deinit(self.allocator);

            var remaining = self.encodeBoolConstant(true);
            var combined = self.encodeBoolConstant(false);
            for (0..num_regions) |region_index| {
                const raw_predicate = try self.buildOraSwitchCasePredicate(
                    scrutinee,
                    metadata.case_kinds,
                    metadata.case_values,
                    metadata.range_starts,
                    metadata.range_ends,
                    region_index,
                );
                const branch_condition = if (metadata.default_case_index != null and metadata.default_case_index.? == @as(i64, @intCast(region_index)))
                    remaining
                else
                    self.encodeAnd(&.{ remaining, raw_predicate });

                const branch_value = (try self.extractRegionYieldValue(start_op, @intCast(region_index), 0)) orelse return null;
                const branch_summary = (try self.trySummarizeTryValue(branch_value, mode)) orelse return null;
                const branch_pred = self.encodeOr(&.{
                    branch_summary.is_err,
                    self.encodeAnd(&.{ self.encodeNot(branch_summary.is_err), rest }),
                });
                combined = self.encodeOr(&.{ combined, self.encodeAnd(&.{ branch_condition, branch_pred }) });

                if (metadata.default_case_index == null or metadata.default_case_index.? != @as(i64, @intCast(region_index))) {
                    remaining = self.encodeAnd(&.{ remaining, self.encodeNot(raw_predicate) });
                }
            }
            return combined;
        }

        if (std.mem.eql(u8, name, "scf.execute_region")) {
            const rest = (try self.tryExtractCatchPredicateFromSequence(next, mode, continuation)) orelse return null;
            const region = mlir.oraOperationGetRegion(start_op, 0);
            if (mlir.oraRegionIsNull(region)) return null;
            const block = mlir.oraRegionGetFirstBlock(region);
            return try self.tryExtractCatchPredicateFromBlock(block, mode, rest);
        }

        if (std.mem.eql(u8, name, "ora.sstore") or
            std.mem.eql(u8, name, "ora.map_store") or
            std.mem.eql(u8, name, "ora.tstore") or
            std.mem.eql(u8, name, "ora.create") or
            std.mem.eql(u8, name, "ora.destroy") or
            std.mem.eql(u8, name, "ora.move") or
            std.mem.eql(u8, name, "memref.store"))
        {
            return try self.tryExtractCatchPredicateFromSequence(next, mode, continuation);
        }

        if (std.mem.eql(u8, name, "scf.for")) {
            if (try self.tryExtractFiniteScfForCatchPredicate(start_op, mode, continuation)) |pred| {
                return pred;
            }
            if (try self.tryExtractSingleIterationScfForCatchPredicate(start_op, mode, continuation)) |pred| {
                return pred;
            }
            if (try self.tryExtractFixedIterationScfForCatchPredicate(start_op, mode, continuation)) |pred| {
                return pred;
            }
            if (try self.tryExtractLoopInvariantScfForCatchPredicate(start_op, mode, continuation)) |pred| {
                return pred;
            }
            return null;
        }

        if (std.mem.eql(u8, name, "scf.while")) {
            if (try self.tryExtractFiniteScfWhileCatchPredicate(start_op, mode, continuation)) |pred| {
                return pred;
            }
            if (try self.tryExtractCountedIterationScfWhileCatchPredicate(start_op, mode, continuation)) |pred| {
                return pred;
            }
            if (try self.tryExtractSingleIterationScfWhileCatchPredicate(start_op, mode, continuation)) |pred| {
                return pred;
            }
            if (try self.tryExtractSymbolicSingleEntryScfWhileCatchPredicate(start_op, mode, continuation)) |pred| {
                return pred;
            }
            return null;
        }

        if (std.mem.eql(u8, name, "ora.try_stmt")) {
            const rest = (try self.tryExtractCatchPredicateFromSequence(next, mode, continuation)) orelse return null;
            const catch_region = mlir.oraOperationGetRegion(start_op, 1);
            if (!self.regionMayEnterCatch(catch_region)) {
                return rest;
            }
            const catch_block = mlir.oraRegionGetFirstBlock(catch_region);
            const catch_pred = (try self.tryExtractCatchPredicateFromBlock(catch_block, mode, rest)) orelse return null;
            if (try self.tryStmtAlwaysEntersCatch(start_op, mode)) {
                return catch_pred;
            }
            if (!self.tryStmtMayEnterCatch(start_op)) {
                return rest;
            }
            if (try self.tryExtractTryRegionCatchPredicate(start_op, mode)) |try_catch_pred| {
                return self.encodeOr(&.{
                    self.encodeAnd(&.{ try_catch_pred, catch_pred }),
                    self.encodeAnd(&.{ self.encodeNot(try_catch_pred), rest }),
                });
            }
            return null;
        }

        return try self.tryExtractCatchPredicateFromSequence(next, mode, continuation);
    }

    fn tryExtractFiniteScfForCatchPredicate(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const loop_ctx = self.getFiniteScfForContext(for_op) orelse return null;
        const carried = try self.getScfForInitCarriedValues(for_op, mode);
        defer self.allocator.free(carried);
        return try self.extractFiniteScfForCatchPredicate(loop_ctx, 0, carried, mode, continuation);
    }

    fn extractFiniteScfForCatchPredicate(
        self: *Encoder,
        loop_ctx: FiniteScfForContext,
        iter_index: usize,
        carried: []const z3.Z3_ast,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        if (iter_index >= loop_ctx.trip_count) return continuation;

        const iv_value = loop_ctx.lower_bound + iter_index * loop_ctx.step;
        try self.bindFiniteScfForLoopArgs(loop_ctx, iv_value, carried);
        self.invalidateBlockValueCaches(loop_ctx.body);
        const yielded = (try self.extractScfForYieldValues(loop_ctx, mode)) orelse {
            self.unbindFiniteScfForLoopArgs(loop_ctx);
            return null;
        };
        self.unbindFiniteScfForLoopArgs(loop_ctx);
        defer self.allocator.free(yielded);

        const rest = (try self.extractFiniteScfForCatchPredicate(loop_ctx, iter_index + 1, yielded, mode, continuation)) orelse return null;

        try self.bindFiniteScfForLoopArgs(loop_ctx, iv_value, carried);
        defer self.unbindFiniteScfForLoopArgs(loop_ctx);
        self.invalidateBlockValueCaches(loop_ctx.body);
        return try self.tryExtractCatchPredicateFromBlock(loop_ctx.body, mode, rest);
    }

    fn tryExtractLoopInvariantScfForCatchPredicate(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(for_op));
        if (num_operands != 3) return null;

        const body = mlir.oraScfForOpGetBodyBlock(for_op);
        if (mlir.oraBlockIsNull(body)) return null;

        const body_arg_count: usize = @intCast(mlir.oraBlockGetNumArguments(body));
        if (body_arg_count != 1) return null;

        const iv = mlir.oraBlockGetArgument(body, 0);
        const lb_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, 0), mode);
        const ub_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, 1), mode);
        const iv_sort = z3.Z3_get_sort(self.context.ctx, lb_ast);

        const iv_name = try std.fmt.allocPrint(self.allocator, "scf_for_catch_iv_{d}", .{@intFromPtr(for_op.ptr)});
        defer self.allocator.free(iv_name);
        const iv_symbol = z3.Z3_mk_string_symbol(self.context.ctx, iv_name.ptr);
        const iv_ast = z3.Z3_mk_const(self.context.ctx, iv_symbol, iv_sort);

        try self.bindValueWithComputedStorageModel(iv, iv_ast);
        defer self.unbindValue(iv);
        self.invalidateBlockValueCaches(body);

        const body_pred = (try self.tryExtractCatchPredicateFromBlock(body, mode, self.encodeBoolConstant(false))) orelse return null;
        const body_pred_text = std.mem.span(z3.Z3_ast_to_string(self.context.ctx, body_pred));
        if (std.mem.indexOf(u8, body_pred_text, iv_name) != null) return null;

        const unsigned_cmp = mlir_helpers.getScfForUnsignedCmp(for_op) catch {
            self.noteSoundnessLossAtOp(.missing_control_flow_summary, for_op, "scf.for missing unsignedCmp metadata");
            return error.UnsupportedOperation;
        };

        const enters_loop = if (unsigned_cmp)
            z3.Z3_mk_bvult(self.context.ctx, lb_ast, ub_ast)
        else
            z3.Z3_mk_bvslt(self.context.ctx, lb_ast, ub_ast);
        const catches_in_loop = self.encodeAnd(&.{ enters_loop, body_pred });
        return self.encodeOr(&.{
            catches_in_loop,
            self.encodeAnd(&.{ self.encodeNot(catches_in_loop), continuation }),
        });
    }

    fn tryCollectEqCatchTargetsFromIfChain(
        self: *Encoder,
        if_op: mlir.MlirOperation,
        iv: mlir.MlirValue,
        mode: EncodeMode,
        targets: *std.ArrayListUnmanaged(mlir.MlirValue),
        branch_preds: *std.ArrayListUnmanaged(z3.Z3_ast),
    ) EncodeError!bool {
        if (mlir.oraOperationIsNull(if_op)) return false;
        if (!self.operationNameEq(if_op, "scf.if")) return false;
        if (mlir.oraOperationGetNumOperands(if_op) < 1) return false;

        const cond_value = mlir.oraOperationGetOperand(if_op, 0);
        if (!mlir.oraValueIsAOpResult(cond_value)) return false;
        const cmp_op = mlir.oraOpResultGetOwner(cond_value);
        if (mlir.oraOperationIsNull(cmp_op) or !self.operationNameEq(cmp_op, "arith.cmpi")) return false;
        const predicate = try self.getCmpPredicate(cmp_op);
        if (predicate != 0) return false;
        if (mlir.oraOperationGetNumOperands(cmp_op) < 2) return false;

        const lhs = mlir.oraOperationGetOperand(cmp_op, 0);
        const rhs = mlir.oraOperationGetOperand(cmp_op, 1);
        const target = if (lhs.ptr == iv.ptr)
            rhs
        else if (rhs.ptr == iv.ptr)
            lhs
        else
            return false;

        const false_pred = self.encodeBoolConstant(false);
        const then_pred = (try self.tryExtractCatchPredicateFromBlock(mlir.oraScfIfOpGetThenBlock(if_op), mode, false_pred)) orelse return false;
        try targets.append(self.allocator, target);
        try branch_preds.append(self.allocator, then_pred);

        const else_block = mlir.oraScfIfOpGetElseBlock(if_op);
        var current = mlir.oraBlockGetFirstOperation(else_block);
        var nested_if: ?mlir.MlirOperation = null;
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "scf.yield")) {
                current = mlir.oraOperationGetNextInBlock(current);
                continue;
            }
            if (std.mem.eql(u8, name, "arith.cmpi")) {
                current = mlir.oraOperationGetNextInBlock(current);
                continue;
            }
            if (std.mem.eql(u8, name, "scf.if") and nested_if == null) {
                nested_if = current;
                current = mlir.oraOperationGetNextInBlock(current);
                continue;
            }
            return false;
        }

        if (nested_if) |next_if| {
            return try self.tryCollectEqCatchTargetsFromIfChain(next_if, iv, mode, targets, branch_preds);
        }

        const else_pred = (try self.tryExtractCatchPredicateFromBlock(else_block, mode, false_pred)) orelse return false;
        return self.astEquivalent(else_pred, false_pred);
    }

    fn tryExtractFixedIterationScfForCatchPredicate(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(for_op));
        if (num_operands != 3) return null;

        const lb_const = self.tryGetConstIntValue(mlir.oraOperationGetOperand(for_op, 0)) orelse return null;
        const step_const = self.tryGetConstIntValue(mlir.oraOperationGetOperand(for_op, 2)) orelse return null;
        if (lb_const != 0 or step_const != 1) return null;

        const body = mlir.oraScfForOpGetBodyBlock(for_op);
        if (mlir.oraBlockIsNull(body)) return null;
        const body_arg_count: usize = @intCast(mlir.oraBlockGetNumArguments(body));
        if (body_arg_count != 1) return null;
        const iv = mlir.oraBlockGetArgument(body, 0);

        var if_op: ?mlir.MlirOperation = null;
        var current = mlir.oraBlockGetFirstOperation(body);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "scf.if")) {
                if (if_op != null) return null;
                if_op = current;
                current = mlir.oraOperationGetNextInBlock(current);
                continue;
            }

            if (std.mem.eql(u8, name, "scf.yield")) break;
            current = mlir.oraOperationGetNextInBlock(current);
        }

        const branch_op = if_op orelse return null;
        var targets = std.ArrayListUnmanaged(mlir.MlirValue).empty;
        defer targets.deinit(self.allocator);
        var branch_preds = std.ArrayListUnmanaged(z3.Z3_ast).empty;
        defer branch_preds.deinit(self.allocator);
        if (!(try self.tryCollectEqCatchTargetsFromIfChain(branch_op, iv, mode, &targets, &branch_preds))) return null;
        if (targets.items.len == 0) return null;

        const ub_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, 1), mode);
        var catch_cases = std.ArrayListUnmanaged(z3.Z3_ast).empty;
        defer catch_cases.deinit(self.allocator);
        var miss_cases = std.ArrayListUnmanaged(z3.Z3_ast).empty;
        defer miss_cases.deinit(self.allocator);
        for (targets.items, branch_preds.items) |target, pred| {
            const target_ast = try self.encodeValueWithMode(target, mode);
            const unsigned_cmp = mlir_helpers.getScfForUnsignedCmp(for_op) catch {
                self.noteSoundnessLossAtOp(.missing_control_flow_summary, for_op, "scf.for missing unsignedCmp metadata");
                return error.UnsupportedOperation;
            };
            const reaches_target = if (unsigned_cmp)
                z3.Z3_mk_bvugt(self.context.ctx, ub_ast, target_ast)
            else
                z3.Z3_mk_bvsgt(self.context.ctx, ub_ast, target_ast);
            try catch_cases.append(self.allocator, self.encodeAnd(&.{ reaches_target, pred }));
            try miss_cases.append(self.allocator, self.encodeNot(reaches_target));
        }
        const catches_any = self.encodeOr(catch_cases.items);
        const misses_all = self.encodeAnd(miss_cases.items);

        return self.encodeOr(&.{
            catches_any,
            self.encodeAnd(&.{ misses_all, continuation }),
        });
    }

    fn tryExtractFiniteScfWhileCatchPredicate(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const carried = try self.getScfWhileInitValues(while_op, mode);
        defer self.allocator.free(carried);
        return try self.extractFiniteScfWhileCatchPredicate(while_op, carried, mode, continuation, 0);
    }

    fn extractFiniteScfWhileCatchPredicate(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        carried: []const z3.Z3_ast,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
        depth: usize,
    ) EncodeError!?z3.Z3_ast {
        if (depth >= finite_scf_while_unroll_limit) return null;

        const condition_op = self.findScfConditionOp(while_op) orelse return null;

        const before_bind_count = try self.bindScfWhileBeforeArgsFromValues(while_op, carried);
        self.invalidateBlockValueCaches(mlir.oraScfWhileOpGetBeforeBlock(while_op));
        self.invalidateBlockValueCaches(mlir.oraScfWhileOpGetAfterBlock(while_op));
        const condition_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(condition_op, 0), mode);
        const condition_const = self.astSimplifiesToBool(condition_ast) orelse {
            self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            return null;
        };
        if (!condition_const) {
            self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            return continuation;
        }

        const after_bind_count = try self.bindScfWhileAfterArgsFromCondition(while_op, condition_op, mode);
        const yielded = (try self.extractScfWhileYieldValues(while_op, mode)) orelse {
            self.unbindScfWhileAfterArgs(while_op, after_bind_count);
            self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            return null;
        };
        self.unbindScfWhileAfterArgs(while_op, after_bind_count);
        self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
        defer self.allocator.free(yielded);

        const rest = (try self.extractFiniteScfWhileCatchPredicate(while_op, yielded, mode, continuation, depth + 1)) orelse return null;

        const replay_before_bind_count = try self.bindScfWhileBeforeArgsFromValues(while_op, carried);
        defer self.unbindScfWhileBeforeArgs(while_op, replay_before_bind_count);
        self.invalidateBlockValueCaches(mlir.oraScfWhileOpGetBeforeBlock(while_op));
        self.invalidateBlockValueCaches(mlir.oraScfWhileOpGetAfterBlock(while_op));
        const replay_after_bind_count = try self.bindScfWhileAfterArgsFromCondition(while_op, condition_op, mode);
        defer self.unbindScfWhileAfterArgs(while_op, replay_after_bind_count);
        return try self.tryExtractCatchPredicateFromBlock(mlir.oraScfWhileOpGetAfterBlock(while_op), mode, rest);
    }

    fn tryExtractSingleIterationScfForCatchPredicate(
        self: *Encoder,
        for_op: mlir.MlirOperation,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(for_op));
        if (num_operands < 3) return null;

        const lb_const = self.tryGetConstIntValue(mlir.oraOperationGetOperand(for_op, 0)) orelse return null;
        const ub_const = self.tryGetConstIntValue(mlir.oraOperationGetOperand(for_op, 1)) orelse return null;
        const step_const = self.tryGetConstIntValue(mlir.oraOperationGetOperand(for_op, 2)) orelse return null;
        if (step_const == 0 or lb_const >= ub_const) return null;
        if (step_const < ub_const - lb_const) return null;

        const body = mlir.oraScfForOpGetBodyBlock(for_op);
        if (mlir.oraBlockIsNull(body)) return null;

        const body_arg_count: usize = @intCast(mlir.oraBlockGetNumArguments(body));
        if (body_arg_count == 0) return null;

        const iv_ast = try self.encodeValueWithMode(mlir.oraOperationGetOperand(for_op, 0), mode);
        try self.bindValueWithComputedStorageModel(mlir.oraBlockGetArgument(body, 0), iv_ast);
        defer self.unbindValue(mlir.oraBlockGetArgument(body, 0));

        const iter_bind_count = @min(body_arg_count - 1, num_operands - 3);
        for (0..iter_bind_count) |idx| {
            const iter_value = mlir.oraOperationGetOperand(for_op, @intCast(idx + 3));
            const iter_ast = try self.encodeValueWithMode(iter_value, mode);
            try self.bindValueWithComputedStorageModel(mlir.oraBlockGetArgument(body, @intCast(idx + 1)), iter_ast);
        }
        defer {
            for (0..iter_bind_count) |idx| {
                self.unbindValue(mlir.oraBlockGetArgument(body, @intCast(idx + 1)));
            }
        }

        self.invalidateBlockValueCaches(body);
        return try self.tryExtractCatchPredicateFromBlock(body, mode, continuation);
    }

    fn tryExtractCountedIterationScfWhileCatchPredicate(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(while_op));
        if (num_operands != 1) return null;

        const init_const = self.tryGetConstIntValue(mlir.oraOperationGetOperand(while_op, 0)) orelse return null;
        if (init_const != 0) return null;

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(before_block) or mlir.oraBlockIsNull(after_block)) return null;

        const before_arg_count: usize = @intCast(mlir.oraBlockGetNumArguments(before_block));
        const after_arg_count: usize = @intCast(mlir.oraBlockGetNumArguments(after_block));
        if (before_arg_count != 1 or after_arg_count != 1) return null;

        const before_iv = mlir.oraBlockGetArgument(before_block, 0);
        const after_iv = mlir.oraBlockGetArgument(after_block, 0);

        const condition_op = self.findScfConditionOp(while_op) orelse return null;
        if (mlir.oraOperationGetNumOperands(condition_op) < 1) return null;
        const cond_value = mlir.oraOperationGetOperand(condition_op, 0);
        if (!mlir.oraValueIsAOpResult(cond_value)) return null;
        const cmp_op = mlir.oraOpResultGetOwner(cond_value);
        if (mlir.oraOperationIsNull(cmp_op)) return null;
        const cmp_name_ref = self.getOperationName(cmp_op);
        defer @import("mlir_c_api").freeStringRef(cmp_name_ref);
        const cmp_name = if (cmp_name_ref.data == null or cmp_name_ref.length == 0)
            ""
        else
            cmp_name_ref.data[0..cmp_name_ref.length];
        if (!std.mem.eql(u8, cmp_name, "arith.cmpi")) return null;
        const predicate = try self.getCmpPredicate(cmp_op);
        if (predicate != 6) return null; // ult
        if (mlir.oraOperationGetNumOperands(cmp_op) < 2) return null;

        const cmp_lhs = mlir.oraOperationGetOperand(cmp_op, 0);
        const cmp_rhs = mlir.oraOperationGetOperand(cmp_op, 1);
        if (cmp_lhs.ptr != before_iv.ptr) return null;
        const limit_value = cmp_rhs;

        var if_op: ?mlir.MlirOperation = null;
        var yielded_value: ?mlir.MlirValue = null;
        var current = mlir.oraBlockGetFirstOperation(after_block);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "scf.if")) {
                if (if_op != null) return null;
                if_op = current;
                current = mlir.oraOperationGetNextInBlock(current);
                continue;
            }

            if (std.mem.eql(u8, name, "scf.yield")) {
                if (mlir.oraOperationGetNumOperands(current) != 1) return null;
                yielded_value = mlir.oraOperationGetOperand(current, 0);
                break;
            }

            current = mlir.oraOperationGetNextInBlock(current);
        }

        const branch_op = if_op orelse return null;
        const yielded = yielded_value orelse return null;
        if (!mlir.oraValueIsAOpResult(yielded)) return null;
        const yielded_owner = mlir.oraOpResultGetOwner(yielded);
        if (mlir.oraOperationIsNull(yielded_owner)) return null;
        const yielded_name_ref = self.getOperationName(yielded_owner);
        defer @import("mlir_c_api").freeStringRef(yielded_name_ref);
        const yielded_name = if (yielded_name_ref.data == null or yielded_name_ref.length == 0)
            ""
        else
            yielded_name_ref.data[0..yielded_name_ref.length];
        if (!std.mem.eql(u8, yielded_name, "arith.addi")) return null;
        if (mlir.oraOperationGetNumOperands(yielded_owner) < 2) return null;
        const add_lhs = mlir.oraOperationGetOperand(yielded_owner, 0);
        const add_rhs = mlir.oraOperationGetOperand(yielded_owner, 1);
        if (add_lhs.ptr == after_iv.ptr and self.tryGetConstIntValue(add_rhs) == 1) {} else if (add_rhs.ptr == after_iv.ptr and self.tryGetConstIntValue(add_lhs) == 1) {} else {
            return null;
        }

        var targets = std.ArrayListUnmanaged(mlir.MlirValue).empty;
        defer targets.deinit(self.allocator);
        var branch_preds = std.ArrayListUnmanaged(z3.Z3_ast).empty;
        defer branch_preds.deinit(self.allocator);
        if (!(try self.tryCollectEqCatchTargetsFromIfChain(branch_op, after_iv, mode, &targets, &branch_preds))) return null;
        if (targets.items.len == 0) return null;

        const limit_ast = try self.encodeValueWithMode(limit_value, mode);
        var catch_cases = std.ArrayListUnmanaged(z3.Z3_ast).empty;
        defer catch_cases.deinit(self.allocator);
        var miss_cases = std.ArrayListUnmanaged(z3.Z3_ast).empty;
        defer miss_cases.deinit(self.allocator);
        for (targets.items, branch_preds.items) |target, pred| {
            const target_ast = try self.encodeValueWithMode(target, mode);
            const reaches_target = z3.Z3_mk_bvugt(self.context.ctx, limit_ast, target_ast);
            try catch_cases.append(self.allocator, self.encodeAnd(&.{ reaches_target, pred }));
            try miss_cases.append(self.allocator, self.encodeNot(reaches_target));
        }
        const catches_any = self.encodeOr(catch_cases.items);
        const misses_all = self.encodeAnd(miss_cases.items);

        return self.encodeOr(&.{
            catches_any,
            self.encodeAnd(&.{ misses_all, continuation }),
        });
    }

    fn tryExtractSingleIterationScfWhileCatchPredicate(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const before_bind_count = try self.bindScfWhileBeforeArgs(while_op, mode);

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(before_block) or mlir.oraBlockIsNull(after_block)) {
            self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            return null;
        }

        self.invalidateBlockValueCaches(before_block);
        self.invalidateBlockValueCaches(after_block);

        const condition_op = self.findScfConditionOp(while_op) orelse return null;
        if (mlir.oraOperationGetNumOperands(condition_op) < 1) {
            self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            return null;
        }
        const initial_condition = try self.encodeValueWithMode(mlir.oraOperationGetOperand(condition_op, 0), mode);
        if (!self.isBoolConst(initial_condition, true)) {
            self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            return null;
        }

        const after_bind_count = try self.bindScfWhileAfterArgsFromCondition(while_op, condition_op, mode);
        const body_pred = (try self.tryExtractCatchPredicateFromBlock(after_block, mode, continuation)) orelse {
            self.unbindScfWhileAfterArgs(while_op, after_bind_count);
            self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            return null;
        };
        const yielded = (try self.extractScfWhileYieldValues(while_op, mode)) orelse {
            self.unbindScfWhileAfterArgs(while_op, after_bind_count);
            self.unbindScfWhileBeforeArgs(while_op, before_bind_count);
            return null;
        };
        defer self.allocator.free(yielded);

        self.unbindScfWhileAfterArgs(while_op, after_bind_count);
        self.unbindScfWhileBeforeArgs(while_op, before_bind_count);

        const second_bind_count = try self.bindScfWhileBeforeArgsFromValues(while_op, yielded);
        defer self.unbindScfWhileBeforeArgs(while_op, second_bind_count);

        self.invalidateBlockValueCaches(before_block);
        self.invalidateBlockValueCaches(after_block);

        const next_condition = try self.encodeValueWithMode(mlir.oraOperationGetOperand(condition_op, 0), mode);
        if (!self.isBoolConst(next_condition, false)) return null;

        return body_pred;
    }

    fn tryExtractSymbolicSingleEntryScfWhileCatchPredicate(
        self: *Encoder,
        while_op: mlir.MlirOperation,
        mode: EncodeMode,
        continuation: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const before_bind_count = try self.bindScfWhileBeforeArgs(while_op, mode);
        defer self.unbindScfWhileBeforeArgs(while_op, before_bind_count);

        const before_block = mlir.oraScfWhileOpGetBeforeBlock(while_op);
        const after_block = mlir.oraScfWhileOpGetAfterBlock(while_op);
        if (mlir.oraBlockIsNull(before_block) or mlir.oraBlockIsNull(after_block)) return null;

        self.invalidateBlockValueCaches(before_block);
        self.invalidateBlockValueCaches(after_block);

        const condition_op = self.findScfConditionOp(while_op) orelse return null;
        if (mlir.oraOperationGetNumOperands(condition_op) < 1) return null;
        const initial_condition = try self.encodeValueWithMode(mlir.oraOperationGetOperand(condition_op, 0), mode);

        const after_bind_count = try self.bindScfWhileAfterArgsFromCondition(while_op, condition_op, mode);
        const body_pred = (try self.tryExtractCatchPredicateFromBlock(after_block, mode, self.encodeBoolConstant(false))) orelse {
            self.unbindScfWhileAfterArgs(while_op, after_bind_count);
            return null;
        };
        const yielded = (try self.extractScfWhileYieldValues(while_op, mode)) orelse {
            self.unbindScfWhileAfterArgs(while_op, after_bind_count);
            return null;
        };
        defer self.allocator.free(yielded);

        self.unbindScfWhileAfterArgs(while_op, after_bind_count);

        const second_bind_count = try self.bindScfWhileBeforeArgsFromValues(while_op, yielded);
        defer self.unbindScfWhileBeforeArgs(while_op, second_bind_count);

        self.invalidateBlockValueCaches(before_block);
        self.invalidateBlockValueCaches(after_block);

        const next_condition = try self.encodeValueWithMode(mlir.oraOperationGetOperand(condition_op, 0), mode);
        if (!self.isBoolConst(next_condition, false)) return null;

        return self.encodeOr(&.{
            self.encodeAnd(&.{ initial_condition, body_pred }),
            self.encodeAnd(&.{ self.encodeNot(initial_condition), continuation }),
        });
    }

    pub fn tryExtractTryRegionCatchPredicate(
        self: *Encoder,
        try_stmt: mlir.MlirOperation,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const try_region = mlir.oraOperationGetRegion(try_stmt, 0);
        if (mlir.oraRegionIsNull(try_region)) return null;
        const try_block = mlir.oraRegionGetFirstBlock(try_region);
        return try self.tryExtractCatchPredicateFromBlock(try_block, mode, self.encodeBoolConstant(false));
    }

    fn tryGetDirectErrorUnwrapPredicateFromBlock(
        self: *Encoder,
        block: mlir.MlirBlock,
        mode: EncodeMode,
    ) EncodeError!?DirectTryUnwrapInfo {
        if (mlir.oraBlockIsNull(block)) return null;

        var unwrap_op: ?mlir.MlirOperation = null;
        var current = mlir.oraBlockGetFirstOperation(block);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "ora.yield") or std.mem.eql(u8, name, "scf.yield")) {
                if (unwrap_op == null) return null;

                const unwrap_operand = mlir.oraOperationGetOperand(unwrap_op.?, 0);
                const operand_type = mlir.oraValueGetType(unwrap_operand);
                const success_type = mlir.oraErrorUnionTypeGetSuccessType(operand_type);
                if (mlir.oraTypeIsNull(success_type)) return null;

                const operand_expr = try self.encodeValueWithMode(unwrap_operand, mode);
                const eu = try self.getErrorUnionSort(operand_type, success_type);
                const is_err = try self.errorUnionIsErr(eu, operand_expr);
                const ok_expr = z3.Z3_mk_app(self.context.ctx, eu.proj_ok, 1, &[_]z3.Z3_ast{operand_expr});
                return .{ .is_err = is_err, .ok_expr = ok_expr };
            }

            if (std.mem.eql(u8, name, "ora.error.unwrap")) {
                if (unwrap_op != null) return null;
                unwrap_op = current;
                current = mlir.oraOperationGetNextInBlock(current);
                continue;
            }

            if (std.mem.eql(u8, name, "scf.if") or
                std.mem.eql(u8, name, "ora.switch") or
                std.mem.eql(u8, name, "ora.conditional_return") or
                std.mem.eql(u8, name, "scf.execute_region") or
                std.mem.eql(u8, name, "scf.for") or
                std.mem.eql(u8, name, "scf.while") or
                std.mem.eql(u8, name, "ora.try_stmt") or
                std.mem.eql(u8, name, "ora.return") or
                std.mem.eql(u8, name, "func.return"))
            {
                return null;
            }

            current = mlir.oraOperationGetNextInBlock(current);
        }

        return null;
    }

    fn tryGetDirectErrorUnwrapBlockInfo(
        self: *Encoder,
        block: mlir.MlirBlock,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?DirectTryUnwrapInfo {
        if (result_index != 0 or mlir.oraBlockIsNull(block)) return null;

        var unwrap_op: ?mlir.MlirOperation = null;
        var current = mlir.oraBlockGetFirstOperation(block);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, name, "ora.yield") or std.mem.eql(u8, name, "scf.yield")) {
                if (unwrap_op == null) return null;
                const num_operands: u32 = @intCast(mlir.oraOperationGetNumOperands(current));
                if (num_operands <= result_index) return null;
                const yielded = mlir.oraOperationGetOperand(current, result_index);
                const unwrap_result = mlir.oraOperationGetResult(unwrap_op.?, 0);
                if (yielded.ptr != unwrap_result.ptr) return null;

                const unwrap_operand = mlir.oraOperationGetOperand(unwrap_op.?, 0);
                const operand_type = mlir.oraValueGetType(unwrap_operand);
                const success_type = mlir.oraErrorUnionTypeGetSuccessType(operand_type);
                if (mlir.oraTypeIsNull(success_type)) return null;

                const operand_expr = try self.encodeValueWithMode(unwrap_operand, mode);
                const eu = try self.getErrorUnionSort(operand_type, success_type);
                const is_err = try self.errorUnionIsErr(eu, operand_expr);
                const ok_expr = z3.Z3_mk_app(self.context.ctx, eu.proj_ok, 1, &[_]z3.Z3_ast{operand_expr});
                return .{ .is_err = is_err, .ok_expr = ok_expr };
            }

            if (std.mem.eql(u8, name, "ora.error.unwrap")) {
                if (unwrap_op != null) return null;
                unwrap_op = current;
                current = mlir.oraOperationGetNextInBlock(current);
                continue;
            }

            if (std.mem.eql(u8, name, "scf.if") or
                std.mem.eql(u8, name, "ora.switch") or
                std.mem.eql(u8, name, "ora.conditional_return") or
                std.mem.eql(u8, name, "scf.execute_region") or
                std.mem.eql(u8, name, "scf.for") or
                std.mem.eql(u8, name, "scf.while") or
                std.mem.eql(u8, name, "ora.try_stmt") or
                std.mem.eql(u8, name, "ora.return") or
                std.mem.eql(u8, name, "func.return"))
            {
                return null;
            }

            current = mlir.oraOperationGetNextInBlock(current);
        }

        return null;
    }

    fn tryGetDirectErrorUnwrapTryInfo(
        self: *Encoder,
        try_stmt: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?DirectTryUnwrapInfo {
        const try_region = mlir.oraOperationGetRegion(try_stmt, 0);
        if (mlir.oraRegionIsNull(try_region)) return null;
        return try self.tryGetDirectErrorUnwrapBlockInfo(mlir.oraRegionGetFirstBlock(try_region), result_index, mode);
    }

    fn tryGetDirectErrorUnwrapTryPredicate(
        self: *Encoder,
        try_stmt: mlir.MlirOperation,
        mode: EncodeMode,
    ) EncodeError!?DirectTryUnwrapInfo {
        const try_region = mlir.oraOperationGetRegion(try_stmt, 0);
        if (mlir.oraRegionIsNull(try_region)) return null;
        return try self.tryGetDirectErrorUnwrapPredicateFromBlock(mlir.oraRegionGetFirstBlock(try_region), mode);
    }

    fn tryExtractDirectErrorUnwrapTryStmtResult(
        self: *Encoder,
        try_stmt: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const catch_expr = (try self.extractRegionYield(try_stmt, 1, result_index, mode)) orelse return null;
        const info = (try self.tryGetDirectErrorUnwrapTryInfo(try_stmt, result_index, mode)) orelse return null;
        return try self.encodeControlFlow("scf.if", info.is_err, catch_expr, info.ok_expr);
    }

    fn extractRegionYieldValue(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        region_index: u32,
        result_index: u32,
    ) EncodeError!?mlir.MlirValue {
        _ = self;
        const region = mlir.oraOperationGetRegion(mlir_op, region_index);
        if (mlir.oraRegionIsNull(region)) return null;
        const block = mlir.oraRegionGetFirstBlock(region);
        if (mlir.oraBlockIsNull(block)) return null;

        var current = mlir.oraBlockGetFirstOperation(block);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = mlir.oraOperationGetName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, name, "scf.yield") or std.mem.eql(u8, name, "ora.yield")) {
                const num_operands: u32 = @intCast(mlir.oraOperationGetNumOperands(current));
                if (num_operands > result_index) {
                    return mlir.oraOperationGetOperand(current, result_index);
                }
                return null;
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }
        return null;
    }

    fn extractScfIfReturnedExpr(
        self: *Encoder,
        if_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
        fallthrough_expr: ?z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const num_operands = mlir.oraOperationGetNumOperands(if_op);
        if (num_operands < 1) return null;
        const condition_value = mlir.oraOperationGetOperand(if_op, 0);
        const condition = try self.encodeValueWithMode(condition_value, mode);

        const saved_len = self.return_path_assumptions.items.len;
        defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);

        try self.return_path_assumptions.append(self.allocator, condition);
        var then_expr = try self.extractReturnedExprFromBlock(mlir.oraScfIfOpGetThenBlock(if_op), result_index, mode);

        self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
        try self.return_path_assumptions.append(self.allocator, z3.Z3_mk_not(self.context.ctx, self.coerceToBool(condition)));
        var else_expr = try self.extractReturnedExprFromBlock(mlir.oraScfIfOpGetElseBlock(if_op), result_index, mode);

        if (then_expr == null) then_expr = fallthrough_expr;
        if (else_expr == null) else_expr = fallthrough_expr;
        if (then_expr == null or else_expr == null) return null;
        return try self.encodeControlFlow("scf.if", condition, then_expr, else_expr);
    }

    fn extractConditionalReturnExpr(
        self: *Encoder,
        conditional_ret_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
        fallthrough_expr: ?z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const num_operands = mlir.oraOperationGetNumOperands(conditional_ret_op);
        if (num_operands < 1) return null;

        const condition_value = mlir.oraOperationGetOperand(conditional_ret_op, 0);
        const condition = try self.encodeValueWithMode(condition_value, mode);
        const saved_len = self.return_path_assumptions.items.len;
        defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);

        try self.return_path_assumptions.append(self.allocator, condition);
        var then_expr = try self.extractReturnedExprFromBlock(mlir.oraConditionalReturnOpGetThenBlock(conditional_ret_op), result_index, mode);

        self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
        try self.return_path_assumptions.append(self.allocator, z3.Z3_mk_not(self.context.ctx, self.coerceToBool(condition)));
        var else_expr = try self.extractReturnedExprFromBlock(mlir.oraConditionalReturnOpGetElseBlock(conditional_ret_op), result_index, mode);

        if (then_expr == null) then_expr = fallthrough_expr;
        if (else_expr == null) else_expr = fallthrough_expr;
        if (then_expr == null or else_expr == null) return null;
        return try self.encodeControlFlow("scf.if", condition, then_expr, else_expr);
    }

    fn extractSwitchReturnedExpr(
        self: *Encoder,
        switch_op: mlir.MlirOperation,
        result_index: u32,
        mode: EncodeMode,
        fallthrough_expr: ?z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const num_operands = mlir.oraOperationGetNumOperands(switch_op);
        if (num_operands < 1) return null;

        const scrutinee_value = mlir.oraOperationGetOperand(switch_op, 0);
        const scrutinee = try self.encodeValueWithMode(scrutinee_value, mode);
        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(switch_op));
        if (num_regions == 0) return fallthrough_expr;

        var metadata = try self.getSwitchCaseMetadata(switch_op, num_regions);
        defer metadata.deinit(self.allocator);

        const saved_len = self.return_path_assumptions.items.len;
        defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);

        var branch_conditions = try self.allocator.alloc(z3.Z3_ast, num_regions);
        defer self.allocator.free(branch_conditions);
        var branch_exprs = try self.allocator.alloc(?z3.Z3_ast, num_regions);
        defer self.allocator.free(branch_exprs);

        var remaining = self.encodeBoolConstant(true);
        for (0..num_regions) |region_index| {
            const raw_predicate = try self.buildOraSwitchCasePredicate(
                scrutinee,
                metadata.case_kinds,
                metadata.case_values,
                metadata.range_starts,
                metadata.range_ends,
                region_index,
            );
            const effective_predicate = if (metadata.default_case_index != null and metadata.default_case_index.? == @as(i64, @intCast(region_index)))
                remaining
            else
                self.encodeAnd(&.{ remaining, raw_predicate });
            branch_conditions[region_index] = effective_predicate;

            self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
            try self.return_path_assumptions.append(self.allocator, effective_predicate);
            const region = mlir.oraOperationGetRegion(switch_op, @intCast(region_index));
            const block = mlir.oraRegionGetFirstBlock(region);
            branch_exprs[region_index] = try self.extractReturnedExprFromBlock(block, result_index, mode);

            if (metadata.default_case_index == null or metadata.default_case_index.? != @as(i64, @intCast(region_index))) {
                remaining = self.encodeAnd(&.{ remaining, self.encodeNot(raw_predicate) });
            }
        }

        var combined = fallthrough_expr;
        var index = num_regions;
        while (index > 0) {
            index -= 1;
            const branch_expr = branch_exprs[index] orelse fallthrough_expr;
            if (branch_expr == null) return null;
            combined = if (combined) |else_expr|
                try self.encodeControlFlow("scf.if", branch_conditions[index], branch_expr.?, else_expr)
            else
                branch_expr;
        }

        return combined;
    }

    fn tryInlineFunctionCallSummary(
        self: *Encoder,
        call_op: mlir.MlirOperation,
        callee: []const u8,
        func_op: mlir.MlirOperation,
        operands: []const z3.Z3_ast,
        slots: []CallSlotState,
        result_exprs: []?z3.Z3_ast,
    ) EncodeError!bool {
        // Stop recursive/non-terminating expansion; fall back to UF summaries.
        const force_opaque_imported_summary = self.shouldForceOpaqueImportedSummary(call_op, func_op);
        const should_fallback =
            force_opaque_imported_summary or
            self.inlineStackContains(callee) or
            self.inline_function_stack.items.len >= self.max_summary_inline_depth;

        const body_region = mlir.oraOperationGetRegion(func_op, 0);
        if (mlir.oraRegionIsNull(body_region)) return false;
        const entry_block = mlir.oraRegionGetFirstBlock(body_region);
        if (mlir.oraBlockIsNull(entry_block)) return false;

        var callee_requires = std.ArrayList(z3.Z3_ast).empty;
        defer callee_requires.deinit(self.allocator);
        var callee_require_source_fact_ids = std.ArrayList(?u32).empty;
        defer callee_require_source_fact_ids.deinit(self.allocator);
        var any_result = false;
        const will_run_summary_encoder = slots.len > 0 or result_exprs.len == 0;
        {
            var result_encoder = Encoder.init(self.context, self.allocator);
            defer result_encoder.deinit();
            result_encoder.setVerifyCalls(self.verify_calls);
            result_encoder.setVerifyState(self.verify_state);
            result_encoder.max_summary_inline_depth = self.max_summary_inline_depth;
            result_encoder.setSummaryOnlyImportedCalls(self.summary_only_imported_calls);
            result_encoder.setSeparateFunctionBodyVerification(self.separate_function_body_verification);
            try result_encoder.copyFunctionRegistryFrom(self);
            try result_encoder.copyStructRegistryFrom(self);
            try result_encoder.copyEnumRegistryFrom(self);
            try result_encoder.copyInlineStackFrom(self);
            try result_encoder.copyEnvMapFrom(self);
            try result_encoder.copyReturnPathAssumptionsFrom(self);
            try result_encoder.copyComputedStorageModelsFrom(self);
            try result_encoder.pushInlineFunction(callee);

            for (slots) |slot| {
                const g_key = try result_encoder.allocator.dupe(u8, slot.name);
                try result_encoder.global_map.put(g_key, slot.pre);
                const old_key = try result_encoder.allocator.dupe(u8, slot.name);
                try result_encoder.global_old_map.put(old_key, slot.pre);
                const entry_key = try result_encoder.allocator.dupe(u8, slot.name);
                try result_encoder.global_entry_map.put(entry_key, slot.pre);
            }

            const arg_count = mlir.oraBlockGetNumArguments(entry_block);
            const bind_count = @min(arg_count, operands.len);
            for (0..bind_count) |i| {
                const arg_value = mlir.oraBlockGetArgument(entry_block, i);
                try result_encoder.bindValueWithComputedStorageModel(arg_value, operands[i]);
                try result_encoder.copyComputedStorageValueModelForValueFrom(
                    arg_value,
                    operands[i],
                    self,
                    mlir.oraOperationGetOperand(call_op, @intCast(i)),
                );
            }

            try result_encoder.collectRequiresForSummary(func_op, &callee_requires, &callee_require_source_fact_ids);
            self.addCalleePreconditions(callee_requires.items, callee_require_source_fact_ids.items, callee);

            if (!should_fallback) {
                for (0..result_exprs.len) |i| {
                    const encoded = try result_encoder.extractFunctionReturnExpr(func_op, @intCast(i), .Current);
                    if (encoded) |expr| {
                        result_exprs[i] = expr;
                        any_result = true;
                    }
                }
            }

            if (result_encoder.isDegraded()) {
                const reason = result_encoder.degradationReason() orelse "summary encoder degraded while extracting call results";
                if (result_exprs.len > 0) {
                    self.recordCalleeResultDegradation(call_op, callee, reason);
                } else {
                    self.recordSoundnessLoss(.inexact_call_summary, reason);
                }
            }

            if (!should_fallback and !will_run_summary_encoder and !self.functionIsExternallyVerified(func_op)) {
                try result_encoder.collectEnsuresForSummary(func_op, callee);
            }

            try self.replayCalleeSummarySideEffects(&result_encoder, func_op, callee, callee_requires.items, !will_run_summary_encoder);
            try self.copyComputedStorageModelsFrom(&result_encoder);
        }

        if (should_fallback) {
            return false;
        }

        if (will_run_summary_encoder) {
            var summary_encoder = Encoder.init(self.context, self.allocator);
            defer summary_encoder.deinit();
            summary_encoder.setVerifyCalls(self.verify_calls);
            summary_encoder.setVerifyState(self.verify_state);
            summary_encoder.max_summary_inline_depth = self.max_summary_inline_depth;
            summary_encoder.setSummaryOnlyImportedCalls(self.summary_only_imported_calls);
            summary_encoder.setSeparateFunctionBodyVerification(self.separate_function_body_verification);
            try summary_encoder.copyFunctionRegistryFrom(self);
            try summary_encoder.copyStructRegistryFrom(self);
            try summary_encoder.copyEnumRegistryFrom(self);
            try summary_encoder.copyInlineStackFrom(self);
            try summary_encoder.copyEnvMapFrom(self);
            try summary_encoder.copyReturnPathAssumptionsFrom(self);
            try summary_encoder.copyComputedStorageModelsFrom(self);
            try summary_encoder.pushInlineFunction(callee);

            for (slots) |slot| {
                const g_key = try summary_encoder.allocator.dupe(u8, slot.name);
                try summary_encoder.global_map.put(g_key, slot.pre);
                const old_key = try summary_encoder.allocator.dupe(u8, slot.name);
                try summary_encoder.global_old_map.put(old_key, slot.pre);
                const entry_key = try summary_encoder.allocator.dupe(u8, slot.name);
                try summary_encoder.global_entry_map.put(entry_key, slot.pre);
            }

            const arg_count = mlir.oraBlockGetNumArguments(entry_block);
            const bind_count = @min(arg_count, operands.len);
            for (0..bind_count) |i| {
                const arg_value = mlir.oraBlockGetArgument(entry_block, i);
                try summary_encoder.bindValueWithComputedStorageModel(arg_value, operands[i]);
                try summary_encoder.copyComputedStorageValueModelForValueFrom(
                    arg_value,
                    operands[i],
                    self,
                    mlir.oraOperationGetOperand(call_op, @intCast(i)),
                );
            }

            var base_state = try summary_encoder.captureStateSnapshot();
            defer base_state.deinit(summary_encoder.allocator);

            for (0..result_exprs.len) |i| {
                if (result_exprs[i] == null) {
                    result_exprs[i] = try summary_encoder.extractFunctionReturnExpr(func_op, @intCast(i), .Current);
                    any_result = any_result or (result_exprs[i] != null);
                }
            }

            try summary_encoder.restoreStateSnapshot(&base_state);
            summary_encoder.encodeStateEffectsInOperation(func_op);

            if (!self.functionIsExternallyVerified(func_op)) {
                try summary_encoder.collectEnsuresForSummary(func_op, callee);
            }

            if (summary_encoder.isDegraded()) {
                const reason = summary_encoder.degradationReason() orelse "summary encoder degraded while materializing call summary";
                if (slots.len > 0) {
                    self.recordSoundnessLoss(.inexact_call_summary, reason);
                }
                if (result_exprs.len > 0) {
                    self.recordCalleeResultDegradation(call_op, callee, reason);
                }
            }

            try self.replayCalleeSummarySideEffects(&summary_encoder, func_op, callee, callee_requires.items, true);
            try self.copyComputedStorageModelsFrom(&summary_encoder);

            for (slots) |*slot| {
                if (summary_encoder.global_map.get(slot.name)) |post| {
                    if (!slot.is_write or summary_encoder.hasWrittenGlobalSlot(slot.name)) {
                        slot.post = post;
                    } else if (!summary_encoder.isDegraded()) {
                        slot.post = slot.pre;
                    } else if (self.astEquivalent(post, slot.pre)) {
                        slot.post = slot.pre;
                    }
                } else if (slot.is_write and !summary_encoder.isDegraded() and !summary_encoder.hasWrittenGlobalSlot(slot.name)) {
                    slot.post = slot.pre;
                }
            }
        }

        return any_result or slots.len > 0;
    }

    fn collectRequiresForSummary(
        self: *Encoder,
        op: mlir.MlirOperation,
        out: *std.ArrayList(z3.Z3_ast),
        source_fact_ids: *std.ArrayList(?u32),
    ) EncodeError!void {
        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        if (name_ref.data != null and name_ref.length > 0) {
            const op_name = name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, op_name, "cf.assert")) {
                const requires_attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate("ora.requires", 12));
                if (!mlir.oraAttributeIsNull(requires_attr) and mlir.oraOperationGetNumOperands(op) >= 1) {
                    const condition_value = mlir.oraOperationGetOperand(op, 0);
                    const encoded = self.encodeValue(condition_value) catch blk: {
                        self.recordSoundnessLoss(.inexact_call_summary, "failed to encode summary precondition");
                        break :blk null;
                    };
                    if (encoded) |cond| {
                        try out.append(self.allocator, self.coerceToBool(cond));
                        try source_fact_ids.append(self.allocator, sourceFactIdForSummaryOp(op));
                    }
                }
            } else if (std.mem.eql(u8, op_name, "ora.requires")) {
                if (mlir.oraOperationGetNumOperands(op) >= 1) {
                    const condition_value = mlir.oraOperationGetOperand(op, 0);
                    const encoded = self.encodeValue(condition_value) catch blk: {
                        self.recordSoundnessLoss(.inexact_call_summary, "failed to encode summary precondition");
                        break :blk null;
                    };
                    if (encoded) |cond| {
                        try out.append(self.allocator, self.coerceToBool(cond));
                        try source_fact_ids.append(self.allocator, sourceFactIdForSummaryOp(op));
                    }
                }
            }
        }

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            const region = mlir.oraOperationGetRegion(op, region_idx);
            if (mlir.oraRegionIsNull(region)) continue;
            var block = mlir.oraRegionGetFirstBlock(region);
            while (!mlir.oraBlockIsNull(block)) {
                var nested = mlir.oraBlockGetFirstOperation(block);
                while (!mlir.oraOperationIsNull(nested)) {
                    try self.collectRequiresForSummary(nested, out, source_fact_ids);
                    nested = mlir.oraOperationGetNextInBlock(nested);
                }
                block = mlir.oraBlockGetNextInRegion(block);
            }
        }
    }

    fn collectEnsuresForSummary(
        self: *Encoder,
        op: mlir.MlirOperation,
        callee_name: []const u8,
    ) EncodeError!void {
        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        if (name_ref.data != null and name_ref.length > 0) {
            const op_name = name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, op_name, "cf.assert")) {
                const ensures_attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate("ora.ensures", 11));
                if (!mlir.oraAttributeIsNull(ensures_attr) and mlir.oraOperationGetNumOperands(op) >= 1) {
                    const encoded = if (try self.tryEncodeAssertCondition(op, .Current)) |specialized|
                        specialized
                    else blk: {
                        const condition_value = mlir.oraOperationGetOperand(op, 0);
                        break :blk self.encodeValue(condition_value) catch {
                            self.recordSoundnessLoss(.inexact_call_summary, "failed to encode summary ensures");
                            return;
                        };
                    };
                    self.addImportedCalleeEnsures(
                        self.coerceToBool(encoded),
                        callee_name,
                        sourceFactIdForSummaryOp(op),
                    );
                }
            } else if (std.mem.eql(u8, op_name, "ora.ensures")) {
                if (mlir.oraOperationGetNumOperands(op) >= 1) {
                    const condition_value = mlir.oraOperationGetOperand(op, 0);
                    const encoded = if (try self.tryEncodeAssertCondition(op, .Current)) |specialized|
                        specialized
                    else
                        self.encodeValue(condition_value) catch {
                            self.recordSoundnessLoss(.inexact_call_summary, "failed to encode summary ensures");
                            return;
                        };
                    self.addImportedCalleeEnsures(
                        self.coerceToBool(encoded),
                        callee_name,
                        sourceFactIdForSummaryOp(op),
                    );
                }
            }
        }

        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            const region = mlir.oraOperationGetRegion(op, region_idx);
            if (mlir.oraRegionIsNull(region)) continue;
            var block = mlir.oraRegionGetFirstBlock(region);
            while (!mlir.oraBlockIsNull(block)) {
                var nested = mlir.oraBlockGetFirstOperation(block);
                while (!mlir.oraOperationIsNull(nested)) {
                    try self.collectEnsuresForSummary(nested, callee_name);
                    nested = mlir.oraOperationGetNextInBlock(nested);
                }
                block = mlir.oraBlockGetNextInRegion(block);
            }
        }
    }

    fn functionIsExternallyVerified(_: *Encoder, func_op: mlir.MlirOperation) bool {
        const visibility_attr = mlir.oraOperationGetAttributeByName(func_op, mlir.oraStringRefCreate("ora.visibility", 14));
        if (mlir.oraAttributeIsNull(visibility_attr)) return true;
        const visibility_ref = mlir.oraStringAttrGetValue(visibility_attr);
        if (visibility_ref.data == null or visibility_ref.length == 0) return true;
        const visibility = visibility_ref.data[0..visibility_ref.length];
        return std.mem.eql(u8, visibility, "pub");
    }

    fn functionIsInline(self: *Encoder, func_op: mlir.MlirOperation) bool {
        return self.hasAttribute(func_op, "ora.inline");
    }

    fn functionMayInlineThroughImportedSummary(self: *Encoder, func_op: mlir.MlirOperation) bool {
        if (!self.functionIsInline(func_op)) return false;
        const sym_name = self.getStringAttr(func_op, "sym_name") orelse return false;
        return std.mem.startsWith(u8, sym_name, "std.storage.");
    }

    fn shouldForceOpaqueImportedSummary(self: *Encoder, call_op: mlir.MlirOperation, func_op: mlir.MlirOperation) bool {
        return self.shouldUseOpaqueImportedSummary(call_op) and !self.functionMayInlineThroughImportedSummary(func_op);
    }

    fn materializeInlineVoidFunctionState(
        self: *Encoder,
        call_op: mlir.MlirOperation,
        callee: []const u8,
        func_op: mlir.MlirOperation,
        operands: []const z3.Z3_ast,
    ) EncodeError!bool {
        if (!self.functionIsInline(func_op)) return false;
        if (self.shouldForceOpaqueImportedSummary(call_op, func_op)) return false;
        if (self.inlineStackContains(callee)) return false;
        if (self.inline_function_stack.items.len >= self.max_summary_inline_depth) return false;

        const body_region = mlir.oraOperationGetRegion(func_op, 0);
        if (mlir.oraRegionIsNull(body_region)) return false;
        const entry_block = mlir.oraRegionGetFirstBlock(body_region);
        if (mlir.oraBlockIsNull(entry_block)) return false;

        try self.pushInlineFunction(callee);
        defer self.popInlineFunction();

        const arg_count = mlir.oraBlockGetNumArguments(entry_block);
        const bind_count = @min(arg_count, operands.len);
        var bound_values = try self.allocator.alloc(mlir.MlirValue, bind_count);
        defer self.allocator.free(bound_values);
        defer {
            var index = bind_count;
            while (index > 0) {
                index -= 1;
                self.unbindValue(bound_values[index]);
                self.clearTrackedMemrefStateForValue(bound_values[index]);
            }
        }

        for (0..bind_count) |i| {
            const arg_value = mlir.oraBlockGetArgument(entry_block, i);
            bound_values[i] = arg_value;
            try self.bindValueWithComputedStorageModel(arg_value, operands[i]);
            try self.copyComputedStorageValueModelForValueFrom(
                arg_value,
                operands[i],
                self,
                mlir.oraOperationGetOperand(call_op, @intCast(i)),
            );
            try self.copyTrackedMemrefStateForValueFrom(
                arg_value,
                self,
                mlir.oraOperationGetOperand(call_op, @intCast(i)),
            );
        }

        var callee_requires = std.ArrayList(z3.Z3_ast).empty;
        defer callee_requires.deinit(self.allocator);
        var callee_require_source_fact_ids = std.ArrayList(?u32).empty;
        defer callee_require_source_fact_ids.deinit(self.allocator);
        try self.collectRequiresForSummary(func_op, &callee_requires, &callee_require_source_fact_ids);
        self.addCalleePreconditions(callee_requires.items, callee_require_source_fact_ids.items, callee);

        self.encodeStateEffectsInRegion(body_region);
        if (!self.functionIsExternallyVerified(func_op)) {
            try self.collectEnsuresForSummary(func_op, callee);
        }

        return true;
    }

    fn addSummaryObligations(
        self: *Encoder,
        obligations: []const PendingObligation,
        callee_name: []const u8,
        requires: []const z3.Z3_ast,
        path_guards: []const z3.Z3_ast,
    ) void {
        if (obligations.len == 0) return;
        const callerVisible = struct {
            fn include(separate_function_body_verification: bool, obligation: PendingObligation) bool {
                if (!separate_function_body_verification) return true;
                return switch (obligation.source_kind) {
                    // Function bodies present in the artifact are verified in
                    // their own symbolic context. Callers prove preconditions
                    // separately and consume summaries; they do not replay the
                    // callee's internal safety obligations.
                    .local, .imported_callee_obligation, .callee_precondition => false,
                    .imported_callee_ensures => true,
                };
            }
        };
        const importedSourceKind = struct {
            fn resolve(obligation: PendingObligation, default_callee_name: []const u8) struct {
                callee_name: []const u8,
                source_kind: PendingObligationSourceKind,
            } {
                return .{
                    .callee_name = obligation.imported_callee_name orelse default_callee_name,
                    .source_kind = switch (obligation.source_kind) {
                        .local => .imported_callee_obligation,
                        .imported_callee_obligation => .imported_callee_obligation,
                        .imported_callee_ensures => .imported_callee_ensures,
                        .callee_precondition => .callee_precondition,
                    },
                };
            }
        };
        if (requires.len == 0 and path_guards.len == 0) {
            for (obligations) |obl| {
                if (!callerVisible.include(self.separate_function_body_verification, obl)) continue;
                const imported = importedSourceKind.resolve(obl, callee_name);
                self.addObligationWithSource(
                    obl.ast,
                    imported.callee_name,
                    obl.imported_source_fact_id,
                    imported.source_kind,
                );
            }
            return;
        }

        var guard_terms = std.ArrayList(z3.Z3_ast).empty;
        defer guard_terms.deinit(self.allocator);
        guard_terms.appendSlice(self.allocator, requires) catch {
            self.recordSoundnessLoss(.inexact_call_summary, "failed to allocate summary obligation guards");
            for (obligations) |obl| {
                if (!callerVisible.include(self.separate_function_body_verification, obl)) continue;
                const imported = importedSourceKind.resolve(obl, callee_name);
                self.addObligationWithSource(
                    obl.ast,
                    imported.callee_name,
                    obl.imported_source_fact_id,
                    imported.source_kind,
                );
            }
            return;
        };
        guard_terms.appendSlice(self.allocator, path_guards) catch {
            self.recordSoundnessLoss(.inexact_call_summary, "failed to allocate summary obligation guards");
            for (obligations) |obl| {
                if (!callerVisible.include(self.separate_function_body_verification, obl)) continue;
                const imported = importedSourceKind.resolve(obl, callee_name);
                self.addObligationWithSource(
                    obl.ast,
                    imported.callee_name,
                    obl.imported_source_fact_id,
                    imported.source_kind,
                );
            }
            return;
        };

        const precondition_guard = self.encodeAnd(guard_terms.items);
        for (obligations) |obl| {
            if (!callerVisible.include(self.separate_function_body_verification, obl)) continue;
            const imported = importedSourceKind.resolve(obl, callee_name);
            self.addObligationWithSource(
                self.encodeImplies(precondition_guard, obl.ast),
                imported.callee_name,
                obl.imported_source_fact_id,
                imported.source_kind,
            );
        }
    }

    pub fn encodeStateEffectsInOperation(self: *Encoder, op: mlir.MlirOperation) void {
        const name_ref = mlir.oraOperationGetName(op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        if (name_ref.data != null and name_ref.length > 0) {
            const op_name = name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, op_name, "func.func")) {
                self.encodeStateEffectsInRegions(op);
                return;
            }
            if (std.mem.eql(u8, op_name, "ora.lock") or std.mem.eql(u8, op_name, "ora.unlock")) {
                self.applyLockFrameOp(op, std.mem.eql(u8, op_name, "ora.lock")) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to encode runtime lock-frame state");
                };
                return;
            }
            if (std.mem.eql(u8, op_name, "scf.if")) {
                if (mlir.oraOperationGetNumOperands(op) < 1) {
                    self.recordSoundnessLoss(.inexact_state_summary, "scf.if missing condition while encoding state effects");
                    return;
                }

                const condition_value = mlir.oraOperationGetOperand(op, 0);
                const condition = self.encodeValue(condition_value) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to encode scf.if condition for state summary");
                    return;
                };

                var base_state = self.captureStateSnapshot() catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to capture base state for scf.if summary");
                    return;
                };
                defer base_state.deinit(self.allocator);

                var then_state = StateSnapshot.init(self.allocator);
                defer then_state.deinit(self.allocator);
                var else_state = StateSnapshot.init(self.allocator);
                defer else_state.deinit(self.allocator);

                self.restoreStateSnapshot(&base_state) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to restore base state for scf.if then-branch");
                    return;
                };
                const then_region = mlir.oraOperationGetRegion(op, 0);
                if (!mlir.oraRegionIsNull(then_region)) {
                    const saved_len = self.return_path_assumptions.items.len;
                    defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
                    self.return_path_assumptions.append(self.allocator, self.coerceToBool(condition)) catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to record scf.if then-branch path assumption");
                        return;
                    };
                    self.encodeStateEffectsInRegion(then_region);
                }
                then_state = self.captureStateSnapshot() catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to capture scf.if then-branch state summary");
                    return;
                };

                self.restoreStateSnapshot(&base_state) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to restore base state for scf.if else-branch");
                    return;
                };
                const else_region = mlir.oraOperationGetRegion(op, 1);
                if (!mlir.oraRegionIsNull(else_region)) {
                    const saved_len = self.return_path_assumptions.items.len;
                    defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
                    self.return_path_assumptions.append(self.allocator, z3.Z3_mk_not(self.context.ctx, self.coerceToBool(condition))) catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to record scf.if else-branch path assumption");
                        return;
                    };
                    self.encodeStateEffectsInRegion(else_region);
                }
                else_state = self.captureStateSnapshot() catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to capture scf.if else-branch state summary");
                    return;
                };

                self.mergeStateSnapshotsIf(condition, &base_state, &then_state, &else_state) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to merge scf.if branch state summary");
                    return;
                };
                return;
            }

            if (std.mem.eql(u8, op_name, "scf.execute_region")) {
                self.encodeStateEffectsInRegions(op);
                return;
            }

            if (std.mem.eql(u8, op_name, "scf.for")) {
                const loop_writes_state = self.operationMayWriteTrackedState(op) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to recover scf.for write set for state summary");
                    return;
                };
                if (!loop_writes_state) return;
                if (self.isZeroIterationScfFor(op)) return;
                if (self.tryEncodeFiniteScfForStateEffects(op)) return;
                self.recordSoundnessLoss(.inexact_state_summary, "loop state summary is not encoded exactly");
                return;
            }

            if (std.mem.eql(u8, op_name, "scf.while")) {
                const loop_writes_state = self.operationMayWriteTrackedState(op) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to recover scf.while write set for state summary");
                    return;
                };
                const loop_writes_local_memref = self.operationMayWriteLocalMemrefState(op);
                if ((self.isStaticallyFalseScfWhile(op, .Current) catch false)) return;
                if (!loop_writes_state and !loop_writes_local_memref) return;
                if (self.tryEncodeFiniteScfWhileStateEffects(op)) return;
                self.recordSoundnessLoss(.inexact_state_summary, "loop state summary is not encoded exactly");
                return;
            }

            if (std.mem.eql(u8, op_name, "ora.try_stmt")) {
                if ((self.tryStmtAlwaysEntersCatch(op, .Current) catch false)) {
                    const catch_region = mlir.oraOperationGetRegion(op, 1);
                    if (!mlir.oraRegionIsNull(catch_region)) {
                        self.encodeStateEffectsInRegion(catch_region);
                    }
                    return;
                }

                if (!self.tryStmtMayEnterCatch(op)) {
                    const try_region = mlir.oraOperationGetRegion(op, 0);
                    if (!mlir.oraRegionIsNull(try_region)) {
                        self.encodeStateEffectsInRegion(try_region);
                    }
                    return;
                }

                if (self.tryGetDirectErrorUnwrapTryPredicate(op, .Current) catch null) |info| {
                    var base_state = self.captureStateSnapshot() catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to capture base state for direct ora.try_stmt summary");
                        return;
                    };
                    defer base_state.deinit(self.allocator);

                    var try_state = StateSnapshot.init(self.allocator);
                    defer try_state.deinit(self.allocator);
                    var catch_state = StateSnapshot.init(self.allocator);
                    defer catch_state.deinit(self.allocator);

                    self.restoreStateSnapshot(&base_state) catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to restore base state for direct ora.try_stmt try-summary");
                        return;
                    };
                    const try_region = mlir.oraOperationGetRegion(op, 0);
                    if (!mlir.oraRegionIsNull(try_region)) {
                        const saved_len = self.return_path_assumptions.items.len;
                        defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
                        self.return_path_assumptions.append(self.allocator, self.encodeNot(info.is_err)) catch {
                            self.recordSoundnessLoss(.inexact_state_summary, "failed to record direct ora.try_stmt success-path assumption");
                            return;
                        };
                        self.encodeStateEffectsInRegion(try_region);
                    }
                    try_state = self.captureStateSnapshot() catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to capture direct ora.try_stmt try-state summary");
                        return;
                    };

                    self.restoreStateSnapshot(&base_state) catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to restore base state for direct ora.try_stmt catch-summary");
                        return;
                    };
                    const catch_region = mlir.oraOperationGetRegion(op, 1);
                    if (!mlir.oraRegionIsNull(catch_region)) {
                        const saved_len = self.return_path_assumptions.items.len;
                        defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
                        self.return_path_assumptions.append(self.allocator, info.is_err) catch {
                            self.recordSoundnessLoss(.inexact_state_summary, "failed to record direct ora.try_stmt catch-path assumption");
                            return;
                        };
                        self.encodeStateEffectsInRegion(catch_region);
                    }
                    catch_state = self.captureStateSnapshot() catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to capture direct ora.try_stmt catch-state summary");
                        return;
                    };

                    self.mergeStateSnapshotsIf(info.is_err, &base_state, &catch_state, &try_state) catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to merge direct ora.try_stmt state summary");
                        return;
                    };
                    return;
                }

                var base_state = self.captureStateSnapshot() catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to capture base state for ora.try_stmt summary");
                    return;
                };
                defer base_state.deinit(self.allocator);

                var try_state = StateSnapshot.init(self.allocator);
                defer try_state.deinit(self.allocator);
                var catch_state = StateSnapshot.init(self.allocator);
                defer catch_state.deinit(self.allocator);

                self.restoreStateSnapshot(&base_state) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to restore base state for ora.try_stmt try-summary");
                    return;
                };
                const try_region = mlir.oraOperationGetRegion(op, 0);
                if (!mlir.oraRegionIsNull(try_region)) {
                    self.encodeStateEffectsInRegion(try_region);
                }
                try_state = self.captureStateSnapshot() catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to capture ora.try_stmt try-state summary");
                    return;
                };

                self.restoreStateSnapshot(&base_state) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to restore base state for ora.try_stmt catch-summary");
                    return;
                };
                const catch_region = mlir.oraOperationGetRegion(op, 1);
                if (!mlir.oraRegionIsNull(catch_region)) {
                    self.encodeStateEffectsInRegion(catch_region);
                }
                catch_state = self.captureStateSnapshot() catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to capture ora.try_stmt catch-state summary");
                    return;
                };

                const branch_condition = self.tryExtractTryRegionCatchPredicate(op, .Current) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to extract branch-conditioned ora.try_stmt catch predicate");
                    return;
                };
                if (branch_condition) |catch_pred| {
                    self.mergeStateSnapshotsIf(catch_pred, &base_state, &catch_state, &try_state) catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to merge branch-conditioned ora.try_stmt state summary");
                        return;
                    };
                    return;
                }

                if (self.stateSnapshotsEquivalent(&try_state, &catch_state)) {
                    self.restoreStateSnapshot(&try_state) catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to restore equivalent ora.try_stmt state summary");
                    };
                    return;
                }

                self.restoreEquivalentTryStateSnapshot(&base_state, &try_state, &catch_state, @intFromPtr(op.ptr)) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to preserve equivalent ora.try_stmt state summary slots");
                    return;
                };
                self.recordSoundnessLoss(.inexact_state_summary, "try state summary is not encoded exactly");
                return;
            }

            if (std.mem.eql(u8, op_name, "ora.switch") or std.mem.eql(u8, op_name, "ora.switch_expr")) {
                if (mlir.oraOperationGetNumOperands(op) < 1) {
                    self.recordSoundnessLoss(.inexact_state_summary, "ora.switch missing scrutinee while encoding state effects");
                    return;
                }

                const scrutinee_value = mlir.oraOperationGetOperand(op, 0);
                const scrutinee = self.encodeValue(scrutinee_value) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to encode ora.switch scrutinee for state summary");
                    return;
                };

                const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
                var metadata = self.getSwitchCaseMetadata(op, num_regions) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to recover ora.switch case metadata for state summary");
                    return;
                };
                defer metadata.deinit(self.allocator);

                var base_state = self.captureStateSnapshot() catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to capture base state for ora.switch summary");
                    return;
                };
                defer base_state.deinit(self.allocator);

                var branch_states = self.allocator.alloc(StateSnapshot, num_regions) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to allocate ora.switch branch summary state");
                    return;
                };
                defer self.allocator.free(branch_states);
                for (branch_states) |*branch_state| branch_state.* = StateSnapshot.init(self.allocator);
                defer {
                    for (branch_states) |*branch_state| branch_state.deinit(self.allocator);
                }

                var branch_conditions = self.allocator.alloc(z3.Z3_ast, num_regions) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to allocate ora.switch branch predicates");
                    return;
                };
                defer self.allocator.free(branch_conditions);

                var remaining = self.encodeBoolConstant(true);
                for (0..num_regions) |region_index| {
                    self.restoreStateSnapshot(&base_state) catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to restore base state for ora.switch branch summary");
                        return;
                    };

                    const raw_predicate = self.buildOraSwitchCasePredicate(
                        scrutinee,
                        metadata.case_kinds,
                        metadata.case_values,
                        metadata.range_starts,
                        metadata.range_ends,
                        region_index,
                    ) catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to encode ora.switch branch predicate for state summary");
                        return;
                    };
                    const effective_predicate = if (metadata.default_case_index != null and metadata.default_case_index.? == @as(i64, @intCast(region_index)))
                        remaining
                    else
                        self.encodeAnd(&.{ remaining, raw_predicate });
                    branch_conditions[region_index] = effective_predicate;

                    const region = mlir.oraOperationGetRegion(op, @intCast(region_index));
                    self.encodeStateEffectsInRegion(region);
                    branch_states[region_index] = self.captureStateSnapshot() catch {
                        self.recordSoundnessLoss(.inexact_state_summary, "failed to capture ora.switch branch state summary");
                        return;
                    };

                    if (metadata.default_case_index == null or metadata.default_case_index.? != @as(i64, @intCast(region_index))) {
                        remaining = self.encodeAnd(&.{ remaining, self.encodeNot(raw_predicate) });
                    }
                }

                self.mergeStateSnapshotsMany(branch_conditions, &base_state, branch_states) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to merge ora.switch branch state summary");
                    return;
                };
                return;
            }

            if (std.mem.eql(u8, op_name, "ora.sstore") or
                std.mem.eql(u8, op_name, "ora.tstore") or
                std.mem.eql(u8, op_name, "ora.map_store") or
                std.mem.eql(u8, op_name, "ora.create") or
                std.mem.eql(u8, op_name, "ora.destroy") or
                std.mem.eql(u8, op_name, "ora.move") or
                std.mem.eql(u8, op_name, "ora.storage.word_store") or
                std.mem.eql(u8, op_name, "ora.storage.range_erase") or
                std.mem.eql(u8, op_name, "memref.store") or
                std.mem.eql(u8, op_name, "func.call") or
                std.mem.eql(u8, op_name, "call") or
                std.mem.eql(u8, op_name, "ora.assert"))
            {
                _ = self.encodeOperation(op) catch {
                    self.recordSoundnessLoss(.inexact_state_summary, "failed to encode state effect operation");
                };
            }
        }

        self.encodeStateEffectsInRegions(op);
    }

    fn encodeStateEffectsInConditionalReturn(
        self: *Encoder,
        op: mlir.MlirOperation,
        next_op: mlir.MlirOperation,
    ) void {
        if (mlir.oraOperationGetNumOperands(op) < 1) {
            self.recordSoundnessLoss(.inexact_state_summary, "ora.conditional_return missing condition while encoding state effects");
            return;
        }

        const condition_value = mlir.oraOperationGetOperand(op, 0);
        const condition = self.encodeValue(condition_value) catch {
            self.recordSoundnessLoss(.inexact_state_summary, "failed to encode ora.conditional_return condition for state summary");
            return;
        };

        var base_state = self.captureStateSnapshot() catch {
            self.recordSoundnessLoss(.inexact_state_summary, "failed to capture base state for ora.conditional_return summary");
            return;
        };
        defer base_state.deinit(self.allocator);

        var then_state = StateSnapshot.init(self.allocator);
        defer then_state.deinit(self.allocator);
        var else_state = StateSnapshot.init(self.allocator);
        defer else_state.deinit(self.allocator);

        self.restoreStateSnapshot(&base_state) catch {
            self.recordSoundnessLoss(.inexact_state_summary, "failed to restore base state for ora.conditional_return then-branch");
            return;
        };
        const then_block = mlir.oraConditionalReturnOpGetThenBlock(op);
        if (!mlir.oraBlockIsNull(then_block)) {
            const saved_len = self.return_path_assumptions.items.len;
            defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
            self.return_path_assumptions.append(self.allocator, self.coerceToBool(condition)) catch {
                self.recordSoundnessLoss(.inexact_state_summary, "failed to record ora.conditional_return then-branch path assumption");
                return;
            };
            self.encodeStateEffectsInBlockFrom(then_block, mlir.oraBlockGetFirstOperation(then_block));
            if (self.blockFallsThrough(then_block) and !mlir.oraOperationIsNull(next_op)) {
                const parent_block = mlir.mlirOperationGetBlock(op);
                if (!mlir.oraBlockIsNull(parent_block)) {
                    self.encodeStateEffectsInBlockFrom(parent_block, next_op);
                }
            }
        }
        then_state = self.captureStateSnapshot() catch {
            self.recordSoundnessLoss(.inexact_state_summary, "failed to capture ora.conditional_return then-branch state summary");
            return;
        };

        self.restoreStateSnapshot(&base_state) catch {
            self.recordSoundnessLoss(.inexact_state_summary, "failed to restore base state for ora.conditional_return else-branch");
            return;
        };
        const else_block = mlir.oraConditionalReturnOpGetElseBlock(op);
        if (!mlir.oraBlockIsNull(else_block)) {
            const saved_len = self.return_path_assumptions.items.len;
            defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
            self.return_path_assumptions.append(self.allocator, z3.Z3_mk_not(self.context.ctx, self.coerceToBool(condition))) catch {
                self.recordSoundnessLoss(.inexact_state_summary, "failed to record ora.conditional_return else-branch path assumption");
                return;
            };
            self.encodeStateEffectsInBlockFrom(else_block, mlir.oraBlockGetFirstOperation(else_block));
            if (self.blockFallsThrough(else_block) and !mlir.oraOperationIsNull(next_op)) {
                const parent_block = mlir.mlirOperationGetBlock(op);
                if (!mlir.oraBlockIsNull(parent_block)) {
                    self.encodeStateEffectsInBlockFrom(parent_block, next_op);
                }
            }
        }
        else_state = self.captureStateSnapshot() catch {
            self.recordSoundnessLoss(.inexact_state_summary, "failed to capture ora.conditional_return else-branch state summary");
            return;
        };

        self.mergeStateSnapshotsIf(condition, &base_state, &then_state, &else_state) catch {
            self.recordSoundnessLoss(.inexact_state_summary, "failed to merge ora.conditional_return branch state summary");
            return;
        };
    }

    fn encodeStateEffectsInBlockFrom(self: *Encoder, block: mlir.MlirBlock, start_op: mlir.MlirOperation) void {
        if (mlir.oraBlockIsNull(block)) return;
        var current = start_op;
        while (!mlir.oraOperationIsNull(current)) {
            const next = mlir.oraOperationGetNextInBlock(current);
            const name_ref = mlir.oraOperationGetName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const op_name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, op_name, "ora.conditional_return")) {
                self.encodeStateEffectsInConditionalReturn(current, next);
                return;
            }

            self.encodeStateEffectsInOperation(current);
            current = next;
        }
    }

    fn encodeStateEffectsInRegion(self: *Encoder, region: mlir.MlirRegion) void {
        if (mlir.oraRegionIsNull(region)) return;
        var block = mlir.oraRegionGetFirstBlock(region);
        while (!mlir.oraBlockIsNull(block)) {
            self.encodeStateEffectsInBlockFrom(block, mlir.oraBlockGetFirstOperation(block));
            block = mlir.oraBlockGetNextInRegion(block);
        }
    }

    fn encodeStateEffectsInRegions(self: *Encoder, op: mlir.MlirOperation) void {
        const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(op));
        for (0..num_regions) |region_idx| {
            const region = mlir.oraOperationGetRegion(op, region_idx);
            self.encodeStateEffectsInRegion(region);
        }
    }

    fn materializeCallSummaryCurrent(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        operands: []const z3.Z3_ast,
    ) EncodeError!void {
        const call_id = @intFromPtr(mlir_op.ptr);
        if (self.materialized_calls.contains(call_id)) return;
        try self.refreshActiveLockFramesFromBlockPrefix(mlir_op);

        const callee = try self.getOpaqueCalleeKey(mlir_op);
        defer self.allocator.free(callee);
        const func_op = self.function_ops.get(callee);
        const num_results: usize = @intCast(mlir.oraOperationGetNumResults(mlir_op));
        const certified_index = try self.certifiedCallee(mlir_op);

        if (func_op) |fop| {
            if (certified_index == null and num_results == 0 and try self.materializeInlineVoidFunctionState(mlir_op, callee, fop, operands)) {
                try self.materialized_calls.put(call_id, {});
                return;
            }
        }

        var write_slots = std.ArrayList([]u8).empty;
        defer {
            for (write_slots.items) |slot_name| self.allocator.free(slot_name);
            write_slots.deinit(self.allocator);
        }
        var read_slots = std.ArrayList([]u8).empty;
        defer {
            for (read_slots.items) |slot_name| self.allocator.free(slot_name);
            read_slots.deinit(self.allocator);
        }
        var writes_unknown = false;
        var reads_unknown = false;
        var declared_modifies_paths = std.ArrayList([]u8).empty;
        defer {
            for (declared_modifies_paths.items) |path| self.allocator.free(path);
            declared_modifies_paths.deinit(self.allocator);
        }
        if (self.verify_state) {
            if (func_op) |fop| {
                const has_tracked_effect_metadata = self.functionHasTrackedEffectMetadata(fop);
                const has_declared_modifies_metadata = self.functionHasDeclaredModifiesMetadata(fop);
                if ((!has_tracked_effect_metadata and !has_declared_modifies_metadata) or self.functionMayWriteTrackedState(fop)) {
                    try self.collectFunctionWriteInfo(fop, &write_slots, &writes_unknown);
                }
                if (has_declared_modifies_metadata) {
                    try self.collectDeclaredModifiesPaths(fop, &declared_modifies_paths);
                }
                if (!has_tracked_effect_metadata or self.functionHasReadEffect(fop)) {
                    try self.collectFunctionReadInfo(fop, &read_slots, &reads_unknown);
                }
                if (writes_unknown) {
                    self.recordSoundnessLoss(.inexact_call_summary, "failed to recover known callee write set exactly");
                }
                if (reads_unknown) {
                    self.recordSoundnessLoss(.inexact_call_summary, "failed to recover known callee read set exactly");
                }
            } else if (self.isNoWriteExternalCall(mlir_op)) {
                // EVM STATICCALL cannot write storage. Result values remain opaque
                // UFs, but current-contract storage is framed instead of degraded.
                try self.seedDeclaredGlobalSlotsForUnresolvedCall(mlir_op, &read_slots);
            } else if (self.isTrustedExternCallerStorageFrame(mlir_op)) {
                // A trusted extern `call fn` summary is an explicit spec boundary:
                // the callee result is constrained by the lowered summary clauses,
                // and current-contract storage is framed as caller-local state.
                // This is intentionally separate from ora.modifies_slots, which
                // comes from a verified function body rather than a trusted extern
                // summary.
                try self.seedDeclaredGlobalSlotsForUnresolvedCall(mlir_op, &read_slots);
            } else if (self.hasActiveLockedCallFrame(mlir_op)) {
                // Runtime @lock evidence permits framing only the active locked
                // storage paths across an otherwise unresolved ordinary CALL.
                // All declared caller storage roots are still modeled as
                // potentially changed; locked paths get explicit frame
                // constraints below.
                try self.seedDeclaredGlobalSlotsForUnresolvedCall(mlir_op, &write_slots);
            } else {
                self.recordSoundnessLoss(.unresolved_callee, "unresolved external callee has no sound state summary");
                try self.seedDeclaredGlobalSlotsForUnresolvedCall(mlir_op, &write_slots);
                writes_unknown = true;
            }
        }

        var slots = std.ArrayList(CallSlotState).empty;
        defer {
            self.freeSlotStates(slots.items);
            slots.deinit(self.allocator);
        }

        if (self.verify_state) {
            var g_it = self.global_map.iterator();
            while (g_it.next()) |entry| {
                try self.appendSlotState(&slots, entry.key_ptr.*, false, func_op);
            }

            for (read_slots.items) |slot_name| {
                try self.appendSlotState(&slots, slot_name, false, func_op);
            }

            for (write_slots.items) |slot_name| {
                try self.appendSlotState(&slots, slot_name, true, func_op);
            }

            if (writes_unknown) {
                for (slots.items) |*slot| {
                    slot.is_write = true;
                }
            }
        }

        self.sortSlotStates(slots.items);

        var result_exprs = try self.allocator.alloc(?z3.Z3_ast, num_results);
        defer self.allocator.free(result_exprs);
        for (0..num_results) |i| result_exprs[i] = null;

        if (certified_index) |index| {
            const provider = self.certified_calls.?;
            const relation = provider.instantiate(provider.data, self, mlir_op, index, operands, slots.items, result_exprs) catch |err| {
                self.noteSoundnessLossAtOp(.inexact_call_summary, mlir_op, @errorName(err));
                return error.UnsupportedOperation;
            };
            self.addObligation(relation.ready);
            // A missing return must not make a failed prefix precondition UNSAT.
            self.addConstraintWithSource(self.encodeImplies(relation.ready, relation.joint), .binding, "certified call joint relation");
            try self.certified_evidence.append(self.allocator, relation.evidence);
        } else if (func_op) |fop| {
            var summarized = false;
            if (!self.functionMayWriteTrackedState(fop) and slots.items.len == 0 and num_results > 0) {
                for (0..num_results) |i| {
                    result_exprs[i] = try self.tryInlinePureCallResult(mlir_op, callee, fop, operands, @intCast(i), .Current);
                    summarized = summarized or (result_exprs[i] != null);
                }
            }
            if (!summarized) {
                summarized = try self.tryInlineFunctionCallSummary(mlir_op, callee, fop, operands, slots.items, result_exprs);
            }
            if (!summarized) {
                if (num_results > 0) {
                    self.recordCalleeResultDegradation(mlir_op, callee, "failed to encode known callee results exactly");
                }
            }
        }

        for (0..num_results) |i| {
            const result_value = mlir.oraOperationGetResult(mlir_op, i);
            const result_type = mlir.oraValueGetType(result_value);
            const result_sort = try self.encodeMLIRType(result_type);
            const encoded = if (result_exprs[i]) |expr|
                expr
            else
                try self.encodeCallResultUFSymbol(callee, operands, slots.items, @intCast(i), result_sort);
            if (func_op != null and result_exprs[i] == null) {
                self.recordCalleeResultDegradation(mlir_op, callee, "known callee result fell back to opaque UF summary");
            }
            const result_id = @intFromPtr(result_value.ptr);
            try self.value_map.put(result_id, encoded);
            if (certified_index != null) try self.bindValue(result_value, encoded);
        }

        if (self.verify_state) {
            for (slots.items, 0..) |slot, slot_idx| {
                const slot_preserved_exactly = slot.is_write and slot.post != null and self.astEquivalent(slot.post.?, slot.pre);
                var post = slot.post orelse slot.pre;
                if (slot.is_write and slot.post == null) {
                    const opaque_path_post = try self.encodeOpaqueModifiesPathPost(
                        callee,
                        slot,
                        operands,
                        slots.items,
                        declared_modifies_paths.items,
                        call_id +% (@as(u64, @intCast(slot_idx + 1)) << 24),
                    );
                    if (opaque_path_post) |path_post| {
                        post = path_post;
                    } else {
                        const covered_by_declared_modifies = Encoder.declaredModifiesCoversRoot(declared_modifies_paths.items, slot.name);
                        if (func_op != null and !covered_by_declared_modifies) {
                            self.recordSoundnessLoss(.inexact_call_summary, "known callee state fell back to opaque UF summary");
                        } else if (func_op != null) {
                            if (Encoder.declaredModifiesPathPrecisePathForRoot(declared_modifies_paths.items, slot.name)) |declared_path| {
                                self.recordPrecisionNoteForCall(
                                    .path_precise_modifies_fallback_unavailable,
                                    mlir_op,
                                    callee,
                                    slot.name,
                                    declared_path,
                                );
                            }
                        }
                        post = try self.encodeCallStateTransitionUFSymbol(callee, slot, operands, slots.items);
                    }
                } else if (!slot.is_write) {
                    self.addConstraintWithSource(
                        z3.Z3_mk_eq(self.context.ctx, post, slot.pre),
                        .frame,
                        "frame condition",
                    );
                }

                if (self.hasActiveLockedCallFrame(mlir_op)) {
                    const call_id_u64: u64 = @intCast(@intFromPtr(mlir_op.ptr));
                    for (self.active_lock_frames.items) |frame| {
                        self.addLockedCallFrameConstraint(frame, slot, post, call_id_u64) catch {
                            self.recordSoundnessLoss(.inexact_call_summary, "failed to encode locked-call frame constraint");
                        };
                    }
                }

                if (self.global_map.getPtr(slot.name)) |existing| {
                    existing.* = post;
                } else {
                    const key = try self.allocator.dupe(u8, slot.name);
                    try self.global_map.put(key, post);
                }
                if (slot.is_write and slot.post != null and !slot_preserved_exactly) {
                    try self.markGlobalSlotWritten(slot.name);
                }
            }
        }

        try self.materialized_calls.put(call_id, {});
    }

    fn resolveCalleeName(self: *Encoder, mlir_op: mlir.MlirOperation) EncodeError!?[]u8 {
        if (self.getStringAttr(mlir_op, "callee")) |callee| {
            return try self.allocator.dupe(u8, callee);
        }

        const printed = mlir.oraOperationPrintToString(mlir_op);
        defer if (printed.data != null) {
            const mlir_c = @import("mlir_c_api");
            mlir_c.freeStringRef(printed);
        };
        if (printed.data == null or printed.length == 0) return null;

        const text = printed.data[0..printed.length];
        const at_pos = std.mem.indexOfScalar(u8, text, '@') orelse return null;
        var end = at_pos + 1;
        while (end < text.len) : (end += 1) {
            const ch = text[end];
            if (!(std.ascii.isAlphanumeric(ch) or ch == '_' or ch == '.' or ch == '$')) {
                break;
            }
        }
        if (end <= at_pos + 1) return null;
        return try self.allocator.dupe(u8, text[at_pos + 1 .. end]);
    }

    fn resolveGlobalNameFromMapOperand(self: *Encoder, value: mlir.MlirValue) ?[]const u8 {
        if (mlir.mlirValueIsABlockArgument(value)) {
            const init_operand = self.tryResolveBlockArgInitOperand(value) orelse return null;
            return self.resolveGlobalNameFromMapOperand(init_operand);
        }
        if (!mlir.oraValueIsAOpResult(value)) return null;
        const owner = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(owner)) return null;

        const name_ref = mlir.oraOperationGetName(owner);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.sload")) {
            return self.getStringAttr(owner, "global");
        }

        // Nested map access: ora.map_get(parent_map, key) — the write
        // targets the root global that the parent map was loaded from.
        if (std.mem.eql(u8, op_name, "ora.map_get")) {
            const num_operands = mlir.oraOperationGetNumOperands(owner);
            if (num_operands < 1) return null;
            const parent_map = mlir.oraOperationGetOperand(owner, 0);
            return self.resolveGlobalNameFromMapOperand(parent_map);
        }

        if (std.mem.eql(u8, op_name, "ora.refinement_to_base") or
            std.mem.eql(u8, op_name, "ora.base_to_refinement") or
            std.mem.eql(u8, op_name, "arith.bitcast") or
            std.mem.eql(u8, op_name, "arith.extui") or
            std.mem.eql(u8, op_name, "arith.extsi") or
            std.mem.eql(u8, op_name, "arith.trunci") or
            std.mem.eql(u8, op_name, "arith.index_cast") or
            std.mem.eql(u8, op_name, "arith.index_castui") or
            std.mem.eql(u8, op_name, "arith.index_castsi") or
            std.mem.eql(u8, op_name, "builtin.unrealized_conversion_cast") or
            std.mem.eql(u8, op_name, "tensor.cast"))
        {
            const num_operands = mlir.oraOperationGetNumOperands(owner);
            if (num_operands < 1) return null;
            const inner = mlir.oraOperationGetOperand(owner, 0);
            return self.resolveGlobalNameFromMapOperand(inner);
        }

        return null;
    }

    fn mapOperandUsesNestedGet(self: *Encoder, value: mlir.MlirValue) bool {
        if (mlir.mlirValueIsABlockArgument(value)) {
            const init_operand = self.tryResolveBlockArgInitOperand(value) orelse return false;
            return self.mapOperandUsesNestedGet(init_operand);
        }
        if (!mlir.oraValueIsAOpResult(value)) return false;
        const owner = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(owner)) return false;

        const name_ref = mlir.oraOperationGetName(owner);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.map_get")) return true;

        if (std.mem.eql(u8, op_name, "ora.refinement_to_base") or
            std.mem.eql(u8, op_name, "ora.base_to_refinement") or
            std.mem.eql(u8, op_name, "arith.bitcast") or
            std.mem.eql(u8, op_name, "arith.extui") or
            std.mem.eql(u8, op_name, "arith.extsi") or
            std.mem.eql(u8, op_name, "arith.trunci") or
            std.mem.eql(u8, op_name, "arith.index_cast") or
            std.mem.eql(u8, op_name, "arith.index_castui") or
            std.mem.eql(u8, op_name, "arith.index_castsi") or
            std.mem.eql(u8, op_name, "builtin.unrealized_conversion_cast") or
            std.mem.eql(u8, op_name, "tensor.cast"))
        {
            const num_operands = mlir.oraOperationGetNumOperands(owner);
            if (num_operands < 1) return false;
            return self.mapOperandUsesNestedGet(mlir.oraOperationGetOperand(owner, 0));
        }

        return false;
    }

    const MapGetAncestor = struct {
        parent_map: mlir.MlirValue,
        key: mlir.MlirValue,
    };

    const ResourcePlaceState = struct {
        root_operand: mlir.MlirValue,
        root_name: ?[]const u8,
        root_name_owned: bool = false,
        root: z3.Z3_ast,
        field_path: []ResourceFieldProjection,
        containers: []z3.Z3_ast,
        keys: []z3.Z3_ast,
        current: z3.Z3_ast,

        fn deinit(self: *ResourcePlaceState, allocator: std.mem.Allocator) void {
            if (self.root_name_owned) {
                if (self.root_name) |name| allocator.free(name);
            }
            allocator.free(self.field_path);
            allocator.free(self.containers);
            allocator.free(self.keys);
        }
    };

    const ResourceFieldProjection = struct {
        name: []const u8,
        source_type: mlir.MlirType,
        source_value: mlir.MlirValue,
    };

    const ResourceRootName = struct {
        name: []const u8,
        owned: bool = false,
    };

    fn getDenseI32ArrayAttr(self: *Encoder, op: mlir.MlirOperation, name: []const u8) ?mlir.MlirAttribute {
        _ = self;
        const attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate(name.ptr, name.len));
        if (mlir.oraAttributeIsNull(attr)) return null;
        if (mlir.oraDenseI32ArrayAttrGetNumElements(attr) == 0) return null;
        return attr;
    }

    fn getOperandSegmentSize(self: *Encoder, op: mlir.MlirOperation, index: usize) ?usize {
        const attr = self.getDenseI32ArrayAttr(op, "operand_segment_sizes") orelse
            self.getDenseI32ArrayAttr(op, "operandSegmentSizes") orelse
            return null;
        if (index >= mlir.oraDenseI32ArrayAttrGetNumElements(attr)) return null;
        const raw = mlir.oraDenseI32ArrayAttrGetElement(attr, index);
        if (raw < 0) return null;
        return @intCast(raw);
    }

    fn collectResourceFieldPathFromPlaceOperand(
        self: *Encoder,
        value: mlir.MlirValue,
        field_path: *std.ArrayList(ResourceFieldProjection),
    ) EncodeError!mlir.MlirValue {
        if (mlir.mlirValueIsABlockArgument(value)) {
            const init_operand = self.tryResolveBlockArgInitOperand(value) orelse return value;
            return try self.collectResourceFieldPathFromPlaceOperand(init_operand, field_path);
        }
        if (!mlir.oraValueIsAOpResult(value)) return value;

        const owner = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(owner)) return value;

        const name_ref = mlir.oraOperationGetName(owner);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.struct_field_extract")) {
            const num_operands = mlir.oraOperationGetNumOperands(owner);
            if (num_operands < 1) return error.UnsupportedOperation;
            const source_value = mlir.oraOperationGetOperand(owner, 0);
            const root = try self.collectResourceFieldPathFromPlaceOperand(source_value, field_path);
            const field_name = self.getStringAttr(owner, "field_name") orelse {
                self.recordSoundnessLoss(.missing_product_metadata, "resource struct-field place missing field_name");
                return error.UnsupportedOperation;
            };
            try field_path.append(self.allocator, .{
                .name = field_name,
                .source_type = mlir.oraValueGetType(source_value),
                .source_value = source_value,
            });
            return root;
        }

        if (std.mem.eql(u8, op_name, "ora.refinement_to_base") or
            std.mem.eql(u8, op_name, "ora.base_to_refinement") or
            std.mem.eql(u8, op_name, "arith.bitcast") or
            std.mem.eql(u8, op_name, "arith.extui") or
            std.mem.eql(u8, op_name, "arith.extsi") or
            std.mem.eql(u8, op_name, "arith.trunci") or
            std.mem.eql(u8, op_name, "arith.index_cast") or
            std.mem.eql(u8, op_name, "arith.index_castui") or
            std.mem.eql(u8, op_name, "arith.index_castsi") or
            std.mem.eql(u8, op_name, "builtin.unrealized_conversion_cast") or
            std.mem.eql(u8, op_name, "tensor.cast"))
        {
            const num_operands = mlir.oraOperationGetNumOperands(owner);
            if (num_operands < 1) return value;
            return try self.collectResourceFieldPathFromPlaceOperand(mlir.oraOperationGetOperand(owner, 0), field_path);
        }

        return value;
    }

    fn encodeResourceFieldPathProjection(
        self: *Encoder,
        op: mlir.MlirOperation,
        base: z3.Z3_ast,
        field_path: []const ResourceFieldProjection,
    ) EncodeError!z3.Z3_ast {
        var current = base;
        for (field_path) |projection| {
            var product = self.getProductSort(projection.source_type) catch |err| switch (err) {
                error.UnsupportedOperation => null,
                else => return err,
            };
            if (product == null) {
                product = self.recoverProductSortFromStructMetadata(
                    op,
                    projection.source_type,
                    projection.source_value,
                    "resource struct-field place missing struct field metadata",
                    "resource struct-field place missing struct field type metadata",
                ) catch |err| switch (err) {
                    error.UnsupportedOperation => null,
                    else => return err,
                };
            }
            const resolved = product orelse return error.UnsupportedOperation;
            const field = resolved.findField(projection.name) orelse return error.UnsupportedOperation;
            current = z3.Z3_mk_app(self.context.ctx, field.projection, 1, &[_]z3.Z3_ast{current});
        }
        return current;
    }

    fn buildResourcePlaceState(
        self: *Encoder,
        op: mlir.MlirOperation,
        operands: []const z3.Z3_ast,
        mode: EncodeMode,
        start: usize,
        len: usize,
        label: []const u8,
        op_id: usize,
    ) EncodeError!ResourcePlaceState {
        if (len == 0 or start + len > operands.len) return error.InvalidOperandCount;

        const place_operand = mlir.oraOperationGetOperand(op, @intCast(start));
        var field_path_list = std.ArrayList(ResourceFieldProjection).empty;
        defer field_path_list.deinit(self.allocator);
        const root_operand = try self.collectResourceFieldPathFromPlaceOperand(place_operand, &field_path_list);
        const root_name = (try self.resolveResourceRootNameFromPlaceOperand(root_operand)) orelse {
            self.recordSoundnessLoss(.unsupported_operation, "resource place does not resolve to a tracked storage root");
            return error.UnsupportedOperation;
        };
        errdefer if (root_name.owned) self.allocator.free(root_name.name);

        const field_path = try self.allocator.dupe(ResourceFieldProjection, field_path_list.items);
        errdefer self.allocator.free(field_path);

        const root = if (field_path.len == 0)
            operands[start]
        else blk: {
            const root_sort = try self.encodeMLIRType(mlir.oraValueGetType(root_operand));
            break :blk if (mode == .Old)
                try self.getOrCreateOldGlobal(root_name.name, root_sort)
            else
                try self.getOrCreateGlobal(root_name.name, root_sort);
        };

        if (len == 1) {
            const current = if (field_path.len == 0)
                root
            else
                try self.encodeResourceFieldPathProjection(op, root, field_path);
            return .{
                .root_operand = root_operand,
                .root_name = root_name.name,
                .root_name_owned = root_name.owned,
                .root = root,
                .field_path = field_path,
                .containers = try self.allocator.alloc(z3.Z3_ast, 0),
                .keys = try self.allocator.alloc(z3.Z3_ast, 0),
                .current = current,
            };
        }

        if (field_path.len != 0) {
            self.recordSoundnessLoss(.unsupported_operation, "resource map-contained struct-field places are not modeled");
            return error.UnsupportedOperation;
        }

        const key_count = len - 1;
        var containers = try self.allocator.alloc(z3.Z3_ast, key_count);
        errdefer self.allocator.free(containers);
        var keys = try self.allocator.alloc(z3.Z3_ast, key_count);
        errdefer self.allocator.free(keys);

        var container = root;
        for (0..key_count) |key_index| {
            const container_sort = z3.Z3_get_sort(self.context.ctx, container);
            if (!self.isArraySort(container_sort)) {
                self.recordSoundnessLoss(.unsupported_operation, "resource map place root is not an SMT array");
                return error.UnsupportedOperation;
            }
            const key_sort = z3.Z3_get_array_sort_domain(self.context.ctx, container_sort);
            const raw_key = operands[start + 1 + key_index];
            const key_operand = mlir.oraOperationGetOperand(op, @intCast(start + 1 + key_index));
            const key_type = mlir.oraValueGetType(key_operand);
            const key = try self.coerceTypedAstToSortOrUndef(raw_key, key_type, key_sort, label, op_id);
            containers[key_index] = container;
            keys[key_index] = key;
            container = self.encodeSelect(container, key);
        }

        return .{
            .root_operand = root_operand,
            .root_name = root_name.name,
            .root_name_owned = root_name.owned,
            .root = root,
            .field_path = field_path,
            .containers = containers,
            .keys = keys,
            .current = container,
        };
    }

    fn buildResourceUpdatedRootFrom(
        self: *Encoder,
        op: mlir.MlirOperation,
        place: *const ResourcePlaceState,
        base_root: z3.Z3_ast,
        new_value: z3.Z3_ast,
    ) EncodeError!z3.Z3_ast {
        const updated_value = if (place.field_path.len == 0)
            new_value
        else
            try self.buildResourceFieldPathUpdate(op, base_root, place.field_path, 0, new_value);

        if (place.keys.len == 0) return updated_value;

        var containers = try self.allocator.alloc(z3.Z3_ast, place.keys.len);
        defer self.allocator.free(containers);

        var container = base_root;
        for (0..place.keys.len) |index| {
            containers[index] = container;
            if (index + 1 < place.keys.len) {
                container = self.encodeSelect(container, place.keys[index]);
            }
        }

        var updated = self.encodeStore(containers[place.keys.len - 1], place.keys[place.keys.len - 1], updated_value);
        var index = place.keys.len - 1;
        while (index > 0) {
            index -= 1;
            updated = self.encodeStore(containers[index], place.keys[index], updated);
        }
        return updated;
    }

    fn buildResourceFieldPathUpdate(
        self: *Encoder,
        op: mlir.MlirOperation,
        base: z3.Z3_ast,
        field_path: []const ResourceFieldProjection,
        index: usize,
        new_value: z3.Z3_ast,
    ) EncodeError!z3.Z3_ast {
        if (index >= field_path.len) return new_value;

        const projection = field_path[index];
        var product = self.getProductSort(projection.source_type) catch |err| switch (err) {
            error.UnsupportedOperation => null,
            else => return err,
        };
        if (product == null) {
            product = self.recoverProductSortFromStructMetadata(
                op,
                projection.source_type,
                projection.source_value,
                "resource struct-field place missing struct field metadata",
                "resource struct-field place missing struct field type metadata",
            ) catch |err| switch (err) {
                error.UnsupportedOperation => null,
                else => return err,
            };
        }
        const resolved = product orelse return error.UnsupportedOperation;

        var args = try self.allocator.alloc(z3.Z3_ast, resolved.fields.len);
        defer self.allocator.free(args);
        for (resolved.fields, 0..) |field, field_index| {
            const current_field = z3.Z3_mk_app(self.context.ctx, field.projection, 1, &[_]z3.Z3_ast{base});
            args[field_index] = if (std.mem.eql(u8, field.name, projection.name))
                try self.buildResourceFieldPathUpdate(op, current_field, field_path, index + 1, new_value)
            else
                current_field;
        }
        return z3.Z3_mk_app(self.context.ctx, resolved.ctor, @intCast(args.len), args.ptr);
    }

    fn buildResourceUpdatedRoot(self: *Encoder, op: mlir.MlirOperation, place: *const ResourcePlaceState, new_value: z3.Z3_ast) EncodeError!z3.Z3_ast {
        return try self.buildResourceUpdatedRootFrom(op, place, place.root, new_value);
    }

    fn applyResourceUpdatedRoot(self: *Encoder, place: *const ResourcePlaceState, updated_root: z3.Z3_ast, mode: EncodeMode) EncodeError!void {
        if (mode != .Current) return;

        const root_operand_id = @intFromPtr(place.root_operand.ptr);
        try self.value_bindings.put(root_operand_id, updated_root);
        try self.value_map.put(root_operand_id, updated_root);

        const root_name = place.root_name orelse {
            self.recordSoundnessLoss(.unsupported_operation, "resource place update has no tracked storage root");
            return error.UnsupportedOperation;
        };
        _ = try self.getOrCreateGlobal(root_name, z3.Z3_get_sort(self.context.ctx, updated_root));
        if (self.global_map.getPtr(root_name)) |existing| {
            existing.* = updated_root;
        } else {
            const global_key = try self.allocator.dupe(u8, root_name);
            try self.global_map.put(global_key, updated_root);
        }
        try self.markGlobalSlotWritten(root_name);
    }

    fn coerceResourceAmount(self: *Encoder, op: mlir.MlirOperation, operands: []const z3.Z3_ast, amount_index: usize, value_sort: z3.Z3_sort, label: []const u8, op_id: usize) EncodeError!z3.Z3_ast {
        if (amount_index >= operands.len) return error.InvalidOperandCount;
        const amount_operand = mlir.oraOperationGetOperand(op, @intCast(amount_index));
        return try self.coerceTypedAstToSortOrUndef(
            operands[amount_index],
            mlir.oraValueGetType(amount_operand),
            value_sort,
            label,
            op_id,
        );
    }

    fn resourceCarrierIsSigned(self: *Encoder, op: mlir.MlirOperation, amount_index: usize) bool {
        const signed_attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate("carrier_signed".ptr, "carrier_signed".len));
        if (!mlir.oraAttributeIsNull(signed_attr)) {
            return mlir.oraBoolAttrGetValue(signed_attr);
        }

        const carrier_attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate("carrier_type".ptr, "carrier_type".len));
        if (!mlir.oraAttributeIsNull(carrier_attr)) {
            const carrier_type = mlir.oraTypeAttrGetValue(carrier_attr);
            if (!mlir.oraTypeIsNull(carrier_type)) {
                return self.isSignedMlirIntegerType(carrier_type);
            }
        }
        const amount_operand = mlir.oraOperationGetOperand(op, @intCast(amount_index));
        const amount_type = mlir.oraValueGetType(amount_operand);
        return self.isSignedMlirIntegerType(amount_type);
    }

    fn encodeResourceBoundaryOp(
        self: *Encoder,
        op: mlir.MlirOperation,
        operands: []const z3.Z3_ast,
        mode: EncodeMode,
        is_create: bool,
    ) EncodeError!z3.Z3_ast {
        if (operands.len < 2) return error.InvalidOperandCount;
        if (!self.verify_state) {
            self.recordSoundnessLoss(.user_disabled_state_verification, "state verification is disabled; resource operations are not modeled");
            return self.encodeBoolConstant(true);
        }

        const op_id = @intFromPtr(op.ptr);
        var place = try self.buildResourcePlaceState(op, operands, mode, 0, operands.len - 1, "resource_place_key", op_id);
        defer place.deinit(self.allocator);

        const value_sort = z3.Z3_get_sort(self.context.ctx, place.current);
        const amount = try self.coerceResourceAmount(op, operands, operands.len - 1, value_sort, "resource_amount", op_id);
        const is_signed = self.resourceCarrierIsSigned(op, operands.len - 1);
        if (is_signed) {
            self.addObligation(self.checkSignedNonNegative(amount));
        }
        const updated_value = if (is_create) blk: {
            if (is_signed) {
                self.addObligation(z3.Z3_mk_not(self.context.ctx, self.checkSignedAddOverflowFromNonNegativeAmount(place.current, amount)));
            } else {
                self.addObligation(z3.Z3_mk_not(self.context.ctx, self.checkAddOverflow(place.current, amount)));
            }
            break :blk z3.Z3_mk_bv_add(self.context.ctx, place.current, amount);
        } else blk: {
            if (is_signed) {
                self.addObligation(z3.Z3_mk_not(self.context.ctx, self.checkSignedSubUnderflowFromNonNegativeAmount(place.current, amount)));
            } else {
                self.addObligation(z3.Z3_mk_not(self.context.ctx, self.checkSubUnderflow(place.current, amount)));
            }
            break :blk z3.Z3_mk_bv_sub(self.context.ctx, place.current, amount);
        };

        const updated_root = try self.buildResourceUpdatedRoot(op, &place, updated_value);
        try self.applyResourceUpdatedRoot(&place, updated_root, mode);
        return self.encodeBoolConstant(true);
    }

    fn resourcePlaceIdentityCondition(self: *Encoder, source: *const ResourcePlaceState, dest: *const ResourcePlaceState) EncodeError!z3.Z3_ast {
        const source_name = source.root_name orelse return error.UnsupportedOperation;
        const dest_name = dest.root_name orelse return error.UnsupportedOperation;
        if (!std.mem.eql(u8, source_name, dest_name)) return self.encodeBoolConstant(false);
        if (!resourceFieldPathsEqual(source.field_path, dest.field_path)) return self.encodeBoolConstant(false);
        if (source.keys.len != dest.keys.len) {
            self.recordSoundnessLoss(.unsupported_operation, "resource move place identities are not comparable");
            return error.UnsupportedOperation;
        }
        if (source.keys.len == 0) return self.encodeBoolConstant(true);

        var predicates = try self.allocator.alloc(z3.Z3_ast, source.keys.len);
        defer self.allocator.free(predicates);
        for (0..source.keys.len) |index| {
            predicates[index] = z3.Z3_mk_eq(self.context.ctx, source.keys[index], dest.keys[index]);
        }
        return self.encodeAnd(predicates);
    }

    fn resourceFieldPathsEqual(source: []const ResourceFieldProjection, dest: []const ResourceFieldProjection) bool {
        if (source.len != dest.len) return false;
        for (source, dest) |lhs, rhs| {
            if (!std.mem.eql(u8, lhs.name, rhs.name)) return false;
        }
        return true;
    }

    fn encodeResourceMoveOp(
        self: *Encoder,
        op: mlir.MlirOperation,
        operands: []const z3.Z3_ast,
        mode: EncodeMode,
    ) EncodeError!z3.Z3_ast {
        if (operands.len < 3) return error.InvalidOperandCount;
        if (!self.verify_state) {
            self.recordSoundnessLoss(.user_disabled_state_verification, "state verification is disabled; resource operations are not modeled");
            return self.encodeBoolConstant(true);
        }

        const source_len = self.getOperandSegmentSize(op, 0) orelse return error.UnsupportedOperation;
        const dest_len = self.getOperandSegmentSize(op, 1) orelse return error.UnsupportedOperation;
        const amount_len = self.getOperandSegmentSize(op, 2) orelse return error.UnsupportedOperation;
        if (source_len == 0 or dest_len == 0 or amount_len != 1 or source_len + dest_len + amount_len != operands.len) {
            return error.InvalidOperandCount;
        }

        const op_id = @intFromPtr(op.ptr);
        var source = try self.buildResourcePlaceState(op, operands, mode, 0, source_len, "resource_source_key", op_id);
        defer source.deinit(self.allocator);
        var dest = try self.buildResourcePlaceState(op, operands, mode, source_len, dest_len, "resource_destination_key", op_id);
        defer dest.deinit(self.allocator);

        const value_sort = z3.Z3_get_sort(self.context.ctx, source.current);
        const amount_index = source_len + dest_len;
        const amount = try self.coerceResourceAmount(op, operands, amount_index, value_sort, "resource_amount", op_id);
        const is_signed = self.resourceCarrierIsSigned(op, amount_index);
        const dest_amount = try self.coerceTypedAstToSortOrUndef(
            amount,
            mlir.oraValueGetType(mlir.oraOperationGetOperand(op, @intCast(amount_index))),
            z3.Z3_get_sort(self.context.ctx, dest.current),
            "resource_destination_amount",
            op_id,
        );

        const same_place = try self.resourcePlaceIdentityCondition(&source, &dest);
        const source_after = z3.Z3_mk_bv_sub(self.context.ctx, source.current, amount);
        const dest_after = z3.Z3_mk_bv_add(self.context.ctx, dest.current, dest_amount);
        if (is_signed) {
            self.addObligation(self.checkSignedNonNegative(amount));
            self.addObligation(z3.Z3_mk_not(self.context.ctx, self.checkSignedSubUnderflowFromNonNegativeAmount(source.current, amount)));
            self.addObligation(self.encodeImplies(self.encodeNot(same_place), z3.Z3_mk_not(self.context.ctx, self.checkSignedAddOverflowFromNonNegativeAmount(dest.current, dest_amount))));
        } else {
            self.addObligation(z3.Z3_mk_not(self.context.ctx, self.checkSubUnderflow(source.current, amount)));
            self.addObligation(self.encodeImplies(self.encodeNot(same_place), z3.Z3_mk_not(self.context.ctx, self.checkAddOverflow(dest.current, dest_amount))));
        }

        const source_name = source.root_name orelse return error.UnsupportedOperation;
        const dest_name = dest.root_name orelse return error.UnsupportedOperation;
        if (!std.mem.eql(u8, source_name, dest_name)) {
            const source_root = try self.buildResourceUpdatedRoot(op, &source, source_after);
            const dest_root = try self.buildResourceUpdatedRoot(op, &dest, dest_after);
            try self.applyResourceUpdatedRoot(&source, source_root, mode);
            try self.applyResourceUpdatedRoot(&dest, dest_root, mode);
            return self.encodeBoolConstant(true);
        }

        const source_root = try self.buildResourceUpdatedRoot(op, &source, source_after);
        const distinct_root = try self.buildResourceUpdatedRootFrom(op, &dest, source_root, dest_after);
        const final_root = self.encodeIte(same_place, source.root, distinct_root);
        try self.applyResourceUpdatedRoot(&source, final_root, mode);
        return self.encodeBoolConstant(true);
    }

    fn isTransparentMapSourceOp(op_name: []const u8) bool {
        return std.mem.eql(u8, op_name, "ora.refinement_to_base") or
            std.mem.eql(u8, op_name, "ora.base_to_refinement") or
            std.mem.eql(u8, op_name, "arith.bitcast") or
            std.mem.eql(u8, op_name, "arith.extui") or
            std.mem.eql(u8, op_name, "arith.extsi") or
            std.mem.eql(u8, op_name, "arith.trunci") or
            std.mem.eql(u8, op_name, "arith.index_cast") or
            std.mem.eql(u8, op_name, "arith.index_castui") or
            std.mem.eql(u8, op_name, "arith.index_castsi") or
            std.mem.eql(u8, op_name, "builtin.unrealized_conversion_cast") or
            std.mem.eql(u8, op_name, "tensor.cast");
    }

    fn tryUpdateNestedGlobalMapStore(
        self: *Encoder,
        map_operand: mlir.MlirValue,
        stored_value: z3.Z3_ast,
        mode: EncodeMode,
    ) EncodeError!void {
        // Collect map_get chain from leaf map operand to root map value.
        var chain = std.ArrayList(MapGetAncestor).empty;
        defer chain.deinit(self.allocator);

        var root_candidate = map_operand;
        while (true) {
            if (mlir.mlirValueIsABlockArgument(root_candidate)) {
                root_candidate = self.tryResolveBlockArgInitOperand(root_candidate) orelse break;
                continue;
            }
            if (!mlir.oraValueIsAOpResult(root_candidate)) break;
            const owner = mlir.oraOpResultGetOwner(root_candidate);
            if (mlir.oraOperationIsNull(owner)) break;

            const name_ref = mlir.oraOperationGetName(owner);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const op_name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];

            if (std.mem.eql(u8, op_name, "ora.map_get")) {
                const num_operands = mlir.oraOperationGetNumOperands(owner);
                if (num_operands < 2) break;
                const parent_map = mlir.oraOperationGetOperand(owner, 0);
                const key = mlir.oraOperationGetOperand(owner, 1);
                try chain.append(self.allocator, .{ .parent_map = parent_map, .key = key });
                root_candidate = parent_map;
                continue;
            }

            if (isTransparentMapSourceOp(op_name)) {
                const num_operands = mlir.oraOperationGetNumOperands(owner);
                if (num_operands < 1) break;
                root_candidate = mlir.oraOperationGetOperand(owner, 0);
                continue;
            }

            break;
        }

        if (chain.items.len == 0) {
            self.recordSoundnessLoss(.inexact_state_summary, "nested map store summary could not recover map_get chain");
            return;
        }
        const global_name = self.resolveGlobalNameFromMapOperand(root_candidate) orelse {
            self.recordSoundnessLoss(.inexact_state_summary, "nested map store summary could not resolve root global");
            return;
        };

        // Rebuild parent stores from leaf -> root:
        // updated_leaf, then store into each parent map_get site.
        var updated = stored_value;
        var updated_type = mlir.oraValueGetType(map_operand);
        for (chain.items) |ancestor| {
            const parent_map_ast = try self.encodeValueWithMode(ancestor.parent_map, mode);
            const parent_sort = z3.Z3_get_sort(self.context.ctx, parent_map_ast);
            if (!self.isArraySort(parent_sort)) {
                self.recordSoundnessLoss(.inexact_state_summary, "nested map store summary parent is not an array sort");
                return;
            }

            const key_sort = z3.Z3_get_array_sort_domain(self.context.ctx, parent_sort);
            const value_sort = z3.Z3_get_array_sort_range(self.context.ctx, parent_sort);
            const raw_key = try self.encodeValueWithMode(ancestor.key, mode);
            const key_type = mlir.oraValueGetType(ancestor.key);
            const parent_key = try self.coerceTypedAstToSortOrUndef(
                raw_key,
                key_type,
                key_sort,
                "nested_map_parent_key",
                @intFromPtr(ancestor.parent_map.ptr),
            );
            const parent_value = if (mlir.oraTypeIsNull(updated_type))
                try self.soundnessLossUndef(value_sort, "nested_map_parent_value", @intFromPtr(ancestor.parent_map.ptr), .missing_type_metadata, "missing nested map parent value type metadata")
            else
                try self.coerceTypedAstToSortOrUndef(
                    updated,
                    updated_type,
                    value_sort,
                    "nested_map_parent_value",
                    @intFromPtr(ancestor.parent_map.ptr),
                );

            updated = self.encodeStore(parent_map_ast, parent_key, parent_value);
            updated_type = mlir.oraValueGetType(ancestor.parent_map);
        }

        if (self.global_map.getPtr(global_name)) |existing| {
            existing.* = updated;
        } else {
            const global_key = try self.allocator.dupe(u8, global_name);
            try self.global_map.put(global_key, updated);
        }
        try self.markGlobalSlotWritten(global_name);
    }

    fn extractRegionYield(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        region_index: u32,
        result_index: u32,
        mode: EncodeMode,
    ) EncodeError!?z3.Z3_ast {
        const region = mlir.oraOperationGetRegion(mlir_op, region_index);
        if (mlir.oraRegionIsNull(region)) return null;
        const block = mlir.oraRegionGetFirstBlock(region);
        if (mlir.oraBlockIsNull(block)) return null;

        var current = mlir.oraBlockGetFirstOperation(block);
        while (!mlir.oraOperationIsNull(current)) {
            const name_ref = self.getOperationName(current);
            defer @import("mlir_c_api").freeStringRef(name_ref);
            const name = if (name_ref.data == null or name_ref.length == 0)
                ""
            else
                name_ref.data[0..name_ref.length];
            if (std.mem.eql(u8, name, "scf.yield") or std.mem.eql(u8, name, "ora.yield")) {
                const num_operands: u32 = @intCast(mlir.oraOperationGetNumOperands(current));
                if (num_operands > result_index) {
                    const value = mlir.oraOperationGetOperand(current, result_index);
                    return try self.encodeValueWithMode(value, mode);
                }
                return null;
            }
            current = mlir.oraOperationGetNextInBlock(current);
        }
        return null;
    }

    fn getSwitchCaseAttrValues(self: *Encoder, op: mlir.MlirOperation, name: []const u8) EncodeError![]i64 {
        const attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate(name.ptr, name.len));
        if (mlir.oraAttributeIsNull(attr)) return try self.allocator.alloc(i64, 0);

        const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(attr));
        var values = try self.allocator.alloc(i64, count);
        for (0..count) |i| {
            values[i] = mlir.oraIntegerAttrGetValueSInt(mlir.oraArrayAttrGetElement(attr, i));
        }
        return values;
    }

    fn getSwitchDefaultCaseIndex(_: *Encoder, op: mlir.MlirOperation) ?i64 {
        const attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate("default_case_index".ptr, "default_case_index".len));
        if (mlir.oraAttributeIsNull(attr)) return null;
        return mlir.oraIntegerAttrGetValueSInt(attr);
    }

    fn getSwitchCaseMetadata(self: *Encoder, op: mlir.MlirOperation, num_regions: usize) EncodeError!SwitchCaseMetadata {
        var metadata = SwitchCaseMetadata{
            .case_kinds = try self.allocator.alloc(i64, num_regions),
            .case_values = try self.allocator.alloc(i64, num_regions),
            .range_starts = try self.allocator.alloc(i64, num_regions),
            .range_ends = try self.allocator.alloc(i64, num_regions),
            .default_case_index = null,
        };
        errdefer metadata.deinit(self.allocator);

        @memset(metadata.case_kinds, 0);
        @memset(metadata.case_values, 0);
        @memset(metadata.range_starts, 0);
        @memset(metadata.range_ends, 0);

        const attr_case_kinds = try self.getSwitchCaseAttrValues(op, "case_kinds");
        defer self.allocator.free(attr_case_kinds);
        const attr_case_values = try self.getSwitchCaseAttrValues(op, "case_values");
        defer self.allocator.free(attr_case_values);
        const attr_range_starts = try self.getSwitchCaseAttrValues(op, "range_starts");
        defer self.allocator.free(attr_range_starts);
        const attr_range_ends = try self.getSwitchCaseAttrValues(op, "range_ends");
        defer self.allocator.free(attr_range_ends);
        const attr_default = self.getSwitchDefaultCaseIndex(op);

        if (attr_case_kinds.len >= num_regions) {
            @memcpy(metadata.case_kinds, attr_case_kinds[0..num_regions]);
            if (attr_case_values.len >= num_regions) @memcpy(metadata.case_values, attr_case_values[0..num_regions]);
            if (attr_range_starts.len >= num_regions) @memcpy(metadata.range_starts, attr_range_starts[0..num_regions]);
            if (attr_range_ends.len >= num_regions) @memcpy(metadata.range_ends, attr_range_ends[0..num_regions]);
            metadata.default_case_index = attr_default;
            return metadata;
        }

        try self.parseSwitchCaseMetadataFromPrint(op, &metadata);
        return metadata;
    }

    fn extractRegionYieldGuarded(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        region_index: u32,
        result_index: u32,
        mode: EncodeMode,
        guard: z3.Z3_ast,
    ) EncodeError!?z3.Z3_ast {
        const saved_len = self.return_path_assumptions.items.len;
        defer self.return_path_assumptions.shrinkRetainingCapacity(saved_len);
        try self.return_path_assumptions.append(self.allocator, guard);
        return try self.extractRegionYield(mlir_op, region_index, result_index, mode);
    }

    fn parseSwitchCaseMetadataFromPrint(self: *Encoder, op: mlir.MlirOperation, metadata: *SwitchCaseMetadata) EncodeError!void {
        const printed = mlir.oraOperationPrintToString(op);
        defer if (printed.data != null) @import("mlir_c_api").freeStringRef(printed);
        if (printed.data == null or printed.length == 0) return error.UnsupportedOperation;

        var case_index: usize = 0;
        var lines = std.mem.splitScalar(u8, printed.data[0..printed.length], '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (std.mem.startsWith(u8, trimmed, "case ")) {
                if (case_index >= metadata.case_kinds.len) break;
                const body = trimmed["case ".len..];
                const arrow_index = std.mem.indexOf(u8, body, "=>") orelse continue;
                const pattern = std.mem.trim(u8, body[0..arrow_index], " \t");
                if (std.mem.indexOf(u8, pattern, "...")) |range_index| {
                    metadata.case_kinds[case_index] = 1;
                    metadata.range_starts[case_index] = try self.parseSwitchPatternInt(pattern[0..range_index]);
                    metadata.range_ends[case_index] = try self.parseSwitchPatternInt(pattern[range_index + 3 ..]);
                } else {
                    metadata.case_kinds[case_index] = 0;
                    metadata.case_values[case_index] = try self.parseSwitchPatternInt(pattern);
                }
                case_index += 1;
            } else if (std.mem.startsWith(u8, trimmed, "else =>")) {
                if (case_index >= metadata.case_kinds.len) break;
                metadata.case_kinds[case_index] = 2;
                metadata.default_case_index = @intCast(case_index);
                case_index += 1;
            }
        }

        if (case_index < metadata.case_kinds.len) return error.UnsupportedOperation;
    }

    fn parseSwitchPatternInt(_: *Encoder, text: []const u8) EncodeError!i64 {
        const trimmed = std.mem.trim(u8, text, " \t");
        if (std.mem.eql(u8, trimmed, "true")) return 1;
        if (std.mem.eql(u8, trimmed, "false")) return 0;
        return std.fmt.parseInt(i64, trimmed, 10) catch error.UnsupportedOperation;
    }

    fn buildOraSwitchCasePredicate(
        self: *Encoder,
        scrutinee: z3.Z3_ast,
        case_kinds: []const i64,
        case_values: []const i64,
        range_starts: []const i64,
        range_ends: []const i64,
        case_index: usize,
    ) EncodeError!z3.Z3_ast {
        if (case_index >= case_kinds.len) return error.UnsupportedOperation;
        const sort = z3.Z3_get_sort(self.context.ctx, scrutinee);
        return switch (case_kinds[case_index]) {
            0 => blk: {
                if (case_index >= case_values.len) return error.UnsupportedOperation;
                const case_value = try self.encodeScalarValueForSort(case_values[case_index], sort);
                break :blk self.encodeComparisonOp(.Eq, scrutinee, case_value);
            },
            1 => blk: {
                if (case_index >= range_starts.len or case_index >= range_ends.len) return error.UnsupportedOperation;
                const start_value = try self.encodeScalarValueForSort(range_starts[case_index], sort);
                const end_value = try self.encodeScalarValueForSort(range_ends[case_index], sort);
                const lower = self.encodeComparisonOp(.Ge, scrutinee, start_value);
                const upper = self.encodeComparisonOp(.Le, scrutinee, end_value);
                break :blk self.encodeAnd(&.{ lower, upper });
            },
            2 => self.encodeBoolConstant(true),
            else => error.UnsupportedOperation,
        };
    }

    fn getOperationName(_: *Encoder, op: mlir.MlirOperation) mlir.MlirStringRef {
        return mlir.oraOperationGetName(op);
    }

    fn hasAttribute(_: *Encoder, op: mlir.MlirOperation, name: []const u8) bool {
        const attr_name_ref = mlir.oraStringRefCreate(name.ptr, name.len);
        const attr = mlir.oraOperationGetAttributeByName(op, attr_name_ref);
        return !mlir.oraAttributeIsNull(attr);
    }

    fn shouldUseOpaqueImportedSummary(self: *Encoder, op: mlir.MlirOperation) bool {
        if (!self.summary_only_imported_calls or !self.hasAttribute(op, "ora.imported_call")) return false;

        // Imported calls default to summary boundaries only when the lowering
        // attached a verifier contract that the opaque path can consume. Pure
        // imported helpers without such metadata still use exact body inlining.
        if (self.hasAttribute(op, "ora.trusted_extern_frame")) return true;

        const owned_callee = self.resolveCalleeName(op) catch return false;
        defer if (owned_callee) |callee| self.allocator.free(callee);
        const callee = owned_callee orelse return false;
        const func_op = self.function_ops.get(callee) orelse return false;
        return self.functionHasDeclaredModifiesMetadata(func_op);
    }

    fn getStringAttr(_: *Encoder, op: mlir.MlirOperation, name: []const u8) ?[]const u8 {
        const attr_name_ref = mlir.oraStringRefCreate(name.ptr, name.len);
        const attr = mlir.oraOperationGetAttributeByName(op, attr_name_ref);
        if (mlir.oraAttributeIsNull(attr)) return null;
        const value = mlir.oraStringAttrGetValue(attr);
        if (value.data == null or value.length == 0) return null;
        return value.data[0..value.length];
    }

    fn getBoolAttr(_: *Encoder, op: mlir.MlirOperation, name: []const u8) ?bool {
        const attr_name_ref = mlir.oraStringRefCreate(name.ptr, name.len);
        const attr = mlir.oraOperationGetAttributeByName(op, attr_name_ref);
        if (mlir.oraAttributeIsNull(attr)) return null;
        return mlir.oraBoolAttrGetValue(attr);
    }

    fn sourceFactIdForSummaryOp(op: mlir.MlirOperation) ?u32 {
        const name = "ora.source_fact_id";
        const attr = mlir.oraOperationGetAttributeByName(op, mlir.oraStringRefCreate(name.ptr, name.len));
        if (mlir.oraAttributeIsNull(attr)) return null;
        const value = mlir.oraIntegerAttrGetValueSInt(attr);
        if (value < 0) return null;
        return std.math.cast(u32, value);
    }

    const MlirPrintCollector = struct {
        allocator: std.mem.Allocator,
        buffer: std.ArrayList(u8),
        failed: bool = false,
    };

    fn printMlirChunk(value: mlir.MlirStringRef, user_data: ?*anyopaque) callconv(.c) void {
        const collector: *MlirPrintCollector = @ptrCast(@alignCast(user_data orelse return));
        if (value.data == null or value.length == 0) return;
        collector.buffer.appendSlice(collector.allocator, value.data[0..value.length]) catch {
            collector.failed = true;
        };
    }

    fn printMlirTypeOwned(self: *Encoder, ty: mlir.MlirType) ![]u8 {
        var collector = MlirPrintCollector{
            .allocator = self.allocator,
            .buffer = std.ArrayList(u8).empty,
        };
        errdefer collector.buffer.deinit(self.allocator);
        mlir.mlirTypePrint(ty, printMlirChunk, &collector);
        if (collector.failed) {
            self.recordSoundnessLoss(.missing_type_metadata, "failed to collect printed MLIR type");
        }
        return try collector.buffer.toOwnedSlice(self.allocator);
    }

    fn printMlirAttributeOwned(self: *Encoder, attr: mlir.MlirAttribute) ![]u8 {
        var collector = MlirPrintCollector{
            .allocator = self.allocator,
            .buffer = std.ArrayList(u8).empty,
        };
        errdefer collector.buffer.deinit(self.allocator);
        mlir.mlirAttributePrint(attr, printMlirChunk, &collector);
        return try collector.buffer.toOwnedSlice(self.allocator);
    }

    fn parseStructTypeName(type_text: []const u8) ?[]const u8 {
        const trimmed = std.mem.trim(u8, type_text, " \t\n\r");
        const prefix = "!ora.struct<";
        if (!std.mem.startsWith(u8, trimmed, prefix) or trimmed.len <= prefix.len or trimmed[trimmed.len - 1] != '>') {
            return null;
        }
        const body = trimmed[prefix.len .. trimmed.len - 1];
        if (std.mem.indexOfScalar(u8, body, '"')) |first_quote| {
            const rest = body[first_quote + 1 ..];
            if (std.mem.indexOfScalar(u8, rest, '"')) |second_quote| {
                const quoted = rest[0..second_quote];
                if (quoted.len > 0) return quoted;
            }
        }
        const inner = std.mem.trim(u8, body, " \t\n\r\"");
        if (inner.len == 0) return null;
        return inner;
    }

    fn parseEnumTypeName(type_text: []const u8) ?[]const u8 {
        const trimmed = std.mem.trim(u8, type_text, " \t\n\r");
        const prefix = "!ora.enum<";
        if (!std.mem.startsWith(u8, trimmed, prefix) or trimmed.len <= prefix.len or trimmed[trimmed.len - 1] != '>') {
            return null;
        }
        const body = trimmed[prefix.len .. trimmed.len - 1];
        if (std.mem.indexOfScalar(u8, body, '"')) |first_quote| {
            const rest = body[first_quote + 1 ..];
            if (std.mem.indexOfScalar(u8, rest, '"')) |second_quote| {
                const quoted = rest[0..second_quote];
                if (quoted.len > 0) return quoted;
            }
        }
        const separator = std.mem.indexOfAny(u8, body, ",:") orelse body.len;
        const inner = std.mem.trim(u8, body[0..separator], " \t\n\r\"@");
        if (inner.len == 0) return null;
        return inner;
    }

    fn resolveRegisteredEnumName(self: *Encoder, query: []const u8) ?[]const u8 {
        if (self.enum_decl_ops.contains(query)) return query;

        const trimmed = std.mem.trim(u8, query, " \t\n\r\"@");
        if (trimmed.len > 0 and self.enum_decl_ops.contains(trimmed)) return trimmed;

        if (std.mem.lastIndexOfAny(u8, trimmed, ".:")) |sep| {
            const suffix = trimmed[sep + 1 ..];
            if (suffix.len > 0 and self.enum_decl_ops.contains(suffix)) return suffix;
        }

        var it = self.enum_decl_ops.iterator();
        while (it.next()) |entry| {
            const registered = entry.key_ptr.*;
            if (registered.len > 0 and std.mem.endsWith(u8, trimmed, registered)) return registered;
            if (registered.len > 0 and std.mem.indexOf(u8, trimmed, registered) != null) return registered;
        }
        return null;
    }

    fn resolveRegisteredStructName(self: *Encoder, query: []const u8) ?[]const u8 {
        if (self.struct_decl_ops.contains(query) or self.struct_field_names_csv.contains(query)) {
            return query;
        }

        if (std.mem.lastIndexOfAny(u8, query, ".:")) |sep| {
            const suffix = query[sep + 1 ..];
            if (suffix.len > 0 and (self.struct_decl_ops.contains(suffix) or self.struct_field_names_csv.contains(suffix))) {
                return suffix;
            }
        }

        var it = self.struct_decl_ops.iterator();
        while (it.next()) |entry| {
            const registered = entry.key_ptr.*;
            if (std.mem.endsWith(u8, query, registered) or std.mem.endsWith(u8, registered, query)) {
                return registered;
            }
        }

        var field_it = self.struct_field_names_csv.iterator();
        while (field_it.next()) |entry| {
            const registered = entry.key_ptr.*;
            if (std.mem.endsWith(u8, query, registered) or std.mem.endsWith(u8, registered, query)) {
                return registered;
            }
        }

        return null;
    }

    fn lookupStructFieldNames(self: *Encoder, ty: mlir.MlirType) !?[]const u8 {
        const type_text = try self.printMlirTypeOwned(ty);
        defer self.allocator.free(type_text);
        if (self.struct_field_names_csv.get(type_text)) |direct| return direct;
        const parsed_name = parseStructTypeName(type_text) orelse return null;
        const struct_name = self.resolveRegisteredStructName(parsed_name) orelse parsed_name;
        return self.struct_field_names_csv.get(struct_name);
    }

    fn lookupStructFieldNamesInScope(
        self: *Encoder,
        scope_op: mlir.MlirOperation,
        ty: mlir.MlirType,
    ) !?[]u8 {
        const field_count = mlir.oraStructTypeGetFieldCountInScope(scope_op, ty);
        if (field_count == 0) return null;

        var csv_builder = std.ArrayList(u8).empty;
        defer csv_builder.deinit(self.allocator);

        for (0..field_count) |i| {
            const field_ref = mlir.oraStructTypeGetFieldNameInScope(scope_op, ty, i);
            if (field_ref.data == null or field_ref.length == 0) return null;
            if (csv_builder.items.len > 0) try csv_builder.append(self.allocator, ',');
            try csv_builder.appendSlice(self.allocator, field_ref.data[0..field_ref.length]);
        }

        if (csv_builder.items.len == 0) return null;
        return try csv_builder.toOwnedSlice(self.allocator);
    }

    fn blockFallsThrough(self: *Encoder, block: mlir.MlirBlock) bool {
        _ = self;
        if (mlir.oraBlockIsNull(block)) return true;
        var current = mlir.oraBlockGetFirstOperation(block);
        var last: mlir.MlirOperation = .{ .ptr = null };
        while (!mlir.oraOperationIsNull(current)) {
            last = current;
            current = mlir.oraOperationGetNextInBlock(current);
        }
        if (mlir.oraOperationIsNull(last)) return true;
        const name_ref = mlir.oraOperationGetName(last);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];
        return !(std.mem.eql(u8, name, "ora.return") or std.mem.eql(u8, name, "func.return"));
    }

    fn lookupStructFieldType(self: *Encoder, ty: mlir.MlirType, index: usize) !mlir.MlirType {
        const type_text = try self.printMlirTypeOwned(ty);
        defer self.allocator.free(type_text);
        const struct_decl = blk: {
            if (self.struct_decl_ops.get(type_text)) |direct| break :blk direct;
            const parsed_name = parseStructTypeName(type_text) orelse return .{ .ptr = null };
            const struct_name = self.resolveRegisteredStructName(parsed_name) orelse parsed_name;
            break :blk self.struct_decl_ops.get(struct_name) orelse return .{ .ptr = null };
        };
        var field_types_attr = mlir.oraOperationGetAttributeByName(struct_decl, mlir.oraStringRefCreate("ora.field_types", 15));
        if (mlir.oraAttributeIsNull(field_types_attr)) {
            field_types_attr = mlir.oraOperationGetAttributeByName(struct_decl, mlir.oraStringRefCreate("ora.param_types", 15));
        }
        if (mlir.oraAttributeIsNull(field_types_attr)) return .{ .ptr = null };
        const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(field_types_attr));
        if (index >= count) return .{ .ptr = null };
        const field_type_attr = mlir.oraArrayAttrGetElement(field_types_attr, index);
        if (mlir.oraAttributeIsNull(field_type_attr)) return .{ .ptr = null };
        const field_type_text = try self.printMlirAttributeOwned(field_type_attr);
        defer self.allocator.free(field_type_text);
        var type_slice = std.mem.trim(u8, field_type_text, " \t\n\r");
        const type_prefix = "type<";
        if (std.mem.startsWith(u8, type_slice, type_prefix) and type_slice.len > type_prefix.len and type_slice[type_slice.len - 1] == '>') {
            type_slice = type_slice[type_prefix.len .. type_slice.len - 1];
        }
        return mlir.mlirTypeParseGet(mlir.mlirTypeGetContext(ty), mlir.oraStringRefCreate(type_slice.ptr, type_slice.len));
    }

    fn lookupStructFieldTypeInScope(
        self: *Encoder,
        scope_op: mlir.MlirOperation,
        ty: mlir.MlirType,
        index: usize,
    ) mlir.MlirType {
        _ = self;
        return mlir.oraStructTypeGetFieldTypeInScope(scope_op, ty, index);
    }

    fn buildFieldNamesCsvFromAttr(self: *Encoder, attr: mlir.MlirAttribute) !?[]u8 {
        if (mlir.oraAttributeIsNull(attr)) return null;

        const direct = mlir.oraStringAttrGetValue(attr);
        if (direct.data != null and direct.length > 0) {
            const copy = try self.allocator.dupe(u8, direct.data[0..direct.length]);
            return copy;
        }

        var csv_builder = std.ArrayList(u8).empty;
        defer csv_builder.deinit(self.allocator);

        const count: usize = @intCast(mlir.oraArrayAttrGetNumElements(attr));
        if (count == 0) return null;
        for (0..count) |i| {
            const field_attr = mlir.oraArrayAttrGetElement(attr, i);
            if (mlir.oraAttributeIsNull(field_attr)) continue;
            const field_ref = mlir.oraStringAttrGetValue(field_attr);
            if (field_ref.data == null or field_ref.length == 0) continue;
            if (csv_builder.items.len > 0) try csv_builder.append(self.allocator, ',');
            try csv_builder.appendSlice(self.allocator, field_ref.data[0..field_ref.length]);
        }
        if (csv_builder.items.len == 0) return null;
        const csv = try csv_builder.toOwnedSlice(self.allocator);
        return csv;
    }

    fn mergeRecoveredFieldNames(
        self: *Encoder,
        lhs: ?[]u8,
        rhs: ?[]u8,
    ) !?[]u8 {
        if (lhs == null) return rhs;
        if (rhs == null) return lhs;

        const lhs_csv = lhs.?;
        const rhs_csv = rhs.?;
        if (std.mem.eql(u8, lhs_csv, rhs_csv)) {
            self.allocator.free(rhs_csv);
            return lhs_csv;
        }

        self.allocator.free(lhs_csv);
        self.allocator.free(rhs_csv);
        return null;
    }

    fn mergeRecoveredFieldTypes(
        self: *Encoder,
        lhs: mlir.MlirType,
        rhs: mlir.MlirType,
    ) mlir.MlirType {
        _ = self;
        if (mlir.oraTypeIsNull(lhs)) return rhs;
        if (mlir.oraTypeIsNull(rhs)) return lhs;
        if (mlir.mlirTypeEqual(lhs, rhs)) return lhs;
        return .{ .ptr = null };
    }

    fn tryResolveBlockArgInitOperand(self: *Encoder, value: mlir.MlirValue) ?mlir.MlirValue {
        _ = self;
        if (!mlir.mlirValueIsABlockArgument(value)) return null;

        const owner_block = mlir.mlirBlockArgumentGetOwner(value);
        if (mlir.oraBlockIsNull(owner_block)) return null;

        const parent_op = mlir.mlirBlockGetParentOperation(owner_block);
        if (mlir.oraOperationIsNull(parent_op)) return null;

        const arg_no: usize = @intCast(mlir.mlirBlockArgumentGetArgNumber(value));
        const name_ref = mlir.oraOperationGetName(parent_op);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "scf.while")) {
            const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(parent_op));
            if (arg_no < num_operands) {
                return mlir.oraOperationGetOperand(parent_op, @intCast(arg_no));
            }
            return null;
        }

        if (std.mem.eql(u8, op_name, "scf.for")) {
            if (arg_no == 0) return null;
            const init_operand_index = arg_no + 2;
            const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(parent_op));
            if (init_operand_index < num_operands) {
                return mlir.oraOperationGetOperand(parent_op, @intCast(init_operand_index));
            }
            return null;
        }

        return null;
    }

    fn tryLookupStructFieldNamesFromBlockArg(self: *Encoder, value: mlir.MlirValue) EncodeError!?[]u8 {
        const init_operand = self.tryResolveBlockArgInitOperand(value) orelse return null;
        return try self.tryLookupStructFieldNamesFromValue(init_operand);
    }

    fn tryLookupStructFieldTypeFromBlockArg(self: *Encoder, value: mlir.MlirValue, index: usize) EncodeError!mlir.MlirType {
        const init_operand = self.tryResolveBlockArgInitOperand(value) orelse return .{ .ptr = null };
        return try self.tryLookupStructFieldTypeFromValue(init_operand, index);
    }

    fn tryLookupStructFieldNamesFromValue(self: *Encoder, value: mlir.MlirValue) !?[]u8 {
        if (!mlir.oraValueIsAOpResult(value)) {
            if (mlir.mlirValueIsABlockArgument(value)) {
                return try self.tryLookupStructFieldNamesFromBlockArg(value);
            }
            return null;
        }
        const owner = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(owner)) return null;

        const name_ref = mlir.oraOperationGetName(owner);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.struct_init")) {
            const names_attr = mlir.oraOperationGetAttributeByName(owner, mlir.oraStringRefCreate("ora.field_names", 15));
            if (try self.buildFieldNamesCsvFromAttr(names_attr)) |csv| return csv;
            return try self.lookupStructFieldNamesInScope(owner, mlir.oraValueGetType(value));
        }

        if (std.mem.eql(u8, op_name, "ora.struct_instantiate")) {
            if (self.getStringAttr(owner, "struct_name")) |struct_name| {
                if (self.struct_field_names_csv.get(struct_name)) |csv| {
                    const copy = try self.allocator.dupe(u8, csv);
                    return copy;
                }
            }
            const names_attr = mlir.oraOperationGetAttributeByName(owner, mlir.oraStringRefCreate("ora.field_names", 15));
            if (try self.buildFieldNamesCsvFromAttr(names_attr)) |csv| return csv;
            return try self.lookupStructFieldNamesInScope(owner, mlir.oraValueGetType(value));
        }

        if (std.mem.eql(u8, op_name, "ora.struct_field_update")) {
            return try self.tryLookupStructFieldNamesFromValue(mlir.oraOperationGetOperand(owner, 0));
        }

        if (std.mem.eql(u8, op_name, "func.call") or std.mem.eql(u8, op_name, "call")) {
            const callee = self.resolveCalleeName(owner) catch return null;
            defer if (callee) |name| self.allocator.free(name);
            const func_op = if (callee) |name| self.function_ops.get(name) else null;
            if (func_op) |known_func| {
                const result_index = self.getResultIndex(owner, value) orelse return null;
                if (try self.extractFunctionReturnValue(known_func, result_index)) |returned_value| {
                    return try self.tryLookupStructFieldNamesFromValue(returned_value);
                }
                return try self.tryLookupStructFieldNamesFromFunctionReturn(known_func, result_index);
            }
        }

        if (std.mem.eql(u8, op_name, "scf.if")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            const then_value = (try self.extractRegionYieldValue(owner, 0, result_index)) orelse return null;
            const else_value = (try self.extractRegionYieldValue(owner, 1, result_index)) orelse return null;
            const then_csv = try self.tryLookupStructFieldNamesFromValue(then_value);
            const else_csv = try self.tryLookupStructFieldNamesFromValue(else_value);
            return try self.mergeRecoveredFieldNames(then_csv, else_csv);
        }

        if (std.mem.eql(u8, op_name, "scf.execute_region")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            const yielded_value = (try self.extractRegionYieldValue(owner, 0, result_index)) orelse return null;
            return try self.tryLookupStructFieldNamesFromValue(yielded_value);
        }

        if (std.mem.eql(u8, op_name, "scf.for")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            const yielded_value = self.extractScfForYieldValue(owner, result_index) orelse return null;
            return try self.tryLookupStructFieldNamesFromValue(yielded_value);
        }

        if (std.mem.eql(u8, op_name, "scf.while")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            const yielded_value = self.extractScfWhileYieldValue(owner, result_index) orelse return null;
            return try self.tryLookupStructFieldNamesFromValue(yielded_value);
        }

        if (std.mem.eql(u8, op_name, "ora.switch_expr") or std.mem.eql(u8, op_name, "ora.switch")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(owner));
            var recovered: ?[]u8 = null;
            for (0..num_regions) |region_index| {
                const branch_value = (try self.extractRegionYieldValue(owner, @intCast(region_index), result_index)) orelse continue;
                const branch_csv = try self.tryLookupStructFieldNamesFromValue(branch_value);
                recovered = try self.mergeRecoveredFieldNames(recovered, branch_csv);
                if (recovered == null and branch_csv != null) return null;
            }
            return recovered;
        }

        if (std.mem.eql(u8, op_name, "ora.try_stmt")) {
            const result_index = self.getResultIndex(owner, value) orelse return null;
            const try_value = (try self.extractRegionYieldValue(owner, 0, result_index)) orelse return null;
            const catch_value = (try self.extractRegionYieldValue(owner, 1, result_index)) orelse return null;
            const try_csv = try self.tryLookupStructFieldNamesFromValue(try_value);
            const catch_csv = try self.tryLookupStructFieldNamesFromValue(catch_value);
            return try self.mergeRecoveredFieldNames(try_csv, catch_csv);
        }

        return null;
    }

    fn tryLookupStructFieldTypeFromValue(self: *Encoder, value: mlir.MlirValue, index: usize) !mlir.MlirType {
        if (!mlir.oraValueIsAOpResult(value)) {
            if (mlir.mlirValueIsABlockArgument(value)) {
                return try self.tryLookupStructFieldTypeFromBlockArg(value, index);
            }
            return .{ .ptr = null };
        }
        const owner = mlir.oraOpResultGetOwner(value);
        if (mlir.oraOperationIsNull(owner)) return .{ .ptr = null };

        const name_ref = mlir.oraOperationGetName(owner);
        defer @import("mlir_c_api").freeStringRef(name_ref);
        const op_name = if (name_ref.data == null or name_ref.length == 0)
            ""
        else
            name_ref.data[0..name_ref.length];

        if (std.mem.eql(u8, op_name, "ora.struct_init") or std.mem.eql(u8, op_name, "ora.struct_instantiate")) {
            const num_operands: usize = @intCast(mlir.oraOperationGetNumOperands(owner));
            if (index >= num_operands) return .{ .ptr = null };
            return mlir.oraValueGetType(mlir.oraOperationGetOperand(owner, @intCast(index)));
        }

        if (std.mem.eql(u8, op_name, "ora.struct_field_update")) {
            const field_names_csv = try self.tryLookupStructFieldNamesFromValue(value);
            defer if (field_names_csv) |csv| self.allocator.free(csv);

            const updated_field_name = self.getStringAttr(owner, "field_name") orelse return .{ .ptr = null };
            if (field_names_csv) |csv| {
                var it = std.mem.splitScalar(u8, csv, ',');
                var field_idx: usize = 0;
                while (it.next()) |part| : (field_idx += 1) {
                    const trimmed = std.mem.trim(u8, part, " \t\n\r");
                    if (!std.mem.eql(u8, trimmed, updated_field_name)) continue;
                    if (field_idx == index) {
                        return mlir.oraValueGetType(mlir.oraOperationGetOperand(owner, 1));
                    }
                    break;
                }
            }
            return try self.tryLookupStructFieldTypeFromValue(mlir.oraOperationGetOperand(owner, 0), index);
        }

        if (std.mem.eql(u8, op_name, "func.call") or std.mem.eql(u8, op_name, "call")) {
            const callee = self.resolveCalleeName(owner) catch return .{ .ptr = null };
            defer if (callee) |name| self.allocator.free(name);
            const func_op = if (callee) |name| self.function_ops.get(name) else null;
            if (func_op) |known_func| {
                const result_index = self.getResultIndex(owner, value) orelse return .{ .ptr = null };
                if (try self.extractFunctionReturnValue(known_func, result_index)) |returned_value| {
                    return try self.tryLookupStructFieldTypeFromValue(returned_value, index);
                }
                return try self.tryLookupStructFieldTypeFromFunctionReturn(known_func, result_index, index);
            }
        }

        if (std.mem.eql(u8, op_name, "scf.if")) {
            const result_index = self.getResultIndex(owner, value) orelse return .{ .ptr = null };
            const then_value = (try self.extractRegionYieldValue(owner, 0, result_index)) orelse return .{ .ptr = null };
            const else_value = (try self.extractRegionYieldValue(owner, 1, result_index)) orelse return .{ .ptr = null };
            return self.mergeRecoveredFieldTypes(
                try self.tryLookupStructFieldTypeFromValue(then_value, index),
                try self.tryLookupStructFieldTypeFromValue(else_value, index),
            );
        }

        if (std.mem.eql(u8, op_name, "scf.execute_region")) {
            const result_index = self.getResultIndex(owner, value) orelse return .{ .ptr = null };
            const yielded_value = (try self.extractRegionYieldValue(owner, 0, result_index)) orelse return .{ .ptr = null };
            return try self.tryLookupStructFieldTypeFromValue(yielded_value, index);
        }

        if (std.mem.eql(u8, op_name, "scf.for")) {
            const result_index = self.getResultIndex(owner, value) orelse return .{ .ptr = null };
            const yielded_value = self.extractScfForYieldValue(owner, result_index) orelse return .{ .ptr = null };
            return try self.tryLookupStructFieldTypeFromValue(yielded_value, index);
        }

        if (std.mem.eql(u8, op_name, "scf.while")) {
            const result_index = self.getResultIndex(owner, value) orelse return .{ .ptr = null };
            const yielded_value = self.extractScfWhileYieldValue(owner, result_index) orelse return .{ .ptr = null };
            return try self.tryLookupStructFieldTypeFromValue(yielded_value, index);
        }

        if (std.mem.eql(u8, op_name, "ora.switch_expr") or std.mem.eql(u8, op_name, "ora.switch")) {
            const result_index = self.getResultIndex(owner, value) orelse return .{ .ptr = null };
            const num_regions: usize = @intCast(mlir.oraOperationGetNumRegions(owner));
            var recovered: mlir.MlirType = .{ .ptr = null };
            for (0..num_regions) |region_index| {
                const branch_value = (try self.extractRegionYieldValue(owner, @intCast(region_index), result_index)) orelse continue;
                recovered = self.mergeRecoveredFieldTypes(
                    recovered,
                    try self.tryLookupStructFieldTypeFromValue(branch_value, index),
                );
                if (mlir.oraTypeIsNull(recovered)) return .{ .ptr = null };
            }
            return recovered;
        }

        if (std.mem.eql(u8, op_name, "ora.try_stmt")) {
            const result_index = self.getResultIndex(owner, value) orelse return .{ .ptr = null };
            const try_value = (try self.extractRegionYieldValue(owner, 0, result_index)) orelse return .{ .ptr = null };
            const catch_value = (try self.extractRegionYieldValue(owner, 1, result_index)) orelse return .{ .ptr = null };
            return self.mergeRecoveredFieldTypes(
                try self.tryLookupStructFieldTypeFromValue(try_value, index),
                try self.tryLookupStructFieldTypeFromValue(catch_value, index),
            );
        }

        return .{ .ptr = null };
    }

    fn resolveFieldNameForIndex(self: *Encoder, field_names_csv: ?[]const u8, index: usize) ![]u8 {
        if (field_names_csv) |csv| {
            var it = std.mem.splitScalar(u8, csv, ',');
            var idx: usize = 0;
            while (it.next()) |part| {
                if (idx == index) {
                    const trimmed = std.mem.trim(u8, part, " \t\n\r");
                    if (trimmed.len > 0) {
                        return self.allocator.dupe(u8, trimmed);
                    }
                    break;
                }
                idx += 1;
            }
        }
        return std.fmt.allocPrint(self.allocator, "field_{d}", .{index});
    }

    fn coerceToBool(self: *Encoder, ast: z3.Z3_ast) z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, ast);
        const kind = z3.Z3_get_sort_kind(self.context.ctx, sort);
        if (kind == z3.Z3_BOOL_SORT) return ast;
        if (kind == z3.Z3_BV_SORT) {
            const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, sort);
            return z3.Z3_mk_not(self.context.ctx, z3.Z3_mk_eq(self.context.ctx, ast, zero));
        }
        self.recordSoundnessLoss(.unsupported_sort_coercion, "coerceToBool on non-bool non-bv sort");
        return ast;
    }

    pub fn coerceBoolean(self: *Encoder, ast: z3.Z3_ast) z3.Z3_ast {
        return self.coerceToBool(ast);
    }

    fn collectUncacheableValueKeys(
        self: *Encoder,
        map: *const std.AutoHashMap(u64, z3.Z3_ast),
        keys: *std.ArrayList(u64),
    ) !void {
        var it = map.iterator();
        while (it.next()) |entry| {
            const value = mlir.MlirValue{ .ptr = @ptrFromInt(entry.key_ptr.*) };
            if (!self.valueIsCacheable(value)) {
                try keys.append(self.allocator, entry.key_ptr.*);
            }
        }
    }

    pub fn invalidateValueCaches(self: *Encoder) void {
        var remove_keys = std.ArrayList(u64).empty;
        defer remove_keys.deinit(self.allocator);

        self.collectUncacheableValueKeys(&self.value_map, &remove_keys) catch {
            self.value_map.clearRetainingCapacity();
            self.value_map_old.clearRetainingCapacity();
            return;
        };
        self.collectUncacheableValueKeys(&self.value_map_old, &remove_keys) catch {
            self.value_map.clearRetainingCapacity();
            self.value_map_old.clearRetainingCapacity();
            return;
        };

        for (remove_keys.items) |key| {
            _ = self.value_map.remove(key);
            _ = self.value_map_old.remove(key);
        }
    }

    pub fn encodeScalarValueForSort(self: *Encoder, value: i64, sort: z3.Z3_sort) EncodeError!z3.Z3_ast {
        const kind = z3.Z3_get_sort_kind(self.context.ctx, sort);
        if (kind == z3.Z3_BOOL_SORT) {
            return self.encodeBoolConstant(value != 0);
        }
        if (kind == z3.Z3_BV_SORT) {
            const width = z3.Z3_get_bv_sort_size(self.context.ctx, sort);
            return self.encodeIntegerConstant(self.normalizeSignedIntToWidth(value, width), width);
        }
        return error.UnsupportedOperation;
    }

    fn quantifiedVarSortFromTypeString(self: *Encoder, type_name: []const u8) EncodeError!z3.Z3_sort {
        if (std.mem.eql(u8, type_name, "bool")) {
            return z3.Z3_mk_bool_sort(self.context.ctx);
        }
        if (std.mem.eql(u8, type_name, "address")) {
            return self.mkBitVectorSort(160);
        }
        if (std.mem.eql(u8, type_name, "string")) {
            return self.byteSequenceSort();
        }
        if (std.mem.eql(u8, type_name, "bytes")) {
            return self.byteSequenceSort();
        }

        if (type_name.len >= 2 and (type_name[0] == 'u' or type_name[0] == 'i')) {
            const digits = type_name[1..];
            for (digits) |byte| {
                if (byte < '0' or byte > '9') {
                    self.recordSoundnessLoss(.missing_type_metadata, "ora.quantified binder integer type has malformed width");
                    return error.UnsupportedOperation;
                }
            }
            const width = std.fmt.parseInt(u32, digits, 10) catch {
                self.recordSoundnessLoss(.missing_type_metadata, "ora.quantified binder integer type width is out of range");
                return error.UnsupportedOperation;
            };
            if (width == 0) {
                self.recordSoundnessLoss(.missing_type_metadata, "ora.quantified binder integer type has zero width");
                return error.UnsupportedOperation;
            }
            return self.mkBitVectorSort(width);
        }

        self.recordSoundnessLoss(.unsupported_operation, "unsupported quantified binder type");
        return error.UnsupportedOperation;
    }

    fn requiredQuantifiedStringAttr(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        primary_name: []const u8,
        fallback_name: []const u8,
        missing_detail: []const u8,
    ) EncodeError![]const u8 {
        return self.getStringAttr(mlir_op, primary_name) orelse
            self.getStringAttr(mlir_op, fallback_name) orelse {
            self.recordSoundnessLoss(.missing_type_metadata, missing_detail);
            return error.UnsupportedOperation;
        };
    }

    fn encodeQuantifiedOp(self: *Encoder, mlir_op: mlir.MlirOperation, mode: EncodeMode) EncodeError!z3.Z3_ast {
        const num_operands = mlir.oraOperationGetNumOperands(mlir_op);
        if (num_operands < 1) return error.InvalidOperandCount;
        const quantifier = try self.requiredQuantifiedStringAttr(
            mlir_op,
            "quantifier",
            "ora.quantifier",
            "ora.quantified missing quantifier attribute",
        );
        const variable = try self.requiredQuantifiedStringAttr(
            mlir_op,
            "variable",
            "ora.bound_variable",
            "ora.quantified missing variable attribute",
        );
        const variable_type = try self.requiredQuantifiedStringAttr(
            mlir_op,
            "variable_type",
            "ora.variable_type",
            "ora.quantified missing variable_type attribute",
        );
        const quantifier_is_exists = if (std.ascii.eqlIgnoreCase(quantifier, "exists"))
            true
        else if (std.ascii.eqlIgnoreCase(quantifier, "forall"))
            false
        else {
            self.recordSoundnessLoss(.unsupported_operation, "ora.quantified unsupported quantifier attribute");
            return error.UnsupportedOperation;
        };

        const var_sort = try self.quantifiedVarSortFromTypeString(variable_type);
        const bound_var = try self.mkVariable(variable, var_sort);
        try self.pushQuantifiedBinding(variable, bound_var);
        defer self.popQuantifiedBinding();

        const body_value = mlir.oraOperationGetOperand(mlir_op, num_operands - 1);
        var quantified_body = self.coerceToBool(try self.encodeValueWithMode(body_value, mode));

        if (num_operands > 1) {
            const condition_value = mlir.oraOperationGetOperand(mlir_op, 0);
            const condition = self.coerceToBool(try self.encodeValueWithMode(condition_value, mode));
            if (quantifier_is_exists) {
                quantified_body = z3.Z3_mk_and(self.context.ctx, 2, &[_]z3.Z3_ast{ condition, quantified_body });
            } else {
                quantified_body = z3.Z3_mk_implies(self.context.ctx, condition, quantified_body);
            }
        }

        var bounds = [_]z3.Z3_app{z3.Z3_to_app(self.context.ctx, bound_var)};
        const no_patterns_reason = "user quantified expression trigger inference is not implemented yet";
        if (quantifier_is_exists) {
            return try self.mkQuantifier(.exists, &bounds, .{ .no_patterns = .{ .reason = no_patterns_reason } }, quantified_body);
        }
        return try self.mkQuantifier(.forall, &bounds, .{ .no_patterns = .{ .reason = no_patterns_reason } }, quantified_body);
    }

    fn bitMaskForWidth(_: *Encoder, width: u32) u256 {
        if (width == 0) return 0;
        if (width >= 256) return std.math.maxInt(u256);
        return (@as(u256, 1) << @intCast(width)) - 1;
    }

    fn normalizeUnsignedToWidth(self: *Encoder, value: u256, width: u32) u256 {
        return value & self.bitMaskForWidth(width);
    }

    fn negateModuloWidth(self: *Encoder, abs_value: u256, width: u32) u256 {
        const mask = self.bitMaskForWidth(width);
        const narrowed = abs_value & mask;
        if (narrowed == 0) return 0;
        return ((~narrowed) +% 1) & mask;
    }

    fn normalizeSignedIntToWidth(self: *Encoder, value: i64, width: u32) u256 {
        if (value >= 0) {
            return self.normalizeUnsignedToWidth(@intCast(value), width);
        }
        const signed_wide: i128 = value;
        const abs_wide: i128 = -signed_wide;
        const abs_u128: u128 = @intCast(abs_wide);
        return self.negateModuloWidth(@intCast(abs_u128), width);
    }

    fn parseLiteralToWidth(self: *Encoder, literal: []const u8, width: u32) ?u256 {
        if (literal.len == 0) return null;
        var negative = false;
        var body = literal;

        if (body[0] == '-') {
            negative = true;
            body = body[1..];
        }
        if (body.len == 0) return null;

        var base: u8 = 10;
        if (body.len >= 2 and body[0] == '0' and (body[1] == 'x' or body[1] == 'X')) {
            base = 16;
            body = body[2..];
            if (body.len == 0) return null;
        }

        const parsed = std.fmt.parseUnsigned(u256, body, base) catch return null;
        if (negative) return self.negateModuloWidth(parsed, width);
        return self.normalizeUnsignedToWidth(parsed, width);
    }

    fn coerceAstToSeqIndexInt(self: *Encoder, ast: z3.Z3_ast, signed: bool) z3.Z3_ast {
        const sort = z3.Z3_get_sort(self.context.ctx, ast);
        return switch (z3.Z3_get_sort_kind(self.context.ctx, sort)) {
            z3.Z3_BV_SORT => z3.Z3_mk_bv2int(self.context.ctx, ast, signed),
            else => ast,
        };
    }

    fn byteSequenceSort(self: *Encoder) z3.Z3_sort {
        return z3.Z3_mk_seq_sort(self.context.ctx, self.mkBitVectorSort(8));
    }

    fn byteSequenceLengthBvDecl(self: *Encoder) z3.Z3_func_decl {
        const symbol = z3.Z3_mk_string_symbol(self.context.ctx, "ora_byte_sequence_len_bv");
        var domain = [_]z3.Z3_sort{self.byteSequenceSort()};
        return z3.Z3_mk_func_decl(self.context.ctx, symbol, 1, &domain, self.mkBitVectorSort(256));
    }

    fn encodeByteSequenceLengthBv(self: *Encoder, seq_ast: z3.Z3_ast) z3.Z3_ast {
        const decl = self.byteSequenceLengthBvDecl();
        return z3.Z3_mk_app(self.context.ctx, decl, 1, &[_]z3.Z3_ast{seq_ast});
    }

    fn addByteSequenceLengthFact(self: *Encoder, seq_ast: z3.Z3_ast, len: usize) EncodeError!void {
        const actual = self.encodeByteSequenceLengthBv(seq_ast);
        const expected = try self.encodeIntegerConstant(@intCast(len), 256);
        const fact = z3.Z3_mk_eq(self.context.ctx, actual, expected);
        self.addGlobalConstraintWithSource(fact, .env_assume, "environment assumption (concrete byte-sequence length)");
    }

    fn addByteSequenceConcatLengthFact(self: *Encoder, result: z3.Z3_ast, lhs: z3.Z3_ast, rhs: z3.Z3_ast) EncodeError!void {
        const actual = self.encodeByteSequenceLengthBv(result);
        const lhs_len = self.encodeByteSequenceLengthBv(lhs);
        const rhs_len = self.encodeByteSequenceLengthBv(rhs);
        const expected = z3.Z3_mk_bv_add(self.context.ctx, lhs_len, rhs_len);
        const fact = z3.Z3_mk_eq(self.context.ctx, actual, expected);
        self.addGlobalConstraintWithSource(fact, .env_assume, "environment assumption (byte-sequence concat length)");
    }

    fn addByteSequenceSliceLengthFact(self: *Encoder, result: z3.Z3_ast, len_bv: z3.Z3_ast) EncodeError!void {
        const actual = self.encodeByteSequenceLengthBv(result);
        const expected = self.coerceAstToSort(len_bv, self.mkBitVectorSort(256));
        const fact = z3.Z3_mk_eq(self.context.ctx, actual, expected);
        self.addGlobalConstraintWithSource(fact, .env_assume, "environment assumption (byte-sequence slice length)");
    }

    fn encodeByteSequenceConcat(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast) EncodeError!z3.Z3_ast {
        var operands = [_]z3.Z3_ast{ lhs, rhs };
        const result = z3.Z3_mk_seq_concat(self.context.ctx, operands.len, &operands);
        try self.addByteSequenceLengthBound(result);
        try self.addByteSequenceConcatLengthFact(result, lhs, rhs);
        return result;
    }

    fn encodeByteSequenceSlice(self: *Encoder, seq_ast: z3.Z3_ast, offset_bv: z3.Z3_ast, len_bv: z3.Z3_ast) EncodeError!z3.Z3_ast {
        const offset = self.coerceAstToSeqIndexInt(offset_bv, false);
        const len = self.coerceAstToSeqIndexInt(len_bv, false);
        const result = z3.Z3_mk_seq_extract(self.context.ctx, seq_ast, offset, len);
        try self.addByteSequenceLengthBound(result);
        // This helper is for verified slice-style ops: callers must establish
        // offset/length bounds before relying on the projected u256 length.
        try self.addByteSequenceSliceLengthFact(result, len_bv);
        return result;
    }

    fn tryGetConstantByteSequenceLength(self: *Encoder, value: mlir.MlirValue) EncodeError!?usize {
        if (!mlir.oraValueIsAOpResult(value)) return null;
        const owner = mlir.oraOpResultGetOwner(value);
        if (self.operationNameEq(owner, "ora.string.constant")) {
            const bytes = self.getStringAttr(owner, "value") orelse return null;
            return bytes.len;
        }
        if (self.operationNameEq(owner, "ora.bytes.constant")) {
            const literal = self.getStringAttr(owner, "value") orelse return null;
            return try self.decodedBytesHexLiteralLength(literal);
        }
        return null;
    }

    fn decodedBytesHexLiteralLength(_: *Encoder, literal: []const u8) EncodeError!usize {
        var hex = literal;
        if (hex.len >= 2 and hex[0] == '0' and (hex[1] == 'x' or hex[1] == 'X')) {
            hex = hex[2..];
        }
        if (hex.len % 2 != 0) return error.UnsupportedOperation;
        return hex.len / 2;
    }

    fn encodeByteSequence(self: *Encoder, bytes: []const u8) EncodeError!z3.Z3_ast {
        const seq_sort = self.byteSequenceSort();
        var current = z3.Z3_mk_seq_empty(self.context.ctx, seq_sort);
        const u8_sort = self.mkBitVectorSort(8);
        var operands: [2]z3.Z3_ast = undefined;

        for (bytes) |byte| {
            const byte_ast = z3.Z3_mk_unsigned_int64(self.context.ctx, byte, u8_sort);
            const unit_ast = z3.Z3_mk_seq_unit(self.context.ctx, byte_ast);
            operands = .{ current, unit_ast };
            current = z3.Z3_mk_seq_concat(self.context.ctx, 2, &operands);
        }

        try self.addByteSequenceLengthFact(current, bytes.len);
        return current;
    }

    fn decodeBytesHexLiteral(self: *Encoder, literal: []const u8) EncodeError![]u8 {
        var hex = literal;
        if (hex.len >= 2 and hex[0] == '0' and (hex[1] == 'x' or hex[1] == 'X')) {
            hex = hex[2..];
        }

        if (hex.len % 2 != 0) return error.UnsupportedOperation;

        const decoded = try self.allocator.alloc(u8, hex.len / 2);
        errdefer self.allocator.free(decoded);

        var i: usize = 0;
        while (i < hex.len) : (i += 2) {
            const hi = std.fmt.charToDigit(hex[i], 16) catch return error.UnsupportedOperation;
            const lo = std.fmt.charToDigit(hex[i + 1], 16) catch return error.UnsupportedOperation;
            decoded[i / 2] = @as(u8, @intCast((hi << 4) | lo));
        }

        return decoded;
    }

    fn parseConstAttrValue(self: *Encoder, attr: mlir.MlirAttribute, width: u32) ?u256 {
        if (mlir.oraAttributeIsNull(attr)) return null;
        const str = mlir.oraStringAttrGetValue(attr);
        if (str.data != null and str.length > 0) {
            const slice = str.data[0..str.length];
            return self.parseLiteralToWidth(slice, width);
        }
        const int_str = mlir.oraIntegerAttrGetValueString(attr);
        defer if (int_str.data != null) @import("mlir_c_api").freeStringRef(int_str);
        if (int_str.data != null and int_str.length > 0) {
            const slice = int_str.data[0..int_str.length];
            return self.parseLiteralToWidth(slice, width);
        }
        return self.normalizeSignedIntToWidth(mlir.oraIntegerAttrGetValueSInt(attr), width);
    }

    /// Get comparison predicate from MLIR operation
    fn getCmpPredicate(self: *Encoder, mlir_op: mlir.MlirOperation) EncodeError!u32 {
        // extract predicate from arith.cmpi attributes
        // the predicate attribute contains the comparison type (eq, ne, ult, ule, ugt, uge, etc.)
        const attr_name_ref = mlir.oraStringRefCreate("predicate".ptr, "predicate".len);
        const attr = mlir.oraOperationGetAttributeByName(mlir_op, attr_name_ref);
        if (mlir.oraAttributeIsNull(attr)) {
            self.recordSoundnessLoss(.unsupported_operation, "arith.cmpi missing predicate");
            return error.UnsupportedOperation;
        }

        // get the integer value of the predicate
        const predicate = mlir.oraIntegerAttrGetValueSInt(attr);
        // mlir predicate values: 0=eq, 1=ne, 2=slt, 3=sle, 4=sgt, 5=sge, 6=ult, 7=ule, 8=ugt, 9=uge
        // we use unsigned comparisons for EVM (u256), so map signed to unsigned if needed
        // predicate values are always non-negative, so safe to cast
        return @intCast(predicate);
    }

    /// Get constant value from MLIR constant operation
    fn getConstantValue(self: *Encoder, mlir_op: mlir.MlirOperation, width: u32) u256 {
        // extract constant value from arith.constant attributes
        // the value attribute contains the integer constant
        const attr_name_ref = mlir.oraStringRefCreate("value".ptr, "value".len);
        const attr = mlir.oraOperationGetAttributeByName(mlir_op, attr_name_ref);
        return self.parseConstAttrValue(attr, width) orelse blk: {
            self.recordSoundnessLoss(.internal_encoding_failure, "failed to decode constant value");
            break :blk 0;
        };
    }

    /// Encode MLIR arithmetic operation (arith.addi, arith.subi, etc.)
    pub fn encodeArithOp(self: *Encoder, op_name: []const u8, operands: []const z3.Z3_ast, mlir_op: mlir.MlirOperation) !z3.Z3_ast {
        if (operands.len < 2) {
            return error.UnsupportedOperation;
        }

        const lhs = operands[0];
        const rhs = operands[1];

        const arith_op = if (std.mem.eql(u8, op_name, "arith.addi"))
            ArithmeticOp.Add
        else if (std.mem.eql(u8, op_name, "arith.subi"))
            ArithmeticOp.Sub
        else if (std.mem.eql(u8, op_name, "arith.muli"))
            ArithmeticOp.Mul
        else if (std.mem.eql(u8, op_name, "arith.divui"))
            ArithmeticOp.DivUnsigned
        else if (std.mem.eql(u8, op_name, "arith.divsi"))
            ArithmeticOp.DivSigned
        else if (std.mem.eql(u8, op_name, "arith.remui"))
            ArithmeticOp.RemUnsigned
        else if (std.mem.eql(u8, op_name, "arith.remsi"))
            ArithmeticOp.RemSigned
        else {
            return error.UnsupportedOperation;
        };

        const guard_internal = if (self.getStringAttr(mlir_op, "ora.guard_internal")) |value|
            std.mem.eql(u8, value, "true")
        else
            false;
        const source_safety_asserted = self.getBoolAttr(mlir_op, "ora.arithmetic_safety_asserted") orelse false;
        if (!guard_internal and !source_safety_asserted) {
            // For arith.* ops, only emit div-by-zero obligations here.
            // Overflow obligations for add/sub/mul are emitted by ora.assert ops
            // that the MLIR lowering places alongside checked arithmetic.
            // Wrapping operators (+%, -%, *%) don't have ora.assert, so they
            // correctly get no overflow obligation.
            switch (arith_op) {
                .DivUnsigned, .DivSigned, .RemUnsigned, .RemSigned => {
                    const non_zero = z3.Z3_mk_not(self.context.ctx, self.checkDivByZero(rhs));
                    self.addObligation(non_zero);
                },
                else => {},
            }
        }
        return self.encodeArithmeticOp(arith_op, lhs, rhs);
    }

    fn getTypeBitWidth(_: *Encoder, ty: mlir.MlirType) ?u32 {
        if (mlir.oraTypeIsIntegerType(ty)) {
            const builtin = mlir.oraTypeToBuiltin(ty);
            return @intCast(mlir.oraIntegerTypeGetWidth(builtin));
        }
        if (mlir.oraTypeIsAInteger(ty)) {
            return @intCast(mlir.oraIntegerTypeGetWidth(ty));
        }
        const type_ctx = mlir.mlirTypeGetContext(ty);
        const index_ty = mlir.oraIndexTypeCreate(type_ctx);
        if (!mlir.oraTypeIsNull(index_ty) and mlir.oraTypeEqual(ty, index_ty)) {
            return 256;
        }
        return null;
    }

    fn isSignedMlirIntegerType(_: *Encoder, ty: mlir.MlirType) bool {
        if (mlir.oraTypeIsIntegerType(ty) or mlir.oraTypeIsAInteger(ty)) {
            return mlir.oraIntegerTypeIsSigned(ty);
        }
        return false;
    }

    fn isSignedBitPatternType(self: *Encoder, ty: mlir.MlirType) bool {
        if (mlir.oraTypeIsAddressType(ty)) return false;
        return self.isSignedMlirIntegerType(ty);
    }

    fn encodeUnaryIntCast(
        self: *Encoder,
        mlir_op: mlir.MlirOperation,
        op_name: []const u8,
        operands: []const z3.Z3_ast,
    ) !z3.Z3_ast {
        if (operands.len < 1) return error.InvalidOperandCount;
        const operand_value = mlir.oraOperationGetOperand(mlir_op, 0);
        const operand_type = mlir.oraValueGetType(operand_value);
        const result_value = mlir.oraOperationGetResult(mlir_op, 0);
        const result_type = mlir.oraValueGetType(result_value);

        const result_sort = try self.encodeMLIRTypeForSymbol(result_type);
        const op_id = @intFromPtr(mlir_op.ptr);
        const in_width = self.getTypeBitWidth(operand_type) orelse return try self.soundnessLossUndef(result_sort, "cast_width", op_id, .missing_type_metadata, "failed to determine operand cast width");
        const out_width = self.getTypeBitWidth(result_type) orelse return try self.soundnessLossUndef(result_sort, "cast_width", op_id, .missing_type_metadata, "failed to determine result cast width");
        if (in_width == out_width) return operands[0];

        // Convert Bool sort to BitVec<1> if needed (Z3_mk_zero_ext/sign_ext require bitvector operands)
        var operand = operands[0];
        const sort = z3.Z3_get_sort(self.context.ctx, operand);
        const kind = z3.Z3_get_sort_kind(self.context.ctx, sort);
        if (kind == z3.Z3_BOOL_SORT) {
            // Convert bool to bitvector<1>: ite(bool, bv1(1), bv1(0))
            const bv1_sort = self.mkBitVectorSort(1);
            const one = z3.Z3_mk_unsigned_int64(self.context.ctx, 1, bv1_sort);
            const zero = z3.Z3_mk_unsigned_int64(self.context.ctx, 0, bv1_sort);
            operand = z3.Z3_mk_ite(self.context.ctx, operand, one, zero);
        }

        if (out_width > in_width) {
            const extend = out_width - in_width;
            const is_signed = std.mem.eql(u8, op_name, "arith.extsi") or std.mem.eql(u8, op_name, "arith.index_castsi");
            return if (is_signed)
                z3.Z3_mk_sign_ext(self.context.ctx, extend, operand)
            else
                z3.Z3_mk_zero_ext(self.context.ctx, extend, operand);
        }

        const high: u32 = out_width - 1;
        return z3.Z3_mk_extract(self.context.ctx, high, 0, operand);
    }

    fn extendBitVectorForComparison(self: *Encoder, ast: z3.Z3_ast, target_sort: z3.Z3_sort, signed: bool) z3.Z3_ast {
        const src_sort = z3.Z3_get_sort(self.context.ctx, ast);
        if (src_sort == target_sort) return ast;

        const src_kind = z3.Z3_get_sort_kind(self.context.ctx, src_sort);
        const dst_kind = z3.Z3_get_sort_kind(self.context.ctx, target_sort);
        if (src_kind != z3.Z3_BV_SORT or dst_kind != z3.Z3_BV_SORT) {
            return self.coerceAstToSort(ast, target_sort);
        }

        const src_width = z3.Z3_get_bv_sort_size(self.context.ctx, src_sort);
        const dst_width = z3.Z3_get_bv_sort_size(self.context.ctx, target_sort);
        if (src_width == dst_width) return ast;
        if (src_width < dst_width) {
            const extend = dst_width - src_width;
            return if (signed)
                z3.Z3_mk_sign_ext(self.context.ctx, extend, ast)
            else
                z3.Z3_mk_zero_ext(self.context.ctx, extend, ast);
        }
        return z3.Z3_mk_extract(self.context.ctx, dst_width - 1, 0, ast);
    }

    /// Encode MLIR comparison operation (arith.cmpi)
    pub fn encodeCmpOp(self: *Encoder, predicate: u32, operands: []const z3.Z3_ast) !z3.Z3_ast {
        if (operands.len < 2) {
            return error.InvalidOperandCount;
        }

        const signed_predicate = predicate >= 2 and predicate <= 5;
        const coerced = self.coerceComparisonOperands(operands[0], operands[1], signed_predicate);
        const lhs = coerced.lhs;
        const rhs = coerced.rhs;

        return switch (predicate) {
            0 => self.encodeComparisonOp(.Eq, lhs, rhs),
            1 => self.encodeComparisonOp(.Ne, lhs, rhs),
            2 => z3.Z3_mk_bvslt(self.context.ctx, lhs, rhs),
            3 => z3.Z3_mk_bvsle(self.context.ctx, lhs, rhs),
            4 => z3.Z3_mk_bvsgt(self.context.ctx, lhs, rhs),
            5 => z3.Z3_mk_bvsge(self.context.ctx, lhs, rhs),
            6 => self.encodeComparisonOp(.Lt, lhs, rhs),
            7 => self.encodeComparisonOp(.Le, lhs, rhs),
            8 => self.encodeComparisonOp(.Gt, lhs, rhs),
            9 => self.encodeComparisonOp(.Ge, lhs, rhs),
            else => return error.UnsupportedPredicate,
        };
    }

    fn encodeTypedCmpOp(
        self: *Encoder,
        predicate: u32,
        operands: []const z3.Z3_ast,
        operand_types: []const mlir.MlirType,
        op_id: usize,
    ) EncodeError!z3.Z3_ast {
        if (operands.len < 2 or operand_types.len < 2) {
            return error.InvalidOperandCount;
        }

        const signed_predicate = predicate >= 2 and predicate <= 5;
        const coerced = try self.coerceTypedComparisonOperands(
            operands[0],
            operand_types[0],
            operands[1],
            operand_types[1],
            signed_predicate,
            op_id,
        );
        const lhs = coerced.lhs;
        const rhs = coerced.rhs;

        return switch (predicate) {
            0 => z3.Z3_mk_eq(self.context.ctx, lhs, rhs),
            1 => z3.Z3_mk_not(self.context.ctx, z3.Z3_mk_eq(self.context.ctx, lhs, rhs)),
            2 => z3.Z3_mk_bvslt(self.context.ctx, lhs, rhs),
            3 => z3.Z3_mk_bvsle(self.context.ctx, lhs, rhs),
            4 => z3.Z3_mk_bvsgt(self.context.ctx, lhs, rhs),
            5 => z3.Z3_mk_bvsge(self.context.ctx, lhs, rhs),
            6 => z3.Z3_mk_bvult(self.context.ctx, lhs, rhs),
            7 => z3.Z3_mk_bvule(self.context.ctx, lhs, rhs),
            8 => z3.Z3_mk_bvugt(self.context.ctx, lhs, rhs),
            9 => z3.Z3_mk_bvuge(self.context.ctx, lhs, rhs),
            else => return error.UnsupportedPredicate,
        };
    }

    fn coerceComparisonOperands(self: *Encoder, lhs: z3.Z3_ast, rhs: z3.Z3_ast, signed: bool) struct { lhs: z3.Z3_ast, rhs: z3.Z3_ast } {
        const lhs_sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const rhs_sort = z3.Z3_get_sort(self.context.ctx, rhs);
        if (lhs_sort == rhs_sort) return .{ .lhs = lhs, .rhs = rhs };

        const lhs_kind = z3.Z3_get_sort_kind(self.context.ctx, lhs_sort);
        const rhs_kind = z3.Z3_get_sort_kind(self.context.ctx, rhs_sort);
        if (lhs_kind == z3.Z3_BV_SORT and rhs_kind == z3.Z3_BV_SORT) {
            const lhs_width = z3.Z3_get_bv_sort_size(self.context.ctx, lhs_sort);
            const rhs_width = z3.Z3_get_bv_sort_size(self.context.ctx, rhs_sort);
            const target_sort = if (lhs_width >= rhs_width) lhs_sort else rhs_sort;
            return .{
                .lhs = self.extendBitVectorForComparison(lhs, target_sort, signed),
                .rhs = self.extendBitVectorForComparison(rhs, target_sort, signed),
            };
        }

        return .{
            .lhs = lhs,
            .rhs = self.coerceAstToSort(rhs, lhs_sort),
        };
    }

    fn coerceTypedComparisonOperands(
        self: *Encoder,
        lhs: z3.Z3_ast,
        lhs_type: mlir.MlirType,
        rhs: z3.Z3_ast,
        rhs_type: mlir.MlirType,
        signed: bool,
        op_id: usize,
    ) EncodeError!struct { lhs: z3.Z3_ast, rhs: z3.Z3_ast } {
        const lhs_sort = z3.Z3_get_sort(self.context.ctx, lhs);
        const rhs_sort = z3.Z3_get_sort(self.context.ctx, rhs);
        if (lhs_sort == rhs_sort) return .{ .lhs = lhs, .rhs = rhs };

        const lhs_kind = z3.Z3_get_sort_kind(self.context.ctx, lhs_sort);
        const rhs_kind = z3.Z3_get_sort_kind(self.context.ctx, rhs_sort);
        if (lhs_kind == z3.Z3_BV_SORT and rhs_kind == z3.Z3_BV_SORT) {
            const lhs_width = z3.Z3_get_bv_sort_size(self.context.ctx, lhs_sort);
            const rhs_width = z3.Z3_get_bv_sort_size(self.context.ctx, rhs_sort);
            const target_sort = if (lhs_width >= rhs_width) lhs_sort else rhs_sort;
            return .{
                .lhs = self.extendBitVectorForComparison(lhs, target_sort, signed),
                .rhs = self.extendBitVectorForComparison(rhs, target_sort, signed),
            };
        }

        if (lhs_kind == z3.Z3_BV_SORT) {
            return .{
                .lhs = lhs,
                .rhs = try self.coerceTypedAstToSortOrUndef(rhs, rhs_type, lhs_sort, "comparison_rhs", op_id),
            };
        }

        if (rhs_kind == z3.Z3_BV_SORT) {
            return .{
                .lhs = try self.coerceTypedAstToSortOrUndef(lhs, lhs_type, rhs_sort, "comparison_lhs", op_id),
                .rhs = rhs,
            };
        }

        return .{
            .lhs = lhs,
            .rhs = try self.coerceTypedAstToSortOrUndef(rhs, rhs_type, lhs_sort, "comparison_rhs", op_id),
        };
    }

    /// Encode MLIR constant operation (arith.constant)
    pub fn encodeConstantOp(self: *Encoder, value: u256, width: u32) EncodeError!z3.Z3_ast {
        if (width == 1) {
            return self.encodeBoolConstant(value != 0);
        }
        return self.encodeIntegerConstant(value, width);
    }

    /// Encode MLIR storage load (ora.sload)
    pub fn encodeStorageLoad(self: *Encoder, storage_var: z3.Z3_ast, key: z3.Z3_ast) z3.Z3_ast {
        // storage is modeled as an array: address -> value
        return self.encodeSelect(storage_var, key);
    }

    /// Encode MLIR storage store (ora.sstore)
    pub fn encodeStorageStore(self: *Encoder, storage_var: z3.Z3_ast, key: z3.Z3_ast, value: z3.Z3_ast) z3.Z3_ast {
        // storage is modeled as an array: address -> value
        return self.encodeStore(storage_var, key, value);
    }

    /// Encode MLIR control flow (scf.if, scf.while)
    pub fn encodeControlFlow(self: *Encoder, op_name: []const u8, condition: z3.Z3_ast, then_expr: ?z3.Z3_ast, else_expr: ?z3.Z3_ast) EncodeError!z3.Z3_ast {
        if (std.mem.eql(u8, op_name, "scf.if")) {
            if (then_expr) |then_val| {
                if (else_expr) |else_val| {
                    return self.encodeIte(condition, then_val, else_val);
                } else {
                    // if without else - return then value or undefined
                    return then_val;
                }
            } else {
                return error.InvalidControlFlow;
            }
        } else {
            return error.UnsupportedOperation;
        }
    }

    //===----------------------------------------------------------------------===//
    // error Types
    //===----------------------------------------------------------------------===//

    pub const EncodingError = error{
        InvalidOperandCount,
        UnsupportedOperation,
        UnsupportedPredicate,
        InvalidControlFlow,
    };

    pub const EncodeError = EncodingError || std.mem.Allocator.Error;
};

test "encoder normalizes path-shaped effect metadata to root slots" {
    try std.testing.expectEqualStrings("balances", Encoder.effectSlotPathRoot("balances[param#0]"));
    try std.testing.expectEqualStrings("allowances", Encoder.effectSlotPathRoot("allowances[param#0][param#1]"));
    try std.testing.expectEqualStrings("config", Encoder.effectSlotPathRoot("config.owner"));
    try std.testing.expectEqualStrings("total", Encoder.effectSlotPathRoot("total"));
}

test "encoder parses indexed modifies paths" {
    var z3_ctx = try Context.init(std.testing.allocator);
    defer z3_ctx.deinit();

    var encoder = Encoder.init(&z3_ctx, std.testing.allocator);
    defer encoder.deinit();

    const parsed = (try encoder.parseIndexedEffectSlotPath("allowances[param#0][param#1]")).?;
    defer parsed.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("allowances", parsed.root);
    try std.testing.expectEqual(@as(usize, 2), parsed.keys.len);
    try std.testing.expectEqualStrings("param#0", parsed.keys[0]);
    try std.testing.expectEqualStrings("param#1", parsed.keys[1]);

    try std.testing.expect((try encoder.parseIndexedEffectSlotPath("config.owner")) == null);
}

test "encoder parses field modifies paths" {
    var z3_ctx = try Context.init(std.testing.allocator);
    defer z3_ctx.deinit();

    var encoder = Encoder.init(&z3_ctx, std.testing.allocator);
    defer encoder.deinit();

    const parsed = (try encoder.parseFieldEffectSlotPath("config.owner.admin")).?;
    defer parsed.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("config", parsed.root);
    try std.testing.expectEqual(@as(usize, 2), parsed.keys.len);
    try std.testing.expectEqualStrings("owner", parsed.keys[0]);
    try std.testing.expectEqualStrings("admin", parsed.keys[1]);

    try std.testing.expect((try encoder.parseFieldEffectSlotPath("balances[param#0]")) == null);
    try std.testing.expect((try encoder.parseIndexedEffectSlotPath("users[param#0].balance")) == null);
    const mixed_path = try std.testing.allocator.dupe(u8, "users[param#0].balance");
    defer std.testing.allocator.free(mixed_path);
    try std.testing.expect(Encoder.declaredModifiesHasPathPreciseShapeForRoot(&[_][]u8{mixed_path}, "users"));
}

test "encoder parses sema formatted indexed modifies path forms" {
    var z3_ctx = try Context.init(std.testing.allocator);
    defer z3_ctx.deinit();

    var encoder = Encoder.init(&z3_ctx, std.testing.allocator);
    defer encoder.deinit();

    // Keep these examples aligned with sema.model.formatEffectSlotPath. The
    // encoder stays standalone, so this test pins the serialized contract
    // without importing sema into the z3 module.
    const parsed = (try encoder.parseIndexedEffectSlotPath("allowances[param#0][param#1][msg.sender][tx.origin][42]")).?;
    defer parsed.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("allowances", parsed.root);
    try std.testing.expectEqual(@as(usize, 5), parsed.keys.len);
    try std.testing.expectEqualStrings("param#0", parsed.keys[0]);
    try std.testing.expectEqualStrings("param#1", parsed.keys[1]);
    try std.testing.expectEqualStrings("msg.sender", parsed.keys[2]);
    try std.testing.expectEqualStrings("tx.origin", parsed.keys[3]);
    try std.testing.expectEqualStrings("42", parsed.keys[4]);
}

test "opaque indexed modifies path preserves disjoint map keys" {
    const Solver = @import("solver.zig").Solver;

    var z3_ctx = try Context.init(std.testing.allocator);
    defer z3_ctx.deinit();

    var encoder = Encoder.init(&z3_ctx, std.testing.allocator);
    defer encoder.deinit();

    const key_sort = encoder.mkBitVectorSort(160);
    const value_sort = encoder.mkBitVectorSort(256);
    const map_sort = z3.Z3_mk_array_sort(z3_ctx.ctx, key_sort, value_sort);

    const pre = try encoder.mkVariable("pre_balances", map_sort);
    const user = try encoder.mkVariable("user", key_sort);
    const other = try encoder.mkVariable("other", key_sort);
    const slot = Encoder.CallSlotState{
        .name = "balances",
        .pre = pre,
        .sort = map_sort,
        .is_write = true,
    };
    const path = try std.testing.allocator.dupe(u8, "balances[param#0]");
    defer std.testing.allocator.free(path);

    const post = (try encoder.encodeOpaqueModifiesPathPost(
        "set_balance",
        slot,
        &[_]z3.Z3_ast{user},
        &[_]Encoder.CallSlotState{slot},
        &[_][]u8{path},
        1,
    )).?;

    var preserved_solver = try Solver.init(&z3_ctx, std.testing.allocator);
    defer preserved_solver.deinit();
    preserved_solver.assert(z3.Z3_mk_not(z3_ctx.ctx, z3.Z3_mk_eq(z3_ctx.ctx, user, other)));
    const other_preserved = z3.Z3_mk_eq(
        z3_ctx.ctx,
        encoder.encodeSelect(post, other),
        encoder.encodeSelect(pre, other),
    );
    preserved_solver.assert(z3.Z3_mk_not(z3_ctx.ctx, other_preserved));
    try std.testing.expectEqual(@as(z3.Z3_lbool, z3.Z3_L_FALSE), preserved_solver.check());

    var changed_solver = try Solver.init(&z3_ctx, std.testing.allocator);
    defer changed_solver.deinit();
    const user_changed = z3.Z3_mk_not(
        z3_ctx.ctx,
        z3.Z3_mk_eq(z3_ctx.ctx, encoder.encodeSelect(post, user), encoder.encodeSelect(pre, user)),
    );
    changed_solver.assert(user_changed);
    try std.testing.expectEqual(@as(z3.Z3_lbool, z3.Z3_L_TRUE), changed_solver.check());
}

test "opaque indexed modifies path emits explicit frame constraint" {
    var z3_ctx = try Context.init(std.testing.allocator);
    defer z3_ctx.deinit();

    var encoder = Encoder.init(&z3_ctx, std.testing.allocator);
    defer encoder.deinit();

    const key_sort = encoder.mkBitVectorSort(160);
    const value_sort = encoder.mkBitVectorSort(256);
    const map_sort = z3.Z3_mk_array_sort(z3_ctx.ctx, key_sort, value_sort);

    const pre = try encoder.mkVariable("pre_opaque_frame_balances", map_sort);
    const user = try encoder.mkVariable("opaque_frame_user", key_sort);
    const slot = Encoder.CallSlotState{
        .name = "balances",
        .pre = pre,
        .sort = map_sort,
        .is_write = true,
    };
    const path = try std.testing.allocator.dupe(u8, "balances[param#0]");
    defer std.testing.allocator.free(path);

    _ = (try encoder.encodeOpaqueModifiesPathPost(
        "set_balance",
        slot,
        &[_]z3.Z3_ast{user},
        &[_]Encoder.CallSlotState{slot},
        &[_][]u8{path},
        1234,
    )).?;

    const constraints = try encoder.takeConstraints(std.testing.allocator);
    defer if (constraints.len > 0) std.testing.allocator.free(constraints);

    var saw_frame = false;
    for (constraints) |constraint| {
        const text = std.mem.span(z3.Z3_ast_to_string(z3_ctx.ctx, constraint));
        if (std.mem.indexOf(u8, text, "forall") != null and
            std.mem.indexOf(u8, text, "frame_k_") != null)
        {
            saw_frame = true;
            break;
        }
    }
    try std.testing.expect(saw_frame);
}

test "opaque indexed modifies path composes multiple paths on one root" {
    const Solver = @import("solver.zig").Solver;

    var z3_ctx = try Context.init(std.testing.allocator);
    defer z3_ctx.deinit();

    var encoder = Encoder.init(&z3_ctx, std.testing.allocator);
    defer encoder.deinit();

    const key_sort = encoder.mkBitVectorSort(160);
    const value_sort = encoder.mkBitVectorSort(256);
    const map_sort = z3.Z3_mk_array_sort(z3_ctx.ctx, key_sort, value_sort);

    const pre = try encoder.mkVariable("pre_balances_multi", map_sort);
    const first = try encoder.mkVariable("first", key_sort);
    const second = try encoder.mkVariable("second", key_sort);
    const other = try encoder.mkVariable("other_multi", key_sort);
    const slot = Encoder.CallSlotState{
        .name = "balances",
        .pre = pre,
        .sort = map_sort,
        .is_write = true,
    };
    const path_first = try std.testing.allocator.dupe(u8, "balances[param#0]");
    defer std.testing.allocator.free(path_first);
    const path_second = try std.testing.allocator.dupe(u8, "balances[param#1]");
    defer std.testing.allocator.free(path_second);

    const post = (try encoder.encodeOpaqueModifiesPathPost(
        "set_two_balances",
        slot,
        &[_]z3.Z3_ast{ first, second },
        &[_]Encoder.CallSlotState{slot},
        &[_][]u8{ path_first, path_second },
        17,
    )).?;

    var solver = try Solver.init(&z3_ctx, std.testing.allocator);
    defer solver.deinit();
    solver.assert(z3.Z3_mk_not(z3_ctx.ctx, z3.Z3_mk_eq(z3_ctx.ctx, first, other)));
    solver.assert(z3.Z3_mk_not(z3_ctx.ctx, z3.Z3_mk_eq(z3_ctx.ctx, second, other)));
    const other_preserved = z3.Z3_mk_eq(
        z3_ctx.ctx,
        encoder.encodeSelect(post, other),
        encoder.encodeSelect(pre, other),
    );
    solver.assert(z3.Z3_mk_not(z3_ctx.ctx, other_preserved));
    try std.testing.expectEqual(@as(z3.Z3_lbool, z3.Z3_L_FALSE), solver.check());
}

test "opaque indexed modifies path keeps repeated call instances independent" {
    const Solver = @import("solver.zig").Solver;

    var z3_ctx = try Context.init(std.testing.allocator);
    defer z3_ctx.deinit();

    var encoder = Encoder.init(&z3_ctx, std.testing.allocator);
    defer encoder.deinit();

    const key_sort = encoder.mkBitVectorSort(160);
    const value_sort = encoder.mkBitVectorSort(256);
    const map_sort = z3.Z3_mk_array_sort(z3_ctx.ctx, key_sort, value_sort);

    const pre = try encoder.mkVariable("pre_repeated_balances", map_sort);
    const user = try encoder.mkVariable("repeated_user", key_sort);
    const slot1 = Encoder.CallSlotState{
        .name = "balances",
        .pre = pre,
        .sort = map_sort,
        .is_write = true,
    };
    const path = try std.testing.allocator.dupe(u8, "balances[param#0]");
    defer std.testing.allocator.free(path);

    const post1 = (try encoder.encodeOpaqueModifiesPathPost(
        "set_balance",
        slot1,
        &[_]z3.Z3_ast{user},
        &[_]Encoder.CallSlotState{slot1},
        &[_][]u8{path},
        100,
    )).?;
    const slot2 = Encoder.CallSlotState{
        .name = "balances",
        .pre = post1,
        .sort = map_sort,
        .is_write = true,
    };
    const post2 = (try encoder.encodeOpaqueModifiesPathPost(
        "set_balance",
        slot2,
        &[_]z3.Z3_ast{user},
        &[_]Encoder.CallSlotState{slot2},
        &[_][]u8{path},
        200,
    )).?;

    var solver = try Solver.init(&z3_ctx, std.testing.allocator);
    defer solver.deinit();
    const first_value = encoder.encodeSelect(post1, user);
    const second_value = encoder.encodeSelect(post2, user);
    solver.assert(z3.Z3_mk_not(z3_ctx.ctx, z3.Z3_mk_eq(z3_ctx.ctx, first_value, second_value)));
    try std.testing.expectEqual(@as(z3.Z3_lbool, z3.Z3_L_TRUE), solver.check());
}

test "opaque nested modifies path preserves disjoint nested map keys" {
    const Solver = @import("solver.zig").Solver;

    var z3_ctx = try Context.init(std.testing.allocator);
    defer z3_ctx.deinit();

    var encoder = Encoder.init(&z3_ctx, std.testing.allocator);
    defer encoder.deinit();

    const key_sort = encoder.mkBitVectorSort(160);
    const value_sort = encoder.mkBitVectorSort(256);
    const inner_sort = z3.Z3_mk_array_sort(z3_ctx.ctx, key_sort, value_sort);
    const outer_sort = z3.Z3_mk_array_sort(z3_ctx.ctx, key_sort, inner_sort);

    const pre = try encoder.mkVariable("pre_allowances", outer_sort);
    const owner = try encoder.mkVariable("owner", key_sort);
    const spender = try encoder.mkVariable("spender", key_sort);
    const other_spender = try encoder.mkVariable("other_spender", key_sort);
    const slot = Encoder.CallSlotState{
        .name = "allowances",
        .pre = pre,
        .sort = outer_sort,
        .is_write = true,
    };
    const path = try std.testing.allocator.dupe(u8, "allowances[param#0][param#1]");
    defer std.testing.allocator.free(path);

    const post = (try encoder.encodeOpaqueModifiesPathPost(
        "set_allowance",
        slot,
        &[_]z3.Z3_ast{ owner, spender },
        &[_]Encoder.CallSlotState{slot},
        &[_][]u8{path},
        9,
    )).?;

    var solver = try Solver.init(&z3_ctx, std.testing.allocator);
    defer solver.deinit();
    solver.assert(z3.Z3_mk_not(z3_ctx.ctx, z3.Z3_mk_eq(z3_ctx.ctx, spender, other_spender)));
    const post_owner_map = encoder.encodeSelect(post, owner);
    const pre_owner_map = encoder.encodeSelect(pre, owner);
    const other_preserved = z3.Z3_mk_eq(
        z3_ctx.ctx,
        encoder.encodeSelect(post_owner_map, other_spender),
        encoder.encodeSelect(pre_owner_map, other_spender),
    );
    solver.assert(z3.Z3_mk_not(z3_ctx.ctx, other_preserved));
    try std.testing.expectEqual(@as(z3.Z3_lbool, z3.Z3_L_FALSE), solver.check());
}
