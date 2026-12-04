const std = @import("std");
const mlir = @import("mlir_c_api").c;
const ast = @import("../ast/mod.zig");
const sema = @import("../sema/mod.zig");
const sema_model = @import("../sema/model.zig");
const ConstEvalResult = sema.ConstEvalResult;
const ora_types = @import("ora_types");
const integer_constants = ora_types.integer_constants;
const refinements = ora_types.refinement_semantics;
const generic_call_args = @import("../generic_call_args.zig");
const compiler_query = @import("../compiler_query.zig");
const diagnostics = @import("../diagnostics/mod.zig");
const executable_fallbacks = @import("executable_fallbacks.zig");
const source = @import("../source/mod.zig");
const contract_lowering = @import("contract_lowering.zig");
const control_flow = @import("control_flow.zig");
const expr_lowering = @import("expr_lowering.zig");
const function_core = @import("function_core.zig");
const hir_locals = @import("locals.zig");
const module_lowering = @import("module_lowering.zig");
const refinement_guards = @import("../mlir/refinement_guards.zig");
const support = @import("support.zig");
const type_descriptors = @import("../sema/type_descriptors.zig");
const abi_layout_context = @import("../abi/layout_context.zig");
const RefinementArg = ora_types.RefinementArg;

pub const abi = @import("abi.zig");
pub const ExecutableFallbackViolation = executable_fallbacks.ExecutableFallbackViolation;
pub const executable_fallback_attr_name = executable_fallbacks.executable_fallback_attr_name;
pub const protocol_zero_attr_name = executable_fallbacks.protocol_zero_attr_name;
pub const findExecutableFallback = executable_fallbacks.findExecutableFallback;
pub const verifyNoExecutableFallbacks = executable_fallbacks.verifyNoExecutableFallbacks;
pub const isAllowedProtocolZeroPurpose = executable_fallbacks.isAllowedProtocolZeroPurpose;

pub const abi_layout_test_support = struct {
    pub fn mixin(TestLowerer: type, TestContractLowerer: type, TestFunctionLowerer: type, TestHirSymbolKind: type) type {
        const ModuleLowering = module_lowering.mixin(TestLowerer, TestContractLowerer, TestFunctionLowerer, TestHirSymbolKind);
        return struct {
            pub fn abiLayoutForType(self: *TestLowerer, ty: sema.Type) anyerror![]const u8 {
                return ModuleLowering.abiLayoutForType(self, ty);
            }

            pub fn abiLayoutForTypeExpr(self: *TestLowerer, type_expr_id: ast.TypeExprId) anyerror![]const u8 {
                return ModuleLowering.abiLayoutForTypeExpr(self, type_expr_id);
            }

            pub fn staticAbiWordCountForType(self: *TestLowerer, ty: sema.Type) ?usize {
                return ModuleLowering.staticAbiWordCountForType(self, ty);
            }

            pub fn staticAbiWordCountForTypeExpr(self: *TestLowerer, type_expr_id: ast.TypeExprId) ?usize {
                return ModuleLowering.staticAbiWordCountForTypeExpr(self, type_expr_id);
            }
        };
    }
};

const descriptorFromPathName = sema.descriptorFromPathName;
const appendSemaTypeMangleName = sema.appendTypeMangleName;

const VerificationFactEntry = struct {
    owner_index: usize,
    fact_index: usize,
};

const VerificationTraitMethodFactEntry = struct {
    trait_item_index: usize,
    method_index: usize,
    fact_index: usize,
};

const VerificationStatementFactEntry = struct {
    item_index: usize,
    stmt_index: usize,
    fact_index: usize,
};

fn verificationFactEntryLessThan(_: void, lhs: VerificationFactEntry, rhs: VerificationFactEntry) bool {
    if (lhs.owner_index != rhs.owner_index) return lhs.owner_index < rhs.owner_index;
    return lhs.fact_index < rhs.fact_index;
}

fn verificationTraitMethodFactEntryLessThan(_: void, lhs: VerificationTraitMethodFactEntry, rhs: VerificationTraitMethodFactEntry) bool {
    if (lhs.trait_item_index != rhs.trait_item_index) return lhs.trait_item_index < rhs.trait_item_index;
    if (lhs.method_index != rhs.method_index) return lhs.method_index < rhs.method_index;
    return lhs.fact_index < rhs.fact_index;
}

fn verificationStatementFactEntryLessThan(_: void, lhs: VerificationStatementFactEntry, rhs: VerificationStatementFactEntry) bool {
    if (lhs.item_index != rhs.item_index) return lhs.item_index < rhs.item_index;
    if (lhs.stmt_index != rhs.stmt_index) return lhs.stmt_index < rhs.stmt_index;
    return lhs.fact_index < rhs.fact_index;
}

fn buildVerificationFactLookup(allocator: std.mem.Allocator, facts: []const sema.VerificationFact) ![]const VerificationFactEntry {
    var entries: std.ArrayList(VerificationFactEntry) = .empty;
    errdefer entries.deinit(allocator);

    for (facts, 0..) |fact, fact_index| {
        const owner = fact.owner.itemId() orelse continue;
        try entries.append(allocator, .{
            .owner_index = owner.index(),
            .fact_index = fact_index,
        });
    }
    std.mem.sort(VerificationFactEntry, entries.items, {}, verificationFactEntryLessThan);
    return entries.items;
}

fn buildVerificationTraitMethodFactLookup(allocator: std.mem.Allocator, facts: []const sema.VerificationFact) ![]const VerificationTraitMethodFactEntry {
    var entries: std.ArrayList(VerificationTraitMethodFactEntry) = .empty;
    errdefer entries.deinit(allocator);

    for (facts, 0..) |fact, fact_index| {
        const owner = fact.owner.traitMethod() orelse continue;
        try entries.append(allocator, .{
            .trait_item_index = owner.trait_item.index(),
            .method_index = owner.method_index,
            .fact_index = fact_index,
        });
    }
    std.mem.sort(VerificationTraitMethodFactEntry, entries.items, {}, verificationTraitMethodFactEntryLessThan);
    return entries.items;
}

fn buildVerificationStatementFactLookup(allocator: std.mem.Allocator, facts: []const sema.VerificationFact) ![]const VerificationStatementFactEntry {
    var entries: std.ArrayList(VerificationStatementFactEntry) = .empty;
    errdefer entries.deinit(allocator);

    for (facts, 0..) |fact, fact_index| {
        const owner = fact.owner.statementOwner() orelse continue;
        try entries.append(allocator, .{
            .item_index = owner.item.index(),
            .stmt_index = owner.stmt.index(),
            .fact_index = fact_index,
        });
    }
    std.mem.sort(VerificationStatementFactEntry, entries.items, {}, verificationStatementFactEntryLessThan);
    return entries.items;
}

pub const HirSymbolKind = enum {
    contract,
    function,
    struct_,
    bitfield,
    enum_,
    log_decl,
    error_decl,
    field,
    constant,
    unknown,
};

pub const HirItemHandle = struct {
    item_id: ast.ItemId,
    kind: HirSymbolKind,
    symbol_name: []const u8,
    location: source.SourceLocation,
    raw_operation: mlir.MlirOperation = std.mem.zeroes(mlir.MlirOperation),
};

pub const HirModuleHandle = struct {
    module_id: source.ModuleId,
    file_id: source.FileId,
    raw_module: mlir.MlirModule = std.mem.zeroes(mlir.MlirModule),
};

pub const TypeFallbackReason = enum {
    sema_unknown,
    unsupported_function_sema_type,
    unsupported_tuple_sema_type,
    syntax_error_type,
    unsupported_syntax_type,
    invalid_generic_type_arg,
};

pub const TypeFallbackRecord = struct {
    reason: TypeFallbackReason,
    location: source.SourceLocation,
};

const SyntheticFrame = struct {
    index: u32,
    count: u32,
};

pub const LoweringResult = struct {
    arena: std.heap.ArenaAllocator,
    context: mlir.MlirContext = std.mem.zeroes(mlir.MlirContext),
    module: HirModuleHandle,
    items: []HirItemHandle,
    type_fallback_count: usize = 0,
    placeholder_count: usize = 0,
    default_value_count: usize = 0,
    type_fallbacks: []const TypeFallbackRecord = &.{},
    diagnostics: diagnostics.DiagnosticList,

    pub fn executableFallbackCount(self: *const LoweringResult) usize {
        return self.type_fallback_count + self.placeholder_count + self.default_value_count;
    }

    pub fn isEmittable(self: *const LoweringResult) bool {
        return self.type_fallback_count == 0 and
            self.placeholder_count == 0 and
            self.default_value_count == 0;
    }

    pub fn deinit(self: *LoweringResult) void {
        if (!mlir.oraModuleIsNull(self.module.raw_module)) {
            mlir.oraModuleDestroy(self.module.raw_module);
        }
        if (self.context.ptr != null) {
            mlir.oraContextDestroy(self.context);
        }
        self.diagnostics.deinit();
        self.arena.deinit();
    }

    pub fn renderText(self: *const LoweringResult, allocator: std.mem.Allocator) ![]u8 {
        const module_op = mlir.oraModuleGetOperation(self.module.raw_module);
        const text_ref = mlir.oraOperationPrintToString(module_op);
        defer if (text_ref.data != null) mlir.oraStringRefFree(text_ref);

        if (text_ref.data == null or text_ref.length == 0) {
            return allocator.dupe(u8, "");
        }
        return allocator.dupe(u8, text_ref.data[0..text_ref.length]);
    }

    pub fn cleanupRefinementGuards(
        self: *LoweringResult,
        allocator: std.mem.Allocator,
        proven_guard_ids: *const std.StringHashMap(void),
    ) !void {
        try refinement_guards.cleanupRefinementGuards(allocator, self.context, self.module.raw_module, proven_guard_ids);
    }
};

pub fn lowerModule(
    allocator: std.mem.Allocator,
    sources: *const source.SourceStore,
    module_id: source.ModuleId,
    file: *const ast.AstFile,
    item_index: *const sema.ItemIndexResult,
    resolution: *const sema.NameResolutionResult,
    const_eval: *const ConstEvalResult,
    typecheck: *const sema.TypeCheckResult,
    verification_facts: *const sema.ModuleVerificationFactsResult,
    module_query: ?compiler_query.HirView,
) !LoweringResult {
    var result = LoweringResult{
        .arena = std.heap.ArenaAllocator.init(allocator),
        .module = .{
            .module_id = module_id,
            .file_id = file.file_id,
        },
        .items = &[_]HirItemHandle{},
        .type_fallbacks = &.{},
        .diagnostics = diagnostics.DiagnosticList.init(allocator),
    };
    errdefer result.deinit();

    result.context = try support.createContext();

    const root_range = if (file.root_items.len > 0)
        support.itemRange(file, file.root_items[0])
    else
        source.TextRange.empty(0);
    result.module.raw_module = mlir.oraModuleCreateEmpty(support.locationFromRange(result.context, sources, file.file_id, root_range));
    if (mlir.oraModuleIsNull(result.module.raw_module)) return error.MlirModuleCreationFailed;

    const arena = result.arena.allocator();
    const verification_fact_lookup = try buildVerificationFactLookup(arena, verification_facts.facts);
    const verification_trait_method_fact_lookup = try buildVerificationTraitMethodFactLookup(arena, verification_facts.facts);
    const verification_statement_fact_lookup = try buildVerificationStatementFactLookup(arena, verification_facts.facts);

    var lowerer = Lowerer{
        .allocator = arena,
        .context = result.context,
        .module_id = module_id,
        .sources = sources,
        .file = file,
        .item_index = item_index,
        .resolution = resolution,
        .const_eval = const_eval,
        .typecheck = typecheck,
        .verification_facts = verification_facts,
        .verification_fact_lookup = verification_fact_lookup,
        .verification_trait_method_fact_lookup = verification_trait_method_fact_lookup,
        .verification_statement_fact_lookup = verification_statement_fact_lookup,
        .module_query = module_query,
        .module_body = mlir.oraModuleGetBody(result.module.raw_module),
        .items = .empty,
        .type_fallback_count = 0,
        .type_fallbacks = .empty,
        .placeholder_count = 0,
        .default_value_count = 0,
        .diagnostics = &result.diagnostics,
        .contract_body_blocks = try arena.alloc(mlir.MlirBlock, file.items.len),
        .monomorphized_function_names = std.StringHashMap(void).init(arena),
    };
    @memset(lowerer.contract_body_blocks, std.mem.zeroes(mlir.MlirBlock));

    for (typecheck.instantiated_structs) |instantiated| {
        if (lowerer.enclosingContractForItem(instantiated.template_item_id) != null) continue;
        try lowerer.lowerInstantiatedStructDecl(instantiated, lowerer.module_body);
    }
    for (typecheck.instantiated_enums) |instantiated| {
        if (lowerer.enclosingContractForItem(instantiated.template_item_id) != null) continue;
        try lowerer.lowerInstantiatedEnumDecl(instantiated, lowerer.module_body);
    }
    for (typecheck.instantiated_bitfields) |instantiated| {
        if (lowerer.enclosingContractForItem(instantiated.template_item_id) != null) continue;
        try lowerer.lowerInstantiatedBitfieldDecl(instantiated, lowerer.module_body);
    }

    for (file.root_items) |item_id| {
        try lowerer.lowerItem(item_id, lowerer.module_body);
    }

    result.items = lowerer.items.items;
    result.type_fallbacks = lowerer.type_fallbacks.items;
    result.type_fallback_count = lowerer.type_fallback_count;
    result.placeholder_count = lowerer.placeholder_count;
    result.default_value_count = lowerer.default_value_count;
    return result;
}

const Lowerer = struct {
    pub const inline_generic_binding_capacity = 8;

    pub const InlineKnownArgValue = union(enum) {
        integer: []const u8,
        boolean: bool,
        refinement: sema.Type,
    };

    pub const InlineKnownArgBinding = struct {
        parameter_name: []const u8,
        value: InlineKnownArgValue,
    };

    pub const GenericBindingValue = union(enum) {
        ty: sema.Type,
        integer: []const u8,
    };

    pub const GenericTypeBinding = struct {
        name: []const u8,
        value: GenericBindingValue,
        mangle_name: []const u8,
    };

    pub const ResolvedBitfieldField = struct {
        field: ast.BitfieldField,
        field_type: ?sema.Type = null,
        offset: u32,
        width: u32,
        sign: u8,
    };

    allocator: std.mem.Allocator,
    context: mlir.MlirContext,
    module_id: source.ModuleId,
    sources: *const source.SourceStore,
    file: *const ast.AstFile,
    item_index: *const sema.ItemIndexResult,
    resolution: *const sema.NameResolutionResult,
    const_eval: *const ConstEvalResult,
    typecheck: *const sema.TypeCheckResult,
    verification_facts: *const sema.ModuleVerificationFactsResult,
    verification_fact_lookup: []const VerificationFactEntry,
    verification_trait_method_fact_lookup: []const VerificationTraitMethodFactEntry,
    verification_statement_fact_lookup: []const VerificationStatementFactEntry,
    module_query: ?compiler_query.HirView,
    module_body: mlir.MlirBlock,
    items: std.ArrayList(HirItemHandle),
    type_fallback_count: usize,
    type_fallbacks: std.ArrayList(TypeFallbackRecord),
    placeholder_count: usize,
    default_value_count: usize,
    diagnostics: *diagnostics.DiagnosticList,
    guarded_storage_roots: ?*const std.StringHashMap(void) = null,
    contract_body_blocks: []mlir.MlirBlock,
    monomorphized_function_names: std.StringHashMap(void),
    active_type_bindings: []const GenericTypeBinding = &.{},
    active_inline_known_args: []const InlineKnownArgBinding = &.{},
    active_impl_contract_scope: ?ast.ItemId = null,
    // Destination contract while lowering a module-level function cloned into a
    // contract body. Keeps the clone's transitive calls scoped to the same
    // contract so their callees are reachable from its symbol table. Distinct
    // from active_impl_contract_scope, which drives impl-method semantics.
    effective_clone_contract_scope: ?ast.ItemId = null,
    active_impl_self_type: ?sema.Type = null,
    current_statement_id: ?ast.StmtId = null,
    current_synthetic_index: ?u32 = null,
    current_synthetic_count: ?u32 = null,
    synthetic_stack_len: u8 = 0,
    synthetic_stack: [16]SyntheticFrame = undefined,

    const ModuleLowering = module_lowering.mixin(Lowerer, ContractLowerer, FunctionLowerer, HirSymbolKind);
    pub const lowerItem = ModuleLowering.lowerItem;
    pub const lowerContract = ModuleLowering.lowerContract;
    pub const lowerFunction = ModuleLowering.lowerFunction;
    pub const lowerInstantiatedStructDecl = ModuleLowering.lowerInstantiatedStructDecl;
    pub const lowerInstantiatedEnumDecl = ModuleLowering.lowerInstantiatedEnumDecl;
    pub const lowerInstantiatedBitfieldDecl = ModuleLowering.lowerInstantiatedBitfieldDecl;
    pub const lowerStructDecl = ModuleLowering.lowerStructDecl;
    pub const lowerEnumDecl = ModuleLowering.lowerEnumDecl;
    pub const lowerField = ModuleLowering.lowerField;
    pub const lowerConstant = ModuleLowering.lowerConstant;
    pub const lowerLogDecl = ModuleLowering.lowerLogDecl;
    pub const lowerErrorDecl = ModuleLowering.lowerErrorDecl;
    pub const errorDeclRuntimeIdForItem = ModuleLowering.errorDeclRuntimeIdForItem;
    pub const abiLayoutForType = ModuleLowering.abiLayoutForType;
    pub const lowerDeclPlaceholder = ModuleLowering.lowerDeclPlaceholder;
    pub const createNamedPlaceholderOp = ModuleLowering.createNamedPlaceholderOp;
    pub const createPlaceholderOp = ModuleLowering.createPlaceholderOp;
    pub const appendItemHandle = ModuleLowering.appendItemHandle;
    pub const enclosingContractForItem = ModuleLowering.enclosingContractForItem;
    pub const ensureMonomorphizedFunction = ModuleLowering.ensureMonomorphizedFunction;
    pub const ensureImportedFunctionSymbol = ModuleLowering.ensureImportedFunctionSymbol;
    pub const ensureLoweredImplMethod = ModuleLowering.ensureLoweredImplMethod;
    pub const attachBitfieldParamMetadata = ModuleLowering.attachBitfieldParamMetadata;
    pub const attachBitfieldParamMetadataForType = ModuleLowering.attachBitfieldParamMetadataForType;
    pub const attachBitfieldOpMetadata = ModuleLowering.attachBitfieldOpMetadata;
    pub const attachBitfieldOpMetadataForType = ModuleLowering.attachBitfieldOpMetadataForType;
    pub const bitfieldMetadataForTypeExpr = ModuleLowering.bitfieldMetadataForTypeExpr;
    pub const bitfieldMetadataForType = ModuleLowering.bitfieldMetadataForType;
    pub const buildBitfieldLayout = ModuleLowering.buildBitfieldLayout;
    pub const buildInstantiatedBitfieldLayout = ModuleLowering.buildInstantiatedBitfieldLayout;
    pub const bitfieldFieldSign = ModuleLowering.bitfieldFieldSign;

    pub fn location(self: *const Lowerer, range: source.TextRange) mlir.MlirLocation {
        var loc = support.locationFromRangeWithStmt(self.context, self.sources, self.file.file_id, range, self.current_statement_id);
        var i: usize = 0;
        while (i < self.synthetic_stack_len) : (i += 1) {
            const frame = self.synthetic_stack[i];
            loc = mlir.oraLocationSyntheticTaggedGet(
                self.context,
                loc,
                frame.index,
                frame.count,
            );
        }
        return loc;
    }

    pub fn pushSyntheticFrame(self: *Lowerer, index: u32, count: u32) void {
        // This stack should never overflow under the current nested-unroll policy.
        // Keep the bound explicit so future budget changes do not silently truncate provenance.
        std.debug.assert(self.synthetic_stack_len < self.synthetic_stack.len);
        self.synthetic_stack[self.synthetic_stack_len] = .{ .index = index, .count = count };
        self.synthetic_stack_len += 1;
        self.current_synthetic_index = index;
        self.current_synthetic_count = count;
    }

    pub fn popSyntheticFrame(self: *Lowerer) void {
        if (self.synthetic_stack_len == 0) {
            self.current_synthetic_index = null;
            self.current_synthetic_count = null;
            return;
        }
        self.synthetic_stack_len -= 1;
        if (self.synthetic_stack_len == 0) {
            self.current_synthetic_index = null;
            self.current_synthetic_count = null;
            return;
        }
        const frame = self.synthetic_stack[self.synthetic_stack_len - 1];
        self.current_synthetic_index = frame.index;
        self.current_synthetic_count = frame.count;
    }

    pub fn itemVerificationFactEntries(self: *const Lowerer, item_id: ast.ItemId) []const VerificationFactEntry {
        const owner_index = item_id.index();
        var low: usize = 0;
        var high = self.verification_fact_lookup.len;
        while (low < high) {
            const mid = low + (high - low) / 2;
            if (self.verification_fact_lookup[mid].owner_index < owner_index) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }

        const start = low;
        while (low < self.verification_fact_lookup.len and self.verification_fact_lookup[low].owner_index == owner_index) {
            low += 1;
        }
        return self.verification_fact_lookup[start..low];
    }

    pub fn verificationFact(self: *const Lowerer, entry: VerificationFactEntry) *const sema.VerificationFact {
        return &self.verification_facts.facts[entry.fact_index];
    }

    pub fn traitMethodVerificationFactEntries(self: *const Lowerer, owner: sema.VerificationTraitMethodOwner) []const VerificationTraitMethodFactEntry {
        const trait_item_index = owner.trait_item.index();
        var low: usize = 0;
        var high = self.verification_trait_method_fact_lookup.len;
        while (low < high) {
            const mid = low + (high - low) / 2;
            const entry = self.verification_trait_method_fact_lookup[mid];
            if (entry.trait_item_index < trait_item_index or
                (entry.trait_item_index == trait_item_index and entry.method_index < owner.method_index))
            {
                low = mid + 1;
            } else {
                high = mid;
            }
        }

        const start = low;
        while (low < self.verification_trait_method_fact_lookup.len) {
            const entry = self.verification_trait_method_fact_lookup[low];
            if (entry.trait_item_index != trait_item_index or entry.method_index != owner.method_index) break;
            low += 1;
        }
        return self.verification_trait_method_fact_lookup[start..low];
    }

    pub fn traitMethodVerificationFact(self: *const Lowerer, entry: VerificationTraitMethodFactEntry) *const sema.VerificationFact {
        return &self.verification_facts.facts[entry.fact_index];
    }

    pub fn statementVerificationFactEntries(self: *const Lowerer, owner: sema.VerificationStatementOwner) []const VerificationStatementFactEntry {
        const item_index = owner.item.index();
        const stmt_index = owner.stmt.index();
        var low: usize = 0;
        var high = self.verification_statement_fact_lookup.len;
        while (low < high) {
            const mid = low + (high - low) / 2;
            const entry = self.verification_statement_fact_lookup[mid];
            if (entry.item_index < item_index or
                (entry.item_index == item_index and entry.stmt_index < stmt_index))
            {
                low = mid + 1;
            } else {
                high = mid;
            }
        }

        const start = low;
        while (low < self.verification_statement_fact_lookup.len) {
            const entry = self.verification_statement_fact_lookup[low];
            if (entry.item_index != item_index or entry.stmt_index != stmt_index) break;
            low += 1;
        }
        return self.verification_statement_fact_lookup[start..low];
    }

    pub fn statementVerificationFact(self: *const Lowerer, entry: VerificationStatementFactEntry) *const sema.VerificationFact {
        return &self.verification_facts.facts[entry.fact_index];
    }

    pub fn traitMethodForVerificationOwner(self: *const Lowerer, owner: sema.VerificationTraitMethodOwner) ?ast.nodes.TraitMethod {
        const trait_item = switch (self.file.item(owner.trait_item).*) {
            .Trait => |trait_item| trait_item,
            else => return null,
        };
        if (owner.method_index >= trait_item.methods.len) return null;
        return trait_item.methods[owner.method_index];
    }

    pub fn makeVerificationFactLookup(self: *const Lowerer, facts: []const sema.VerificationFact) ![]const VerificationFactEntry {
        return buildVerificationFactLookup(self.allocator, facts);
    }

    pub fn makeVerificationTraitMethodFactLookup(self: *const Lowerer, facts: []const sema.VerificationFact) ![]const VerificationTraitMethodFactEntry {
        return buildVerificationTraitMethodFactLookup(self.allocator, facts);
    }

    pub fn makeVerificationStatementFactLookup(self: *const Lowerer, facts: []const sema.VerificationFact) ![]const VerificationStatementFactEntry {
        return buildVerificationStatementFactLookup(self.allocator, facts);
    }

    pub fn itemHasVerificationFact(self: *const Lowerer, item_id: ast.ItemId, kind: sema.VerificationFactKind) bool {
        for (self.itemVerificationFactEntries(item_id)) |entry| {
            if (self.verificationFact(entry).kind != kind) continue;
            return true;
        }
        return false;
    }

    pub fn ghostDeclarationContextName(self: *const Lowerer, item_id: ast.ItemId) ?[]const u8 {
        if (self.itemHasVerificationFact(item_id, .ghost_function)) return "ghost_function";
        if (self.itemHasVerificationFact(item_id, .ghost_field)) return "ghost_variable";
        if (self.itemHasVerificationFact(item_id, .ghost_constant)) return "ghost_constant";
        return null;
    }

    pub fn substitutedType(self: *const Lowerer, name: []const u8) ?sema.Type {
        var current_name = name;
        var followed_binding = false;
        var steps: usize = 0;
        while (steps < self.active_type_bindings.len) : (steps += 1) {
            var matched_type: ?sema.Type = null;
            for (self.active_type_bindings) |binding| {
                if (!std.mem.eql(u8, binding.name, current_name)) continue;
                matched_type = switch (binding.value) {
                    .ty => |ty| ty,
                    .integer => return if (followed_binding) .{ .unknown = {} } else null,
                };
                break;
            }
            const substituted = matched_type orelse return if (followed_binding)
                .{ .named = .{ .name = current_name } }
            else
                null;
            followed_binding = true;
            if (substituted != .named) return substituted;
            current_name = substituted.named.name;
        }
        // A type-substitution chain may visit at most one entry per active
        // binding. Reaching the bound means the chain is cyclic; preserve the
        // fail-closed HIR fallback instead of recursing in lowerSemaType.
        return if (followed_binding) .{ .unknown = {} } else null;
    }

    pub fn substitutedInteger(self: *const Lowerer, name: []const u8) ?[]const u8 {
        for (self.active_type_bindings) |binding| {
            if (!std.mem.eql(u8, binding.name, name)) continue;
            switch (binding.value) {
                .integer => |text| return text,
                .ty => {},
            }
        }
        return null;
    }

    pub fn inlineKnownArg(self: *const Lowerer, name: []const u8) ?InlineKnownArgValue {
        for (self.active_inline_known_args) |binding| {
            if (std.mem.eql(u8, binding.parameter_name, name)) return binding.value;
        }
        return null;
    }

    pub fn lowerTypeExpr(self: *Lowerer, type_expr_id: ast.TypeExprId) mlir.MlirType {
        return switch (self.file.typeExpr(type_expr_id).*) {
            .Path => |path| self.lowerNamedPathType(path.name),
            .Generic => |generic| lowerGenericType(self, generic),
            .Tuple => |tuple| blk: {
                var element_types: std.ArrayList(mlir.MlirType) = .empty;
                for (tuple.elements) |element| {
                    element_types.append(self.allocator, self.lowerTypeExpr(element)) catch
                        break :blk self.recordTypeFallback(.unsupported_syntax_type, self.typeExprRange(type_expr_id));
                }
                break :blk mlir.oraTupleTypeGet(
                    self.context,
                    element_types.items.len,
                    if (element_types.items.len == 0) null else element_types.items.ptr,
                );
            },
            .AnonymousStruct => |struct_type| blk: {
                var field_types: std.ArrayList(mlir.MlirType) = .empty;
                for (struct_type.fields) |field| {
                    field_types.append(self.allocator, self.lowerTypeExpr(field.type_expr)) catch
                        break :blk self.recordTypeFallback(.unsupported_syntax_type, self.typeExprRange(type_expr_id));
                }
                break :blk mlir.oraTupleTypeGet(
                    self.context,
                    field_types.items.len,
                    if (field_types.items.len == 0) null else field_types.items.ptr,
                );
            },
            .Array => |array| blk: {
                const len = self.lowerArraySizeOrError(array.size) orelse
                    break :blk self.recordTypeFallback(.unsupported_syntax_type, array.range);
                break :blk support.arrayMemRefType(self.context, self.lowerTypeExpr(array.element), len);
            },
            .Slice => |slice| support.sliceMemRefType(self.context, self.lowerTypeExpr(slice.element)),
            .ErrorUnion => |error_union| blk: {
                const payload_type = self.lowerTypeExpr(error_union.payload);
                var error_types: std.ArrayList(mlir.MlirType) = .empty;
                for (error_union.errors) |error_type_expr| {
                    error_types.append(self.allocator, self.lowerTypeExpr(error_type_expr)) catch
                        break :blk self.recordTypeFallback(.unsupported_syntax_type, self.typeExprRange(type_expr_id));
                }
                break :blk mlir.oraErrorUnionTypeGetWithErrors(
                    self.context,
                    payload_type,
                    error_types.items.len,
                    if (error_types.items.len == 0) null else error_types.items.ptr,
                );
            },
            .Error => self.recordTypeFallback(.syntax_error_type, self.typeExprRange(type_expr_id)),
        };
    }

    fn lowerArraySize(self: *const Lowerer, size: ast.TypeArraySize) ?u32 {
        return switch (size) {
            .Integer => |literal| support.parseArrayLen(literal.text),
            .Name => |name| if (self.substitutedInteger(std.mem.trim(u8, name.name, " \t\n\r"))) |text|
                support.parseArrayLen(text)
            else
                null,
        };
    }

    fn lowerArraySizeOrError(self: *Lowerer, size: ast.TypeArraySize) ?u32 {
        if (self.lowerArraySize(size)) |len| return len;
        switch (size) {
            .Integer => |literal| self.emitLoweringError(
                literal.range,
                "array length '{s}' does not fit in HIR array length type",
                .{literal.text},
            ) catch {},
            .Name => |name| {
                const trimmed = std.mem.trim(u8, name.name, " \t\n\r");
                if (self.substitutedInteger(trimmed)) |text| {
                    self.emitLoweringError(
                        name.range,
                        "array length '{s}' from '{s}' does not fit in HIR array length type",
                        .{ text, trimmed },
                    ) catch {};
                } else {
                    self.emitLoweringError(
                        name.range,
                        "array length '{s}' could not be resolved during HIR lowering",
                        .{trimmed},
                    ) catch {};
                }
            },
        }
        return null;
    }

    pub fn lowerExprType(self: *Lowerer, expr_id: ast.ExprId) mlir.MlirType {
        return self.lowerSemaType(self.typecheck.exprType(expr_id), support.exprRange(self.file, expr_id));
    }

    pub fn errorTypeHasPayload(self: *const Lowerer, ty: sema.Type) bool {
        const ctx = abi_layout_context.LayoutContext{
            .allocator = self.allocator,
            .provider = sema.abiLayoutProvider(self.file, self.item_index, self.typecheck),
        };
        return ctx.errorTypeHasPayload(ty);
    }

    pub fn errorUnionRequiresWideCarrier(self: *const Lowerer, ty: sema.Type) bool {
        return switch (ty) {
            .error_union => |error_union| blk: {
                for (error_union.error_types) |error_type| {
                    if (self.errorTypeHasPayload(error_type)) break :blk true;
                }
                break :blk false;
            },
            else => false,
        };
    }

    pub fn lowerSemaType(self: *Lowerer, ty: sema.Type, range: source.TextRange) mlir.MlirType {
        return switch (ty) {
            .never => support.reprIntegerType(self.context),
            .bool => support.boolType(self.context),
            .integer => |integer| support.lowerIntegerType(self.context, integer),
            .comptime_integer => self.recordTypeFallback(.unsupported_syntax_type, range),
            .address => support.addressType(self.context),
            .string => support.stringType(self.context),
            .bytes => support.bytesType(self.context),
            .fixed_bytes => support.reprIntegerType(self.context),
            .storage_slot => support.reprIntegerType(self.context),
            .storage_range => support.arrayMemRefType(self.context, support.reprIntegerType(self.context), 2),
            .external_proxy => support.addressType(self.context),
            .resource_domain => |resource| self.lowerSemaType(resource.carrier_type.*, range),
            .resource_place => |place| blk: {
                const carrier_type = place.domain_type.resourceCarrierType() orelse {
                    self.emitLoweringError(range, "resource place carrier must be resolved before HIR lowering", .{}) catch {};
                    break :blk self.recordTypeFallback(.unsupported_syntax_type, range);
                };
                break :blk self.lowerSemaType(carrier_type.*, range);
            },
            .void => mlir.oraNoneTypeCreate(self.context),
            .array => |array| blk: {
                const len = array.len orelse {
                    self.emitLoweringError(range, "array length must be resolved before HIR lowering", .{}) catch {};
                    break :blk self.recordTypeFallback(.unsupported_syntax_type, range);
                };
                if (len > std.math.maxInt(u32)) {
                    self.emitLoweringError(range, "array length {d} does not fit in HIR array length type", .{len}) catch {};
                    break :blk self.recordTypeFallback(.unsupported_syntax_type, range);
                }
                break :blk support.arrayMemRefType(self.context, self.lowerSemaType(array.element_type.*, range), @intCast(len));
            },
            .slice => |slice| support.sliceMemRefType(self.context, self.lowerSemaType(slice.element_type.*, range)),
            .map => |map| blk: {
                const key_type = if (map.key_type) |key|
                    self.lowerSemaType(key.*, range)
                else
                    self.recordTypeFallback(.unsupported_syntax_type, range);
                const value_type = if (map.value_type) |value|
                    self.lowerSemaType(value.*, range)
                else
                    self.recordTypeFallback(.unsupported_syntax_type, range);
                break :blk mlir.oraMapTypeGet(self.context, key_type, value_type);
            },
            .refinement => |refinement| blk: {
                const base_type = refinement.base_type.*;
                if (base_type == .named) {
                    if (self.substitutedType(base_type.named.name)) |substituted_base| {
                        var base_copy = substituted_base;
                        var refinement_copy = refinement;
                        refinement_copy.base_type = &base_copy;
                        break :blk support.lowerRefinementType(self.context, refinement_copy, self.allocator) catch
                            return self.recordTypeFallback(.unsupported_syntax_type, range);
                    }
                }
                break :blk support.lowerRefinementType(self.context, refinement, self.allocator) catch
                    return self.recordTypeFallback(.unsupported_syntax_type, range);
            },
            .struct_ => |named| mlir.oraStructTypeGet(self.context, support.strRef(named.name)),
            .contract => |named| mlir.oraStructTypeGet(self.context, support.strRef(named.name)),
            // Bitfields are lowered as packed integer wire values with attrs carrying layout metadata.
            .bitfield => support.reprIntegerType(self.context),
            .enum_ => |named| self.lowerEnumSemaType(named.name, range),
            .named => |named| if (self.substitutedType(named.name)) |substituted|
                self.lowerSemaType(substituted, range)
            else blk: {
                if (self.item_index.lookup(named.name)) |item_id| {
                    if (self.file.item(item_id).* == .Enum) break :blk self.lowerEnumSemaType(named.name, range);
                }
                break :blk mlir.oraStructTypeGet(self.context, support.strRef(named.name));
            },
            .error_union => |error_union| self.lowerErrorUnionSemaType(error_union, range),
            .unknown => self.recordTypeFallback(.sema_unknown, range),
            .function => |function| blk: {
                var param_types: std.ArrayList(mlir.MlirType) = .empty;
                for (function.param_types) |param_type| {
                    param_types.append(self.allocator, self.lowerSemaType(param_type, range)) catch
                        break :blk self.recordTypeFallback(.unsupported_function_sema_type, range);
                }

                var result_types: std.ArrayList(mlir.MlirType) = .empty;
                for (function.return_types) |return_type| {
                    result_types.append(self.allocator, self.lowerSemaType(return_type, range)) catch
                        break :blk self.recordTypeFallback(.unsupported_function_sema_type, range);
                }

                break :blk mlir.oraOraFunctionTypeGet(
                    self.context,
                    param_types.items.len,
                    if (param_types.items.len == 0) null else param_types.items.ptr,
                    result_types.items.len,
                    if (result_types.items.len == 0) null else result_types.items.ptr,
                );
            },
            .tuple => |elements| blk: {
                var element_types: std.ArrayList(mlir.MlirType) = .empty;
                for (elements) |element| {
                    element_types.append(self.allocator, self.lowerSemaType(element, range)) catch
                        break :blk self.recordTypeFallback(.unsupported_tuple_sema_type, range);
                }
                break :blk mlir.oraTupleTypeGet(
                    self.context,
                    element_types.items.len,
                    if (element_types.items.len == 0) null else element_types.items.ptr,
                );
            },
            .anonymous_struct => |struct_type| blk: {
                var field_names: std.ArrayList(mlir.MlirStringRef) = .empty;
                var field_types: std.ArrayList(mlir.MlirType) = .empty;
                for (struct_type.fields) |field| {
                    field_names.append(self.allocator, support.strRef(field.name)) catch
                        break :blk self.recordTypeFallback(.unsupported_tuple_sema_type, range);
                    field_types.append(self.allocator, self.lowerSemaType(field.ty, range)) catch
                        break :blk self.recordTypeFallback(.unsupported_tuple_sema_type, range);
                }
                break :blk mlir.oraAnonymousStructTypeGet(
                    self.context,
                    field_types.items.len,
                    if (field_names.items.len == 0) null else field_names.items.ptr,
                    if (field_types.items.len == 0) null else field_types.items.ptr,
                );
            },
        };
    }

    fn lowerEnumSemaType(self: *Lowerer, name: []const u8, range: source.TextRange) mlir.MlirType {
        if (self.typecheck.instantiatedEnumByName(name)) |instantiated| {
            if (enumInstHasPayload(instantiated)) return self.lowerInstantiatedEnumAdtType(instantiated, range);
            if (instantiated.repr_type) |repr| return self.lowerSemaType(repr, range);
            return support.reprIntegerType(self.context);
        }
        const item_id = self.item_index.lookup(name) orelse return self.recordTypeFallback(.unsupported_syntax_type, range);
        const enum_item = switch (self.file.item(item_id).*) {
            .Enum => |enum_item| enum_item,
            else => return self.recordTypeFallback(.unsupported_syntax_type, range),
        };
        if (enumItemHasPayload(enum_item)) return self.lowerEnumAdtType(enum_item, range);
        const base_type = enum_item.base_type orelse return support.reprIntegerType(self.context);
        const repr = type_descriptors.descriptorFromTypeExpr(self.allocator, self.file, self.item_index, base_type) catch
            return self.recordTypeFallback(.unsupported_syntax_type, range);
        return self.lowerSemaType(repr, range);
    }

    fn enumItemHasPayload(enum_item: ast.EnumItem) bool {
        for (enum_item.variants) |variant| {
            switch (variant.payload) {
                .none => {},
                else => return true,
            }
        }
        return false;
    }

    fn enumInstHasPayload(instantiated: sema.InstantiatedEnum) bool {
        for (instantiated.variants) |variant| {
            if (variant.payload_type != null) return true;
        }
        return false;
    }

    fn lowerInstantiatedEnumAdtType(self: *Lowerer, instantiated: sema.InstantiatedEnum, range: source.TextRange) mlir.MlirType {
        var variant_names: std.ArrayList(mlir.MlirStringRef) = .empty;
        var payload_types: std.ArrayList(mlir.MlirType) = .empty;
        for (instantiated.variants) |variant| {
            variant_names.append(self.allocator, support.strRef(variant.name)) catch
                return self.recordTypeFallback(.unsupported_syntax_type, range);
            payload_types.append(
                self.allocator,
                if (variant.payload_type) |payload| self.lowerSemaType(payload, range) else mlir.oraNoneTypeCreate(self.context),
            ) catch return self.recordTypeFallback(.unsupported_syntax_type, range);
        }
        return mlir.oraAdtTypeGet(
            self.context,
            support.strRef(instantiated.mangled_name),
            variant_names.items.len,
            if (variant_names.items.len == 0) null else variant_names.items.ptr,
            if (payload_types.items.len == 0) null else payload_types.items.ptr,
        );
    }

    fn lowerEnumAdtType(self: *Lowerer, enum_item: ast.EnumItem, range: source.TextRange) mlir.MlirType {
        var variant_names: std.ArrayList(mlir.MlirStringRef) = .empty;
        var payload_types: std.ArrayList(mlir.MlirType) = .empty;
        for (enum_item.variants) |variant| {
            variant_names.append(self.allocator, support.strRef(variant.name)) catch
                return self.recordTypeFallback(.unsupported_syntax_type, range);
            payload_types.append(self.allocator, self.lowerEnumVariantPayloadType(variant.payload, variant.range)) catch
                return self.recordTypeFallback(.unsupported_syntax_type, range);
        }
        return mlir.oraAdtTypeGet(
            self.context,
            support.strRef(enum_item.name),
            variant_names.items.len,
            if (variant_names.items.len == 0) null else variant_names.items.ptr,
            if (payload_types.items.len == 0) null else payload_types.items.ptr,
        );
    }

    fn lowerEnumVariantPayloadType(self: *Lowerer, payload: ast.EnumVariantPayload, range: source.TextRange) mlir.MlirType {
        return switch (payload) {
            .none => mlir.oraNoneTypeCreate(self.context),
            .positional => |types| blk: {
                if (types.len == 0) break :blk mlir.oraNoneTypeCreate(self.context);
                if (types.len == 1) break :blk self.lowerEnumPayloadTypeExpr(types[0], range);
                var element_types: std.ArrayList(mlir.MlirType) = .empty;
                for (types) |type_expr| {
                    element_types.append(self.allocator, self.lowerEnumPayloadTypeExpr(type_expr, range)) catch
                        break :blk self.recordTypeFallback(.unsupported_syntax_type, range);
                }
                break :blk mlir.oraTupleTypeGet(
                    self.context,
                    element_types.items.len,
                    if (element_types.items.len == 0) null else element_types.items.ptr,
                );
            },
            .named => |fields| blk: {
                if (fields.len == 0) break :blk mlir.oraNoneTypeCreate(self.context);
                var field_names: std.ArrayList(mlir.MlirStringRef) = .empty;
                var field_types: std.ArrayList(mlir.MlirType) = .empty;
                for (fields) |field| {
                    field_names.append(self.allocator, support.strRef(field.name)) catch
                        break :blk self.recordTypeFallback(.unsupported_syntax_type, range);
                    field_types.append(self.allocator, self.lowerEnumPayloadTypeExpr(field.type_expr, field.range)) catch
                        break :blk self.recordTypeFallback(.unsupported_syntax_type, range);
                }
                break :blk mlir.oraAnonymousStructTypeGet(
                    self.context,
                    field_types.items.len,
                    if (field_names.items.len == 0) null else field_names.items.ptr,
                    if (field_types.items.len == 0) null else field_types.items.ptr,
                );
            },
        };
    }

    fn lowerEnumPayloadTypeExpr(self: *Lowerer, type_expr: ast.TypeExprId, range: source.TextRange) mlir.MlirType {
        const ty = type_descriptors.descriptorFromTypeExpr(self.allocator, self.file, self.item_index, type_expr) catch
            return self.recordTypeFallback(.unsupported_syntax_type, range);
        return self.lowerSemaType(ty, range);
    }

    fn lowerErrorUnionSemaType(self: *Lowerer, error_union: sema_model.ErrorUnionType, range: source.TextRange) mlir.MlirType {
        const payload_type = self.lowerSemaType(error_union.payload_type.*, range);
        var error_types: std.ArrayList(mlir.MlirType) = .empty;
        for (error_union.error_types) |error_type| {
            error_types.append(self.allocator, self.lowerSemaType(error_type, range)) catch
                return self.recordTypeFallback(.unsupported_syntax_type, range);
        }
        return mlir.oraErrorUnionTypeGetWithErrors(
            self.context,
            payload_type,
            error_types.items.len,
            if (error_types.items.len == 0) null else error_types.items.ptr,
        );
    }

    pub fn lowerNamedPathType(self: *Lowerer, name: []const u8) mlir.MlirType {
        if (self.substitutedType(name)) |substituted| {
            return self.lowerSemaType(substituted, source.TextRange.empty(0));
        }
        if (refinements.isPathFormName(name)) {
            return mlir.oraNonZeroAddressTypeGet(self.context);
        }
        if (self.item_index.lookup(name)) |item_id| {
            switch (self.file.item(item_id).*) {
                .Bitfield => return support.reprIntegerType(self.context),
                else => {},
            }
        }
        return support.lowerPathType(self.context, name);
    }

    pub fn bitfieldItemByName(self: *const Lowerer, name: []const u8) ?ast.BitfieldItem {
        const item_id = self.item_index.lookup(name) orelse return null;
        return switch (self.file.item(item_id).*) {
            .Bitfield => |bitfield| bitfield,
            else => null,
        };
    }

    pub fn instantiatedBitfieldByName(self: *const Lowerer, name: []const u8) ?sema.InstantiatedBitfield {
        return self.typecheck.instantiatedBitfieldByName(name);
    }

    pub fn bitfieldFieldWidth(self: *const Lowerer, type_expr_id: ast.TypeExprId) ?u32 {
        return switch (self.file.typeExpr(type_expr_id).*) {
            .Path => |path| blk: {
                const trimmed = std.mem.trim(u8, path.name, " \t\n\r");
                if (std.mem.eql(u8, trimmed, "bool")) break :blk 1;
                if (std.mem.eql(u8, trimmed, "address")) break :blk 160;
                if (support.parseBitfieldIntegerType(trimmed)) |int_info| break :blk int_info.bits;
                break :blk null;
            },
            else => null,
        };
    }

    pub fn bitfieldFieldWidthFromType(self: *const Lowerer, ty: sema.Type) ?u32 {
        _ = self;
        return switch (ty) {
            .bool => 1,
            .address => 160,
            .integer => |integer| integer.bits,
            else => null,
        };
    }

    pub fn bitfieldFieldSignFromType(self: *const Lowerer, ty: sema.Type) u8 {
        _ = self;
        return switch (ty) {
            .integer => |integer| if (integer.signed == true) 's' else 'u',
            else => 'u',
        };
    }

    pub fn resolveBitfieldField(self: *const Lowerer, bitfield_name: []const u8, field_name: []const u8) anyerror!?ResolvedBitfieldField {
        if (self.instantiatedBitfieldByName(bitfield_name)) |bitfield| {
            const template = self.file.item(bitfield.template_item_id).Bitfield;
            const field_index = bitfield.fieldIndex(field_name) orelse return null;
            if (field_index >= bitfield.fields.len or field_index >= template.fields.len) return null;
            var next_offset: u32 = 0;
            for (bitfield.fields[0..field_index]) |field| {
                const width = field.width orelse self.bitfieldFieldWidthFromType(field.ty) orelse return error.InvalidBitfieldFieldType;
                const offset = field.offset orelse next_offset;
                next_offset = offset + width;
            }
            const field = bitfield.fields[field_index];
            const width = field.width orelse self.bitfieldFieldWidthFromType(field.ty) orelse return error.InvalidBitfieldFieldType;
            const offset = field.offset orelse next_offset;
            return .{
                .field = template.fields[field_index],
                .field_type = field.ty,
                .offset = offset,
                .width = width,
                .sign = self.bitfieldFieldSignFromType(field.ty),
            };
        }
        const bitfield_item_id = self.item_index.lookup(bitfield_name) orelse return null;
        const bitfield = switch (self.file.item(bitfield_item_id).*) {
            .Bitfield => |bitfield| bitfield,
            else => return null,
        };
        const field_index = self.item_index.lookupBitfieldFieldIndex(bitfield_item_id, field_name) orelse return null;
        if (field_index >= bitfield.fields.len) return null;
        var next_offset: u32 = 0;
        for (bitfield.fields[0..field_index]) |field| {
            const width = field.width orelse self.bitfieldFieldWidth(field.type_expr) orelse return error.InvalidBitfieldFieldType;
            const offset = field.offset orelse next_offset;
            next_offset = offset + width;
        }
        const field = bitfield.fields[field_index];
        const width = field.width orelse self.bitfieldFieldWidth(field.type_expr) orelse return error.InvalidBitfieldFieldType;
        const offset = field.offset orelse next_offset;
        return .{
            .field = field,
            .field_type = null,
            .offset = offset,
            .width = width,
            .sign = self.bitfieldFieldSign(field.type_expr),
        };
    }

    pub fn lowerResolvedBitfieldFieldType(self: *Lowerer, resolved: ResolvedBitfieldField, range: source.TextRange) mlir.MlirType {
        if (resolved.field_type) |field_type| {
            if (field_type.kind() != .comptime_integer) {
                return self.lowerSemaType(field_type, range);
            }
        }
        switch (self.file.typeExpr(resolved.field.type_expr).*) {
            .Path => |path| {
                const trimmed = std.mem.trim(u8, path.name, " \t\n\r");
                if (std.mem.eql(u8, trimmed, "bool")) return support.boolType(self.context);
                if (support.parseBitfieldIntegerType(trimmed) != null) {
                    return mlir.oraIntegerTypeCreate(self.context, @intCast(resolved.width));
                }
            },
            else => {},
        }
        return self.lowerTypeExpr(resolved.field.type_expr);
    }

    pub fn isGenericTypeParameter(self: *const Lowerer, parameter: ast.Parameter) bool {
        if (!parameter.is_comptime) return false;
        return switch (self.file.typeExpr(parameter.type_expr).*) {
            .Path => |path| std.mem.eql(u8, path.name, "type"),
            else => false,
        };
    }

    pub fn runtimeFunctionParameters(self: *const Lowerer, function: ast.FunctionItem) ![]const ast.Parameter {
        var first_runtime: ?usize = null;
        var runtime_count: usize = 0;
        var has_comptime_after_runtime = false;
        for (function.parameters, 0..) |parameter, index| {
            if (parameter.is_comptime) {
                if (first_runtime != null) has_comptime_after_runtime = true;
                continue;
            }
            if (first_runtime == null) first_runtime = index;
            runtime_count += 1;
        }

        const start = first_runtime orelse return &.{};
        if (!has_comptime_after_runtime) return function.parameters[start..];

        var parameters: std.ArrayList(ast.Parameter) = .empty;
        for (function.parameters) |parameter| {
            if (parameter.is_comptime) continue;
            try parameters.append(self.allocator, parameter);
        }
        std.debug.assert(parameters.items.len == runtime_count);
        return parameters.toOwnedSlice(self.allocator);
    }

    pub fn resolvedRuntimeParameterTypeForCall(self: *Lowerer, function: ast.FunctionItem, parameter: ast.Parameter, call: ast.CallExpr) !sema.Type {
        if (!function.is_generic) {
            return self.typecheck.pattern_types[parameter.pattern.index()].type;
        }

        var inline_bindings: [inline_generic_binding_capacity]GenericTypeBinding = undefined;
        const bindings = (try self.genericTypeBindingsForCall(function, call, inline_bindings[0..])) orelse {
            return self.typecheck.pattern_types[parameter.pattern.index()].type;
        };

        const type_expr = parameter.type_expr;
        const type_expr_node = self.file.typeExpr(type_expr).*;
        switch (type_expr_node) {
            .Path => |path| {
                const trimmed = std.mem.trim(u8, path.name, " \t\n\r");
                for (bindings) |binding| {
                    if (!std.mem.eql(u8, binding.name, trimmed)) continue;
                    if (hirGenericBindingType(binding)) |bound_type| return bound_type;
                    break;
                }
            },
            else => {},
        }

        return self.typecheck.pattern_types[parameter.pattern.index()].type;
    }

    pub fn genericTypeBindingsForCall(
        self: *Lowerer,
        function: ast.FunctionItem,
        call: ast.CallExpr,
        scratch: []GenericTypeBinding,
    ) !?[]const GenericTypeBinding {
        const comptime_count = self.comptimeParameterCount(function);
        if (comptime_count == 0) return &.{};
        const method_receiver_supplied = self.callSuppliesMethodReceiver(call.callee) and self.functionHasRuntimeSelf(function);
        const effective_runtime_count = generic_call_args.explicitArgumentCount(function, .{ .skip_first_runtime_parameter = method_receiver_supplied }) - comptime_count;

        if (call.args.len == comptime_count + effective_runtime_count) {
            const bindings = try self.genericTypeBindingBuffer(comptime_count, scratch);
            self.bindExplicitGenericCallArguments(function, call, method_receiver_supplied, bindings) catch |err| switch (err) {
                error.InvalidGenericArgumentCount => return null,
                else => return err,
            };
            return bindings;
        }

        if (call.args.len != effective_runtime_count) return null;

        const bindings = try self.genericTypeBindingBuffer(comptime_count, scratch);
        for (function.parameters[0..comptime_count], 0..) |param, index| {
            const name = self.patternName(param.pattern) orelse return null;
            bindings[index] = .{
                .name = name,
                .value = .{ .ty = .{ .unknown = {} } },
                .mangle_name = "",
            };
        }

        var runtime_index: usize = 0;
        for (function.parameters) |parameter| {
            if (parameter.is_comptime) continue;
            if (method_receiver_supplied and runtime_index == 0 and std.mem.eql(u8, self.patternName(parameter.pattern) orelse "", "self")) continue;
            if (runtime_index >= call.args.len) break;
            const arg_type = self.typecheck.exprType(call.args[runtime_index]);
            if (arg_type.kind() != .unknown) {
                try self.inferHirBinding(function, comptime_count, parameter, arg_type, bindings);
            }
            runtime_index += 1;
        }

        for (bindings) |*binding| {
            if (binding.mangle_name.len == 0) {
                binding.mangle_name = switch (binding.value) {
                    .ty => |ty| try self.typeMangleName(ty),
                    .integer => |text| text,
                };
            }
        }

        return bindings;
    }

    fn bindExplicitGenericCallArguments(
        self: *Lowerer,
        function: ast.FunctionItem,
        call: ast.CallExpr,
        method_receiver_supplied: bool,
        bindings: []GenericTypeBinding,
    ) !void {
        var iter = generic_call_args.iterator(function, call, .{ .skip_first_runtime_parameter = method_receiver_supplied });
        while (try iter.next()) |entry| {
            if (entry.comptime_index) |binding_index| {
                if (binding_index >= bindings.len) return error.InvalidGenericArgumentCount;
                const type_name = self.patternName(entry.parameter.pattern) orelse return error.InvalidGenericArgumentCount;
                const binding = (try self.genericBindingForCallArg(entry.parameter, type_name, entry.arg)) orelse return error.InvalidGenericArgumentCount;
                bindings[binding_index] = .{
                    .name = binding.name,
                    .value = binding.value,
                    .mangle_name = binding.mangle_name,
                };
            }
        }
        if (iter.comptime_index != bindings.len or iter.arg_index != call.args.len) return error.InvalidGenericArgumentCount;
    }

    fn genericTypeBindingBuffer(self: *Lowerer, count: usize, scratch: []GenericTypeBinding) ![]GenericTypeBinding {
        if (count <= scratch.len) return scratch[0..count];
        return self.allocator.alloc(GenericTypeBinding, count);
    }

    pub fn stripGenericCallArgs(self: *Lowerer, function: ast.FunctionItem, call: ast.CallExpr) []const ast.ExprId {
        const comptime_count = self.comptimeParameterCount(function);
        const runtime_count = generic_call_args.runtimeParameterCount(function);
        if (call.args.len == runtime_count) return call.args;
        if (call.args.len != comptime_count + runtime_count) return &.{};

        const runtime_args = self.allocator.alloc(ast.ExprId, runtime_count) catch return &.{};
        var out_index: usize = 0;
        var iter = generic_call_args.iterator(function, call, .{});
        while ((iter.next() catch return &.{})) |entry| {
            if (entry.comptime_index != null) continue;
            if (out_index >= runtime_args.len) return &.{};
            runtime_args[out_index] = entry.arg;
            out_index += 1;
        }
        return if (out_index == runtime_args.len) runtime_args else &.{};
    }

    pub fn leadingComptimeParameterCount(self: *const Lowerer, function: ast.FunctionItem) usize {
        _ = self;
        var count: usize = 0;
        for (function.parameters) |parameter| {
            if (!parameter.is_comptime) break;
            count += 1;
        }
        return count;
    }

    pub fn comptimeParameterCount(self: *const Lowerer, function: ast.FunctionItem) usize {
        _ = self;
        return generic_call_args.comptimeParameterCount(function);
    }

    pub fn leadingGenericTypeParameterCount(self: *const Lowerer, function: ast.FunctionItem) usize {
        var count: usize = 0;
        for (function.parameters) |parameter| {
            if (!parameter.is_comptime) break;
            if (!self.isGenericTypeParameter(parameter)) break;
            count += 1;
        }
        return count;
    }

    pub fn functionHasRuntimeSelf(self: *const Lowerer, function: ast.FunctionItem) bool {
        return sema_model.functionHasRuntimeSelf(self.file, function);
    }

    pub fn callSuppliesMethodReceiver(self: *const Lowerer, expr_id: ast.ExprId) bool {
        if (expr_id.index() >= self.file.expressions.len) return false;
        return switch (self.file.expression(expr_id).*) {
            .Field => true,
            .Group => |group| self.callSuppliesMethodReceiver(group.expr),
            else => false,
        };
    }

    pub fn mangleGenericFunctionName(self: *Lowerer, base_name: []const u8, bindings: []const GenericTypeBinding) ![]const u8 {
        var name = std.ArrayList(u8).empty;
        var total_len = base_name.len;
        for (bindings) |binding| {
            total_len += 2 + binding.mangle_name.len;
        }
        try name.ensureTotalCapacityPrecise(self.allocator, total_len);
        try name.appendSlice(self.allocator, base_name);
        for (bindings) |binding| {
            try name.appendSlice(self.allocator, "__");
            for (binding.mangle_name) |ch| {
                try name.append(self.allocator, if (std.ascii.isAlphanumeric(ch)) ch else '_');
            }
        }
        return name.toOwnedSlice(self.allocator);
    }

    pub fn patternName(self: *const Lowerer, pattern_id: ast.PatternId) ?[]const u8 {
        return switch (self.file.pattern(pattern_id).*) {
            .Name => |name| name.name,
            else => null,
        };
    }

    fn typeArgNameFromExpr(self: *const Lowerer, expr_id: ast.ExprId) ?[]const u8 {
        return switch (self.file.expression(expr_id).*) {
            .Name => |name| name.name,
            .TypeValue => |type_value| self.typeArgNameFromTypeExpr(type_value.type_expr),
            .Group => |group| self.typeArgNameFromExpr(group.expr),
            else => null,
        };
    }

    fn typeArgNameFromTypeExpr(self: *const Lowerer, type_expr_id: ast.TypeExprId) ?[]const u8 {
        return switch (self.file.typeExpr(type_expr_id).*) {
            .Path => |path| path.name,
            else => null,
        };
    }

    fn typeArgTypeFromExpr(self: *const Lowerer, expr_id: ast.ExprId) ?sema.Type {
        return switch (self.file.expression(expr_id).*) {
            .TypeValue => self.typecheck.exprType(expr_id),
            .Group => |group| self.typeArgTypeFromExpr(group.expr),
            else => null,
        };
    }

    fn integerArgText(self: *const Lowerer, expr_id: ast.ExprId) ?[]const u8 {
        return switch (self.file.expression(expr_id).*) {
            .IntegerLiteral => |literal| std.mem.trim(u8, literal.text, " \t\n\r"),
            .Group => |group| self.integerArgText(group.expr),
            else => null,
        };
    }

    fn genericBindingForCallArg(self: *Lowerer, parameter: ast.Parameter, name: []const u8, arg_expr: ast.ExprId) !?GenericTypeBinding {
        if (self.isGenericTypeParameter(parameter)) {
            if (self.typeArgTypeFromExpr(arg_expr)) |arg_type| {
                if (arg_type.kind() != .unknown) {
                    return .{
                        .name = name,
                        .value = .{ .ty = arg_type },
                        .mangle_name = try self.typeMangleName(arg_type),
                    };
                }
            }
            const concrete_name = self.typeArgNameFromExpr(arg_expr) orelse return null;
            return .{
                .name = name,
                .value = .{ .ty = descriptorFromPathName(self.file, self.item_index, concrete_name) },
                .mangle_name = try self.allocator.dupe(u8, std.mem.trim(u8, concrete_name, " \t\n\r")),
            };
        }
        if (parameter.is_comptime) {
            const integer_text = self.integerArgText(arg_expr) orelse return null;
            return .{
                .name = name,
                .value = .{ .integer = integer_text },
                .mangle_name = try self.allocator.dupe(u8, integer_text),
            };
        }
        return null;
    }

    fn inferHirBinding(
        self: *Lowerer,
        function: ast.FunctionItem,
        generic_count: usize,
        param: ast.Parameter,
        arg_type: sema.Type,
        bindings: []GenericTypeBinding,
    ) !void {
        try self.inferHirBindingsFromTypeExpr(function, generic_count, param.type_expr, arg_type, bindings);
    }

    fn inferHirBindingsFromTypeExpr(
        self: *Lowerer,
        function: ast.FunctionItem,
        generic_count: usize,
        type_expr_id: ast.TypeExprId,
        arg_type: sema.Type,
        bindings: []GenericTypeBinding,
    ) !void {
        switch (self.file.typeExpr(type_expr_id).*) {
            .Path => |path| {
                const name = path.name;
                var index: usize = 0;
                for (function.parameters) |generic_param| {
                    if (!generic_param.is_comptime) continue;
                    if (index >= generic_count) break;
                    defer index += 1;
                    const param_name = self.patternName(generic_param.pattern) orelse continue;
                    if (!std.mem.eql(u8, name, param_name)) continue;
                    if (!self.isGenericTypeParameter(generic_param)) continue;

                    if (bindings[index].mangle_name.len > 0) {
                        const existing = hirGenericBindingType(bindings[index]) orelse return;
                        if (shouldDeferLiteralMangleBinding(existing, arg_type)) return;
                        const existing_mangle = try self.typeMangleName(existing);
                        const arg_mangle = try self.typeMangleName(arg_type);
                        if (!std.mem.eql(u8, existing_mangle, arg_mangle)) {
                            bindings[index].mangle_name = "";
                            bindings[index].value = .{ .ty = .{ .unknown = {} } };
                        }
                        return;
                    }

                    bindings[index].value = .{ .ty = arg_type };
                    bindings[index].mangle_name = try self.typeMangleName(arg_type);
                    return;
                }
            },
            .Generic => |generic| {
                const base_name = std.mem.trim(u8, generic.name, " \t\n\r");
                if (std.mem.eql(u8, base_name, "Result") and generic.args.len == 2 and arg_type.kind() == .error_union) {
                    if (generic.args[0] == .Type) {
                        try self.inferHirBindingsFromTypeExpr(function, generic_count, generic.args[0].Type, arg_type.error_union.payload_type.*, bindings);
                    }
                    if (generic.args[1] == .Type and arg_type.error_union.error_types.len == 1) {
                        try self.inferHirBindingsFromTypeExpr(function, generic_count, generic.args[1].Type, arg_type.error_union.error_types[0], bindings);
                    }
                }
            },
            .Array => |array| {
                if (arg_type.kind() != .array) return;
                try self.inferHirBindingFromArraySize(function, generic_count, array.size, arg_type.array.len, bindings);
                try self.inferHirBindingsFromTypeExpr(function, generic_count, array.element, arg_type.array.element_type.*, bindings);
            },
            .ErrorUnion => |error_union| {
                if (arg_type.kind() != .error_union) return;
                try self.inferHirBindingsFromTypeExpr(function, generic_count, error_union.payload, arg_type.error_union.payload_type.*, bindings);
                if (error_union.errors.len == 1 and arg_type.error_union.error_types.len == 1) {
                    try self.inferHirBindingsFromTypeExpr(function, generic_count, error_union.errors[0], arg_type.error_union.error_types[0], bindings);
                }
            },
            else => {},
        }
    }

    fn inferHirBindingFromArraySize(
        self: *Lowerer,
        function: ast.FunctionItem,
        generic_count: usize,
        size: ast.TypeArraySize,
        arg_len: ?u32,
        bindings: []GenericTypeBinding,
    ) !void {
        const len = arg_len orelse return;
        const name = switch (size) {
            .Name => |path| std.mem.trim(u8, path.name, " \t\n\r"),
            .Integer => return,
        };
        const value_text = try std.fmt.allocPrint(self.allocator, "{d}", .{len});
        self.bindHirGenericInteger(function, generic_count, name, value_text, bindings);
    }

    fn bindHirGenericInteger(
        self: *Lowerer,
        function: ast.FunctionItem,
        generic_count: usize,
        name: []const u8,
        integer_text: []const u8,
        bindings: []GenericTypeBinding,
    ) void {
        var index: usize = 0;
        for (function.parameters) |generic_param| {
            if (!generic_param.is_comptime) continue;
            if (index >= generic_count) break;
            defer index += 1;
            const param_name = self.patternName(generic_param.pattern) orelse continue;
            if (!std.mem.eql(u8, name, param_name)) continue;
            if (!self.isGenericIntegerParameter(generic_param)) continue;

            if (bindings[index].mangle_name.len > 0) {
                const existing = hirGenericBindingInteger(bindings[index]) orelse return;
                if (!std.mem.eql(u8, existing, integer_text)) {
                    bindings[index].mangle_name = "";
                    bindings[index].value = .{ .ty = .{ .unknown = {} } };
                }
                return;
            }

            bindings[index].value = .{ .integer = integer_text };
            bindings[index].mangle_name = integer_text;
            return;
        }
    }

    fn hirGenericBindingType(binding: GenericTypeBinding) ?sema.Type {
        return switch (binding.value) {
            .ty => |ty| ty,
            .integer => null,
        };
    }

    fn hirGenericBindingInteger(binding: GenericTypeBinding) ?[]const u8 {
        return switch (binding.value) {
            .integer => |text| text,
            .ty => null,
        };
    }

    fn isGenericIntegerParameter(self: *const Lowerer, parameter: ast.Parameter) bool {
        if (!parameter.is_comptime) return false;
        return switch (self.file.typeExpr(parameter.type_expr).*) {
            .Path => |path| type_descriptors.integerTypeFromName(std.mem.trim(u8, path.name, " \t\n\r")) != null,
            else => false,
        };
    }

    fn shouldDeferLiteralMangleBinding(existing: sema.Type, candidate: sema.Type) bool {
        if (!hirTypeIsInteger(existing) or !hirTypeIsInteger(candidate)) return false;
        return candidate.kind() == .comptime_integer;
    }

    fn hirTypeIsInteger(ty: sema.Type) bool {
        return switch (ty.kind()) {
            .integer, .comptime_integer => true,
            else => false,
        };
    }

    pub fn typeMangleName(self: *Lowerer, ty: sema.Type) ![]const u8 {
        var name = std.ArrayList(u8).empty;
        try appendSemaTypeMangleName(self.allocator, &name, ty);
        return name.toOwnedSlice(self.allocator);
    }

    fn recordTypeFallback(self: *Lowerer, reason: TypeFallbackReason, range: source.TextRange) mlir.MlirType {
        self.type_fallback_count += 1;
        self.type_fallbacks.append(self.allocator, .{
            .reason = reason,
            .location = .{
                .file_id = self.file.file_id,
                .range = range,
            },
        }) catch {};
        return support.unknownTypeFallbackI256(self.context);
    }

    pub fn recordPlaceholder(self: *Lowerer) void {
        self.placeholder_count += 1;
    }

    pub fn emitLoweringError(self: *Lowerer, range: source.TextRange, comptime fmt: []const u8, args: anytype) !void {
        const message = try std.fmt.allocPrint(self.allocator, fmt, args);
        defer self.allocator.free(message);
        try self.diagnostics.appendError(message, .{
            .file_id = self.file.file_id,
            .range = range,
        });
    }

    fn typeExprRange(self: *const Lowerer, type_expr_id: ast.TypeExprId) source.TextRange {
        return switch (self.file.typeExpr(type_expr_id).*) {
            .Path => |node| node.range,
            .Generic => |node| node.range,
            .Tuple => |node| node.range,
            .AnonymousStruct => |node| node.range,
            .Array => |node| node.range,
            .Slice => |node| node.range,
            .ErrorUnion => |node| node.range,
            .Error => |node| node.range,
        };
    }
};

const ContractLowerer = struct {
    parent: *Lowerer,
    block: mlir.MlirBlock,

    const ContractLowering = contract_lowering.mixin(ContractLowerer, Lowerer, FunctionLowerer);
    pub const lowerInvariant = ContractLowering.lowerInvariant;
};

const FunctionLowerer = struct {
    pub const CheckedRefinement = struct {
        value: mlir.MlirValue,
        refinement: sema.RefinementType,
        block: mlir.MlirBlock,
        guard: mlir.MlirOperation,
        previous: ?*const CheckedRefinement,
    };

    const DeferredReturnKind = enum {
        none,
        ora_yield,
        scf_yield,
    };

    pub const ExtraVerificationClause = struct {
        kind: ast.SpecClauseKind,
        expr: ast.ExprId,
        range: source.TextRange,
        source_fact_id: ?ast.SourceFactId = null,
        verification_context: ?[]const u8 = null,
        pattern_aliases: []const PatternAlias = &.{},
    };

    pub const PatternAlias = struct {
        source: ast.PatternId,
        target: ast.PatternId,
    };

    parent: *Lowerer,
    item_id: ?ast.ItemId,
    function: ?ast.FunctionItem,
    op: mlir.MlirOperation,
    block: mlir.MlirBlock,
    locals: hir_locals.LocalEnv,
    return_type: ?mlir.MlirType,
    semantic_return_type: ?sema.Type = null,
    checked_refinements: ?*const CheckedRefinement = null,
    current_return_value: ?mlir.MlirValue = null,
    deferred_return_flag: ?mlir.MlirValue = null,
    deferred_return_value_slot: ?mlir.MlirValue = null,
    deferred_return_kind: DeferredReturnKind = .none,
    deferred_return_carried_locals: []const hir_locals.LocalId = &.{},
    in_try_block: bool = false,
    in_ghost_context: bool = false,
    extra_verification_clauses: []const ExtraVerificationClause = &.{},
    current_scf_carried_locals: ?[]const hir_locals.LocalId = null,
    loop_context: ?*const support.LoopContext = null,
    block_context: ?*const support.BlockContext = null,
    switch_context: ?*const support.SwitchContext = null,
    unrolled_loop_context: ?*support.UnrolledLoopContext = null,
    unroll_multiplier: u64 = 1,

    const FunctionCore = function_core.mixin(FunctionLowerer, Lowerer);
    const ControlFlow = control_flow.mixin(FunctionLowerer, Lowerer);
    const ExprLowering = expr_lowering.mixin(FunctionLowerer, Lowerer);

    pub const init = FunctionCore.init;
    pub const initContractContext = FunctionCore.initContractContext;
    pub const lower = FunctionCore.lower;
    pub const cloneLocals = FunctionCore.cloneLocals;
    pub const lowerBody = FunctionCore.lowerBody;
    pub const lowerStmt = FunctionCore.lowerStmt;
    pub const lowerInvariantFact = FunctionCore.lowerInvariantFact;
    pub const lowerStatementInvariants = FunctionCore.lowerStatementInvariants;
    pub const ensureDeferredReturnSlots = FunctionCore.ensureDeferredReturnSlots;
    pub const attachAssertMessageSelector = FunctionCore.attachAssertMessageSelector;
    pub const appendDeferredReturnTerminator = FunctionCore.appendDeferredReturnTerminator;
    pub const appendDeferredReturnCheck = FunctionCore.appendDeferredReturnCheck;
    pub const bindPatternValue = FunctionCore.bindPatternValue;
    pub const storePattern = FunctionCore.storePattern;
    pub const convertValueForFlow = FunctionCore.convertValueForFlow;
    pub const convertValueForFlowWithSignedness = FunctionCore.convertValueForFlowWithSignedness;
    pub const convertValueForSemaFlow = FunctionCore.convertValueForSemaFlow;
    pub const convertValueForCheckedFlow = FunctionCore.convertValueForCheckedFlow;
    pub const lowerCheckedPower = FunctionCore.lowerCheckedPower;
    pub const lowerPowerWithOverflow = FunctionCore.lowerPowerWithOverflow;
    pub const createBitfieldFieldExtract = FunctionCore.createBitfieldFieldExtract;
    pub const createBitfieldFieldUpdate = FunctionCore.createBitfieldFieldUpdate;
    pub const appendUnsupportedControlPlaceholder = FunctionCore.appendUnsupportedControlPlaceholder;
    pub const filterCarriedLocals = FunctionCore.filterCarriedLocals;
    pub const buildCarriedResultTypes = FunctionCore.buildCarriedResultTypes;
    pub const materializeCarriedLocalValue = FunctionCore.materializeCarriedLocalValue;
    pub const attachLoopControlManifest = FunctionCore.attachLoopControlManifest;
    pub const evalKnownIntExpr = FunctionCore.evalKnownIntExpr;
    pub const evalKnownBoolExpr = FunctionCore.evalKnownBoolExpr;
    pub const evalKnownExprValue = FunctionCore.evalKnownExprValue;
    pub const appendOraYieldFromLocals = FunctionCore.appendOraYieldFromLocals;
    pub const appendScfYieldFromLocals = FunctionCore.appendScfYieldFromLocals;
    pub const writeBackCarriedLocals = FunctionCore.writeBackCarriedLocals;
    pub const annotateCarriedLocalResults = FunctionCore.annotateCarriedLocalResults;
    pub const emitCheckedShiftAmountAssert = FunctionCore.emitCheckedShiftAmountAssert;
    pub const emitCheckedDivRemSafetyAsserts = FunctionCore.emitCheckedDivRemSafetyAsserts;
    pub const emitFixedArrayBoundsAssert = FunctionCore.emitFixedArrayBoundsAssert;
    pub const emitDynamicIndexBoundsAssert = FunctionCore.emitDynamicIndexBoundsAssert;
    pub const emitOverflowAssert = FunctionCore.emitOverflowAssert;

    pub const lowerIfStmt = ControlFlow.lowerIfStmt;
    pub const lowerLabeledBlockStmt = ControlFlow.lowerLabeledBlockStmt;
    pub const lowerTryStmt = ControlFlow.lowerTryStmt;
    pub const lowerWhileStmt = ControlFlow.lowerWhileStmt;
    pub const simulateUnrolledBody = ControlFlow.simulateUnrolledBody;
    pub const lowerSwitchStmt = ControlFlow.lowerSwitchStmt;
    pub const buildSwitchPatternData = ControlFlow.buildSwitchPatternData;
    pub const buildSwitchExprPatternData = ControlFlow.buildSwitchExprPatternData;
    pub const appendSwitchPatternData = ControlFlow.appendSwitchPatternData;
    pub const lowerSwitchCaseBlock = ControlFlow.lowerSwitchCaseBlock;
    pub const lowerSwitchExpr = ControlFlow.lowerSwitchExpr;
    pub const switchPatternValue = ControlFlow.switchPatternValue;

    pub const lowerExpr = ExprLowering.lowerExpr;
    pub const lowerExprForFlowTarget = ExprLowering.lowerExprForFlowTarget;
    pub const lowerNameExpr = ExprLowering.lowerNameExpr;
    pub const lowerUnary = ExprLowering.lowerUnary;
    pub const lowerBinary = ExprLowering.lowerBinary;
    pub const annotateIntegerBinary = ExprLowering.annotateIntegerBinary;
    pub const maybeEmitCheckedBinaryOverflowAssert = ExprLowering.maybeEmitCheckedBinaryOverflowAssert;
    pub const createCompareOp = ExprLowering.createCompareOp;
    pub const lowerCall = ExprLowering.lowerCall;
    pub const lowerBuiltin = ExprLowering.lowerBuiltin;
    pub const createValuePlaceholder = ExprLowering.createValuePlaceholder;
    pub const createAggregatePlaceholder = ExprLowering.createAggregatePlaceholder;
    pub const defaultValue = ExprLowering.defaultValue;
    pub const typeIsVoid = ExprLowering.typeIsVoid;
};

fn lowerGenericType(lowerer: *Lowerer, generic: ast.GenericTypeExpr) mlir.MlirType {
    if (std.mem.eql(u8, generic.name, "map") and generic.args.len == 2) {
        const key_type = switch (generic.args[0]) {
            .Type => |type_expr| lowerer.lowerTypeExpr(type_expr),
            else => lowerer.recordTypeFallback(.invalid_generic_type_arg, generic.range),
        };
        const value_type = switch (generic.args[1]) {
            .Type => |type_expr| lowerer.lowerTypeExpr(type_expr),
            else => lowerer.recordTypeFallback(.invalid_generic_type_arg, generic.range),
        };
        return mlir.oraMapTypeGet(lowerer.context, key_type, value_type);
    }
    if (std.mem.eql(u8, generic.name, "Result") and generic.args.len == 2) {
        const payload_type = switch (generic.args[0]) {
            .Type => |type_expr| lowerer.lowerTypeExpr(type_expr),
            else => return lowerer.recordTypeFallback(.invalid_generic_type_arg, generic.range),
        };
        const error_type = switch (generic.args[1]) {
            .Type => |type_expr| lowerer.lowerTypeExpr(type_expr),
            else => return lowerer.recordTypeFallback(.invalid_generic_type_arg, generic.range),
        };
        var error_types = [_]mlir.MlirType{error_type};
        return mlir.oraErrorUnionTypeGetWithErrors(lowerer.context, payload_type, error_types.len, &error_types);
    }
    if (support.isRefinementTypeName(generic.name) and generic.args.len > 0) {
        const resolved_args = lowerRefinementArgs(lowerer, generic.args) orelse return lowerer.recordTypeFallback(.invalid_generic_type_arg, generic.range);
        const base_type = switch (generic.args[0]) {
            .Type => |type_expr| lowerer.lowerTypeExpr(type_expr),
            else => return lowerer.recordTypeFallback(.invalid_generic_type_arg, generic.range),
        };
        return support.buildRefinementType(lowerer.context, generic.name, base_type, resolved_args) orelse
            lowerer.recordTypeFallback(.invalid_generic_type_arg, generic.range);
    }
    if (generic.args.len > 0) {
        return switch (generic.args[0]) {
            .Type => |type_expr| lowerer.lowerTypeExpr(type_expr),
            else => lowerer.recordTypeFallback(.invalid_generic_type_arg, generic.range),
        };
    }
    if (refinements.isPathFormName(generic.name)) {
        return mlir.oraNonZeroAddressTypeGet(lowerer.context);
    }
    return support.lowerPathType(lowerer.context, generic.name);
}

fn lowerRefinementArgs(lowerer: *Lowerer, args: []const ast.TypeArg) ?[]const RefinementArg {
    const resolved = lowerer.allocator.alloc(RefinementArg, args.len) catch return null;
    for (args, 0..) |arg, index| {
        resolved[index] = switch (arg) {
            .Integer => |literal| .{ .Integer = .{ .text = literal.text } },
            .Type => |type_expr| if (typeExprIntegerBinding(lowerer, type_expr)) |integer| blk: {
                break :blk .{ .Integer = .{ .text = integer } };
            } else .{ .Type = {} },
        };
    }
    return resolved;
}

fn typeExprIntegerBinding(lowerer: *const Lowerer, type_expr: ast.TypeExprId) ?[]const u8 {
    return switch (lowerer.file.typeExpr(type_expr).*) {
        .Path => |path| blk: {
            const trimmed = std.mem.trim(u8, path.name, " \t\n\r");
            if (lowerer.substitutedInteger(trimmed)) |integer| break :blk integer;
            break :blk integer_constants.lookup(trimmed);
        },
        else => null,
    };
}
