const std = @import("std");
const mlir = @import("mlir_c_api").c;
const ast = @import("../ast/mod.zig");
const sema = @import("../sema/mod.zig");
const ora_types = @import("ora_types");
const type_builtin = ora_types.builtin;
const integer_constants = ora_types.integer_constants;
const refinements = ora_types.refinement_semantics;
const type_descriptors = @import("../sema/type_descriptors.zig");
const source = @import("../source/mod.zig");
const abi_support = @import("abi.zig");
const hir_locals = @import("locals.zig");
const support = @import("support.zig");
const analysis = @import("analysis.zig");

const appendEmptyScfYield = support.appendEmptyScfYield;
const appendEmptyYield = support.appendEmptyYield;
const appendOp = support.appendOp;
const appendOraYieldValues = support.appendOraYieldValues;
const appendScfYieldValues = support.appendScfYieldValues;
const appendValueOp = support.appendValueOp;
const boolType = support.boolType;
const clearKnownTerminator = support.clearKnownTerminator;
const createIntegerConstant = support.createIntegerConstant;
const cmpPredicate = support.cmpPredicate;
const namedStringAttr = support.namedStringAttr;
const namedBoolAttr = support.namedBoolAttr;
const nullStringRef = support.nullStringRef;
const parseI64Literal = support.parseI64Literal;
const parseUnsignedIntegerLiteral = support.parseUnsignedIntegerLiteral;
const reprIntegerType = support.reprIntegerType;
const strRef = support.strRef;
const LocalEnv = hir_locals.LocalEnv;
const LocalId = hir_locals.LocalId;
const LocalIdList = hir_locals.LocalIdList;
const LocalIdSet = hir_locals.LocalIdSet;
const BlockContext = support.BlockContext;
const LoopContext = support.LoopContext;
const LoopControlKind = support.LoopControlKind;
const LoopControlManifestEntry = support.LoopControlManifestEntry;
const SwitchContext = support.SwitchContext;
const UnrolledLoopContext = support.UnrolledLoopContext;
const UnrolledLoopSignal = support.UnrolledLoopSignal;
const runtime_loop_unroll_limit = support.runtime_loop_unroll_limit;
const runtime_total_unroll_budget = support.runtime_total_unroll_budget;
const bodyContainsLoopControl = analysis.bodyContainsLoopControl;
const bodyMayReturn = analysis.bodyMayReturn;
const collectLoopCarriedLocals = analysis.collectLoopCarriedLocals;
const statementMayReturn = analysis.statementMayReturn;
const RefinementType = ora_types.RefinementType;

const EnsureExitKind = enum { ok, err };

pub fn mixin(FunctionLowerer: type, Lowerer: type) type {
    return struct {
        const PatternValueCache = struct {
            const Entry = struct {
                pattern_id: ast.PatternId,
                value: mlir.MlirValue,
            };

            const IndexEntry = struct {
                pattern_id: ast.PatternId,
                index: mlir.MlirValue,
            };

            entries: std.ArrayList(Entry) = .empty,
            indexes: std.ArrayList(IndexEntry) = .empty,

            fn deinit(self: *PatternValueCache, allocator: std.mem.Allocator) void {
                self.entries.deinit(allocator);
                self.indexes.deinit(allocator);
            }

            fn get(self: *const PatternValueCache, pattern_id: ast.PatternId) ?mlir.MlirValue {
                for (self.entries.items) |entry| {
                    if (entry.pattern_id.index() == pattern_id.index()) return entry.value;
                }
                return null;
            }

            fn put(self: *PatternValueCache, allocator: std.mem.Allocator, pattern_id: ast.PatternId, value: mlir.MlirValue) !void {
                if (self.get(pattern_id) != null) return;
                try self.entries.append(allocator, .{
                    .pattern_id = pattern_id,
                    .value = value,
                });
            }

            fn getIndex(self: *const PatternValueCache, pattern_id: ast.PatternId) ?mlir.MlirValue {
                for (self.indexes.items) |entry| {
                    if (entry.pattern_id.index() == pattern_id.index()) return entry.index;
                }
                return null;
            }

            fn putIndex(self: *PatternValueCache, allocator: std.mem.Allocator, pattern_id: ast.PatternId, index: mlir.MlirValue) !void {
                if (self.getIndex(pattern_id) != null) return;
                try self.indexes.append(allocator, .{
                    .pattern_id = pattern_id,
                    .index = index,
                });
            }

            fn clearValues(self: *PatternValueCache) void {
                self.entries.clearRetainingCapacity();
            }
        };

        pub fn init(parent: *Lowerer, item_id: ast.ItemId, function: ast.FunctionItem, op: mlir.MlirOperation, return_type: ?mlir.MlirType) FunctionLowerer {
            const block = mlir.oraFuncOpGetBodyBlock(op);
            var self = FunctionLowerer{
                .parent = parent,
                .item_id = item_id,
                .function = function,
                .op = op,
                .block = block,
                .locals = LocalEnv.init(parent.allocator),
                .return_type = return_type,
                .deferred_return_flag = null,
                .deferred_return_value_slot = null,
                .deferred_return_kind = .none,
                .deferred_return_carried_locals = &.{},
                .in_try_block = false,
                .in_ghost_context = parent.itemHasVerificationFact(item_id, .ghost_function),
                .current_scf_carried_locals = null,
                .block_context = null,
                .unrolled_loop_context = null,
                .unroll_multiplier = 1,
            };

            var runtime_index: usize = 0;
            for (function.parameters) |parameter| {
                if (parameter.is_comptime) {
                    if (parent.patternName(parameter.pattern)) |name| {
                        if (parent.substitutedInteger(name)) |integer_text| {
                            const param_type = if (parent.active_type_bindings.len == 0)
                                parent.lowerSemaType(parent.typecheck.pattern_types[parameter.pattern.index()].type, parameter.range)
                            else
                                parent.lowerTypeExpr(parameter.type_expr);
                            const parsed_integer = support.parseUnsignedIntegerLiteral(u256, integer_text);
                            const value = if (parsed_integer) |parsed|
                                @This().createTypedIntegerConstant(&self, param_type, parsed, parent.location(parameter.range)) catch blk: {
                                    parent.emitLoweringError(parameter.range, "failed to materialize integer literal '{s}' during HIR lowering", .{integer_text}) catch {};
                                    const placeholder = self.createAggregatePlaceholder("ora.lowering_error", parameter.range, &.{}, param_type) catch continue;
                                    break :blk appendValueOp(block, placeholder);
                                }
                            else blk: {
                                parent.emitLoweringError(parameter.range, "invalid integer literal '{s}' during HIR lowering", .{integer_text}) catch {};
                                const placeholder = self.createAggregatePlaceholder("ora.lowering_error", parameter.range, &.{}, param_type) catch continue;
                                break :blk appendValueOp(block, placeholder);
                            };
                            @This().annotatePatternValue(&self, parameter.pattern, value);
                            self.locals.bindPattern(parent.file, parameter.pattern, value) catch {};
                            if (parsed_integer) |parsed| {
                                if (std.math.cast(i64, parsed)) |known_integer| {
                                    self.locals.setPatternKnownInt(parent.file, parameter.pattern, known_integer) catch {};
                                }
                            }
                        }
                    }
                    continue;
                }
                self.locals.bindPattern(parent.file, parameter.pattern, mlir.oraBlockGetArgument(block, runtime_index)) catch {};
                if (parent.patternName(parameter.pattern)) |name| {
                    if (parent.inlineKnownArg(name)) |known| switch (known) {
                        .integer => |integer_text| {
                            if (parseUnsignedIntegerLiteral(u256, integer_text)) |parsed| {
                                if (std.math.cast(i64, parsed)) |known_integer| {
                                    self.locals.setPatternKnownInt(parent.file, parameter.pattern, known_integer) catch {};
                                }
                            }
                        },
                        .boolean => |boolean| self.locals.setPatternKnownBool(parent.file, parameter.pattern, boolean) catch {},
                        .refinement => {},
                    };
                }
                runtime_index += 1;
            }
            return self;
        }

        pub fn initContractContext(parent: *Lowerer, block: mlir.MlirBlock) FunctionLowerer {
            return .{
                .parent = parent,
                .item_id = null,
                .function = null,
                .op = std.mem.zeroes(mlir.MlirOperation),
                .block = block,
                .locals = LocalEnv.init(parent.allocator),
                .return_type = null,
                .deferred_return_flag = null,
                .deferred_return_value_slot = null,
                .deferred_return_kind = .none,
                .deferred_return_carried_locals = &.{},
                .in_try_block = false,
                .in_ghost_context = false,
                .current_scf_carried_locals = null,
                .block_context = null,
                .unrolled_loop_context = null,
                .unroll_multiplier = 1,
            };
        }

        pub fn lower(self: *FunctionLowerer) anyerror!void {
            if (self.function) |function| {
                try @This().insertParameterRefinementGuards(self, function);
                try @This().emitRequiresClauses(self, &self.locals);
                try @This().emitGuardClauses(self, &self.locals);
                for (self.extra_verification_clauses) |clause| {
                    if (clause.kind != .requires) continue;
                    const condition = try @This().lowerExtraVerificationClauseCondition(self, clause, &self.locals);
                    const op = mlir.oraRequiresOpCreate(self.parent.context, self.parent.location(clause.range), condition);
                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                    if (clause.verification_context) |context| {
                        mlir.oraOperationSetAttributeByName(op, strRef("ora.verification_context"), namedStringAttr(self.parent.context, "ora.verification_context", context).attribute);
                    }
                    try @This().attachFormalSourceFact(
                        self,
                        op,
                        clause.source_fact_id,
                        "requires",
                        &.{"assumption_context"},
                    );
                    appendOp(self.block, op);
                    try @This().emitRuntimeRequiresAssert(self, clause.range, condition, clause.source_fact_id, clause.verification_context, null);
                }
                try @This().emitExtraGuardClauses(self, &self.locals);

                var locals = try self.cloneLocals(&self.locals);
                const terminated = try self.lowerBody(function.body, &locals);
                if (!terminated) {
                    try @This().emitEnsuresClauses(self, &locals, .ok, null);
                    if (self.return_type) |return_type| {
                        if (self.typeIsVoid(return_type)) {
                            const ret = mlir.oraReturnOpCreate(self.parent.context, self.parent.location(function.range), null, 0);
                            if (mlir.oraOperationIsNull(ret)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, ret);
                        } else if (!mlir.oraTypeIsNull(mlir.oraErrorUnionTypeGetSuccessType(return_type)) and
                            self.typeIsVoid(mlir.oraErrorUnionTypeGetSuccessType(return_type)))
                        {
                            const value = try @This().okVoidErrorUnionValue(self, return_type, function.range);
                            const ret = mlir.oraReturnOpCreate(self.parent.context, self.parent.location(function.range), &[_]mlir.MlirValue{value}, 1);
                            if (mlir.oraOperationIsNull(ret)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, ret);
                        } else {
                            try self.parent.emitLoweringError(
                                function.range,
                                "missing return value for function with non-void return type",
                                .{},
                            );
                            const value = appendValueOp(
                                self.block,
                                try self.createAggregatePlaceholder("ora.missing_return", function.range, &.{}, return_type),
                            );
                            const ret = mlir.oraReturnOpCreate(self.parent.context, self.parent.location(function.range), &[_]mlir.MlirValue{value}, 1);
                            if (mlir.oraOperationIsNull(ret)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, ret);
                        }
                    } else {
                        const ret = mlir.oraReturnOpCreate(self.parent.context, self.parent.location(function.range), null, 0);
                        if (mlir.oraOperationIsNull(ret)) return error.MlirOperationCreationFailed;
                        appendOp(self.block, ret);
                    }
                }
            }
        }

        pub fn cloneLocals(self: *FunctionLowerer, locals: *const LocalEnv) anyerror!LocalEnv {
            _ = self;
            return locals.clone();
        }

        fn emitRequiresClauses(self: *FunctionLowerer, locals: *LocalEnv) anyerror!void {
            const item_id = self.item_id orelse return;
            for (self.parent.itemVerificationFactEntries(item_id)) |entry| {
                const fact = self.parent.verificationFact(entry);
                if (fact.kind != .requires) continue;
                const expr = try @This().factExpr(fact.*);
                const runtime_check_key = try @This().runtimeCheckKeyForRequires(self, expr);
                defer if (runtime_check_key) |key| self.parent.allocator.free(key);
                const condition = try self.lowerExpr(expr, locals);
                const op = mlir.oraRequiresOpCreate(self.parent.context, self.parent.location(fact.range), condition);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                try @This().attachFormalSourceFact(
                    self,
                    op,
                    fact.source_fact_id,
                    "requires",
                    &.{"assumption_context"},
                );
                appendOp(self.block, op);
                try @This().emitRuntimeRequiresAssert(self, fact.range, condition, fact.source_fact_id, null, runtime_check_key);
            }
        }

        fn emitRuntimeRequiresAssert(
            self: *FunctionLowerer,
            range: source.TextRange,
            condition: mlir.MlirValue,
            source_fact_id: ?ast.SourceFactId,
            verification_context: ?[]const u8,
            runtime_check_key: ?[]const u8,
        ) anyerror!void {
            const loc = self.parent.location(range);
            const assert_op = mlir.oraAssertOpCreate(self.parent.context, loc, condition, nullStringRef());
            if (mlir.oraOperationIsNull(assert_op)) return error.MlirOperationCreationFailed;
            mlir.oraOperationSetAttributeByName(assert_op, strRef("ora.requires"), namedBoolAttr(self.parent.context, "ora.requires", true).attribute);
            mlir.oraOperationSetAttributeByName(assert_op, strRef("ora.verification"), namedBoolAttr(self.parent.context, "ora.verification", true).attribute);
            mlir.oraOperationSetAttributeByName(assert_op, strRef("ora.formal"), namedBoolAttr(self.parent.context, "ora.formal", true).attribute);
            mlir.oraOperationSetAttributeByName(assert_op, strRef("ora.verification_type"), namedStringAttr(self.parent.context, "ora.verification_type", "requires").attribute);
            mlir.oraOperationSetAttributeByName(
                assert_op,
                strRef("ora.verification_context"),
                namedStringAttr(self.parent.context, "ora.verification_context", verification_context orelse "requires").attribute,
            );
            if (runtime_check_key) |key| {
                mlir.oraOperationSetAttributeByName(assert_op, strRef("ora.runtime_check_key"), namedStringAttr(self.parent.context, "ora.runtime_check_key", key).attribute);
            }
            try @This().attachFormalSourceFact(self, assert_op, source_fact_id, "requires", &.{"runtime_condition"});
            appendOp(self.block, assert_op);
        }

        pub fn attachAssertMessageSelector(self: *FunctionLowerer, assert_op: mlir.MlirOperation, message: []const u8) anyerror!void {
            if (message.len == 0) return;
            const selector = try abi_support.keccakSelectorHex(self.parent.allocator, message);
            defer self.parent.allocator.free(selector);
            mlir.oraOperationSetAttributeByName(
                assert_op,
                strRef("ora.assert_selector"),
                namedStringAttr(self.parent.context, "ora.assert_selector", selector).attribute,
            );
        }

        fn runtimeCheckKeyForRequires(self: *FunctionLowerer, expr_id: ast.ExprId) anyerror!?[]const u8 {
            const expr = self.parent.file.expression(expr_id).*;
            return switch (expr) {
                .Group => |group| @This().runtimeCheckKeyForRequires(self, group.expr),
                .Binary => |binary| @This().runtimeCheckKeyForBinaryRequires(self, binary),
                else => null,
            };
        }

        fn runtimeCheckKeyForBinaryRequires(self: *FunctionLowerer, binary: ast.BinaryExpr) anyerror!?[]const u8 {
            if (binary.op == .ne) {
                if (@This().nameExprText(self, binary.lhs)) |name| {
                    if (@This().exprIsZeroAddress(self, binary.rhs)) return try @This().runtimeCheckNonZeroAddressKey(self, name);
                }
                if (@This().nameExprText(self, binary.rhs)) |name| {
                    if (@This().exprIsZeroAddress(self, binary.lhs)) return try @This().runtimeCheckNonZeroAddressKey(self, name);
                }
                return null;
            }

            switch (binary.op) {
                .ge, .le => {},
                else => return null,
            }

            if (@This().nameExprText(self, binary.lhs)) |name| {
                if (@This().integerLiteralText(self, binary.rhs)) |literal| {
                    const direction: []const u8 = if (binary.op == .ge) "min" else "max";
                    return try @This().runtimeCheckKey(self, name, direction, literal);
                }
            }
            if (@This().integerLiteralText(self, binary.lhs)) |literal| {
                if (@This().nameExprText(self, binary.rhs)) |name| {
                    const direction: []const u8 = if (binary.op == .le) "min" else "max";
                    return try @This().runtimeCheckKey(self, name, direction, literal);
                }
            }
            return null;
        }

        fn exprIsZeroAddress(self: *FunctionLowerer, expr_id: ast.ExprId) bool {
            const expr = self.parent.file.expression(expr_id).*;
            return switch (expr) {
                .Group => |group| @This().exprIsZeroAddress(self, group.expr),
                .IntegerLiteral => |literal| (parseUnsignedIntegerLiteral(u256, literal.text) orelse return false) == 0,
                .AddressLiteral => |literal| @This().addressLiteralIsZero(literal.text),
                .Field => |field| std.mem.eql(u8, field.name, "ZERO_ADDRESS") and @This().exprPathEquals(self, field.base, &.{ "std", "constants" }),
                else => false,
            };
        }

        fn addressLiteralIsZero(text: []const u8) bool {
            const trimmed = std.mem.trim(u8, text, " \t\n\r");
            const digits = if (std.mem.startsWith(u8, trimmed, "0x")) trimmed[2..] else trimmed;
            if (digits.len == 0) return false;
            for (digits) |c| {
                if (c == '_') continue;
                if (c != '0') return false;
            }
            return true;
        }

        fn exprPathEquals(self: *FunctionLowerer, expr_id: ast.ExprId, expected: []const []const u8) bool {
            if (expected.len == 0) return false;
            const expr = self.parent.file.expression(expr_id).*;
            return switch (expr) {
                .Group => |group| @This().exprPathEquals(self, group.expr, expected),
                .Name => |name| expected.len == 1 and std.mem.eql(u8, name.name, expected[0]),
                .Field => |field| expected.len > 1 and
                    std.mem.eql(u8, field.name, expected[expected.len - 1]) and
                    @This().exprPathEquals(self, field.base, expected[0 .. expected.len - 1]),
                else => false,
            };
        }

        fn nameExprText(self: *FunctionLowerer, expr_id: ast.ExprId) ?[]const u8 {
            const expr = self.parent.file.expression(expr_id).*;
            return switch (expr) {
                .Name => |name| name.name,
                .Group => |group| @This().nameExprText(self, group.expr),
                else => null,
            };
        }

        fn integerLiteralText(self: *FunctionLowerer, expr_id: ast.ExprId) ?[]const u8 {
            const expr = self.parent.file.expression(expr_id).*;
            return switch (expr) {
                .IntegerLiteral => |literal| literal.text,
                .Group => |group| @This().integerLiteralText(self, group.expr),
                else => null,
            };
        }

        fn runtimeCheckKey(self: *FunctionLowerer, name: []const u8, direction: []const u8, literal_text: []const u8) ![]const u8 {
            const normalized = try @This().normalizedUnsignedLiteralText(self, literal_text);
            defer self.parent.allocator.free(normalized);
            return std.fmt.allocPrint(self.parent.allocator, "param:{s}:{s}:{s}", .{ name, direction, normalized });
        }

        fn runtimeCheckNonZeroAddressKey(self: *FunctionLowerer, name: []const u8) ![]const u8 {
            return std.fmt.allocPrint(self.parent.allocator, "param:{s}:nonzero_address", .{name});
        }

        fn normalizedUnsignedLiteralText(self: *FunctionLowerer, literal_text: []const u8) ![]const u8 {
            const value = parseUnsignedIntegerLiteral(u256, literal_text) orelse return self.parent.allocator.dupe(u8, literal_text);
            return std.fmt.allocPrint(self.parent.allocator, "{d}", .{value});
        }

        fn emitEnsuresClauses(self: *FunctionLowerer, locals: *LocalEnv, exit_kind: EnsureExitKind, ok_result_value: ?mlir.MlirValue) anyerror!void {
            if (self.item_id) |item_id| {
                for (self.parent.itemVerificationFactEntries(item_id)) |entry| {
                    const fact = self.parent.verificationFact(entry);
                    if (!@This().ensureFactApplies(fact.kind, exit_kind)) continue;
                    const expr = try @This().factExpr(fact.*);
                    const condition = try @This().lowerEnsureCondition(self, fact.kind == .ensures_ok, expr, locals, ok_result_value);
                    const ensure = mlir.oraEnsuresOpCreate(self.parent.context, self.parent.location(fact.range), condition);
                    if (mlir.oraOperationIsNull(ensure)) return error.MlirOperationCreationFailed;
                    try @This().attachFormalSourceFact(
                        self,
                        ensure,
                        fact.source_fact_id,
                        @tagName(fact.kind),
                        &.{"proof_target"},
                    );
                    appendOp(self.block, ensure);
                }
            }
            for (self.extra_verification_clauses) |clause| {
                if (!@This().ensureClauseApplies(clause.kind, exit_kind)) continue;
                const condition = blk: {
                    var clause_locals = try @This().localsWithExtraVerificationAliases(self, locals, clause);
                    break :blk try @This().lowerEnsureCondition(self, clause.kind == .ensures_ok, clause.expr, &clause_locals, ok_result_value);
                };
                const ensure = mlir.oraEnsuresOpCreate(self.parent.context, self.parent.location(clause.range), condition);
                if (mlir.oraOperationIsNull(ensure)) return error.MlirOperationCreationFailed;
                if (clause.verification_context) |context| {
                    mlir.oraOperationSetAttributeByName(ensure, strRef("ora.verification_context"), namedStringAttr(self.parent.context, "ora.verification_context", context).attribute);
                }
                try @This().attachFormalSourceFact(
                    self,
                    ensure,
                    clause.source_fact_id,
                    @tagName(clause.kind),
                    &.{"proof_target"},
                );
                appendOp(self.block, ensure);
            }
        }

        fn lowerEnsureCondition(
            self: *FunctionLowerer,
            bind_ok_result: bool,
            expr: ast.ExprId,
            locals: *LocalEnv,
            ok_result_value: ?mlir.MlirValue,
        ) anyerror!mlir.MlirValue {
            const previous_result = self.current_return_value;
            if (bind_ok_result and ok_result_value != null) {
                self.current_return_value = ok_result_value;
            }
            defer self.current_return_value = previous_result;
            return self.lowerExpr(expr, locals);
        }

        fn ensureFactApplies(kind: sema.VerificationFactKind, exit_kind: EnsureExitKind) bool {
            return switch (kind) {
                .ensures => true,
                .ensures_ok => exit_kind == .ok,
                .ensures_err => exit_kind == .err,
                else => false,
            };
        }

        fn ensureClauseApplies(kind: ast.SpecClauseKind, exit_kind: EnsureExitKind) bool {
            return switch (kind) {
                .ensures => true,
                .ensures_ok => exit_kind == .ok,
                .ensures_err => exit_kind == .err,
                else => false,
            };
        }

        fn emitGuardClauses(self: *FunctionLowerer, locals: *LocalEnv) anyerror!void {
            const item_id = self.item_id orelse return;
            for (self.parent.itemVerificationFactEntries(item_id)) |entry| {
                const fact = self.parent.verificationFact(entry);
                if (fact.kind != .guard) continue;
                try @This().emitRuntimeGuard(self, fact.range, fact.source_fact_id, try @This().factExpr(fact.*), locals);
            }
        }

        fn emitExtraGuardClauses(self: *FunctionLowerer, locals: *LocalEnv) anyerror!void {
            for (self.extra_verification_clauses) |clause| {
                if (clause.kind != .guard) continue;
                var clause_locals = try @This().localsWithExtraVerificationAliases(self, locals, clause);
                try @This().emitRuntimeGuard(self, clause.range, clause.source_fact_id, clause.expr, &clause_locals);
            }
        }

        fn lowerExtraVerificationClauseCondition(self: *FunctionLowerer, clause: FunctionLowerer.ExtraVerificationClause, locals: *LocalEnv) anyerror!mlir.MlirValue {
            var clause_locals = try @This().localsWithExtraVerificationAliases(self, locals, clause);
            return self.lowerExpr(clause.expr, &clause_locals);
        }

        fn localsWithExtraVerificationAliases(self: *FunctionLowerer, locals: *LocalEnv, clause: FunctionLowerer.ExtraVerificationClause) anyerror!LocalEnv {
            var clause_locals = try self.cloneLocals(locals);
            for (clause.pattern_aliases) |alias| {
                try clause_locals.aliasPattern(self.parent.file, alias.source, alias.target);
            }
            return clause_locals;
        }

        fn factExpr(fact: sema.VerificationFact) !ast.ExprId {
            return fact.expr orelse error.InvalidVerificationFact;
        }

        fn attachFormalSourceFact(
            self: *FunctionLowerer,
            op: mlir.MlirOperation,
            source_fact_id: ?ast.SourceFactId,
            kind: []const u8,
            roles: []const []const u8,
        ) !void {
            mlir.oraOperationSetAttributeByName(
                op,
                strRef("ora.source_fact_origin"),
                namedStringAttr(
                    self.parent.context,
                    "ora.source_fact_origin",
                    if (source_fact_id == null) "semantic_generated" else "source_syntax",
                ).attribute,
            );
            if (source_fact_id) |id| {
                mlir.oraOperationSetAttributeByName(
                    op,
                    strRef("ora.source_fact_id"),
                    mlir.oraIntegerAttrCreateI64FromType(reprIntegerType(self.parent.context), @intCast(id)),
                );
            }
            mlir.oraOperationSetAttributeByName(
                op,
                strRef("ora.source_fact_kind"),
                namedStringAttr(self.parent.context, "ora.source_fact_kind", kind).attribute,
            );
            const role_attrs = try self.parent.allocator.alloc(mlir.MlirAttribute, roles.len);
            for (roles, role_attrs) |role, *attr| {
                attr.* = mlir.oraStringAttrCreate(self.parent.context, strRef(role));
            }
            mlir.oraOperationSetAttributeByName(
                op,
                strRef("ora.source_fact_roles"),
                mlir.oraArrayAttrCreate(
                    self.parent.context,
                    @intCast(role_attrs.len),
                    if (role_attrs.len == 0) null else role_attrs.ptr,
                ),
            );
        }

        fn statementFactOwner(self: *FunctionLowerer, statement_id: ast.StmtId) !sema.VerificationStatementOwner {
            return .{
                .item = self.item_id orelse return error.InvalidVerificationFact,
                .stmt = statement_id,
            };
        }

        pub fn lowerInvariantFact(self: *FunctionLowerer, fact: sema.VerificationFact, locals: *LocalEnv) anyerror!void {
            const value = try self.lowerExpr(try @This().factExpr(fact), locals);
            const op = mlir.oraInvariantOpCreate(
                self.parent.context,
                self.parent.location(fact.range),
                value,
            );
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            if (fact.label) |label| {
                mlir.oraOperationSetAttributeByName(op, strRef("ora.label"), namedStringAttr(self.parent.context, "ora.label", label).attribute);
            }
            try @This().attachFormalSourceFact(
                self,
                op,
                fact.source_fact_id,
                @tagName(fact.kind),
                &.{ "proof_target", "assumption_context" },
            );
            appendOp(self.block, op);
        }

        pub fn lowerStatementInvariants(self: *FunctionLowerer, statement_id: ast.StmtId, locals: *LocalEnv) anyerror!void {
            const owner = try @This().statementFactOwner(self, statement_id);
            for (self.parent.statementVerificationFactEntries(owner)) |entry| {
                const fact = self.parent.statementVerificationFact(entry);
                if (fact.kind != .loop_invariant) continue;
                try @This().lowerInvariantFact(self, fact.*, locals);
            }
        }

        fn lowerHavocFact(self: *FunctionLowerer, statement_id: ast.StmtId) anyerror!void {
            const owner = try @This().statementFactOwner(self, statement_id);
            for (self.parent.statementVerificationFactEntries(owner)) |entry| {
                const fact = self.parent.statementVerificationFact(entry);
                if (fact.kind != .havoc) continue;
                const target_name = fact.target_name orelse return error.InvalidVerificationFact;
                const op = mlir.oraHavocOpCreate(self.parent.context, self.parent.location(fact.range), strRef(target_name));
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                try @This().attachFormalSourceFact(self, op, fact.source_fact_id, "havoc", &.{"state_directive"});
                appendOp(self.block, op);
                return;
            }
            return error.InvalidVerificationFact;
        }

        fn emitRuntimeGuard(
            self: *FunctionLowerer,
            range: source.TextRange,
            source_fact_id: ?ast.SourceFactId,
            expr: ast.ExprId,
            locals: *LocalEnv,
        ) anyerror!void {
            const condition = try self.lowerExpr(expr, locals);
            const loc = self.parent.location(range);
            const message = try @This().guardMessage(self, expr);
            const line_col = self.parent.sources.lineColumn(.{ .file_id = self.parent.file.file_id, .range = range });
            const guard_id = try std.fmt.allocPrint(self.parent.allocator, "guard:{s}:{d}:{d}:{d}:guard_clause", .{
                self.parent.sources.file(self.parent.file.file_id).path,
                line_col.line,
                line_col.column,
                range.len(),
            });
            defer self.parent.allocator.free(message);
            defer self.parent.allocator.free(guard_id);

            const assert_op = mlir.oraAssertOpCreate(self.parent.context, loc, condition, strRef(message));
            if (mlir.oraOperationIsNull(assert_op)) return error.MlirOperationCreationFailed;
            mlir.oraOperationSetAttributeByName(assert_op, strRef("ora.verification"), namedBoolAttr(self.parent.context, "ora.verification", true).attribute);
            mlir.oraOperationSetAttributeByName(assert_op, strRef("ora.formal"), namedBoolAttr(self.parent.context, "ora.formal", true).attribute);
            mlir.oraOperationSetAttributeByName(assert_op, strRef("ora.verification_type"), namedStringAttr(self.parent.context, "ora.verification_type", "guard").attribute);
            mlir.oraOperationSetAttributeByName(assert_op, strRef("ora.verification_context"), namedStringAttr(self.parent.context, "ora.verification_context", "guard_clause").attribute);
            mlir.oraOperationSetAttributeByName(assert_op, strRef("ora.guard_id"), namedStringAttr(self.parent.context, "ora.guard_id", guard_id).attribute);
            try @This().attachFormalSourceFact(
                self,
                assert_op,
                source_fact_id,
                "guard",
                &.{ "proof_target", "runtime_condition" },
            );
            appendOp(self.block, assert_op);

            const assume_op = mlir.oraAssumeOpCreate(self.parent.context, loc, condition);
            if (mlir.oraOperationIsNull(assume_op)) return error.MlirOperationCreationFailed;
            mlir.oraOperationSetAttributeByName(assume_op, strRef("ora.verification_context"), namedStringAttr(self.parent.context, "ora.verification_context", "guard_clause").attribute);
            mlir.oraOperationSetAttributeByName(assume_op, strRef("ora.guard_id"), namedStringAttr(self.parent.context, "ora.guard_id", guard_id).attribute);
            appendOp(self.block, assume_op);
        }

        fn guardMessage(self: *FunctionLowerer, expr_id: ast.ExprId) ![]u8 {
            const range = support.exprRange(self.parent.file, expr_id);
            const source_text = self.parent.sources.file(self.parent.file.file_id).text;
            const start: usize = @intCast(range.start);
            const end: usize = @intCast(range.end);
            const expr_text = if (end <= source_text.len and start <= end) source_text[start..end] else "guard";
            return std.fmt.allocPrint(self.parent.allocator, "guard violation path: {s}", .{expr_text});
        }

        fn insertParameterRefinementGuards(self: *FunctionLowerer, function: ast.FunctionItem) anyerror!void {
            for (function.parameters) |parameter| {
                const param_type = self.parent.typecheck.pattern_types[parameter.pattern.index()].type;
                if (param_type.kind() != .refinement) continue;
                if (@This().inlineArgAlreadyProvidesRefinement(self, parameter, param_type)) continue;
                const local_id = self.locals.resolvePatternTarget(self.parent.file, parameter.pattern) orelse continue;
                const param_value = self.locals.getValue(local_id) orelse continue;
                try @This().insertRefinementGuard(self, param_value, param_type.refinement, parameter.range, patternName(self.parent.file, parameter.pattern), "parameter_refinement");
            }
        }

        fn inlineArgAlreadyProvidesRefinement(self: *FunctionLowerer, parameter: ast.Parameter, param_type: sema.Type) bool {
            const name = patternName(self.parent.file, parameter.pattern) orelse return false;
            const known = self.parent.inlineKnownArg(name) orelse return false;
            const actual_type = switch (known) {
                .refinement => |ty| ty,
                else => return false,
            };
            return actual_type.kind() == .refinement and type_descriptors.typesAssignable(param_type, actual_type);
        }

        fn insertRefinementGuard(
            self: *FunctionLowerer,
            value: mlir.MlirValue,
            refinement: RefinementType,
            range: source.TextRange,
            var_name: ?[]const u8,
            verification_context: []const u8,
        ) anyerror!void {
            if (!refinements.supportsRuntimeGuard(refinement)) return;

            const loc = self.parent.location(range);
            const base_value = try @This().unwrapRefinementValue(self, value, loc);
            const condition = switch (refinements.kindForName(refinement.name) orelse return) {
                .min_value => try @This().buildMinValueCheck(self, base_value, refinement),
                .max_value => try @This().buildMaxValueCheck(self, base_value, refinement),
                .in_range => try @This().buildInRangeCheck(self, base_value, refinement),
                .basis_points => try @This().buildBasisPointsCheck(self, base_value, refinement),
                .non_zero => try @This().buildNonZeroCheck(self, base_value, refinement),
                .non_zero_address => try @This().buildNonZeroAddressCheck(self, base_value, range),
                .exact, .scaled => return,
            };

            const message = try @This().refinementMessage(self, refinement);
            const op = mlir.oraRefinementGuardOpCreate(self.parent.context, loc, condition, strRef(message));
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            defer self.parent.allocator.free(message);

            mlir.oraOperationSetAttributeByName(op, strRef("ora.verification"), namedBoolAttr(self.parent.context, "ora.verification", true).attribute);
            mlir.oraOperationSetAttributeByName(op, strRef("ora.formal"), namedBoolAttr(self.parent.context, "ora.formal", true).attribute);
            mlir.oraOperationSetAttributeByName(op, strRef("ora.verification_type"), namedStringAttr(self.parent.context, "ora.verification_type", "refinement_guard").attribute);
            mlir.oraOperationSetAttributeByName(op, strRef("ora.verification_context"), namedStringAttr(self.parent.context, "ora.verification_context", verification_context).attribute);
            mlir.oraOperationSetAttributeByName(op, strRef("ora.refinement_kind"), namedStringAttr(self.parent.context, "ora.refinement_kind", refinement.name).attribute);
            if (var_name) |name| {
                if (try @This().runtimeCheckProvidesForRefinement(self, name, refinement)) |provides| {
                    defer self.parent.allocator.free(provides);
                    mlir.oraOperationSetAttributeByName(op, strRef("ora.runtime_check_provides"), namedStringAttr(self.parent.context, "ora.runtime_check_provides", provides).attribute);
                }
                const guard_id = try std.fmt.allocPrint(self.parent.allocator, "guard:{s}:{d}:{d}:{d}:{s}:{s}", .{
                    self.parent.sources.file(self.parent.file.file_id).path,
                    self.parent.sources.lineColumn(.{ .file_id = self.parent.file.file_id, .range = range }).line,
                    self.parent.sources.lineColumn(.{ .file_id = self.parent.file.file_id, .range = range }).column,
                    range.len(),
                    refinement.name,
                    name,
                });
                defer self.parent.allocator.free(guard_id);
                mlir.oraOperationSetAttributeByName(op, strRef("ora.guard_id"), namedStringAttr(self.parent.context, "ora.guard_id", guard_id).attribute);
            }

            appendOp(self.block, op);
            // Only an emitted check creates evidence. Immutable tails are safe
            // when branch lowerers copy self; no child can update its parent.
            const checked = try self.parent.allocator.create(FunctionLowerer.CheckedRefinement);
            checked.* = .{
                .value = @This().refinementValueIdentity(value),
                .refinement = refinement,
                .block = self.block,
                .guard = op,
                .previous = self.checked_refinements,
            };
            self.checked_refinements = checked;
        }

        fn runtimeCheckProvidesForRefinement(self: *FunctionLowerer, name: []const u8, refinement: RefinementType) !?[]const u8 {
            if (refinements.kindForName(refinement.name) == .non_zero_address) {
                return try @This().runtimeCheckNonZeroAddressKey(self, name);
            }
            // A signed/non-integer NonZero check establishes no lower bound.
            if (refinements.kindForName(refinement.name) == .non_zero and
                (try @This().semaIntegerTypeIsSigned(self, refinement.base_type.*) orelse return null)) return null;
            const bounds = refinements.bounds(refinement) orelse return null;
            if (bounds.min_text) |min_text| {
                if (bounds.max_text) |max_text| {
                    const min_key = try @This().runtimeCheckKey(self, name, "min", min_text);
                    defer self.parent.allocator.free(min_key);
                    const max_key = try @This().runtimeCheckKey(self, name, "max", max_text);
                    defer self.parent.allocator.free(max_key);
                    return try std.fmt.allocPrint(self.parent.allocator, "{s}\n{s}", .{ min_key, max_key });
                }
                return try @This().runtimeCheckKey(self, name, "min", min_text);
            }
            if (bounds.max_text) |max_text| {
                return try @This().runtimeCheckKey(self, name, "max", max_text);
            }
            return null;
        }

        fn unwrapRefinementValue(self: *FunctionLowerer, value: mlir.MlirValue, loc: mlir.MlirLocation) anyerror!mlir.MlirValue {
            const value_type = mlir.oraValueGetType(value);
            const base_type = mlir.oraRefinementTypeGetBaseType(value_type);
            if (mlir.oraTypeIsNull(base_type)) return value;
            const op = mlir.oraRefinementToBaseOpCreate(self.parent.context, loc, value, self.block);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return mlir.oraOperationGetResult(op, 0);
        }

        fn buildMinValueCheck(self: *FunctionLowerer, value: mlir.MlirValue, refinement: RefinementType) anyerror!mlir.MlirValue {
            const bounds = refinements.bounds(refinement) orelse return error.MlirOperationCreationFailed;
            const min_value = parseU256Literal(bounds.min_text orelse return error.MlirOperationCreationFailed) orelse return error.MlirOperationCreationFailed;
            const constant = try @This().createTypedIntegerConstant(self, mlir.oraValueGetType(value), min_value, self.parent.location(.{ .start = 0, .end = 0 }));
            const predicate = comparePredicateForSignedness(try @This().refinementIntegerSignedness(self, refinement, .{ .start = 0, .end = 0 }), true);
            const op = mlir.oraArithCmpIOpCreate(self.parent.context, self.parent.location(.{ .start = 0, .end = 0 }), predicate, value, constant);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        fn buildMaxValueCheck(self: *FunctionLowerer, value: mlir.MlirValue, refinement: RefinementType) anyerror!mlir.MlirValue {
            const bounds = refinements.bounds(refinement) orelse return error.MlirOperationCreationFailed;
            const max_value = parseU256Literal(bounds.max_text orelse return error.MlirOperationCreationFailed) orelse return error.MlirOperationCreationFailed;
            const constant = try @This().createTypedIntegerConstant(self, mlir.oraValueGetType(value), max_value, self.parent.location(.{ .start = 0, .end = 0 }));
            const predicate = comparePredicateForSignedness(try @This().refinementIntegerSignedness(self, refinement, .{ .start = 0, .end = 0 }), false);
            const op = mlir.oraArithCmpIOpCreate(self.parent.context, self.parent.location(.{ .start = 0, .end = 0 }), predicate, value, constant);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        fn buildInRangeCheck(self: *FunctionLowerer, value: mlir.MlirValue, refinement: RefinementType) anyerror!mlir.MlirValue {
            const bounds = refinements.bounds(refinement) orelse return error.MlirOperationCreationFailed;
            const min_value = parseU256Literal(bounds.min_text orelse return error.MlirOperationCreationFailed) orelse return error.MlirOperationCreationFailed;
            const max_value = parseU256Literal(bounds.max_text orelse return error.MlirOperationCreationFailed) orelse return error.MlirOperationCreationFailed;
            const ty = mlir.oraValueGetType(value);
            const min_constant = try @This().createTypedIntegerConstant(self, ty, min_value, self.parent.location(.{ .start = 0, .end = 0 }));
            const max_constant = try @This().createTypedIntegerConstant(self, ty, max_value, self.parent.location(.{ .start = 0, .end = 0 }));
            const is_signed = try @This().refinementIntegerSignedness(self, refinement, .{ .start = 0, .end = 0 });
            const ge_predicate = comparePredicateForSignedness(is_signed, true);
            const le_predicate = comparePredicateForSignedness(is_signed, false);
            const ge_op = mlir.oraArithCmpIOpCreate(self.parent.context, self.parent.location(.{ .start = 0, .end = 0 }), ge_predicate, value, min_constant);
            if (mlir.oraOperationIsNull(ge_op)) return error.MlirOperationCreationFailed;
            const le_op = mlir.oraArithCmpIOpCreate(self.parent.context, self.parent.location(.{ .start = 0, .end = 0 }), le_predicate, value, max_constant);
            if (mlir.oraOperationIsNull(le_op)) return error.MlirOperationCreationFailed;
            const ge_value = appendValueOp(self.block, ge_op);
            const le_value = appendValueOp(self.block, le_op);
            const and_op = mlir.oraArithAndIOpCreate(self.parent.context, self.parent.location(.{ .start = 0, .end = 0 }), ge_value, le_value);
            if (mlir.oraOperationIsNull(and_op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, and_op);
        }

        fn buildBasisPointsCheck(self: *FunctionLowerer, value: mlir.MlirValue, refinement: RefinementType) anyerror!mlir.MlirValue {
            const bounds = refinements.bounds(refinement) orelse return error.MlirOperationCreationFailed;
            const min_value = parseU256Literal(bounds.min_text orelse return error.MlirOperationCreationFailed) orelse return error.MlirOperationCreationFailed;
            const max_value = parseU256Literal(bounds.max_text orelse return error.MlirOperationCreationFailed) orelse return error.MlirOperationCreationFailed;
            return @This().buildRangeBoundsCheck(self, value, min_value, max_value, try @This().refinementIntegerSignedness(self, refinement, .{ .start = 0, .end = 0 }));
        }

        fn buildNonZeroCheck(self: *FunctionLowerer, value: mlir.MlirValue, refinement: RefinementType) anyerror!mlir.MlirValue {
            const ty = mlir.oraValueGetType(value);
            const zero = try @This().createTypedIntegerConstant(self, ty, 0, self.parent.location(.{ .start = 0, .end = 0 }));
            const cmp_op = mlir.oraArithCmpIOpCreate(self.parent.context, self.parent.location(.{ .start = 0, .end = 0 }), cmpPredicate("ne"), value, zero);
            if (mlir.oraOperationIsNull(cmp_op)) return error.MlirOperationCreationFailed;
            _ = refinement;
            return appendValueOp(self.block, cmp_op);
        }

        fn buildRangeBoundsCheck(self: *FunctionLowerer, value: mlir.MlirValue, min_value: u256, max_value: u256, is_signed: bool) anyerror!mlir.MlirValue {
            const ty = mlir.oraValueGetType(value);
            const min_constant = try @This().createTypedIntegerConstant(self, ty, min_value, self.parent.location(.{ .start = 0, .end = 0 }));
            const max_constant = try @This().createTypedIntegerConstant(self, ty, max_value, self.parent.location(.{ .start = 0, .end = 0 }));
            const ge_predicate = comparePredicateForSignedness(is_signed, true);
            const le_predicate = comparePredicateForSignedness(is_signed, false);
            const ge_op = mlir.oraArithCmpIOpCreate(self.parent.context, self.parent.location(.{ .start = 0, .end = 0 }), ge_predicate, value, min_constant);
            if (mlir.oraOperationIsNull(ge_op)) return error.MlirOperationCreationFailed;
            const le_op = mlir.oraArithCmpIOpCreate(self.parent.context, self.parent.location(.{ .start = 0, .end = 0 }), le_predicate, value, max_constant);
            if (mlir.oraOperationIsNull(le_op)) return error.MlirOperationCreationFailed;
            const ge_value = appendValueOp(self.block, ge_op);
            const le_value = appendValueOp(self.block, le_op);
            const and_op = mlir.oraArithAndIOpCreate(self.parent.context, self.parent.location(.{ .start = 0, .end = 0 }), ge_value, le_value);
            if (mlir.oraOperationIsNull(and_op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, and_op);
        }

        fn buildNonZeroAddressCheck(self: *FunctionLowerer, value: mlir.MlirValue, range: source.TextRange) anyerror!mlir.MlirValue {
            const loc = self.parent.location(range);
            const addr_to_i160 = mlir.oraAddrToI160OpCreate(self.parent.context, loc, value);
            if (mlir.oraOperationIsNull(addr_to_i160)) return error.MlirOperationCreationFailed;
            const i160_value = appendValueOp(self.block, addr_to_i160);
            const i160_type = mlir.oraIntegerTypeCreate(self.parent.context, 160);
            const zero = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, i160_type, 0));
            const cmp_op = mlir.oraArithCmpIOpCreate(self.parent.context, loc, cmpPredicate("ne"), i160_value, zero);
            if (mlir.oraOperationIsNull(cmp_op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, cmp_op);
        }

        fn createTypedIntegerConstant(self: *FunctionLowerer, ty: mlir.MlirType, value: u256, loc: mlir.MlirLocation) anyerror!mlir.MlirValue {
            if (mlir.oraTypeIsNull(ty)) return error.InvalidIntegerConstantType;
            const attr = if (value <= std.math.maxInt(i64))
                mlir.oraIntegerAttrCreateI64FromType(ty, @intCast(value))
            else blk: {
                var decimal_buf: [80]u8 = undefined;
                const decimal_text = std.fmt.bufPrint(&decimal_buf, "{}", .{value}) catch return error.MlirOperationCreationFailed;
                break :blk mlir.oraIntegerAttrGetFromString(ty, strRef(decimal_text));
            };
            if (mlir.oraAttributeIsNull(attr)) return error.InvalidIntegerConstantAttribute;
            const op = mlir.oraArithConstantOpCreate(self.parent.context, loc, ty, attr);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        fn eventTopic0Hex(self: *FunctionLowerer, event_name: []const u8, log_decl: ast.LogDeclItem) anyerror![]const u8 {
            var abi_types: std.ArrayList([]const u8) = .empty;
            defer {
                for (abi_types.items) |abi_type| self.parent.allocator.free(abi_type);
                abi_types.deinit(self.parent.allocator);
            }

            for (log_decl.fields) |field| {
                const field_ty = try type_descriptors.descriptorFromTypeExpr(
                    self.parent.allocator,
                    self.parent.file,
                    self.parent.item_index,
                    field.type_expr,
                );
                try abi_types.append(self.parent.allocator, try self.parent.abiLayoutForType(field_ty));
            }

            const signature = try abi_support.signatureForAbiTypes(self.parent.allocator, event_name, abi_types.items);
            defer self.parent.allocator.free(signature);
            return abi_support.keccakTopicHex(self.parent.allocator, signature);
        }

        fn refinementMessage(self: *FunctionLowerer, refinement: RefinementType) anyerror![]const u8 {
            if (refinements.isCompileTimeOnly(refinement)) return error.MlirOperationCreationFailed;
            const expectation = try refinements.expectationText(self.parent.allocator, refinement);
            defer self.parent.allocator.free(expectation);
            return std.fmt.allocPrint(self.parent.allocator, "Refinement violation: {s}", .{expectation});
        }

        fn parseU256Literal(text: []const u8) ?u256 {
            if (integer_constants.lookup(text)) |constant| {
                return parseU256Literal(constant);
            }
            if (std.mem.startsWith(u8, text, "-")) {
                const magnitude = parseU256Literal(text[1..]) orelse return null;
                return @as(u256, 0) -% magnitude;
            }
            if (std.mem.startsWith(u8, text, "+")) {
                return parseU256Literal(text[1..]);
            }
            const base: u8 = if (std.mem.startsWith(u8, text, "0x")) 16 else if (std.mem.startsWith(u8, text, "0b")) 2 else 10;
            const digits = if (base == 10) text else text[2..];
            return std.fmt.parseInt(u256, digits, base) catch null;
        }

        fn semaIntegerTypeIsSigned(self: *FunctionLowerer, ty: sema.Type) anyerror!?bool {
            const unwrapped = support.unwrapRefinementSemaType(ty);
            if (unwrapped == .named) {
                if (self.parent.substitutedType(unwrapped.named.name)) |substituted| {
                    return try @This().semaIntegerTypeIsSigned(self, substituted);
                }
            }
            return support.resolvedIntegerSignedness(ty) catch |err| switch (err) {
                error.MlirOperationCreationFailed => null,
                else => return err,
            };
        }

        fn reportIndeterminateIntegerSignedness(self: *FunctionLowerer, range: source.TextRange) anyerror!bool {
            try self.parent.emitLoweringError(
                range,
                "cannot determine signedness for integer expression; annotate the expression or one operand with a concrete integer type",
                .{},
            );
            return false;
        }

        fn refinementIntegerSignedness(self: *FunctionLowerer, refinement: RefinementType, range: source.TextRange) anyerror!bool {
            return (try @This().semaIntegerTypeIsSigned(self, refinement.base_type.*)) orelse
                try @This().reportIndeterminateIntegerSignedness(self, range);
        }

        fn patternIntegerSignedness(self: *FunctionLowerer, pattern_id: ast.PatternId, locals: *LocalEnv, range: source.TextRange) anyerror!bool {
            return (try @This().semaIntegerTypeIsSigned(self, @This().patternType(self, pattern_id, locals))) orelse
                try @This().reportIndeterminateIntegerSignedness(self, range);
        }

        fn comparePredicateForSignedness(is_signed: bool, lower_bound: bool) i64 {
            if (lower_bound) return if (is_signed) cmpPredicate("sge") else 9;
            return if (is_signed) cmpPredicate("sle") else 7;
        }

        fn patternName(file: *const ast.AstFile, pattern_id: ast.PatternId) ?[]const u8 {
            return switch (file.pattern(pattern_id).*) {
                .Name => |name| name.name,
                else => null,
            };
        }

        fn patternRange(file: *const ast.AstFile, pattern_id: ast.PatternId) source.TextRange {
            return switch (file.pattern(pattern_id).*) {
                .Name => |name| name.range,
                .Field => |field| field.range,
                .Index => |index| index.range,
                .StructDestructure => |destructure| destructure.range,
                .Error => |err| err.range,
            };
        }

        fn wrapValueForReturn(self: *FunctionLowerer, value: mlir.MlirValue, range: source.TextRange) anyerror!mlir.MlirValue {
            const return_type = self.return_type orelse return value;
            const success_type = mlir.oraErrorUnionTypeGetSuccessType(return_type);
            if (mlir.oraTypeIsNull(success_type)) {
                return @This().convertValueForFlow(self, value, return_type, range);
            }
            if (mlir.oraTypeEqual(mlir.oraValueGetType(value), return_type)) return value;

            const payload = try @This().convertValueForFlow(self, value, success_type, range);
            const op = mlir.oraErrorOkOpCreate(self.parent.context, self.parent.location(range), payload, return_type);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        fn lowerReturnExprValue(self: *FunctionLowerer, expr_id: ast.ExprId, is_error_return: bool, locals: *LocalEnv) anyerror!mlir.MlirValue {
            if (!is_error_return) {
                if (self.return_type) |return_type| {
                    const success_type = mlir.oraErrorUnionTypeGetSuccessType(return_type);
                    const target_type = if (mlir.oraTypeIsNull(success_type)) return_type else success_type;
                    const value = try self.lowerExprForFlowTarget(expr_id, target_type, locals);
                    const semantic_return = self.semantic_return_type orelse return error.MlirOperationCreationFailed;
                    const semantic_payload = switch (semantic_return) {
                        .error_union => |error_union| error_union.payload_type.*,
                        else => semantic_return,
                    };
                    const semantic_target = if (semantic_payload == .named)
                        self.parent.substitutedType(semantic_payload.named.name) orelse semantic_payload
                    else
                        semantic_payload;
                    if (!mlir.oraTypeIsNull(mlir.oraErrorUnionTypeGetSuccessType(mlir.oraValueGetType(value))) and
                        (semantic_target == .refinement or !mlir.oraTypeIsNull(mlir.oraRefinementTypeGetBaseType(target_type))))
                    {
                        try @This().checkErrorUnionReturnRefinement(self, value, return_type, target_type, semantic_target, support.exprRange(self.parent.file, expr_id));
                        return value;
                    }
                    return try @This().convertValueForCheckedFlow(self, value, target_type, semantic_target, support.exprRange(self.parent.file, expr_id));
                }
            }
            return try self.lowerExpr(expr_id, locals);
        }

        fn checkErrorUnionReturnRefinement(
            self: *FunctionLowerer,
            value: mlir.MlirValue,
            return_type: mlir.MlirType,
            payload_type: mlir.MlirType,
            semantic_payload: sema.Type,
            range: source.TextRange,
        ) anyerror!void {
            const value_type = mlir.oraValueGetType(value);
            const actual_payload = mlir.oraErrorUnionTypeGetSuccessType(value_type);
            if (mlir.oraTypeIsNull(actual_payload)) return error.InvalidRefinedErrorUnionPayload;
            const refinement_base = mlir.oraRefinementTypeGetBaseType(actual_payload);
            const base_type = if (mlir.oraTypeIsNull(refinement_base)) actual_payload else refinement_base;
            // Type equality binds the representation, never discharges R.
            if (!mlir.oraTypeEqual(value_type, return_type) or !mlir.oraTypeEqual(actual_payload, payload_type) or
                !(mlir.oraTypeIsAInteger(base_type) or mlir.oraTypeIsAddressType(base_type)))
                return error.InvalidRefinedErrorUnionPayload;

            const loc = self.parent.location(range);
            const is_error = mlir.oraErrorIsErrorOpCreate(self.parent.context, loc, value);
            if (mlir.oraOperationIsNull(is_error)) return error.MlirOperationCreationFailed;
            const tag = appendValueOp(self.block, is_error);
            const branch = mlir.oraScfIfOpCreate(self.parent.context, loc, tag, null, 0, true);
            if (mlir.oraOperationIsNull(branch)) return error.MlirOperationCreationFailed;
            appendOp(self.block, branch);
            const err_block = mlir.oraScfIfOpGetThenBlock(branch);
            const ok_block = mlir.oraScfIfOpGetElseBlock(branch);
            if (mlir.oraBlockIsNull(err_block) or mlir.oraBlockIsNull(ok_block)) return error.MlirOperationCreationFailed;

            // RefinementErrorUnion.checkedReturn?: only Ok may read/check T.
            // The Err arm never reads a payload; both arms retain the original value.
            const unwrap = mlir.oraErrorUnwrapOpCreate(self.parent.context, loc, value, actual_payload);
            if (mlir.oraOperationIsNull(unwrap)) return error.MlirOperationCreationFailed;
            const payload = appendValueOp(ok_block, unwrap);
            var ok_lowerer = self.*;
            ok_lowerer.block = ok_block;
            _ = try @This().convertValueForCheckedFlow(&ok_lowerer, payload, payload_type, semantic_payload, range);
            if (!support.blockEndsWithTerminator(err_block)) try appendScfYieldValues(self.parent.context, err_block, loc, &.{});
            if (!support.blockEndsWithTerminator(ok_block)) try appendScfYieldValues(self.parent.context, ok_block, loc, &.{});
        }

        fn voidValue(self: *FunctionLowerer, range: source.TextRange) anyerror!mlir.MlirValue {
            const loc = self.parent.location(range);
            const seed = appendValueOp(
                self.block,
                createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0),
            );
            const none_cast = mlir.oraUnrealizedConversionCastOpCreate(
                self.parent.context,
                loc,
                seed,
                mlir.oraNoneTypeCreate(self.parent.context),
            );
            if (mlir.oraOperationIsNull(none_cast)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, none_cast);
        }

        fn okVoidErrorUnionValue(self: *FunctionLowerer, return_type: mlir.MlirType, range: source.TextRange) anyerror!mlir.MlirValue {
            const payload = try @This().voidValue(self, range);
            const op = mlir.oraErrorOkOpCreate(self.parent.context, self.parent.location(range), payload, return_type);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            if (self.function != null and self.parent.errorUnionRequiresWideCarrier(self.parent.typecheck.body_types[self.function.?.body.index()])) {
                mlir.oraOperationSetAttributeByName(op, strRef("ora.force_wide_error_union"), mlir.oraBoolAttrCreate(self.parent.context, true));
            }
            return appendValueOp(self.block, op);
        }

        fn successResultValueForPostcondition(self: *FunctionLowerer, value: mlir.MlirValue, range: source.TextRange) anyerror!mlir.MlirValue {
            const return_type = self.return_type orelse return value;
            const success_type = mlir.oraErrorUnionTypeGetSuccessType(return_type);
            if (mlir.oraTypeIsNull(success_type)) {
                return @This().convertValueForFlow(self, value, return_type, range);
            }
            return @This().convertValueForFlow(self, value, success_type, range);
        }

        fn wrapErrorValueForReturn(self: *FunctionLowerer, value: mlir.MlirValue, range: source.TextRange) anyerror!mlir.MlirValue {
            const return_type = self.return_type orelse return value;
            const success_type = mlir.oraErrorUnionTypeGetSuccessType(return_type);
            if (mlir.oraTypeIsNull(success_type)) {
                return @This().convertValueForFlow(self, value, return_type, range);
            }
            if (mlir.oraTypeEqual(mlir.oraValueGetType(value), return_type)) return value;

            const op = mlir.oraErrorErrOpCreate(self.parent.context, self.parent.location(range), value, return_type);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        fn returnExprTypeIsDeclaredError(self: *FunctionLowerer, expr_id: ast.ExprId) bool {
            const function = self.function orelse return false;
            const return_type = self.parent.typecheck.body_types[function.body.index()];
            if (return_type.kind() != .error_union) return false;

            const expr_type = self.parent.typecheck.exprType(expr_id);
            for (return_type.errorTypes()) |error_type| {
                if (type_descriptors.typeEql(expr_type, error_type)) return true;
            }
            return false;
        }

        fn returnExprIsErrorShaped(self: *FunctionLowerer, expr_id: ast.ExprId) bool {
            if (@This().returnExprTypeIsDeclaredError(self, expr_id)) return true;

            return switch (self.parent.file.expression(expr_id).*) {
                .ErrorReturn => true,
                .Name => |name| blk: {
                    if (self.parent.item_index.lookup(name.name)) |item_id| {
                        break :blk self.parent.file.item(item_id).* == .ErrorDecl;
                    }
                    break :blk false;
                },
                .Call => |call| blk: {
                    const callee_name = switch (self.parent.file.expression(call.callee).*) {
                        .Name => |name| name.name,
                        else => null,
                    } orelse break :blk false;
                    if (std.mem.eql(u8, callee_name, "Err")) break :blk true;
                    if (self.parent.item_index.lookup(callee_name)) |item_id| {
                        break :blk self.parent.file.item(item_id).* == .ErrorDecl;
                    }
                    break :blk false;
                },
                else => false,
            };
        }

        pub fn ensureDeferredReturnSlots(self: *FunctionLowerer, range: source.TextRange) anyerror!void {
            if (self.deferred_return_flag != null) return;

            const loc = self.parent.location(range);
            const flag_alloc = mlir.oraMemrefAllocaOpCreate(self.parent.context, loc, support.memRefType(self.parent.context, boolType(self.parent.context)));
            if (mlir.oraOperationIsNull(flag_alloc)) return error.MlirOperationCreationFailed;
            self.deferred_return_flag = appendValueOp(self.block, flag_alloc);

            const false_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0));
            const clear_flag = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, false_value, self.deferred_return_flag.?, null, 0);
            if (mlir.oraOperationIsNull(clear_flag)) return error.MlirOperationCreationFailed;
            appendOp(self.block, clear_flag);

            if (self.return_type) |return_type| {
                const value_alloc = mlir.oraMemrefAllocaOpCreate(self.parent.context, loc, support.memRefType(self.parent.context, return_type));
                if (mlir.oraOperationIsNull(value_alloc)) return error.MlirOperationCreationFailed;
                self.deferred_return_value_slot = appendValueOp(self.block, value_alloc);
            }
        }

        pub fn appendDeferredReturnTerminator(self: *FunctionLowerer, range: source.TextRange, locals: *LocalEnv) anyerror!void {
            switch (self.deferred_return_kind) {
                .none => {
                    const loc = self.parent.location(range);
                    if (self.deferred_return_value_slot) |slot| {
                        const return_type = self.return_type orelse return error.MlirOperationCreationFailed;
                        const value_load = mlir.oraMemrefLoadOpCreate(self.parent.context, loc, slot, null, 0, return_type);
                        if (mlir.oraOperationIsNull(value_load)) return error.MlirOperationCreationFailed;
                        const value = appendValueOp(self.block, value_load);
                        const ret = mlir.oraReturnOpCreate(self.parent.context, loc, &[_]mlir.MlirValue{value}, 1);
                        if (mlir.oraOperationIsNull(ret)) return error.MlirOperationCreationFailed;
                        appendOp(self.block, ret);
                    } else {
                        const ret = mlir.oraReturnOpCreate(self.parent.context, loc, null, 0);
                        if (mlir.oraOperationIsNull(ret)) return error.MlirOperationCreationFailed;
                        appendOp(self.block, ret);
                    }
                },
                .ora_yield => try self.appendOraYieldFromLocals(self.block, range, locals, self.deferred_return_carried_locals),
                .scf_yield => try self.appendScfYieldFromLocals(self.block, range, locals, self.deferred_return_carried_locals),
            }
        }

        pub fn appendDeferredReturnCheck(self: *FunctionLowerer, range: source.TextRange, locals: *LocalEnv) anyerror!void {
            const flag = self.deferred_return_flag orelse return;
            if (self.deferred_return_kind != .none) return;
            const loc = self.parent.location(range);
            const flag_load = mlir.oraMemrefLoadOpCreate(self.parent.context, loc, flag, null, 0, boolType(self.parent.context));
            if (mlir.oraOperationIsNull(flag_load)) return error.MlirOperationCreationFailed;
            const should_return = appendValueOp(self.block, flag_load);

            const branch = mlir.oraConditionalReturnOpCreate(self.parent.context, loc, should_return);
            if (mlir.oraOperationIsNull(branch)) return error.MlirOperationCreationFailed;
            appendOp(self.block, branch);

            const then_block = mlir.oraConditionalReturnOpGetThenBlock(branch);
            const else_block = mlir.oraConditionalReturnOpGetElseBlock(branch);
            if (mlir.oraBlockIsNull(then_block) or mlir.oraBlockIsNull(else_block)) {
                return error.MlirOperationCreationFailed;
            }

            var then_lowerer = self.*;
            then_lowerer.block = then_block;
            try then_lowerer.appendDeferredReturnTerminator(range, locals);

            try appendEmptyYield(self.parent.context, else_block, loc);
        }

        pub fn lowerBody(self: *FunctionLowerer, body_id: ast.BodyId, locals: *LocalEnv) anyerror!bool {
            return @This().lowerBodyStatements(self, self.parent.file.body(body_id).*.statements, locals);
        }

        fn lowerBodyStatements(self: *FunctionLowerer, statements: []const ast.StmtId, locals: *LocalEnv) anyerror!bool {
            var seen_loop_control = false;
            var seen_potential_return = false;
            var index: usize = 0;
            while (index < statements.len) : (index += 1) {
                const statement_id = statements[index];
                if (self.loop_context) |loop_context| {
                    if (loop_context.continue_flag.ptr != null and seen_loop_control) {
                        return try @This().lowerBodySuffixGuardedOnLoopControl(self, statements[index..], locals, loop_context);
                    } else if (self.deferred_return_flag != null and self.deferred_return_kind != .none and seen_potential_return) {
                        return try @This().lowerBodySuffixGuardedOnDeferredReturn(self, statements[index..], locals);
                    } else {
                        if (try self.lowerStmt(statement_id, locals)) return true;
                    }
                    if (analysis.stmtContainsLoopControl(self.parent.file, statement_id)) {
                        seen_loop_control = true;
                    }
                } else {
                    if (self.block_context != null and seen_loop_control and !analysis.stmtContainsLoopControl(self.parent.file, statement_id)) {
                        return try @This().lowerBodySuffixGuardedOnBlockExit(self, statements[index..], locals);
                    } else if (self.deferred_return_flag != null and self.deferred_return_kind != .none and seen_potential_return) {
                        return try @This().lowerBodySuffixGuardedOnDeferredReturn(self, statements[index..], locals);
                    } else {
                        if (try self.lowerStmt(statement_id, locals)) return true;
                    }
                    if (analysis.stmtContainsLoopControl(self.parent.file, statement_id)) {
                        seen_loop_control = true;
                    }
                }
                if (statementMayReturn(self.parent.file, statement_id)) {
                    seen_potential_return = true;
                }
            }
            return false;
        }

        fn lowerBodySuffixGuardedOnBlockExit(
            self: *FunctionLowerer,
            statements: []const ast.StmtId,
            locals: *LocalEnv,
        ) anyerror!bool {
            const block_context = self.block_context orelse return @This().lowerBodyStatements(self, statements, locals);
            const first_statement = statements[0];
            const range = support.stmtRange(self.parent.file, first_statement);
            const loc = self.parent.location(range);
            const false_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0));
            var current_block_ctx: ?*const BlockContext = block_context;
            var should_run_value: ?mlir.MlirValue = null;
            while (current_block_ctx) |ctx| : (current_block_ctx = ctx.parent) {
                const exit_value = appendValueOp(self.block, blk: {
                    const load = mlir.oraMemrefLoadOpCreate(self.parent.context, loc, ctx.exit_flag, null, 0, boolType(self.parent.context));
                    if (mlir.oraOperationIsNull(load)) return error.MlirOperationCreationFailed;
                    break :blk load;
                });
                const exit_clear = self.createCompareOp(loc, "eq", exit_value, false_value);
                if (mlir.oraOperationIsNull(exit_clear)) return error.MlirOperationCreationFailed;
                should_run_value = if (should_run_value) |acc|
                    appendValueOp(self.block, blk: {
                        const and_op = mlir.oraArithAndIOpCreate(self.parent.context, loc, acc, appendValueOp(self.block, exit_clear));
                        if (mlir.oraOperationIsNull(and_op)) return error.MlirOperationCreationFailed;
                        break :blk and_op;
                    })
                else
                    appendValueOp(self.block, exit_clear);
            }
            const should_run = should_run_value orelse return @This().lowerBodyStatements(self, statements, locals);

            const result_types = if (block_context.carried_locals.len == 0)
                null
            else
                (try self.buildCarriedResultTypes(locals, block_context.carried_locals)) orelse return error.MlirOperationCreationFailed;

            const if_op = mlir.oraScfIfOpCreate(
                self.parent.context,
                loc,
                should_run,
                if (result_types) |types| types.items.ptr else null,
                if (result_types) |types| types.items.len else 0,
                true,
            );
            if (mlir.oraOperationIsNull(if_op)) return error.MlirOperationCreationFailed;
            appendOp(self.block, if_op);

            const then_block = mlir.oraScfIfOpGetThenBlock(if_op);
            const else_block = mlir.oraScfIfOpGetElseBlock(if_op);
            if (mlir.oraBlockIsNull(then_block) or mlir.oraBlockIsNull(else_block)) {
                return error.MlirOperationCreationFailed;
            }

            var then_lowerer = self.*;
            then_lowerer.block = then_block;
            then_lowerer.current_scf_carried_locals = block_context.carried_locals;
            var then_locals = try self.cloneLocals(locals);
            const terminated = try @This().lowerBodyStatements(&then_lowerer, statements, &then_locals);
            if (!support.blockEndsWithTerminator(then_block)) {
                try then_lowerer.appendScfYieldFromLocals(then_block, range, &then_locals, block_context.carried_locals);
            }

            var else_locals = try self.cloneLocals(locals);
            if (!support.blockEndsWithTerminator(else_block)) {
                try self.appendScfYieldFromLocals(else_block, range, &else_locals, block_context.carried_locals);
            }
            try FunctionLowerer.writeBackCarriedLocals(locals, block_context.carried_locals, if_op);
            @This().annotateCarriedLocalResults(self, block_context.carried_locals, if_op);
            return terminated;
        }

        fn lowerBodySuffixGuardedOnLoopControl(
            self: *FunctionLowerer,
            statements: []const ast.StmtId,
            locals: *LocalEnv,
            loop_context: *const LoopContext,
        ) anyerror!bool {
            const first_statement = statements[0];
            const range = support.stmtRange(self.parent.file, first_statement);
            const loc = self.parent.location(range);
            const continue_value = appendValueOp(self.block, blk: {
                const load = mlir.oraMemrefLoadOpCreate(self.parent.context, loc, loop_context.continue_flag, null, 0, boolType(self.parent.context));
                if (mlir.oraOperationIsNull(load)) return error.MlirOperationCreationFailed;
                break :blk load;
            });
            const break_value = appendValueOp(self.block, blk: {
                const load = mlir.oraMemrefLoadOpCreate(self.parent.context, loc, loop_context.break_flag, null, 0, boolType(self.parent.context));
                if (mlir.oraOperationIsNull(load)) return error.MlirOperationCreationFailed;
                break :blk load;
            });
            const false_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0));
            const continue_clear = self.createCompareOp(loc, "eq", continue_value, false_value);
            if (mlir.oraOperationIsNull(continue_clear)) return error.MlirOperationCreationFailed;
            const break_clear = self.createCompareOp(loc, "eq", break_value, false_value);
            if (mlir.oraOperationIsNull(break_clear)) return error.MlirOperationCreationFailed;
            const should_run = mlir.oraArithAndIOpCreate(
                self.parent.context,
                loc,
                appendValueOp(self.block, continue_clear),
                appendValueOp(self.block, break_clear),
            );
            if (mlir.oraOperationIsNull(should_run)) return error.MlirOperationCreationFailed;

            const result_types = if (loop_context.carried_locals.len == 0)
                null
            else
                (try self.buildCarriedResultTypes(locals, loop_context.carried_locals)) orelse return error.MlirOperationCreationFailed;

            const if_op = mlir.oraScfIfOpCreate(
                self.parent.context,
                loc,
                appendValueOp(self.block, should_run),
                if (result_types) |types| types.items.ptr else null,
                if (result_types) |types| types.items.len else 0,
                true,
            );
            if (mlir.oraOperationIsNull(if_op)) return error.MlirOperationCreationFailed;
            mlir.oraOperationSetAttributeByName(
                if_op,
                strRef("ora.loop_control_runtime_guard"),
                namedBoolAttr(self.parent.context, "ora.loop_control_runtime_guard", true).attribute,
            );
            appendOp(self.block, if_op);

            const then_block = mlir.oraScfIfOpGetThenBlock(if_op);
            const else_block = mlir.oraScfIfOpGetElseBlock(if_op);
            if (mlir.oraBlockIsNull(then_block) or mlir.oraBlockIsNull(else_block)) {
                return error.MlirOperationCreationFailed;
            }

            var then_lowerer = self.*;
            then_lowerer.block = then_block;
            then_lowerer.current_scf_carried_locals = loop_context.carried_locals;
            var then_locals = try self.cloneLocals(locals);
            const terminated = try @This().lowerBodyStatements(&then_lowerer, statements, &then_locals);
            if (!support.blockEndsWithTerminator(then_block)) {
                try then_lowerer.appendScfYieldFromLocals(then_block, range, &then_locals, loop_context.carried_locals);
            }

            var else_locals = try self.cloneLocals(locals);
            if (!support.blockEndsWithTerminator(else_block)) {
                try self.appendScfYieldFromLocals(else_block, range, &else_locals, loop_context.carried_locals);
            }
            try FunctionLowerer.writeBackCarriedLocals(locals, loop_context.carried_locals, if_op);
            @This().annotateCarriedLocalResults(self, loop_context.carried_locals, if_op);
            return terminated;
        }

        fn lowerBodySuffixGuardedOnDeferredReturn(
            self: *FunctionLowerer,
            statements: []const ast.StmtId,
            locals: *LocalEnv,
        ) anyerror!bool {
            const return_flag = self.deferred_return_flag orelse return @This().lowerBodyStatements(self, statements, locals);
            const first_statement = statements[0];
            const range = support.stmtRange(self.parent.file, first_statement);
            const loc = self.parent.location(range);

            const return_value = appendValueOp(self.block, blk: {
                const load = mlir.oraMemrefLoadOpCreate(self.parent.context, loc, return_flag, null, 0, boolType(self.parent.context));
                if (mlir.oraOperationIsNull(load)) return error.MlirOperationCreationFailed;
                break :blk load;
            });
            const false_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0));
            const should_run = self.createCompareOp(loc, "eq", return_value, false_value);
            if (mlir.oraOperationIsNull(should_run)) return error.MlirOperationCreationFailed;

            const carried_locals = self.deferred_return_carried_locals;
            const result_types = if (carried_locals.len == 0)
                null
            else
                (try self.buildCarriedResultTypes(locals, carried_locals)) orelse return error.MlirOperationCreationFailed;

            const if_op = mlir.oraScfIfOpCreate(
                self.parent.context,
                loc,
                appendValueOp(self.block, should_run),
                if (result_types) |types| types.items.ptr else null,
                if (result_types) |types| types.items.len else 0,
                true,
            );
            if (mlir.oraOperationIsNull(if_op)) return error.MlirOperationCreationFailed;
            mlir.oraOperationSetAttributeByName(
                if_op,
                strRef("ora.loop_control_runtime_guard"),
                namedBoolAttr(self.parent.context, "ora.loop_control_runtime_guard", true).attribute,
            );
            appendOp(self.block, if_op);

            const then_block = mlir.oraScfIfOpGetThenBlock(if_op);
            const else_block = mlir.oraScfIfOpGetElseBlock(if_op);
            if (mlir.oraBlockIsNull(then_block) or mlir.oraBlockIsNull(else_block)) {
                return error.MlirOperationCreationFailed;
            }

            var then_lowerer = self.*;
            then_lowerer.block = then_block;
            then_lowerer.current_scf_carried_locals = carried_locals;
            var then_locals = try self.cloneLocals(locals);
            const terminated = try @This().lowerBodyStatements(&then_lowerer, statements, &then_locals);
            if (!support.blockEndsWithTerminator(then_block)) {
                try then_lowerer.appendScfYieldFromLocals(then_block, range, &then_locals, carried_locals);
            }

            var else_locals = try self.cloneLocals(locals);
            if (!support.blockEndsWithTerminator(else_block)) {
                try self.appendScfYieldFromLocals(else_block, range, &else_locals, carried_locals);
            }

            try FunctionLowerer.writeBackCarriedLocals(locals, carried_locals, if_op);
            @This().annotateCarriedLocalResults(self, carried_locals, if_op);
            return terminated;
        }

        fn lowerStmtGuardedOnLoopContinue(
            self: *FunctionLowerer,
            statement_id: ast.StmtId,
            locals: *LocalEnv,
            loop_context: *const LoopContext,
        ) anyerror!bool {
            const range = support.stmtRange(self.parent.file, statement_id);
            const loc = self.parent.location(range);
            const continue_value = appendValueOp(self.block, blk: {
                const load = mlir.oraMemrefLoadOpCreate(self.parent.context, loc, loop_context.continue_flag, null, 0, boolType(self.parent.context));
                if (mlir.oraOperationIsNull(load)) return error.MlirOperationCreationFailed;
                break :blk load;
            });
            const false_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0));
            const should_run = self.createCompareOp(loc, "eq", continue_value, false_value);
            if (mlir.oraOperationIsNull(should_run)) return error.MlirOperationCreationFailed;

            const result_types = if (loop_context.carried_locals.len == 0)
                null
            else
                (try self.buildCarriedResultTypes(locals, loop_context.carried_locals)) orelse return error.MlirOperationCreationFailed;

            const if_op = mlir.oraScfIfOpCreate(
                self.parent.context,
                loc,
                appendValueOp(self.block, should_run),
                if (result_types) |types| types.items.ptr else null,
                if (result_types) |types| types.items.len else 0,
                true,
            );
            if (mlir.oraOperationIsNull(if_op)) return error.MlirOperationCreationFailed;
            appendOp(self.block, if_op);

            const then_block = mlir.oraScfIfOpGetThenBlock(if_op);
            const else_block = mlir.oraScfIfOpGetElseBlock(if_op);
            if (mlir.oraBlockIsNull(then_block) or mlir.oraBlockIsNull(else_block)) {
                return error.MlirOperationCreationFailed;
            }

            var then_lowerer = self.*;
            then_lowerer.block = then_block;
            then_lowerer.current_scf_carried_locals = loop_context.carried_locals;
            var then_locals = try self.cloneLocals(locals);
            const terminated = try then_lowerer.lowerStmt(statement_id, &then_locals);
            if (!support.blockEndsWithTerminator(then_block)) {
                try then_lowerer.appendScfYieldFromLocals(then_block, range, &then_locals, loop_context.carried_locals);
            }
            var else_locals = try self.cloneLocals(locals);
            if (!support.blockEndsWithTerminator(else_block)) {
                try self.appendScfYieldFromLocals(else_block, range, &else_locals, loop_context.carried_locals);
            }
            try FunctionLowerer.writeBackCarriedLocals(locals, loop_context.carried_locals, if_op);
            @This().annotateCarriedLocalResults(self, loop_context.carried_locals, if_op);
            return terminated;
        }

        pub fn lowerStmt(self: *FunctionLowerer, statement_id: ast.StmtId, locals: *LocalEnv) anyerror!bool {
            const previous_statement_id = self.parent.current_statement_id;
            self.parent.current_statement_id = statement_id;
            defer self.parent.current_statement_id = previous_statement_id;
            switch (self.parent.file.statement(statement_id).*) {
                .VariableDecl => |decl| {
                    const value = if (decl.value) |expr_id| blk: {
                        const pattern_type = self.parent.typecheck.pattern_types[decl.pattern.index()].type;
                        if (pattern_type.kind() == .unknown) {
                            break :blk try self.lowerExpr(expr_id, locals);
                        }
                        const target_type = try @This().lowerPatternType(self, decl.pattern) orelse
                            self.parent.lowerSemaType(pattern_type, decl.range);
                        break :blk try self.lowerExprForFlowTarget(expr_id, target_type, locals);
                    } else if (decl.type_expr) |type_expr| blk: {
                        const lowered_type = self.parent.lowerTypeExpr(type_expr);
                        if (decl.storage_class == .memory and mlir.oraTypeIsAMemRef(lowered_type)) {
                            const alloc = mlir.oraMemrefAllocaOpCreate(
                                self.parent.context,
                                self.parent.location(decl.range),
                                lowered_type,
                            );
                            if (mlir.oraOperationIsNull(alloc)) return error.MlirOperationCreationFailed;
                            break :blk appendValueOp(self.block, alloc);
                        }
                        try self.parent.emitLoweringError(
                            decl.range,
                            "local declaration requires an initializer",
                            .{},
                        );
                        const op = try self.createAggregatePlaceholder("ora.uninitialized_local", decl.range, &.{}, lowered_type);
                        break :blk appendValueOp(self.block, op);
                    } else blk: {
                        try self.parent.emitLoweringError(
                            decl.range,
                            "local declaration requires a type or initializer",
                            .{},
                        );
                        const op = try self.createAggregatePlaceholder("ora.uninitialized_local", decl.range, &.{}, reprIntegerType(self.parent.context));
                        break :blk appendValueOp(self.block, op);
                    };
                    try self.bindPatternValue(decl.pattern, value, locals);
                    if (decl.value) |expr_id| {
                        if (@This().evalKnownIntExpr(self, expr_id, locals)) |known_int| {
                            try locals.setPatternKnownInt(self.parent.file, decl.pattern, known_int);
                        } else if (@This().evalKnownBoolExpr(self, expr_id, locals)) |known_bool| {
                            try locals.setPatternKnownBool(self.parent.file, decl.pattern, known_bool);
                        } else {
                            try locals.setPatternKnownInt(self.parent.file, decl.pattern, null);
                            try locals.setPatternKnownBool(self.parent.file, decl.pattern, null);
                        }
                    }
                    return false;
                },
                .Return => |ret| {
                    const loc = self.parent.location(ret.range);
                    if (self.deferred_return_flag) |return_flag| {
                        if (self.deferred_return_kind == .none) {
                            if (ret.value) |expr_id| {
                                const is_error_return = @This().returnExprIsErrorShaped(self, expr_id);
                                const raw_value = try @This().lowerReturnExprValue(self, expr_id, is_error_return, locals);
                                const ok_result = if (is_error_return) null else try @This().successResultValueForPostcondition(self, raw_value, ret.range);
                                const value = if (is_error_return)
                                    try @This().wrapErrorValueForReturn(self, raw_value, ret.range)
                                else
                                    try @This().wrapValueForReturn(self, ok_result.?, ret.range);
                                self.current_return_value = value;
                                defer self.current_return_value = null;
                                try @This().emitEnsuresClauses(self, locals, if (is_error_return) .err else .ok, ok_result);
                                const op = mlir.oraReturnOpCreate(self.parent.context, loc, &[_]mlir.MlirValue{value}, 1);
                                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                                appendOp(self.block, op);
                            } else if (self.return_type) |return_type| {
                                try @This().emitEnsuresClauses(self, locals, .ok, null);
                                const success_type = mlir.oraErrorUnionTypeGetSuccessType(return_type);
                                if (!mlir.oraTypeIsNull(success_type) and self.typeIsVoid(success_type)) {
                                    const value = try @This().okVoidErrorUnionValue(self, return_type, ret.range);
                                    const op = mlir.oraReturnOpCreate(self.parent.context, loc, &[_]mlir.MlirValue{value}, 1);
                                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                                    appendOp(self.block, op);
                                } else {
                                    const op = mlir.oraReturnOpCreate(self.parent.context, loc, null, 0);
                                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                                    appendOp(self.block, op);
                                }
                            } else {
                                try @This().emitEnsuresClauses(self, locals, .ok, null);
                                const op = mlir.oraReturnOpCreate(self.parent.context, loc, null, 0);
                                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                                appendOp(self.block, op);
                            }
                            return true;
                        }
                        var return_control_kind: LoopControlKind = .function_return;
                        if (ret.value) |expr_id| {
                            const is_error_return = @This().returnExprIsErrorShaped(self, expr_id);
                            if (is_error_return) return_control_kind = .error_return;
                            const raw_value = try @This().lowerReturnExprValue(self, expr_id, is_error_return, locals);
                            const ok_result = if (is_error_return) null else try @This().successResultValueForPostcondition(self, raw_value, ret.range);
                            const value = if (is_error_return)
                                try @This().wrapErrorValueForReturn(self, raw_value, ret.range)
                            else
                                try @This().wrapValueForReturn(self, ok_result.?, ret.range);
                            self.current_return_value = value;
                            defer self.current_return_value = null;
                            try @This().emitEnsuresClauses(self, locals, if (is_error_return) .err else .ok, ok_result);
                            if (self.deferred_return_value_slot) |slot| {
                                const store_value = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, value, slot, null, 0);
                                if (mlir.oraOperationIsNull(store_value)) return error.MlirOperationCreationFailed;
                                appendOp(self.block, store_value);
                            }
                        } else {
                            try @This().emitEnsuresClauses(self, locals, .ok, null);
                        }

                        const true_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 1));
                        const set_flag = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, true_value, return_flag, null, 0);
                        if (mlir.oraOperationIsNull(set_flag)) return error.MlirOperationCreationFailed;
                        appendOp(self.block, set_flag);
                        if (self.loop_context) |loop_context| {
                            try @This().appendLoopControlMarker(
                                self,
                                statement_id,
                                ret.range,
                                locals,
                                loop_context,
                                return_control_kind,
                            );
                        }
                        try self.appendDeferredReturnTerminator(ret.range, locals);
                        return true;
                    }

                    if (ret.value) |expr_id| {
                        const is_error_return = @This().returnExprIsErrorShaped(self, expr_id);
                        const raw_value = try @This().lowerReturnExprValue(self, expr_id, is_error_return, locals);
                        const ok_result = if (is_error_return) null else try @This().successResultValueForPostcondition(self, raw_value, ret.range);
                        const value = if (is_error_return)
                            try @This().wrapErrorValueForReturn(self, raw_value, ret.range)
                        else
                            try @This().wrapValueForReturn(self, ok_result.?, ret.range);
                        self.current_return_value = value;
                        defer self.current_return_value = null;
                        try @This().emitEnsuresClauses(self, locals, if (is_error_return) .err else .ok, ok_result);
                        const op = mlir.oraReturnOpCreate(self.parent.context, loc, &[_]mlir.MlirValue{value}, 1);
                        if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                        appendOp(self.block, op);
                    } else if (self.return_type) |return_type| {
                        try @This().emitEnsuresClauses(self, locals, .ok, null);
                        const success_type = mlir.oraErrorUnionTypeGetSuccessType(return_type);
                        if (!mlir.oraTypeIsNull(success_type) and self.typeIsVoid(success_type)) {
                            const value = try @This().okVoidErrorUnionValue(self, return_type, ret.range);
                            const op = mlir.oraReturnOpCreate(self.parent.context, loc, &[_]mlir.MlirValue{value}, 1);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, op);
                        } else {
                            const op = mlir.oraReturnOpCreate(self.parent.context, loc, null, 0);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, op);
                        }
                    } else {
                        try @This().emitEnsuresClauses(self, locals, .ok, null);
                        const op = mlir.oraReturnOpCreate(self.parent.context, loc, null, 0);
                        if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                        appendOp(self.block, op);
                    }
                    return true;
                },
                .Assign => |assign| {
                    const target_local_id = locals.resolvePatternTarget(self.parent.file, assign.target);
                    const known_int = switch (assign.op) {
                        .assign => @This().evalKnownIntExpr(self, assign.value, locals),
                        .add_assign => blk: {
                            const local_id = target_local_id orelse break :blk null;
                            const lhs = locals.getKnownInt(local_id) orelse break :blk null;
                            const rhs = @This().evalKnownIntExpr(self, assign.value, locals) orelse break :blk null;
                            break :blk std.math.add(i64, lhs, rhs) catch null;
                        },
                        .sub_assign => blk: {
                            const local_id = target_local_id orelse break :blk null;
                            const lhs = locals.getKnownInt(local_id) orelse break :blk null;
                            const rhs = @This().evalKnownIntExpr(self, assign.value, locals) orelse break :blk null;
                            break :blk std.math.sub(i64, lhs, rhs) catch null;
                        },
                        else => null,
                    };
                    const known_bool = if (assign.op == .assign) @This().evalKnownBoolExpr(self, assign.value, locals) else null;
                    var pattern_value_cache = PatternValueCache{};
                    defer pattern_value_cache.deinit(self.parent.allocator);
                    const assignment_cache: ?*PatternValueCache = if (assign.op == .assign) null else &pattern_value_cache;
                    const value = switch (assign.op) {
                        .assign => try self.lowerExpr(assign.value, locals),
                        .add_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const op = mlir.oraArithAddIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            FunctionLowerer.annotateIntegerBinary(self, op, .add, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range));
                            const value = appendValueOp(self.block, op);
                            try FunctionLowerer.maybeEmitCheckedBinaryOverflowAssert(self, .add, lhs, rhs, value, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range), assign.range);
                            break :blk value;
                        },
                        .wrapping_add_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const op = mlir.oraAddWrappingOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs, mlir.oraValueGetType(lhs));
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            FunctionLowerer.annotateIntegerBinary(self, op, .wrapping_add, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range));
                            break :blk appendValueOp(self.block, op);
                        },
                        .bit_and_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const op = mlir.oraArithAndIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            break :blk appendValueOp(self.block, op);
                        },
                        .sub_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const op = mlir.oraArithSubIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            FunctionLowerer.annotateIntegerBinary(self, op, .sub, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range));
                            const value = appendValueOp(self.block, op);
                            try FunctionLowerer.maybeEmitCheckedBinaryOverflowAssert(self, .sub, lhs, rhs, value, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range), assign.range);
                            break :blk value;
                        },
                        .wrapping_sub_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const op = mlir.oraSubWrappingOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs, mlir.oraValueGetType(lhs));
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            FunctionLowerer.annotateIntegerBinary(self, op, .wrapping_sub, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range));
                            break :blk appendValueOp(self.block, op);
                        },
                        .bit_or_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const op = mlir.oraArithOrIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            break :blk appendValueOp(self.block, op);
                        },
                        .mul_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const op = mlir.oraArithMulIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            FunctionLowerer.annotateIntegerBinary(self, op, .mul, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range));
                            const value = appendValueOp(self.block, op);
                            try FunctionLowerer.maybeEmitCheckedBinaryOverflowAssert(self, .mul, lhs, rhs, value, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range), assign.range);
                            break :blk value;
                        },
                        .wrapping_mul_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const op = mlir.oraMulWrappingOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs, mlir.oraValueGetType(lhs));
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            FunctionLowerer.annotateIntegerBinary(self, op, .wrapping_mul, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range));
                            break :blk appendValueOp(self.block, op);
                        },
                        .bit_xor_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const op = mlir.oraArithXorIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            break :blk appendValueOp(self.block, op);
                        },
                        .shl_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            try @This().emitCheckedShiftAmountAssert(self, lhs, rhs, assign.range);
                            const op = mlir.oraArithShlIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            FunctionLowerer.annotateIntegerBinary(self, op, .shl, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range));
                            break :blk appendValueOp(self.block, op);
                        },
                        .shr_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            try @This().emitCheckedShiftAmountAssert(self, lhs, rhs, assign.range);
                            const op = if (try @This().patternIntegerSignedness(self, assign.target, locals, assign.range))
                                mlir.oraArithShrSIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs)
                            else
                                mlir.oraArithShrUIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            FunctionLowerer.annotateIntegerBinary(self, op, .shr, try @This().patternIntegerSignedness(self, assign.target, locals, assign.range));
                            break :blk appendValueOp(self.block, op);
                        },
                        .pow_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            break :blk try @This().lowerCheckedPower(self, lhs, rhs, mlir.oraValueGetType(lhs), try @This().patternIntegerSignedness(self, assign.target, locals, assign.range), assign.range);
                        },
                        .div_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const is_signed = try @This().patternIntegerSignedness(self, assign.target, locals, assign.range);
                            try @This().emitCheckedDivRemSafetyAsserts(self, true, is_signed, lhs, rhs, assign.range);
                            const op = if (is_signed)
                                mlir.oraArithDivSIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs)
                            else
                                mlir.oraArithDivUIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            FunctionLowerer.annotateIntegerBinary(self, op, .div, is_signed);
                            break :blk appendValueOp(self.block, op);
                        },
                        .mod_assign => blk: {
                            const lhs = try @This().lowerPatternValueWithCache(self, assign.target, locals, assignment_cache);
                            const rhs = try @This().convertValueForFlow(self, try self.lowerExpr(assign.value, locals), mlir.oraValueGetType(lhs), assign.range);
                            const is_signed = try @This().patternIntegerSignedness(self, assign.target, locals, assign.range);
                            try @This().emitCheckedDivRemSafetyAsserts(self, false, is_signed, lhs, rhs, assign.range);
                            const op = if (is_signed)
                                mlir.oraArithRemSIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs)
                            else
                                mlir.oraArithRemUIOpCreate(self.parent.context, self.parent.location(assign.range), lhs, rhs);
                            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                            FunctionLowerer.annotateIntegerBinary(self, op, .mod, is_signed);
                            break :blk appendValueOp(self.block, op);
                        },
                    };
                    // Keep captured indexes, but reload containers after RHS effects so
                    // an aggregate field update cannot overwrite a changed sibling.
                    if (assignment_cache) |cache| cache.clearValues();
                    try @This().storePatternWithCache(self, assign.target, value, locals, assignment_cache);
                    if (target_local_id) |local_id| {
                        if (known_int) |integer| {
                            try locals.setKnownInt(local_id, integer);
                        } else if (known_bool) |boolean| {
                            try locals.setKnownBool(local_id, boolean);
                        } else {
                            try locals.setKnownInt(local_id, null);
                            try locals.setKnownBool(local_id, null);
                        }
                    }
                    return false;
                },
                .Expr => |expr_stmt| {
                    switch (self.parent.file.expression(expr_stmt.expr).*) {
                        .TypeValue => return false,
                        .Comptime => |comptime_expr| return try @This().lowerComptimeStatementExpr(self, comptime_expr, locals),
                        else => {},
                    }
                    _ = try self.lowerExpr(expr_stmt.expr, locals);
                    return false;
                },
                .Log => |log_stmt| {
                    var args: std.ArrayList(mlir.MlirValue) = .empty;
                    for (log_stmt.args) |arg| {
                        try args.append(self.parent.allocator, try self.lowerExpr(arg, locals));
                    }
                    var event_name = log_stmt.name;
                    var topic0: ?[]const u8 = null;
                    var field_indexed_attrs: ?[]mlir.MlirAttribute = null;
                    if (self.parent.item_index.lookup(log_stmt.name)) |log_item_id| {
                        const item = self.parent.file.item(log_item_id).*;
                        if (item == .LogDecl) {
                            event_name = abi_support.eventWireNameFromLogDecl(self.parent.file, item.LogDecl) orelse log_stmt.name;
                            topic0 = try @This().eventTopic0Hex(self, event_name, item.LogDecl);
                            const indexed = try self.parent.allocator.alloc(mlir.MlirAttribute, item.LogDecl.fields.len);
                            for (item.LogDecl.fields, 0..) |field, index| {
                                indexed[index] = mlir.oraBoolAttrCreate(self.parent.context, field.indexed);
                            }
                            field_indexed_attrs = indexed;
                        }
                    }
                    const op = mlir.oraLogOpCreate(
                        self.parent.context,
                        self.parent.location(log_stmt.range),
                        strRef(event_name),
                        if (args.items.len == 0) null else args.items.ptr,
                        args.items.len,
                    );
                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                    if (topic0) |topic_hex| {
                        defer self.parent.allocator.free(topic_hex);
                        mlir.oraOperationSetAttributeByName(
                            op,
                            strRef("ora.event_topic0"),
                            mlir.oraStringAttrCreate(self.parent.context, strRef(topic_hex)),
                        );
                    }
                    if (field_indexed_attrs) |indexed| {
                        mlir.oraOperationSetAttributeByName(
                            op,
                            strRef("ora.field_indexed"),
                            mlir.oraArrayAttrCreate(self.parent.context, @intCast(indexed.len), indexed.ptr),
                        );
                    }
                    appendOp(self.block, op);
                    return false;
                },
                .Lock => |lock_stmt| {
                    try @This().lowerLockLikeStmt(self, lock_stmt.range, lock_stmt.path, locals, true);
                    return false;
                },
                // Dispatch-layout hint: consumed by sema/module lowering,
                // erased here — it must never produce code.
                .CallHint => return false,
                .Unlock => |unlock_stmt| {
                    try @This().lowerLockLikeStmt(self, unlock_stmt.range, unlock_stmt.path, locals, false);
                    return false;
                },
                .Assert => |assert_stmt| {
                    const condition = try self.lowerExpr(assert_stmt.condition, locals);
                    const message = if (assert_stmt.message) |msg| strRef(msg) else nullStringRef();
                    const op = mlir.oraAssertOpCreate(self.parent.context, self.parent.location(assert_stmt.range), condition, message);
                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                    if (assert_stmt.message) |msg| {
                        try @This().attachAssertMessageSelector(self, op, msg);
                    }
                    if (self.in_ghost_context) {
                        mlir.oraOperationSetAttributeByName(op, strRef("ora.ghost"), namedBoolAttr(self.parent.context, "ora.ghost", true).attribute);
                        mlir.oraOperationSetAttributeByName(op, strRef("ora.verification"), namedBoolAttr(self.parent.context, "ora.verification", true).attribute);
                        mlir.oraOperationSetAttributeByName(op, strRef("ora.formal"), namedBoolAttr(self.parent.context, "ora.formal", true).attribute);
                        mlir.oraOperationSetAttributeByName(op, strRef("ora.verification_type"), namedStringAttr(self.parent.context, "ora.verification_type", "assert").attribute);
                        mlir.oraOperationSetAttributeByName(op, strRef("ora.verification_context"), namedStringAttr(self.parent.context, "ora.verification_context", "ghost_assertion").attribute);
                    }
                    try @This().attachFormalSourceFact(
                        self,
                        op,
                        assert_stmt.source_fact_id,
                        "assert",
                        &.{ "proof_target", "runtime_condition" },
                    );
                    appendOp(self.block, op);
                    return false;
                },
                .Assume => |assume_stmt| {
                    const condition = try self.lowerExpr(assume_stmt.condition, locals);
                    const op = mlir.oraAssumeOpCreate(self.parent.context, self.parent.location(assume_stmt.range), condition);
                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                    try @This().attachFormalSourceFact(
                        self,
                        op,
                        assume_stmt.source_fact_id,
                        "assume",
                        &.{"assumption_context"},
                    );
                    appendOp(self.block, op);
                    return false;
                },
                .Havoc => {
                    try @This().lowerHavocFact(self, statement_id);
                    return false;
                },
                .Block => |block_stmt| {
                    var child_locals = try self.cloneLocals(locals);
                    return self.lowerBody(block_stmt.body, &child_locals);
                },
                .LabeledBlock => |block_stmt| {
                    return self.lowerLabeledBlockStmt(block_stmt, locals);
                },
                .If => |if_stmt| return self.lowerIfStmt(if_stmt, locals),
                .While => |while_stmt| return self.lowerWhileStmt(statement_id, while_stmt, locals),
                .For => |for_stmt| return @This().lowerForStmt(self, statement_id, for_stmt, locals),
                .Switch => |switch_stmt| return self.lowerSwitchStmt(statement_id, switch_stmt, locals),
                .Try => |try_stmt| return self.lowerTryStmt(try_stmt, locals),
                .Break => |jump| {
                    if (jump.label != null) {
                        if (@This().findTargetSwitchContext(self, jump.label)) |switch_context| {
                            const carried_locals = if (self.current_scf_carried_locals) |current_region_locals|
                                current_region_locals
                            else if (@This().currentSwitchRegionCarriedLocals(self, switch_context)) |current_switch_locals|
                                current_switch_locals
                            else if (self.deferred_return_kind == .ora_yield)
                                self.deferred_return_carried_locals
                            else
                                switch_context.carried_locals;
                            if (self.current_scf_carried_locals != null) {
                                if (carried_locals.len == 0) {
                                    try appendEmptyScfYield(self.parent.context, self.block, self.parent.location(jump.range));
                                } else {
                                    try self.appendScfYieldFromLocals(self.block, jump.range, locals, carried_locals);
                                }
                            } else if (carried_locals.len == 0) {
                                try appendEmptyYield(self.parent.context, self.block, self.parent.location(jump.range));
                            } else {
                                try self.appendOraYieldFromLocals(self.block, jump.range, locals, carried_locals);
                            }
                            return true;
                        }
                        if (@This().findTargetBlockContext(self, jump.label)) |block_context| {
                            const loc = self.parent.location(jump.range);
                            const false_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0));
                            const set_continue = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, false_value, block_context.continue_flag, null, 0);
                            if (mlir.oraOperationIsNull(set_continue)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, set_continue);
                            const true_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 1));
                            const set_exit = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, true_value, block_context.exit_flag, null, 0);
                            if (mlir.oraOperationIsNull(set_exit)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, set_exit);
                            const carried_locals = if (self.current_scf_carried_locals) |current_region_locals|
                                current_region_locals
                            else
                                block_context.carried_locals;
                            try self.appendScfYieldFromLocals(self.block, jump.range, locals, carried_locals);
                            return true;
                        }
                    }
                    if (@This().findTargetSwitchContext(self, jump.label)) |switch_context| {
                        const carried_locals = if (self.current_scf_carried_locals) |current_region_locals|
                            current_region_locals
                        else if (@This().currentSwitchRegionCarriedLocals(self, switch_context)) |current_switch_locals|
                            current_switch_locals
                        else if (self.deferred_return_kind == .ora_yield)
                            self.deferred_return_carried_locals
                        else
                            switch_context.carried_locals;
                        if (self.current_scf_carried_locals != null) {
                            if (carried_locals.len == 0) {
                                try appendEmptyScfYield(self.parent.context, self.block, self.parent.location(jump.range));
                            } else {
                                try self.appendScfYieldFromLocals(self.block, jump.range, locals, carried_locals);
                            }
                        } else if (carried_locals.len == 0) {
                            try appendEmptyYield(self.parent.context, self.block, self.parent.location(jump.range));
                        } else {
                            try self.appendOraYieldFromLocals(self.block, jump.range, locals, carried_locals);
                        }
                        return true;
                    }
                    if (@This().findTargetLoopContext(self, jump.label)) |loop_context| {
                        const loc = self.parent.location(jump.range);
                        const true_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 1));
                        const set_break = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, true_value, loop_context.break_flag, null, 0);
                        if (mlir.oraOperationIsNull(set_break)) return error.MlirOperationCreationFailed;
                        appendOp(self.block, set_break);
                        const carried_locals = if (self.current_scf_carried_locals) |current_region_locals|
                            current_region_locals
                        else if (self.deferred_return_kind == .scf_yield)
                            self.deferred_return_carried_locals
                        else
                            loop_context.carried_locals;
                        try @This().appendLoopControlMarker(
                            self,
                            statement_id,
                            jump.range,
                            locals,
                            loop_context,
                            .break_loop,
                        );
                        try self.appendScfYieldFromLocals(self.block, jump.range, locals, carried_locals);
                        return true;
                    }
                    if (@This().findTargetUnrolledLoopContext(self, jump.label)) |unrolled_loop_context| {
                        unrolled_loop_context.signal = .break_loop;
                        return true;
                    }
                    const op = mlir.oraBreakOpCreate(self.parent.context, self.parent.location(jump.range), nullStringRef(), null, 0);
                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                    appendOp(self.block, op);
                    return false;
                },
                .Continue => |jump| {
                    if (jump.label != null) {
                        if (@This().findContinuableSwitchContext(self, jump.label)) |switch_context| {
                            const loc = self.parent.location(jump.range);
                            if (jump.value) |expr_id| {
                                const raw_value = if (switch_context.value_type) |target_type|
                                    try self.lowerExprForFlowTarget(expr_id, target_type, locals)
                                else
                                    try self.lowerExpr(expr_id, locals);
                                const target_type = switch_context.value_type orelse mlir.oraValueGetType(raw_value);
                                const value = try @This().convertValueForFlow(self, raw_value, target_type, jump.range);
                                const store = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, value, switch_context.value_slot.?, null, 0);
                                if (mlir.oraOperationIsNull(store)) return error.MlirOperationCreationFailed;
                                appendOp(self.block, store);
                                try @This().mirrorSwitchConditionLocal(switch_context, locals, value);
                            }
                            const true_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 1));
                            const set_continue = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, true_value, switch_context.continue_flag.?, null, 0);
                            if (mlir.oraOperationIsNull(set_continue)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, set_continue);
                            const carried_locals = if (self.current_scf_carried_locals) |current_region_locals|
                                current_region_locals
                            else if (@This().currentSwitchRegionCarriedLocals(self, switch_context)) |current_switch_locals|
                                current_switch_locals
                            else if (self.deferred_return_kind == .ora_yield)
                                self.deferred_return_carried_locals
                            else
                                switch_context.carried_locals;
                            if (self.current_scf_carried_locals != null) {
                                if (carried_locals.len == 0) {
                                    try appendEmptyScfYield(self.parent.context, self.block, loc);
                                } else {
                                    try self.appendScfYieldFromLocals(self.block, jump.range, locals, carried_locals);
                                }
                            } else if (carried_locals.len == 0) {
                                try appendEmptyYield(self.parent.context, self.block, loc);
                            } else {
                                try self.appendOraYieldFromLocals(self.block, jump.range, locals, carried_locals);
                            }
                            return true;
                        }
                        if (@This().findContinuableBlockContext(self, jump.label)) |block_context| {
                            const loc = self.parent.location(jump.range);
                            const true_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 1));
                            const set_continue = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, true_value, block_context.continue_flag, null, 0);
                            if (mlir.oraOperationIsNull(set_continue)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, set_continue);
                            const set_exit = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, true_value, block_context.exit_flag, null, 0);
                            if (mlir.oraOperationIsNull(set_exit)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, set_exit);
                            const carried_locals = if (self.current_scf_carried_locals) |current_region_locals|
                                current_region_locals
                            else
                                block_context.carried_locals;
                            try self.appendScfYieldFromLocals(self.block, jump.range, locals, carried_locals);
                            return true;
                        }
                    }
                    if (@This().findContinuableSwitchContext(self, jump.label)) |switch_context| {
                        const loc = self.parent.location(jump.range);
                        if (jump.value) |expr_id| {
                            const raw_value = if (switch_context.value_type) |target_type|
                                try self.lowerExprForFlowTarget(expr_id, target_type, locals)
                            else
                                try self.lowerExpr(expr_id, locals);
                            const target_type = switch_context.value_type orelse mlir.oraValueGetType(raw_value);
                            const value = try @This().convertValueForFlow(self, raw_value, target_type, jump.range);
                            const store = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, value, switch_context.value_slot.?, null, 0);
                            if (mlir.oraOperationIsNull(store)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, store);
                            try @This().mirrorSwitchConditionLocal(switch_context, locals, value);
                        }
                        const true_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 1));
                        const set_continue = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, true_value, switch_context.continue_flag.?, null, 0);
                        if (mlir.oraOperationIsNull(set_continue)) return error.MlirOperationCreationFailed;
                        appendOp(self.block, set_continue);
                        const carried_locals = if (self.current_scf_carried_locals) |current_region_locals|
                            current_region_locals
                        else if (@This().currentSwitchRegionCarriedLocals(self, switch_context)) |current_switch_locals|
                            current_switch_locals
                        else if (self.deferred_return_kind == .ora_yield)
                            self.deferred_return_carried_locals
                        else
                            switch_context.carried_locals;
                        if (self.current_scf_carried_locals != null) {
                            if (carried_locals.len == 0) {
                                try appendEmptyScfYield(self.parent.context, self.block, loc);
                            } else {
                                try self.appendScfYieldFromLocals(self.block, jump.range, locals, carried_locals);
                            }
                        } else if (carried_locals.len == 0) {
                            try appendEmptyYield(self.parent.context, self.block, loc);
                        } else {
                            try self.appendOraYieldFromLocals(self.block, jump.range, locals, carried_locals);
                        }
                        return true;
                    }
                    if (self.switch_context != null and jump.label == null) {
                        const op = mlir.oraContinueOpCreate(self.parent.context, self.parent.location(jump.range), nullStringRef());
                        if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                        appendOp(self.block, op);
                        return false;
                    }
                    if (@This().findTargetLoopContext(self, jump.label)) |loop_context| {
                        if (self.current_scf_carried_locals != null and loop_context.continue_flag.ptr != null) {
                            const loc = self.parent.location(jump.range);
                            const true_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 1));
                            const set_continue = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, true_value, loop_context.continue_flag, null, 0);
                            if (mlir.oraOperationIsNull(set_continue)) return error.MlirOperationCreationFailed;
                            appendOp(self.block, set_continue);
                        }
                        const carried_locals = if (self.current_scf_carried_locals) |current_region_locals|
                            current_region_locals
                        else if (self.deferred_return_kind == .scf_yield)
                            self.deferred_return_carried_locals
                        else
                            loop_context.carried_locals;
                        try @This().appendLoopControlMarker(
                            self,
                            statement_id,
                            jump.range,
                            locals,
                            loop_context,
                            .continue_loop,
                        );
                        try self.appendScfYieldFromLocals(self.block, jump.range, locals, carried_locals);
                        return true;
                    }
                    if (@This().findTargetUnrolledLoopContext(self, jump.label)) |unrolled_loop_context| {
                        unrolled_loop_context.signal = .continue_loop;
                        return true;
                    }
                    const op = mlir.oraContinueOpCreate(self.parent.context, self.parent.location(jump.range), nullStringRef());
                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                    appendOp(self.block, op);
                    return false;
                },
                .Error => return false,
            }
        }

        fn lowerComptimeStatementExpr(self: *FunctionLowerer, comptime_expr: ast.ComptimeExpr, locals: *LocalEnv) anyerror!bool {
            var scoped_locals = try self.cloneLocals(locals);
            const terminated = try @This().lowerComptimeBodyStatements(self, comptime_expr.body, &scoped_locals);
            try @This().writeBackExistingLocalState(locals, &scoped_locals);
            return terminated;
        }

        fn lowerComptimeBodyStatements(self: *FunctionLowerer, body_id: ast.BodyId, locals: *LocalEnv) anyerror!bool {
            const body = self.parent.file.body(body_id).*;
            for (body.statements) |statement_id| {
                if (try @This().lowerComptimeStatement(self, statement_id, locals)) return true;
            }
            return false;
        }

        fn lowerComptimeStatement(self: *FunctionLowerer, statement_id: ast.StmtId, locals: *LocalEnv) anyerror!bool {
            return switch (self.parent.file.statement(statement_id).*) {
                .Block => |block_stmt| blk: {
                    var child_locals = try self.cloneLocals(locals);
                    const terminated = try @This().lowerComptimeBodyStatements(self, block_stmt.body, &child_locals);
                    try @This().writeBackExistingLocalState(locals, &child_locals);
                    break :blk terminated;
                },
                .If => |if_stmt| blk: {
                    const condition = @This().knownComptimeCondition(self, if_stmt.condition, locals) orelse {
                        try self.parent.emitLoweringError(
                            if_stmt.range,
                            "comptime if condition is not statically known during HIR lowering",
                            .{},
                        );
                        break :blk false;
                    };
                    if (condition) break :blk try @This().lowerComptimeBodyStatements(self, if_stmt.then_body, locals);
                    if (if_stmt.else_body) |else_body| break :blk try @This().lowerComptimeBodyStatements(self, else_body, locals);
                    break :blk false;
                },
                .While => |while_stmt| try @This().lowerComptimeWhileStatement(self, while_stmt, locals),
                .For => |for_stmt| blk: {
                    if (try @This().lowerUnrolledFiniteForStmt(self, for_stmt, locals)) |terminated| break :blk terminated;
                    try self.parent.emitLoweringError(
                        for_stmt.range,
                        "comptime for loop bounds are not statically known during HIR lowering",
                        .{},
                    );
                    break :blk false;
                },
                .VariableDecl => |decl| try @This().lowerKnownComptimeVariableDecl(self, decl, locals),
                .Assign => |assign| blk: {
                    if (try @This().lowerKnownComptimeAssignment(self, assign, locals)) break :blk false;
                    try self.parent.emitLoweringError(
                        assign.range,
                        "comptime assignment value is not statically known during HIR lowering",
                        .{},
                    );
                    break :blk false;
                },
                .Expr => |expr_stmt| blk: {
                    switch (self.parent.file.expression(expr_stmt.expr).*) {
                        .TypeValue => break :blk false,
                        .Comptime => |comptime_expr| break :blk try @This().lowerComptimeStatementExpr(self, comptime_expr, locals),
                        else => {},
                    }
                    if (@This().evalKnownExprValue(self, expr_stmt.expr, locals) != null) break :blk false;
                    try self.parent.emitLoweringError(
                        expr_stmt.range,
                        "statement-position comptime expression is not statically known during HIR lowering",
                        .{},
                    );
                    break :blk false;
                },
                .Break => |jump| blk: {
                    if (@This().findTargetUnrolledLoopContext(self, jump.label) != null) {
                        break :blk try self.lowerStmt(statement_id, locals);
                    }
                    try self.parent.emitLoweringError(
                        jump.range,
                        "break inside statement-position comptime block does not target a comptime loop",
                        .{},
                    );
                    break :blk false;
                },
                .Continue => |jump| blk: {
                    if (@This().findTargetUnrolledLoopContext(self, jump.label) != null) {
                        break :blk try self.lowerStmt(statement_id, locals);
                    }
                    try self.parent.emitLoweringError(
                        jump.range,
                        "continue inside statement-position comptime block does not target a comptime loop",
                        .{},
                    );
                    break :blk false;
                },
                .Return => |ret| blk: {
                    try self.parent.emitLoweringError(
                        ret.range,
                        "return inside statement-position comptime block is not supported during HIR lowering",
                        .{},
                    );
                    break :blk false;
                },
                else => |stmt| blk: {
                    try self.parent.emitLoweringError(
                        @This().statementRange(stmt),
                        "statement kind is not supported inside statement-position comptime block during HIR lowering",
                        .{},
                    );
                    break :blk false;
                },
            };
        }

        fn lowerKnownComptimeVariableDecl(self: *FunctionLowerer, decl: ast.VariableDeclStmt, locals: *LocalEnv) anyerror!bool {
            const expr_id = decl.value orelse {
                try self.parent.emitLoweringError(
                    decl.range,
                    "comptime local declaration requires a statically known initializer during HIR lowering",
                    .{},
                );
                return false;
            };
            const known_value = @This().evalKnownExprValue(self, expr_id, locals) orelse {
                try self.parent.emitLoweringError(
                    decl.range,
                    "comptime local declaration initializer is not statically known during HIR lowering",
                    .{},
                );
                return false;
            };
            const target_type = if (decl.type_expr) |type_expr|
                self.parent.lowerTypeExpr(type_expr)
            else switch (known_value) {
                .integer => reprIntegerType(self.parent.context),
                .boolean => boolType(self.parent.context),
            };
            const loc = self.parent.location(decl.range);
            const value = switch (known_value) {
                .integer => |integer| appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, target_type, integer)),
                .boolean => |boolean| appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, target_type, if (boolean) 1 else 0)),
            };
            try locals.bindPattern(self.parent.file, decl.pattern, value);
            switch (known_value) {
                .integer => |integer| {
                    try locals.setPatternKnownInt(self.parent.file, decl.pattern, integer);
                    try locals.setPatternKnownBool(self.parent.file, decl.pattern, null);
                },
                .boolean => |boolean| {
                    try locals.setPatternKnownBool(self.parent.file, decl.pattern, boolean);
                    try locals.setPatternKnownInt(self.parent.file, decl.pattern, null);
                },
            }
            return false;
        }

        fn lowerComptimeWhileStatement(self: *FunctionLowerer, while_stmt: ast.WhileStmt, locals: *LocalEnv) anyerror!bool {
            var unrolled_loop_context = UnrolledLoopContext{
                .parent = self.unrolled_loop_context,
                .label = while_stmt.label,
            };
            const prev_unrolled_loop_context = self.unrolled_loop_context;
            self.unrolled_loop_context = &unrolled_loop_context;
            defer self.unrolled_loop_context = prev_unrolled_loop_context;

            var iterations: u64 = 0;
            while (true) {
                const condition = @This().knownComptimeCondition(self, while_stmt.condition, locals) orelse {
                    try self.parent.emitLoweringError(
                        while_stmt.range,
                        "comptime while condition is not statically known during HIR lowering",
                        .{},
                    );
                    return false;
                };
                if (!condition) return false;
                if (iterations >= runtime_total_unroll_budget) {
                    try self.parent.emitLoweringError(
                        while_stmt.range,
                        "comptime while loop exceeds HIR unroll budget",
                        .{},
                    );
                    return false;
                }
                iterations += 1;

                const body_terminated = try @This().lowerComptimeBodyStatements(self, while_stmt.body, locals);
                switch (unrolled_loop_context.signal) {
                    .none => if (body_terminated) return true,
                    .break_loop => {
                        unrolled_loop_context.signal = .none;
                        return false;
                    },
                    .continue_loop => {
                        unrolled_loop_context.signal = .none;
                        continue;
                    },
                }
            }
        }

        fn lowerKnownComptimeAssignment(self: *FunctionLowerer, assign: ast.AssignStmt, locals: *LocalEnv) anyerror!bool {
            const local_id = locals.resolvePatternTarget(self.parent.file, assign.target) orelse return false;
            const current_value = locals.getValue(local_id) orelse return false;
            const known_value = @This().knownComptimeAssignmentValue(self, assign, local_id, locals) orelse return false;
            const target_type = mlir.oraValueGetType(current_value);
            const loc = self.parent.location(assign.range);
            const value = switch (known_value) {
                .integer => |integer| appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, target_type, integer)),
                .boolean => |boolean| appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, target_type, if (boolean) 1 else 0)),
            };
            try locals.setValue(local_id, value);
            switch (known_value) {
                .integer => |integer| try locals.setKnownInt(local_id, integer),
                .boolean => |boolean| try locals.setKnownBool(local_id, boolean),
            }
            return true;
        }

        fn knownComptimeAssignmentValue(self: *FunctionLowerer, assign: ast.AssignStmt, local_id: LocalId, locals: *const LocalEnv) ?KnownExprValue {
            return switch (assign.op) {
                .assign => @This().evalKnownExprValue(self, assign.value, locals),
                .add_assign => blk: {
                    const lhs = locals.getKnownInt(local_id) orelse break :blk null;
                    const rhs = @This().evalKnownIntExpr(self, assign.value, locals) orelse break :blk null;
                    break :blk .{ .integer = std.math.add(i64, lhs, rhs) catch return null };
                },
                .sub_assign => blk: {
                    const lhs = locals.getKnownInt(local_id) orelse break :blk null;
                    const rhs = @This().evalKnownIntExpr(self, assign.value, locals) orelse break :blk null;
                    break :blk .{ .integer = std.math.sub(i64, lhs, rhs) catch return null };
                },
                else => null,
            };
        }

        fn knownComptimeCondition(self: *FunctionLowerer, expr_id: ast.ExprId, locals: *const LocalEnv) ?bool {
            if (@This().evalKnownBoolExpr(self, expr_id, locals)) |known| return known;
            const value = self.parent.const_eval.values[expr_id.index()] orelse return null;
            return switch (value) {
                .boolean => |boolean| boolean,
                .integer => |integer| blk: {
                    const as_i64 = integer.toInt(i64) catch return null;
                    break :blk as_i64 != 0;
                },
                else => null,
            };
        }

        fn writeBackExistingLocalState(parent: *LocalEnv, child: *const LocalEnv) anyerror!void {
            var it = parent.visible_names.iterator();
            while (it.next()) |entry| {
                const local_id = entry.value_ptr.*;
                if (child.values.get(local_id)) |value| {
                    try parent.values.put(local_id, value);
                }
                if (child.known_ints.get(local_id)) |known_int| {
                    try parent.setKnownInt(local_id, known_int);
                } else if (child.known_bools.get(local_id)) |known_bool| {
                    try parent.setKnownBool(local_id, known_bool);
                } else {
                    try parent.setKnownInt(local_id, null);
                    try parent.setKnownBool(local_id, null);
                }
            }
        }

        fn statementRange(stmt: ast.Stmt) source.TextRange {
            return switch (stmt) {
                .VariableDecl => |node| node.range,
                .Return => |node| node.range,
                .If => |node| node.range,
                .While => |node| node.range,
                .For => |node| node.range,
                .Switch => |node| node.range,
                .Try => |node| node.range,
                .Log => |node| node.range,
                .Lock => |node| node.range,
                .CallHint => |node| node.range,
                .Unlock => |node| node.range,
                .Assert => |node| node.range,
                .Assume => |node| node.range,
                .Havoc => |node| node.range,
                .Break => |node| node.range,
                .Continue => |node| node.range,
                .Assign => |node| node.range,
                .Expr => |node| node.range,
                .Block => |node| node.range,
                .LabeledBlock => |node| node.range,
                .Error => |node| node.range,
            };
        }

        fn mirrorSwitchConditionLocal(switch_context: *const SwitchContext, locals: *LocalEnv, value: mlir.MlirValue) !void {
            const local_id = switch_context.condition_local orelse return;
            if (!locals.hasLocal(local_id)) return;
            try locals.setValue(local_id, value);
        }

        fn currentSwitchRegionCarriedLocals(self: *FunctionLowerer, target: *const SwitchContext) ?[]const LocalId {
            const current = self.switch_context orelse return null;
            if (current == target) return null;
            return current.carried_locals;
        }

        fn findTargetSwitchContext(self: *FunctionLowerer, label: ?[]const u8) ?*const SwitchContext {
            var current = self.switch_context;
            while (current) |switch_context| : (current = switch_context.parent) {
                if (label) |target| {
                    if (switch_context.label) |current_label| {
                        if (std.mem.eql(u8, current_label, target)) return switch_context;
                    }
                } else {
                    return switch_context;
                }
            }
            return null;
        }

        fn findTargetLoopContext(self: *FunctionLowerer, label: ?[]const u8) ?*const LoopContext {
            var current = self.loop_context;
            while (current) |loop_context| : (current = loop_context.parent) {
                if (label) |target| {
                    if (loop_context.label) |current_label| {
                        if (std.mem.eql(u8, current_label, target)) return loop_context;
                    }
                } else {
                    return loop_context;
                }
            }
            return null;
        }

        fn findTargetUnrolledLoopContext(self: *FunctionLowerer, label: ?[]const u8) ?*UnrolledLoopContext {
            var current = self.unrolled_loop_context;
            while (current) |unrolled_loop_context| : (current = unrolled_loop_context.parent) {
                if (label) |target| {
                    if (unrolled_loop_context.label) |current_label| {
                        if (std.mem.eql(u8, current_label, target)) return unrolled_loop_context;
                    }
                } else {
                    return unrolled_loop_context;
                }
            }
            return null;
        }

        fn findTargetBlockContext(self: *FunctionLowerer, label: ?[]const u8) ?*const BlockContext {
            var current = self.block_context;
            while (current) |block_context| : (current = block_context.parent) {
                if (label) |target| {
                    if (block_context.label) |current_label| {
                        if (std.mem.eql(u8, current_label, target)) return block_context;
                    }
                } else {
                    return block_context;
                }
            }
            return null;
        }

        fn findContinuableBlockContext(self: *FunctionLowerer, label: ?[]const u8) ?*const BlockContext {
            return @This().findTargetBlockContext(self, label);
        }

        fn findContinuableSwitchContext(self: *FunctionLowerer, label: ?[]const u8) ?*const SwitchContext {
            var current = self.switch_context;
            while (current) |switch_context| : (current = switch_context.parent) {
                if (switch_context.continue_flag == null or switch_context.value_slot == null) continue;
                if (label) |target| {
                    if (switch_context.label) |current_label| {
                        if (std.mem.eql(u8, current_label, target)) return switch_context;
                    }
                } else {
                    return switch_context;
                }
            }
            return null;
        }

        pub fn bindPatternValue(self: *FunctionLowerer, pattern_id: ast.PatternId, value: mlir.MlirValue, locals: *LocalEnv) anyerror!void {
            switch (self.parent.file.pattern(pattern_id).*) {
                .StructDestructure => |destructure| {
                    for (destructure.fields) |field| {
                        const result_type = self.parent.lowerSemaType(self.parent.typecheck.pattern_types[field.binding.index()].type, field.range);
                        const op = mlir.oraStructFieldExtractOpCreate(
                            self.parent.context,
                            self.parent.location(field.range),
                            value,
                            strRef(field.name),
                            result_type,
                        );
                        if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                        const field_value = appendValueOp(self.block, op);
                        try self.bindPatternValue(field.binding, field_value, locals);
                    }
                },
                else => {
                    const range = patternRange(self.parent.file, pattern_id);
                    const target_type = try @This().lowerPatternType(self, pattern_id) orelse
                        self.parent.lowerSemaType(self.parent.typecheck.pattern_types[pattern_id.index()].type, range);
                    const converted = try @This().convertValueForCheckedFlow(self, value, target_type, self.parent.typecheck.pattern_types[pattern_id.index()].type, range);
                    @This().annotatePatternValue(self, pattern_id, converted);
                    try locals.bindPattern(self.parent.file, pattern_id, converted);
                },
            }
        }

        pub fn convertValueForFlow(
            self: *FunctionLowerer,
            value: mlir.MlirValue,
            target_type: mlir.MlirType,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            return @This().convertValueForFlowWithSignedness(self, value, target_type, null, range);
        }

        pub fn convertValueForFlowWithSignedness(
            self: *FunctionLowerer,
            value: mlir.MlirValue,
            target_type: mlir.MlirType,
            source_is_signed: ?bool,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            const value_type = mlir.oraValueGetType(value);
            if (mlir.oraTypeEqual(value_type, target_type)) return value;

            const loc = self.parent.location(range);
            const value_ref_base = mlir.oraRefinementTypeGetBaseType(value_type);
            const target_ref_base = mlir.oraRefinementTypeGetBaseType(target_type);

            if (!mlir.oraTypeIsNull(value_ref_base) and mlir.oraTypeEqual(value_ref_base, target_type)) {
                const op = mlir.oraRefinementToBaseOpCreate(self.parent.context, loc, value, self.block);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return mlir.oraOperationGetResult(op, 0);
            }

            if (!mlir.oraTypeIsNull(target_ref_base) and mlir.oraTypeEqual(value_type, target_ref_base)) {
                const op = mlir.oraBaseToRefinementOpCreate(self.parent.context, loc, value, target_type, self.block);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return mlir.oraOperationGetResult(op, 0);
            }

            if (!mlir.oraTypeIsNull(value_ref_base) and !mlir.oraTypeIsNull(target_ref_base) and mlir.oraTypeEqual(value_ref_base, target_ref_base)) {
                const base_op = mlir.oraRefinementToBaseOpCreate(self.parent.context, loc, value, self.block);
                if (mlir.oraOperationIsNull(base_op)) return error.MlirOperationCreationFailed;
                const base_value = mlir.oraOperationGetResult(base_op, 0);
                const refine_op = mlir.oraBaseToRefinementOpCreate(self.parent.context, loc, base_value, target_type, self.block);
                if (mlir.oraOperationIsNull(refine_op)) return error.MlirOperationCreationFailed;
                return mlir.oraOperationGetResult(refine_op, 0);
            }

            const value_is_int = mlir.oraTypeIsAInteger(value_type);
            const target_is_int = mlir.oraTypeIsAInteger(target_type);

            if (mlir.oraTypeIsAddressType(value_type) and target_is_int and mlir.oraIntegerTypeGetWidth(target_type) == 160) {
                const op = mlir.oraAddrToI160OpCreate(self.parent.context, loc, value);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, op);
            }

            if (value_is_int and mlir.oraTypeIsAddressType(target_type) and mlir.oraIntegerTypeGetWidth(value_type) == 160) {
                const op = mlir.oraI160ToAddrOpCreate(self.parent.context, loc, value);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, op);
            }

            if (mlir.oraTypeEqual(target_type, boolType(self.parent.context)) and value_is_int) {
                const zero = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_type, 0));
                return appendValueOp(self.block, self.createCompareOp(loc, "ne", value, zero));
            }

            const tuple_to_anon = try @This().convertTupleToAnonymousStruct(self, value, value_type, target_type, range);
            if (tuple_to_anon) |converted| {
                return converted;
            }

            const anon_to_tuple = try @This().convertAnonymousStructToTuple(self, value, value_type, target_type, range);
            if (anon_to_tuple) |converted| {
                return converted;
            }

            const value_is_pointer_backed =
                mlir.oraTypeIsAShaped(value_type) or
                mlir.oraTupleTypeGetNumElements(value_type) != 0 or
                mlir.oraAnonymousStructTypeGetFieldCount(value_type) != 0 or
                mlir.oraTypeIsAAdt(value_type);
            if (target_is_int and mlir.oraIntegerTypeGetWidth(target_type) == 256 and value_is_pointer_backed) {
                // Static memrefs used as pointer tables store aggregate handles in
                // i256 slots. The conversion pipeline materializes the cast as the
                // runtime pointer word after aggregate lowering.
                const op = mlir.oraUnrealizedConversionCastOpCreate(self.parent.context, loc, value, target_type);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, op);
            }

            const target_is_pointer_backed =
                mlir.oraTypeIsAShaped(target_type) or
                mlir.oraTupleTypeGetNumElements(target_type) != 0 or
                mlir.oraAnonymousStructTypeGetFieldCount(target_type) != 0 or
                mlir.oraTypeIsAAdt(target_type);
            if (value_is_int and mlir.oraIntegerTypeGetWidth(value_type) == 256 and target_is_pointer_backed) {
                // The inverse path is needed when pointer-backed aggregate
                // handles are read back out of i256 slots, for example nested
                // slice literals materialized through static pointer tables.
                const op = mlir.oraUnrealizedConversionCastOpCreate(self.parent.context, loc, value, target_type);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, op);
            }

            if (!(value_is_int and target_is_int)) return value;

            const value_width = mlir.oraIntegerTypeGetWidth(value_type);
            const target_width = mlir.oraIntegerTypeGetWidth(target_type);
            if (value_width == target_width) {
                const op = mlir.oraArithBitcastOpCreate(self.parent.context, loc, value, target_type);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, op);
            }

            if (value_width > target_width) {
                const op = mlir.oraArithTruncIOpCreate(self.parent.context, loc, value, target_type);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, op);
            }

            const resolved_source_is_signed = source_is_signed orelse if (mlir.oraTypeIsIntegerType(value_type))
                mlir.oraIntegerTypeIsSigned(value_type)
            else {
                try self.parent.emitLoweringError(
                    range,
                    "cannot determine signedness for integer widening conversion",
                    .{},
                );
                const placeholder = try self.createAggregatePlaceholder("ora.lowering_error", range, &.{}, target_type);
                return appendValueOp(self.block, placeholder);
            };

            const op = if (resolved_source_is_signed)
                mlir.oraArithExtSIOpCreate(self.parent.context, loc, value, target_type)
            else
                mlir.oraArithExtUIOpCreate(self.parent.context, loc, value, target_type);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        // Source conversions need semantic predicates even when an earlier pure
        // wrapper already gave the value the target MLIR type. Check once here,
        // before binding/storing or exposing the successful return to ensures.
        pub fn convertValueForCheckedFlow(
            self: *FunctionLowerer,
            value: mlir.MlirValue,
            target_type: mlir.MlirType,
            target_sema_type: sema.Type,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            const semantic_target = if (target_sema_type == .named)
                self.parent.substitutedType(target_sema_type.named.name) orelse target_sema_type
            else
                target_sema_type;
            if (semantic_target != .refinement and
                mlir.oraTypeIsNull(mlir.oraRefinementTypeGetBaseType(target_type)))
                return @This().convertValueForFlow(self, value, target_type, range);
            if (semantic_target != .refinement or
                !mlir.oraTypeEqual(self.parent.lowerSemaType(semantic_target, range), target_type))
            {
                try self.parent.emitLoweringError(range, "refinement conversion requires an exact semantic target", .{});
                return error.MlirOperationCreationFailed;
            }
            return @This().convertValueForSemaFlow(self, value, semantic_target, range);
        }

        fn refinementValueIdentity(value: mlir.MlirValue) mlir.MlirValue {
            var current = value;
            while (mlir.oraValueIsAOpResult(current)) {
                const op = mlir.oraOpResultGetOwner(current);
                if (mlir.oraOperationGetNumOperands(op) != 1 or mlir.oraOperationGetNumResults(op) != 1) break;
                const name = mlir.oraOperationGetName(op);
                defer @import("mlir_c_api").freeStringRef(name);
                if (name.data == null) break;
                const text = name.data[0..name.length];
                if (!std.mem.eql(u8, text, "ora.base_to_refinement") and
                    !std.mem.eql(u8, text, "ora.refinement_to_base")) break;
                const operand = mlir.oraOperationGetOperand(op, 0);
                const from = mlir.oraValueGetType(operand);
                const to = mlir.oraValueGetType(current);
                const from_base = mlir.oraRefinementTypeGetBaseType(from);
                const to_base = mlir.oraRefinementTypeGetBaseType(to);
                if (!mlir.oraTypeEqual(
                    if (mlir.oraTypeIsNull(from_base)) from else from_base,
                    if (mlir.oraTypeIsNull(to_base)) to else to_base,
                )) break;
                current = operand;
            }
            return current;
        }

        fn sameCheckedRefinement(lhs: RefinementType, rhs: RefinementType) bool {
            if (!std.mem.eql(u8, lhs.name, rhs.name) or lhs.args.len != rhs.args.len) return false;
            // Unresolved bases never gain trust from their MLIR representation.
            switch (lhs.base_type.*) {
                .integer => |integer| {
                    if (rhs.base_type.* != .integer or integer.bits != rhs.base_type.integer.bits or
                        integer.signed != rhs.base_type.integer.signed) return false;
                },
                .address => if (rhs.base_type.* != .address) return false,
                else => return false,
            }
            for (lhs.args, rhs.args) |a, b| switch (a) {
                .Type => if (b != .Type) return false, // Concrete type is base_type above.
                .Integer => |integer| {
                    if (b != .Integer or !std.mem.eql(u8, integer.text, b.Integer.text)) return false;
                },
            };
            return true;
        }

        fn hasCheckedRefinement(self: *FunctionLowerer, value: mlir.MlirValue, refinement: RefinementType) bool {
            const identity = @This().refinementValueIdentity(value);
            var cursor = self.checked_refinements;
            while (cursor) |checked| : (cursor = checked.previous) {
                if (checked.block.ptr != self.block.ptr or !mlir.mlirValueEqual(checked.value, identity) or
                    !@This().sameCheckedRefinement(checked.refinement, refinement)) continue;
                // Only an earlier guard still present in this block can be reused.
                var op = mlir.oraBlockGetFirstOperation(self.block);
                while (!mlir.oraOperationIsNull(op)) : (op = mlir.oraOperationGetNextInBlock(op)) {
                    if (op.ptr == checked.guard.ptr) return true;
                }
            }
            return false;
        }

        pub fn convertValueForSemaFlow(
            self: *FunctionLowerer,
            value: mlir.MlirValue,
            target_sema_type: sema.Type,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            const target_type = self.parent.lowerSemaType(target_sema_type, range);
            const converted = try @This().convertValueForFlow(self, value, target_type, range);
            // Types/wrappers (including refinement-typed storage) prove nothing.
            // Reuse only the exact predicate checked on this value in this block.
            if (target_sema_type.kind() == .refinement and
                !@This().hasCheckedRefinement(self, converted, target_sema_type.refinement))
            {
                try @This().insertRefinementGuard(self, converted, target_sema_type.refinement, range, "aggregate", "refinement_conversion");
            }
            return converted;
        }

        fn convertTupleToAnonymousStruct(
            self: *FunctionLowerer,
            value: mlir.MlirValue,
            value_type: mlir.MlirType,
            target_type: mlir.MlirType,
            range: source.TextRange,
        ) anyerror!?mlir.MlirValue {
            const tuple_count = mlir.oraTupleTypeGetNumElements(value_type);
            const field_count = mlir.oraAnonymousStructTypeGetFieldCount(target_type);
            if (tuple_count == 0 or field_count == 0 or tuple_count != field_count) return null;

            const loc = self.parent.location(range);
            var fields: std.ArrayList(mlir.MlirValue) = .empty;
            defer fields.deinit(self.parent.allocator);

            var index: usize = 0;
            while (index < field_count) : (index += 1) {
                const field_type = mlir.oraAnonymousStructTypeGetFieldType(target_type, index);
                if (mlir.oraTypeIsNull(field_type)) return null;
                const extract = mlir.oraTupleExtractOpCreate(
                    self.parent.context,
                    loc,
                    value,
                    @intCast(index),
                    field_type,
                );
                if (mlir.oraOperationIsNull(extract)) return error.MlirOperationCreationFailed;
                const extracted = appendValueOp(self.block, extract);
                const converted = try @This().convertValueForFlow(self, extracted, field_type, range);
                try fields.append(self.parent.allocator, converted);
            }

            const struct_init = mlir.oraStructInitOpCreate(
                self.parent.context,
                loc,
                if (fields.items.len == 0) null else fields.items.ptr,
                fields.items.len,
                target_type,
            );
            if (mlir.oraOperationIsNull(struct_init)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, struct_init);
        }

        fn convertAnonymousStructToTuple(
            self: *FunctionLowerer,
            value: mlir.MlirValue,
            value_type: mlir.MlirType,
            target_type: mlir.MlirType,
            range: source.TextRange,
        ) anyerror!?mlir.MlirValue {
            const field_count = mlir.oraAnonymousStructTypeGetFieldCount(value_type);
            const tuple_count = mlir.oraTupleTypeGetNumElements(target_type);
            if (field_count == 0 or tuple_count == 0 or field_count != tuple_count) return null;

            const loc = self.parent.location(range);
            var elements: std.ArrayList(mlir.MlirValue) = .empty;
            defer elements.deinit(self.parent.allocator);

            var index: usize = 0;
            while (index < field_count) : (index += 1) {
                const field_name = mlir.oraAnonymousStructTypeGetFieldName(value_type, index);
                const target_element_type = mlir.oraTupleTypeGetElementType(target_type, index);
                if (field_name.data == null or mlir.oraTypeIsNull(target_element_type)) return null;
                const extract = mlir.oraStructFieldExtractOpCreate(
                    self.parent.context,
                    loc,
                    value,
                    field_name,
                    target_element_type,
                );
                if (mlir.oraOperationIsNull(extract)) return error.MlirOperationCreationFailed;
                const extracted = appendValueOp(self.block, extract);
                const converted = try @This().convertValueForFlow(self, extracted, target_element_type, range);
                try elements.append(self.parent.allocator, converted);
            }

            const tuple = mlir.oraTupleCreateOpCreate(
                self.parent.context,
                loc,
                if (elements.items.len == 0) null else elements.items.ptr,
                elements.items.len,
                target_type,
            );
            if (mlir.oraOperationIsNull(tuple)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, tuple);
        }

        pub fn lowerPowerWithOverflow(
            self: *FunctionLowerer,
            lhs: mlir.MlirValue,
            rhs: mlir.MlirValue,
            result_type: mlir.MlirType,
            is_signed: bool,
            range: source.TextRange,
        ) anyerror!struct { value: mlir.MlirValue, overflow: mlir.MlirValue } {
            const loc = self.parent.location(range);
            const value_ty = result_type;
            const one = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, 1));
            const zero = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, 0));
            var result = one;
            var factor = lhs;
            var overflow = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0));

            const bit_width: u32 = if (mlir.oraTypeIsAInteger(value_ty))
                @intCast(mlir.oraIntegerTypeGetWidth(value_ty))
            else
                256;

            var bit_index: u32 = 0;
            while (bit_index < bit_width) : (bit_index += 1) {
                const shift_amount = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, @intCast(bit_index)));
                const shifted = try @This().createArithShiftRightUnsigned(self, rhs, shift_amount, loc);
                const current_bit = appendValueOp(self.block, mlir.oraArithAndIOpCreate(self.parent.context, loc, shifted, one));
                const bit_is_set = appendValueOp(self.block, self.createCompareOp(loc, "ne", current_bit, zero));

                const multiplied = appendValueOp(self.block, mlir.oraArithMulIOpCreate(self.parent.context, loc, result, factor));
                const mul_overflow = try @This().computeMulOverflowFlag(self, multiplied, result, factor, value_ty, is_signed, range);
                const overflow_with_mul = appendValueOp(self.block, mlir.oraArithOrIOpCreate(self.parent.context, loc, overflow, mul_overflow));
                const after_mul = try @This().selectPowerState(self, bit_is_set, multiplied, overflow_with_mul, result, overflow, value_ty, boolType(self.parent.context), loc);
                result = after_mul.value;
                overflow = after_mul.overflow;

                if (bit_index + 1 < bit_width) {
                    const next_shift_amount = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, @intCast(bit_index + 1)));
                    const remaining = try @This().createArithShiftRightUnsigned(self, rhs, next_shift_amount, loc);
                    const has_more_bits = appendValueOp(self.block, self.createCompareOp(loc, "ne", remaining, zero));

                    const squared = appendValueOp(self.block, mlir.oraArithMulIOpCreate(self.parent.context, loc, factor, factor));
                    const sq_overflow = try @This().computeMulOverflowFlag(self, squared, factor, factor, value_ty, is_signed, range);
                    const overflow_with_square = appendValueOp(self.block, mlir.oraArithOrIOpCreate(self.parent.context, loc, overflow, sq_overflow));
                    const after_square = try @This().selectPowerState(self, has_more_bits, squared, overflow_with_square, factor, overflow, value_ty, boolType(self.parent.context), loc);
                    factor = after_square.value;
                    overflow = after_square.overflow;
                }
            }

            const power_op = mlir.oraPowerOpCreate(self.parent.context, loc, lhs, rhs, value_ty);
            if (mlir.oraOperationIsNull(power_op)) return error.MlirOperationCreationFailed;
            mlir.oraOperationSetAttributeByName(
                power_op,
                strRef("ora.integer_signed"),
                mlir.oraBoolAttrCreate(self.parent.context, is_signed),
            );
            mlir.oraOperationSetAttributeByName(
                power_op,
                strRef("ora.integer_checked"),
                mlir.oraBoolAttrCreate(self.parent.context, true),
            );
            const power_value = appendValueOp(self.block, power_op);
            return .{ .value = power_value, .overflow = overflow };
        }

        pub fn lowerCheckedPower(
            self: *FunctionLowerer,
            lhs: mlir.MlirValue,
            rhs: mlir.MlirValue,
            result_type: mlir.MlirType,
            is_signed: bool,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            const power = try @This().lowerPowerWithOverflow(self, lhs, rhs, result_type, is_signed, range);
            try @This().emitOverflowAssert(self, power.overflow, "checked power overflow", range);
            return power.value;
        }

        fn createArithShiftRightUnsigned(self: *FunctionLowerer, lhs: mlir.MlirValue, rhs: mlir.MlirValue, loc: mlir.MlirLocation) anyerror!mlir.MlirValue {
            const op = mlir.oraArithShrUIOpCreate(self.parent.context, loc, lhs, rhs);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        fn selectPowerState(
            self: *FunctionLowerer,
            condition: mlir.MlirValue,
            then_value: mlir.MlirValue,
            then_overflow: mlir.MlirValue,
            else_value: mlir.MlirValue,
            else_overflow: mlir.MlirValue,
            value_ty: mlir.MlirType,
            flag_ty: mlir.MlirType,
            loc: mlir.MlirLocation,
        ) anyerror!struct { value: mlir.MlirValue, overflow: mlir.MlirValue } {
            const result_types = [_]mlir.MlirType{ value_ty, flag_ty };
            const if_op = mlir.oraScfIfOpCreate(self.parent.context, loc, condition, &result_types, result_types.len, true);
            if (mlir.oraOperationIsNull(if_op)) return error.MlirOperationCreationFailed;
            appendOp(self.block, if_op);

            const then_block = mlir.oraScfIfOpGetThenBlock(if_op);
            const else_block = mlir.oraScfIfOpGetElseBlock(if_op);
            if (mlir.oraBlockIsNull(then_block) or mlir.oraBlockIsNull(else_block)) return error.MlirOperationCreationFailed;

            try appendScfYieldValues(self.parent.context, then_block, loc, &[_]mlir.MlirValue{ then_value, then_overflow });
            try appendScfYieldValues(self.parent.context, else_block, loc, &[_]mlir.MlirValue{ else_value, else_overflow });

            return .{
                .value = mlir.oraOperationGetResult(if_op, 0),
                .overflow = mlir.oraOperationGetResult(if_op, 1),
            };
        }

        fn computeMulOverflowFlag(
            self: *FunctionLowerer,
            product: mlir.MlirValue,
            lhs: mlir.MlirValue,
            rhs: mlir.MlirValue,
            value_ty: mlir.MlirType,
            is_signed: bool,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            const loc = self.parent.location(range);
            const zero = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, 0));
            const rhs_non_zero = appendValueOp(self.block, self.createCompareOp(loc, "ne", rhs, zero));

            if (!is_signed) {
                const quot_op = mlir.oraArithDivUIOpCreate(self.parent.context, loc, product, rhs);
                if (mlir.oraOperationIsNull(quot_op)) return error.MlirOperationCreationFailed;
                mlir.oraOperationSetAttributeByName(quot_op, strRef("ora.guard_internal"), mlir.oraStringAttrCreate(self.parent.context, strRef("true")));
                const quotient = appendValueOp(self.block, quot_op);
                const mismatch = appendValueOp(self.block, self.createCompareOp(loc, "ne", quotient, lhs));
                const and_op = mlir.oraArithAndIOpCreate(self.parent.context, loc, mismatch, rhs_non_zero);
                if (mlir.oraOperationIsNull(and_op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, and_op);
            }

            const bit_width: u32 = if (mlir.oraTypeIsAInteger(value_ty))
                @intCast(mlir.oraIntegerTypeGetWidth(value_ty))
            else
                256;
            const one = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, 1));
            const shift_amt = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, @intCast(bit_width - 1)));
            const min_int_op = mlir.oraArithShlIOpCreate(self.parent.context, loc, one, shift_amt);
            if (mlir.oraOperationIsNull(min_int_op)) return error.MlirOperationCreationFailed;
            const min_int = appendValueOp(self.block, min_int_op);
            const neg1 = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, -1));

            const lhs_is_min = appendValueOp(self.block, self.createCompareOp(loc, "eq", lhs, min_int));
            const rhs_is_neg1 = appendValueOp(self.block, self.createCompareOp(loc, "eq", rhs, neg1));
            const special_case = appendValueOp(self.block, mlir.oraArithAndIOpCreate(self.parent.context, loc, lhs_is_min, rhs_is_neg1));

            const quot_op = mlir.oraArithDivSIOpCreate(self.parent.context, loc, product, rhs);
            if (mlir.oraOperationIsNull(quot_op)) return error.MlirOperationCreationFailed;
            mlir.oraOperationSetAttributeByName(quot_op, strRef("ora.guard_internal"), mlir.oraStringAttrCreate(self.parent.context, strRef("true")));
            const quotient = appendValueOp(self.block, quot_op);
            const mismatch = appendValueOp(self.block, self.createCompareOp(loc, "ne", quotient, lhs));
            const general_case = appendValueOp(self.block, mlir.oraArithAndIOpCreate(self.parent.context, loc, mismatch, rhs_non_zero));
            const overflow_op = mlir.oraArithOrIOpCreate(self.parent.context, loc, special_case, general_case);
            if (mlir.oraOperationIsNull(overflow_op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, overflow_op);
        }

        pub fn emitCheckedShiftAmountAssert(
            self: *FunctionLowerer,
            lhs: mlir.MlirValue,
            rhs: mlir.MlirValue,
            range: source.TextRange,
        ) anyerror!void {
            const value_ty = mlir.oraValueGetType(lhs);
            if (!mlir.oraTypeIsAInteger(value_ty) or !mlir.oraTypeEqual(value_ty, mlir.oraValueGetType(rhs))) {
                return error.MlirOperationCreationFailed;
            }

            const loc = self.parent.location(range);
            const bit_width: i64 = @intCast(mlir.oraIntegerTypeGetWidth(value_ty));
            const width = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, bit_width));
            const amount_in_range_op = self.createCompareOp(loc, "ult", rhs, width);
            if (mlir.oraOperationIsNull(amount_in_range_op)) return error.MlirOperationCreationFailed;
            const amount_in_range = appendValueOp(self.block, amount_in_range_op);
            try @This().emitSafetyAssert(self, amount_in_range, "checked shift amount out of range", range);
        }

        pub fn emitCheckedDivRemSafetyAsserts(
            self: *FunctionLowerer,
            is_division: bool,
            is_signed: bool,
            lhs: mlir.MlirValue,
            rhs: mlir.MlirValue,
            range: source.TextRange,
        ) anyerror!void {
            const value_ty = mlir.oraValueGetType(lhs);
            if (!mlir.oraTypeIsAInteger(value_ty) or !mlir.oraTypeEqual(value_ty, mlir.oraValueGetType(rhs))) {
                return error.MlirOperationCreationFailed;
            }

            const loc = self.parent.location(range);
            const zero = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, 0));
            const divisor_non_zero_op = self.createCompareOp(loc, "ne", rhs, zero);
            if (mlir.oraOperationIsNull(divisor_non_zero_op)) return error.MlirOperationCreationFailed;
            const divisor_non_zero = appendValueOp(self.block, divisor_non_zero_op);
            try @This().emitSafetyAssert(
                self,
                divisor_non_zero,
                if (is_division) "checked division by zero" else "checked remainder by zero",
                range,
            );

            // Checked signed division and remainder both reject MIN / -1.
            if (!is_signed) return;

            const bit_width = mlir.oraIntegerTypeGetWidth(value_ty);
            if (bit_width == 0) return error.MlirOperationCreationFailed;
            const one = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, 1));
            const shift = appendValueOp(self.block, createIntegerConstant(
                self.parent.context,
                loc,
                value_ty,
                @intCast(bit_width - 1),
            ));
            const min_op = mlir.oraArithShlIOpCreate(self.parent.context, loc, one, shift);
            if (mlir.oraOperationIsNull(min_op)) return error.MlirOperationCreationFailed;
            mlir.oraOperationSetAttributeByName(
                min_op,
                strRef("ora.integer_signed"),
                mlir.oraBoolAttrCreate(self.parent.context, true),
            );
            const min_int = appendValueOp(self.block, min_op);
            const neg_one = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_ty, -1));
            const lhs_is_min = appendValueOp(self.block, self.createCompareOp(loc, "eq", lhs, min_int));
            const rhs_is_neg_one = appendValueOp(self.block, self.createCompareOp(loc, "eq", rhs, neg_one));
            const special_case_op = mlir.oraArithAndIOpCreate(
                self.parent.context,
                loc,
                lhs_is_min,
                rhs_is_neg_one,
            );
            if (mlir.oraOperationIsNull(special_case_op)) return error.MlirOperationCreationFailed;
            const special_case = appendValueOp(self.block, special_case_op);
            try @This().emitOverflowAssert(self, special_case, if (is_division) "checked division overflow" else "checked remainder overflow", range);
        }

        fn emitSafetyAssert(self: *FunctionLowerer, condition: mlir.MlirValue, message: []const u8, range: source.TextRange) anyerror!void {
            const loc = self.parent.location(range);
            const assert_op = mlir.oraAssertOpCreate(self.parent.context, loc, condition, strRef(message));
            if (mlir.oraOperationIsNull(assert_op)) return error.MlirOperationCreationFailed;
            mlir.oraOperationSetAttributeByName(
                assert_op,
                strRef("ora.verification_context"),
                mlir.oraStringAttrCreate(self.parent.context, strRef("arithmetic_safety")),
            );
            try @This().attachAssertMessageSelector(self, assert_op, message);
            appendOp(self.block, assert_op);
        }

        pub fn emitFixedArrayBoundsAssert(
            self: *FunctionLowerer,
            semantic_base_type: sema.Type,
            base: mlir.MlirValue,
            index: mlir.MlirValue,
            range: source.TextRange,
        ) anyerror!void {
            const array = switch (semantic_base_type) {
                .array => |array| array,
                else => return,
            };
            const lowered_base_type = mlir.oraValueGetType(base);
            if (!mlir.oraTypeIsAMemRef(lowered_base_type) or
                mlir.oraShapedTypeGetRank(lowered_base_type) != 1 or
                !mlir.oraShapedTypeHasStaticShape(lowered_base_type))
            {
                try self.parent.emitLoweringError(
                    range,
                    "fixed-array value must have one statically resolved dimension before bounds-check lowering",
                    .{},
                );
                return error.MlirOperationCreationFailed;
            }
            const lowered_extent = mlir.oraShapedTypeGetDimSize(lowered_base_type, 0);
            if (lowered_extent < 0) {
                try self.parent.emitLoweringError(
                    range,
                    "fixed-array extent must be resolved before bounds-check lowering",
                    .{},
                );
                return error.MlirOperationCreationFailed;
            }
            const extent: u64 = if (array.len) |semantic_extent| blk: {
                if (semantic_extent != @as(u64, @intCast(lowered_extent))) {
                    try self.parent.emitLoweringError(
                        range,
                        "fixed-array semantic extent {d} disagrees with lowered extent {d}",
                        .{ semantic_extent, lowered_extent },
                    );
                    return error.MlirOperationCreationFailed;
                }
                break :blk semantic_extent;
            } else @intCast(lowered_extent);
            const index_type = reprIntegerType(self.parent.context);
            if (!mlir.oraTypeEqual(mlir.oraValueGetType(index), index_type)) {
                try self.parent.emitLoweringError(
                    range,
                    "fixed-array index must use the canonical u256 representation before bounds-check lowering",
                    .{},
                );
                return error.MlirOperationCreationFailed;
            }
            const loc = self.parent.location(range);
            const extent_value = appendValueOp(
                self.block,
                createIntegerConstant(self.parent.context, loc, index_type, @intCast(extent)),
            );
            const in_bounds_op = self.createCompareOp(loc, "ult", index, extent_value);
            if (mlir.oraOperationIsNull(in_bounds_op)) return error.MlirOperationCreationFailed;
            const in_bounds = appendValueOp(self.block, in_bounds_op);
            try @This().emitSafetyAssert(self, in_bounds, "fixed-array index out of bounds", range);
        }

        pub fn emitDynamicIndexBoundsAssert(
            self: *FunctionLowerer,
            semantic_base_type: sema.Type,
            base: mlir.MlirValue,
            index: mlir.MlirValue,
            range: source.TextRange,
        ) anyerror!void {
            const index_type = reprIntegerType(self.parent.context);
            if (!mlir.oraTypeEqual(mlir.oraValueGetType(index), index_type)) {
                try self.parent.emitLoweringError(
                    range,
                    "dynamic index must use the canonical u256 representation before bounds-check lowering",
                    .{},
                );
                return error.MlirOperationCreationFailed;
            }

            const loc = self.parent.location(range);
            const length = switch (semantic_base_type.kind()) {
                .slice => blk: {
                    const lowered_base_type = mlir.oraValueGetType(base);
                    if (!mlir.oraTypeIsAMemRef(lowered_base_type) or mlir.oraShapedTypeGetRank(lowered_base_type) != 1) {
                        try self.parent.emitLoweringError(
                            range,
                            "dynamic slice value must have one resolved dimension before bounds-check lowering",
                            .{},
                        );
                        return error.MlirOperationCreationFailed;
                    }
                    const mlir_index_type = mlir.oraIndexTypeCreate(self.parent.context);
                    const dimension = appendValueOp(
                        self.block,
                        createIntegerConstant(self.parent.context, loc, mlir_index_type, 0),
                    );
                    const dim_op = mlir.oraMemrefDimOpCreate(self.parent.context, loc, base, dimension);
                    if (mlir.oraOperationIsNull(dim_op)) return error.MlirOperationCreationFailed;
                    const dim_value = appendValueOp(self.block, dim_op);
                    const cast_op = mlir.oraArithIndexCastUIOpCreate(
                        self.parent.context,
                        loc,
                        dim_value,
                        index_type,
                    );
                    if (mlir.oraOperationIsNull(cast_op)) return error.MlirOperationCreationFailed;
                    break :blk appendValueOp(self.block, cast_op);
                },
                .bytes, .string => blk: {
                    const length_op = mlir.oraLengthOpCreate(self.parent.context, loc, base, index_type);
                    if (mlir.oraOperationIsNull(length_op)) return error.MlirOperationCreationFailed;
                    break :blk appendValueOp(self.block, length_op);
                },
                // Static arrays are checked immediately before this call by
                // emitFixedArrayBoundsAssert.
                .array => return,
                else => {
                    try self.parent.emitLoweringError(
                        range,
                        "indexed value type has no bounds-check lowering owner",
                        .{},
                    );
                    return error.MlirOperationCreationFailed;
                },
            };
            const in_bounds_op = self.createCompareOp(loc, "ult", index, length);
            if (mlir.oraOperationIsNull(in_bounds_op)) return error.MlirOperationCreationFailed;
            const in_bounds = appendValueOp(self.block, in_bounds_op);
            try @This().emitSafetyAssert(self, in_bounds, "dynamic index out of bounds", range);
        }

        pub fn emitOverflowAssert(self: *FunctionLowerer, overflow_flag: mlir.MlirValue, message: []const u8, range: source.TextRange) anyerror!void {
            const loc = self.parent.location(range);
            const true_val = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 1));
            const not_op = mlir.oraArithXorIOpCreate(self.parent.context, loc, overflow_flag, true_val);
            if (mlir.oraOperationIsNull(not_op)) return error.MlirOperationCreationFailed;
            const no_overflow = appendValueOp(self.block, not_op);
            try @This().emitSafetyAssert(self, no_overflow, message, range);
        }

        pub fn storePattern(self: *FunctionLowerer, pattern_id: ast.PatternId, value: mlir.MlirValue, locals: *LocalEnv) anyerror!void {
            return try @This().storePatternWithCache(self, pattern_id, value, locals, null);
        }

        fn storePatternWithCache(
            self: *FunctionLowerer,
            pattern_id: ast.PatternId,
            value: mlir.MlirValue,
            locals: *LocalEnv,
            cache: ?*PatternValueCache,
        ) anyerror!void {
            switch (self.parent.file.pattern(pattern_id).*) {
                .Name => |name| {
                    if (locals.lookupName(name.name)) |local_id| {
                        const target_type = self.parent.lowerSemaType(self.parent.typecheck.pattern_types[local_id.index()].type, name.range);
                        const converted = try @This().convertValueForCheckedFlow(self, value, target_type, self.parent.typecheck.pattern_types[local_id.index()].type, name.range);
                        @This().annotateLocalValue(self, local_id, converted);
                        try locals.setValue(local_id, converted);
                        return;
                    }
                    if (self.parent.item_index.lookup(name.name)) |item_id| {
                        const item = self.parent.file.item(item_id).*;
                        if (item == .Field) {
                            const field = item.Field;
                            const target_type = self.parent.lowerSemaType(self.parent.typecheck.item_types[item_id.index()], name.range);
                            const converted = try @This().convertValueForCheckedFlow(self, value, target_type, self.parent.typecheck.item_types[item_id.index()], name.range);
                            const loc = self.parent.location(name.range);
                            const op = switch (field.storage_class) {
                                .storage => blk: {
                                    try @This().maybeEmitGuardedStorageWrite(self, field.name, name.range);
                                    break :blk mlir.oraSStoreOpCreate(self.parent.context, loc, converted, strRef(field.name));
                                },
                                .memory => mlir.oraMStoreOpCreate(self.parent.context, loc, converted, strRef(field.name)),
                                .tstore => mlir.oraTStoreOpCreate(self.parent.context, loc, converted, strRef(field.name)),
                                .none => std.mem.zeroes(mlir.MlirOperation),
                            };
                            if (!mlir.oraOperationIsNull(op)) appendOp(self.block, op);
                            return;
                        }
                    }
                    return error.UnknownAssignmentTarget;
                },
                .StructDestructure => |destructure| {
                    for (destructure.fields) |field| {
                        const result_type = self.parent.lowerSemaType(self.parent.typecheck.pattern_types[field.binding.index()].type, field.range);
                        const op = mlir.oraStructFieldExtractOpCreate(
                            self.parent.context,
                            self.parent.location(field.range),
                            value,
                            strRef(field.name),
                            result_type,
                        );
                        if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                        const field_value = appendValueOp(self.block, op);
                        try @This().storePatternWithCache(self, field.binding, field_value, locals, cache);
                    }
                    return;
                },
                .Field => |field| {
                    const base_type = @This().patternType(self, field.base, locals);
                    if (@This().isBitfieldLikeType(self, base_type)) {
                        const updated_bitfield = try @This().createBitfieldFieldUpdate(self, try @This().lowerPatternValueWithCache(self, field.base, locals, cache), base_type, field.name, value, field.range);
                        try @This().storePatternWithCache(self, field.base, updated_bitfield, locals, cache);
                        return;
                    }
                    const base_value = try @This().lowerPatternValueWithCache(self, field.base, locals, cache);
                    const target_type = self.parent.lowerSemaType(@This().patternType(self, pattern_id, locals), field.range);
                    const converted = try @This().convertValueForCheckedFlow(self, value, target_type, @This().patternType(self, pattern_id, locals), field.range);
                    const op = mlir.oraStructFieldUpdateOpCreate(
                        self.parent.context,
                        self.parent.location(field.range),
                        base_value,
                        strRef(field.name),
                        converted,
                    );
                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                    const updated_struct = appendValueOp(self.block, op);
                    try @This().storePatternWithCache(self, field.base, updated_struct, locals, cache);
                    return;
                },
                .Index => |index| {
                    const semantic_base_type = @This().patternType(self, index.base, locals);
                    const cached_index = if (cache) |pattern_cache| pattern_cache.getIndex(pattern_id) else null;
                    const reload_storage_base = cached_index != null and
                        @This().patternIsStorageBacked(self, index.base, locals);
                    if (reload_storage_base) cache.?.clearValues();
                    const base_value = try @This().lowerPatternValueWithCache(self, index.base, locals, cache);
                    const base_type = mlir.oraValueGetType(base_value);
                    const target_type = self.parent.lowerSemaType(@This().patternType(self, pattern_id, locals), index.range);
                    const converted = try @This().convertValueForCheckedFlow(self, value, target_type, @This().patternType(self, pattern_id, locals), index.range);
                    if (mlir.oraTypeIsAMemRef(base_type)) {
                        const key_value = cached_index orelse try self.lowerExprForFlowTarget(index.index, reprIntegerType(self.parent.context), locals);
                        if (@This().guardedStorageRootNameForPattern(self, index.base)) |root_name| {
                            try @This().maybeEmitGuardedIndexedStorageWrite(self, root_name, key_value, index.range);
                        }
                        const index_value = try @This().convertIndexToIndexType(self, key_value, index.range);
                        try @This().emitFixedArrayBoundsAssert(self, semantic_base_type, base_value, key_value, index.range);
                        // Memory-backed compound targets may reuse the read-side check:
                        // their local sequence value is unreachable by a callee. A
                        // storage-backed target reloads its descriptor above and checks
                        // the current length again immediately before the store.
                        if (cached_index == null or reload_storage_base) {
                            try @This().emitDynamicIndexBoundsAssert(self, semantic_base_type, base_value, key_value, index.range);
                        }
                        const op = mlir.oraMemrefStoreOpCreate(
                            self.parent.context,
                            self.parent.location(index.range),
                            converted,
                            base_value,
                            &[_]mlir.MlirValue{index_value},
                            1,
                        );
                        if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                        appendOp(self.block, op);
                        return;
                    }
                    const map_value_type = mlir.oraMapTypeGetValueType(base_type);
                    if (map_value_type.ptr != null) {
                        const map_key_type = mlir.oraMapTypeGetKeyType(base_type);
                        const key_value = cached_index orelse if (!mlir.oraTypeIsNull(map_key_type))
                            try self.lowerExprForFlowTarget(index.index, map_key_type, locals)
                        else
                            try self.lowerExpr(index.index, locals);
                        if (@This().guardedStorageRootNameForPattern(self, index.base)) |root_name| {
                            try @This().maybeEmitGuardedIndexedStorageWrite(self, root_name, key_value, index.range);
                        }
                        try @This().appendMapStore(self, index.range, base_value, key_value, converted);
                        return;
                    }
                },
                else => {},
            }
        }

        fn appendMapStore(
            self: *FunctionLowerer,
            range: source.TextRange,
            map_value: mlir.MlirValue,
            key_value: mlir.MlirValue,
            value: mlir.MlirValue,
        ) anyerror!void {
            const map_type = mlir.oraValueGetType(map_value);
            const key_type = mlir.oraMapTypeGetKeyType(map_type);
            const value_type = mlir.oraMapTypeGetValueType(map_type);
            const converted_key = if (!mlir.oraTypeIsNull(key_type))
                try @This().convertValueForFlow(self, key_value, key_type, range)
            else
                key_value;
            const converted_value = if (!mlir.oraTypeIsNull(value_type))
                try @This().convertValueForFlow(self, value, value_type, range)
            else
                value;
            const op = mlir.oraMapStoreOpCreate(self.parent.context, self.parent.location(range), map_value, converted_key, converted_value);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            appendOp(self.block, op);
        }

        fn maybeEmitGuardedStorageWrite(self: *FunctionLowerer, field_name: []const u8, range: source.TextRange) anyerror!void {
            const guarded_roots = self.parent.guarded_storage_roots orelse return;
            if (!guarded_roots.contains(field_name)) return;

            const loc = self.parent.location(range);
            const zero = appendValueOp(
                self.block,
                createIntegerConstant(self.parent.context, loc, reprIntegerType(self.parent.context), 0),
            );
            const guard = mlir.oraTStoreGuardOpCreateWithResource(self.parent.context, loc, zero, strRef(field_name));
            if (mlir.oraOperationIsNull(guard)) return error.MlirOperationCreationFailed;
            appendOp(self.block, guard);
        }

        fn maybeEmitGuardedIndexedStorageWrite(
            self: *FunctionLowerer,
            field_name: []const u8,
            resource: mlir.MlirValue,
            range: source.TextRange,
        ) anyerror!void {
            const guarded_roots = self.parent.guarded_storage_roots orelse return;
            if (!guarded_roots.contains(field_name)) return;

            const loc = self.parent.location(range);
            const key = try std.fmt.allocPrint(self.parent.allocator, "{s}[]", .{field_name});
            defer self.parent.allocator.free(key);

            const guard = mlir.oraTStoreGuardOpCreateWithResource(self.parent.context, loc, resource, strRef(key));
            if (mlir.oraOperationIsNull(guard)) return error.MlirOperationCreationFailed;
            appendOp(self.block, guard);
        }

        fn guardedStorageRootNameForPattern(self: *FunctionLowerer, pattern_id: ast.PatternId) ?[]const u8 {
            return switch (self.parent.file.pattern(pattern_id).*) {
                .Name => |name| name.name,
                .Field => null,
                .Index => |index| @This().guardedStorageRootNameForPattern(self, index.base),
                .StructDestructure, .Error => null,
            };
        }

        fn patternIsStorageBacked(self: *FunctionLowerer, pattern_id: ast.PatternId, locals: *LocalEnv) bool {
            return switch (self.parent.file.pattern(pattern_id).*) {
                .Name => |name| blk: {
                    if (locals.lookupName(name.name) != null) break :blk false;
                    const item_id = self.parent.item_index.lookup(name.name) orelse break :blk false;
                    break :blk switch (self.parent.file.item(item_id).*) {
                        .Field => |field| field.storage_class == .storage,
                        else => false,
                    };
                },
                .Field => |field| @This().patternIsStorageBacked(self, field.base, locals),
                .Index => |index| @This().patternIsStorageBacked(self, index.base, locals),
                .StructDestructure, .Error => false,
            };
        }

        pub fn createBitfieldFieldExtract(
            self: *FunctionLowerer,
            base_value: mlir.MlirValue,
            base_type: sema.Type,
            field_name: []const u8,
            result_type: mlir.MlirType,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            const resolved = (try @This().bitfieldField(self, base_type, field_name)) orelse return error.UnknownAssignmentTarget;
            const loc = self.parent.location(range);
            const word_type = mlir.oraValueGetType(base_value);
            const offset = resolved.offset;
            const width = resolved.width;

            var shifted = base_value;
            if (offset != 0) {
                const offset_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, word_type, @intCast(offset)));
                const shr_op = mlir.oraArithShrUIOpCreate(self.parent.context, loc, base_value, offset_value);
                if (mlir.oraOperationIsNull(shr_op)) return error.MlirOperationCreationFailed;
                shifted = appendValueOp(self.block, shr_op);
            }

            var raw = shifted;
            if (width < 256) {
                const mask = try @This().createWideIntegerConstant(self, word_type, @This().bitfieldMask(width), false, range);
                const and_op = mlir.oraArithAndIOpCreate(self.parent.context, loc, shifted, mask);
                if (mlir.oraOperationIsNull(and_op)) return error.MlirOperationCreationFailed;
                raw = appendValueOp(self.block, and_op);
            }

            const is_signed = resolved.sign == 's';
            var value_word = raw;
            if (is_signed and width < 256) {
                const shift_amount: i64 = @intCast(256 - width);
                const shift_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, word_type, shift_amount));
                const shl_op = mlir.oraArithShlIOpCreate(self.parent.context, loc, raw, shift_value);
                if (mlir.oraOperationIsNull(shl_op)) return error.MlirOperationCreationFailed;
                const shl_result = appendValueOp(self.block, shl_op);
                const sar_op = mlir.oraArithShrSIOpCreate(self.parent.context, loc, shl_result, shift_value);
                if (mlir.oraOperationIsNull(sar_op)) return error.MlirOperationCreationFailed;
                value_word = appendValueOp(self.block, sar_op);
            }

            return try @This().convertBitfieldWordToResult(self, value_word, result_type, is_signed, range);
        }

        pub fn createBitfieldFieldUpdate(
            self: *FunctionLowerer,
            base_value: mlir.MlirValue,
            base_type: sema.Type,
            field_name: []const u8,
            new_value: mlir.MlirValue,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            const resolved = (try @This().bitfieldField(self, base_type, field_name)) orelse return error.UnknownAssignmentTarget;
            const loc = self.parent.location(range);
            const word_type = mlir.oraValueGetType(base_value);
            const offset = resolved.offset;
            const width = resolved.width;
            const field_type = self.parent.lowerResolvedBitfieldFieldType(resolved, range);
            const is_signed = resolved.sign == 's';

            var field_value = try @This().convertValueForFlow(self, new_value, field_type, range);
            field_value = try @This().convertBitfieldValueToWord(self, field_value, word_type, is_signed, range);

            const field_mask = @This().bitfieldMask(width);
            const mask_value = try @This().createWideIntegerConstant(self, word_type, field_mask, false, range);
            const masked_field_op = mlir.oraArithAndIOpCreate(self.parent.context, loc, field_value, mask_value);
            if (mlir.oraOperationIsNull(masked_field_op)) return error.MlirOperationCreationFailed;
            var prepared_field = appendValueOp(self.block, masked_field_op);

            if (offset != 0) {
                const offset_value = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, word_type, @intCast(offset)));
                const shl_op = mlir.oraArithShlIOpCreate(self.parent.context, loc, prepared_field, offset_value);
                if (mlir.oraOperationIsNull(shl_op)) return error.MlirOperationCreationFailed;
                prepared_field = appendValueOp(self.block, shl_op);
            }

            const clear_mask = ~(@as(u256, field_mask) << @intCast(offset));
            const clear_value = try @This().createWideIntegerConstant(self, word_type, clear_mask, false, range);
            const cleared_op = mlir.oraArithAndIOpCreate(self.parent.context, loc, base_value, clear_value);
            if (mlir.oraOperationIsNull(cleared_op)) return error.MlirOperationCreationFailed;
            const cleared = appendValueOp(self.block, cleared_op);

            const or_op = mlir.oraArithOrIOpCreate(self.parent.context, loc, cleared, prepared_field);
            if (mlir.oraOperationIsNull(or_op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, or_op);
        }

        fn convertBitfieldValueToWord(
            self: *FunctionLowerer,
            value: mlir.MlirValue,
            word_type: mlir.MlirType,
            is_signed: bool,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            const value_type = mlir.oraValueGetType(value);
            if (mlir.oraTypeEqual(value_type, word_type)) return value;

            const loc = self.parent.location(range);
            if (mlir.oraTypeEqual(value_type, boolType(self.parent.context))) {
                const ext_op = mlir.oraArithExtUIOpCreate(self.parent.context, loc, value, word_type);
                if (mlir.oraOperationIsNull(ext_op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, ext_op);
            }
            if (!mlir.oraTypeIsAInteger(value_type)) return value;

            const value_width = mlir.oraIntegerTypeGetWidth(value_type);
            const word_width = mlir.oraIntegerTypeGetWidth(word_type);
            if (value_width == word_width) {
                const op = mlir.oraArithBitcastOpCreate(self.parent.context, loc, value, word_type);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, op);
            }
            if (value_width < word_width) {
                const op = if (is_signed)
                    mlir.oraArithExtSIOpCreate(self.parent.context, loc, value, word_type)
                else
                    mlir.oraArithExtUIOpCreate(self.parent.context, loc, value, word_type);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, op);
            }
            const op = mlir.oraArithTruncIOpCreate(self.parent.context, loc, value, word_type);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        fn createWideIntegerConstant(
            self: *FunctionLowerer,
            target_type: mlir.MlirType,
            value: u256,
            negative: bool,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            const attr = if (!negative and value <= std.math.maxInt(i64))
                mlir.oraIntegerAttrCreateI64FromType(target_type, @intCast(value))
            else blk: {
                var buf: [80]u8 = undefined;
                const text = if (negative)
                    std.fmt.bufPrint(&buf, "-{}", .{value}) catch return error.MlirOperationCreationFailed
                else
                    std.fmt.bufPrint(&buf, "{}", .{value}) catch return error.MlirOperationCreationFailed;
                break :blk mlir.oraIntegerAttrGetFromString(target_type, strRef(text));
            };
            const op = mlir.oraArithConstantOpCreate(self.parent.context, self.parent.location(range), target_type, attr);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        fn convertBitfieldWordToResult(
            self: *FunctionLowerer,
            value: mlir.MlirValue,
            result_type: mlir.MlirType,
            is_signed: bool,
            range: source.TextRange,
        ) anyerror!mlir.MlirValue {
            const value_type = mlir.oraValueGetType(value);
            if (mlir.oraTypeEqual(value_type, result_type)) return value;

            const loc = self.parent.location(range);
            if (mlir.oraTypeEqual(result_type, boolType(self.parent.context))) {
                const zero = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, value_type, 0));
                return appendValueOp(self.block, self.createCompareOp(loc, "ne", value, zero));
            }
            if (!mlir.oraTypeIsAInteger(result_type)) return value;

            const value_width = mlir.oraIntegerTypeGetWidth(value_type);
            const result_width = mlir.oraIntegerTypeGetWidth(result_type);
            if (value_width == result_width) {
                const op = mlir.oraArithBitcastOpCreate(self.parent.context, loc, value, result_type);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, op);
            }
            if (value_width > result_width) {
                const op = mlir.oraArithTruncIOpCreate(self.parent.context, loc, value, result_type);
                if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                return appendValueOp(self.block, op);
            }
            const op = if (is_signed)
                mlir.oraArithExtSIOpCreate(self.parent.context, loc, value, result_type)
            else
                mlir.oraArithExtUIOpCreate(self.parent.context, loc, value, result_type);
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        fn bitfieldField(self: *FunctionLowerer, base_type: sema.Type, field_name: []const u8) anyerror!?Lowerer.ResolvedBitfieldField {
            if (base_type.kind() != .bitfield) return null;
            return try self.parent.resolveBitfieldField(base_type.name() orelse return null, field_name);
        }

        fn bitfieldMask(width: u32) u256 {
            if (width >= 256) return std.math.maxInt(u256);
            if (width == 0) return 0;
            return (@as(u256, 1) << @intCast(width)) - 1;
        }

        fn lowerPatternValue(self: *FunctionLowerer, pattern_id: ast.PatternId, locals: *LocalEnv) anyerror!mlir.MlirValue {
            return try @This().lowerPatternValueWithCache(self, pattern_id, locals, null);
        }

        fn lowerPatternValueWithCache(
            self: *FunctionLowerer,
            pattern_id: ast.PatternId,
            locals: *LocalEnv,
            cache: ?*PatternValueCache,
        ) anyerror!mlir.MlirValue {
            if (cache) |pattern_cache| {
                if (pattern_cache.get(pattern_id)) |value| return value;
            }

            const value = switch (self.parent.file.pattern(pattern_id).*) {
                .Name => |name| blk: {
                    if (locals.lookupName(name.name)) |local_id| {
                        if (locals.getValue(local_id)) |value| break :blk value;
                    }
                    if (self.parent.item_index.lookup(name.name)) |item_id| {
                        const item = self.parent.file.item(item_id).*;
                        if (item == .Field) {
                            const field = item.Field;
                            const result_type = self.parent.lowerSemaType(self.parent.typecheck.item_types[item_id.index()], name.range);
                            const op = switch (field.storage_class) {
                                .storage => mlir.oraSLoadOpCreate(self.parent.context, self.parent.location(name.range), strRef(field.name), result_type),
                                .memory => mlir.oraMLoadOpCreate(self.parent.context, self.parent.location(name.range), strRef(field.name), result_type),
                                .tstore => mlir.oraTLoadOpCreate(self.parent.context, self.parent.location(name.range), strRef(field.name), result_type),
                                .none => std.mem.zeroes(mlir.MlirOperation),
                            };
                            if (!mlir.oraOperationIsNull(op)) break :blk appendValueOp(self.block, op);
                        }
                    }
                    return error.UnknownAssignmentTarget;
                },
                .Index => |index| blk: {
                    const semantic_base_type = @This().patternType(self, index.base, locals);
                    const base_value = try @This().lowerPatternValueWithCache(self, index.base, locals, cache);
                    if (mlir.oraTypeIsAMemRef(mlir.oraValueGetType(base_value))) {
                        const key_value = if (cache) |pattern_cache|
                            pattern_cache.getIndex(pattern_id) orelse
                                try self.lowerExprForFlowTarget(index.index, reprIntegerType(self.parent.context), locals)
                        else
                            try self.lowerExprForFlowTarget(index.index, reprIntegerType(self.parent.context), locals);
                        const index_value = try @This().convertIndexToIndexType(self, key_value, index.range);
                        try @This().emitFixedArrayBoundsAssert(self, semantic_base_type, base_value, key_value, index.range);
                        try @This().emitDynamicIndexBoundsAssert(self, semantic_base_type, base_value, key_value, index.range);
                        if (cache) |pattern_cache| {
                            try pattern_cache.putIndex(self.parent.allocator, pattern_id, key_value);
                        }
                        const result_type = self.parent.lowerSemaType(@This().patternType(self, pattern_id, locals), index.range);
                        const op = mlir.oraMemrefLoadOpCreate(
                            self.parent.context,
                            self.parent.location(index.range),
                            base_value,
                            &[_]mlir.MlirValue{index_value},
                            1,
                            result_type,
                        );
                        if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                        break :blk appendValueOp(self.block, op);
                    }
                    const result_type = blk2: {
                        const map_value_type = mlir.oraMapTypeGetValueType(mlir.oraValueGetType(base_value));
                        if (map_value_type.ptr != null) break :blk2 map_value_type;
                        break :blk2 self.parent.lowerSemaType(self.parent.typecheck.pattern_types[pattern_id.index()].type, index.range);
                    };
                    const map_key_type = mlir.oraMapTypeGetKeyType(mlir.oraValueGetType(base_value));
                    const key_value = if (cache) |pattern_cache|
                        pattern_cache.getIndex(pattern_id) orelse if (!mlir.oraTypeIsNull(map_key_type))
                            try self.lowerExprForFlowTarget(index.index, map_key_type, locals)
                        else
                            try self.lowerExpr(index.index, locals)
                    else if (!mlir.oraTypeIsNull(map_key_type))
                        try self.lowerExprForFlowTarget(index.index, map_key_type, locals)
                    else
                        try self.lowerExpr(index.index, locals);
                    if (cache) |pattern_cache| {
                        try pattern_cache.putIndex(self.parent.allocator, pattern_id, key_value);
                    }
                    const converted_key = if (!mlir.oraTypeIsNull(map_key_type))
                        try @This().convertValueForFlow(self, key_value, map_key_type, index.range)
                    else
                        key_value;
                    const op = mlir.oraMapGetOpCreate(self.parent.context, self.parent.location(index.range), base_value, converted_key, result_type);
                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                    break :blk appendValueOp(self.block, op);
                },
                .Field => |field| blk: {
                    const base_type = @This().patternType(self, field.base, locals);
                    if (@This().isBitfieldLikeType(self, base_type)) {
                        const result_type = self.parent.lowerSemaType(@This().patternType(self, pattern_id, locals), field.range);
                        break :blk try @This().createBitfieldFieldExtract(self, try @This().lowerPatternValueWithCache(self, field.base, locals, cache), base_type, field.name, result_type, field.range);
                    }
                    const base_value = try @This().lowerPatternValueWithCache(self, field.base, locals, cache);
                    const result_type = self.parent.lowerSemaType(@This().patternType(self, pattern_id, locals), field.range);
                    const op = mlir.oraStructFieldExtractOpCreate(
                        self.parent.context,
                        self.parent.location(field.range),
                        base_value,
                        strRef(field.name),
                        result_type,
                    );
                    if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
                    break :blk appendValueOp(self.block, op);
                },
                else => return error.UnknownAssignmentTarget,
            };
            if (cache) |pattern_cache| {
                try pattern_cache.put(self.parent.allocator, pattern_id, value);
            }
            return value;
        }

        fn patternType(self: *FunctionLowerer, pattern_id: ast.PatternId, locals: *LocalEnv) sema.Type {
            return switch (self.parent.file.pattern(pattern_id).*) {
                .Name => |name| blk: {
                    if (locals.lookupName(name.name)) |local_id| {
                        break :blk self.parent.typecheck.pattern_types[local_id.index()].type;
                    }
                    if (self.parent.item_index.lookup(name.name)) |item_id| {
                        break :blk self.parent.typecheck.item_types[item_id.index()];
                    }
                    break :blk self.parent.typecheck.pattern_types[pattern_id.index()].type;
                },
                .Field => |field| blk: {
                    const base_type = @This().patternType(self, field.base, locals);
                    if (@This().isBitfieldLikeType(self, base_type)) {
                        const type_name = base_type.name() orelse break :blk self.parent.typecheck.pattern_types[pattern_id.index()].type;
                        const resolved = (self.parent.resolveBitfieldField(type_name, field.name) catch null) orelse
                            break :blk self.parent.typecheck.pattern_types[pattern_id.index()].type;
                        break :blk resolved.field_type orelse
                            (type_descriptors.descriptorFromTypeExpr(self.parent.allocator, self.parent.file, self.parent.item_index, resolved.field.type_expr) catch
                                self.parent.typecheck.pattern_types[pattern_id.index()].type);
                    }
                    if (base_type.kind() == .anonymous_struct) {
                        if (base_type.anonymous_struct.fieldByName(field.name)) |struct_field| break :blk struct_field.ty;
                    }
                    if (base_type.kind() == .struct_) {
                        if (self.parent.typecheck.instantiatedStructByName(base_type.struct_.name)) |instantiated| {
                            if (instantiated.fieldByName(field.name)) |struct_field| break :blk struct_field.ty;
                        }
                    }
                    const type_name = base_type.name() orelse break :blk self.parent.typecheck.pattern_types[pattern_id.index()].type;
                    const item_id = self.parent.item_index.lookup(type_name) orelse break :blk self.parent.typecheck.pattern_types[pattern_id.index()].type;
                    break :blk switch (self.parent.file.item(item_id).*) {
                        .Struct => |struct_item| blk2: {
                            _ = struct_item;
                            const struct_field = self.parent.item_index.lookupStructField(self.parent.file, item_id, field.name) orelse break :blk2 self.parent.typecheck.pattern_types[pattern_id.index()].type;
                            break :blk2 type_descriptors.descriptorFromTypeExpr(self.parent.allocator, self.parent.file, self.parent.item_index, struct_field.type_expr) catch self.parent.typecheck.pattern_types[pattern_id.index()].type;
                        },
                        .ErrorDecl => |error_decl| blk2: {
                            for (error_decl.parameters) |parameter| {
                                const pattern = self.parent.file.pattern(parameter.pattern).*;
                                switch (pattern) {
                                    .Name => |name| if (std.mem.eql(u8, name.name, field.name)) {
                                        break :blk2 type_descriptors.descriptorFromTypeExpr(self.parent.allocator, self.parent.file, self.parent.item_index, parameter.type_expr) catch self.parent.typecheck.pattern_types[pattern_id.index()].type;
                                    },
                                    else => {},
                                }
                            }
                            break :blk2 self.parent.typecheck.pattern_types[pattern_id.index()].type;
                        },
                        else => self.parent.typecheck.pattern_types[pattern_id.index()].type,
                    };
                },
                .Index => |index| blk: {
                    const base_type = @This().patternType(self, index.base, locals);
                    break :blk switch (base_type.kind()) {
                        .array => base_type.array.element_type.*,
                        .slice => base_type.slice.element_type.*,
                        .map => if (base_type.map.value_type) |value_type|
                            value_type.*
                        else
                            self.parent.typecheck.pattern_types[pattern_id.index()].type,
                        else => self.parent.typecheck.pattern_types[pattern_id.index()].type,
                    };
                },
                else => self.parent.typecheck.pattern_types[pattern_id.index()].type,
            };
        }

        fn isBitfieldLikeType(self: *FunctionLowerer, ty: sema.Type) bool {
            if (ty.kind() == .bitfield) return true;
            const name = ty.name() orelse return false;
            if (self.parent.typecheck.instantiatedBitfieldByName(name) != null) return true;
            const item_id = self.parent.item_index.lookup(name) orelse return false;
            return self.parent.file.item(item_id).* == .Bitfield;
        }

        pub fn appendUnsupportedControlPlaceholder(self: *FunctionLowerer, op_name: []const u8, range: source.TextRange) anyerror!void {
            const op = try self.parent.createPlaceholderOp(
                op_name,
                self.parent.location(range),
                &.{namedBoolAttr(self.parent.context, "ora.unsupported", true)},
            );
            appendOp(self.block, op);
        }

        fn lowerLockLikeStmt(
            self: *FunctionLowerer,
            range: source.TextRange,
            path_expr: ast.ExprId,
            locals: *LocalEnv,
            is_lock: bool,
        ) anyerror!void {
            const loc = self.parent.location(range);
            const owned_key = buildRuntimeLockKey(self.parent.allocator, self.parent.file, self.parent.resolution, path_expr);
            const key = owned_key orelse {
                const op = try self.parent.createPlaceholderOp(
                    if (is_lock) "ora.lock_placeholder" else "ora.unlock_placeholder",
                    loc,
                    &.{namedBoolAttr(self.parent.context, "ora.unsupported", true)},
                );
                appendOp(self.block, op);
                return;
            };
            defer self.parent.allocator.free(key);
            const resource = if (lockResourceExpr(self.parent.file, path_expr)) |resource_expr|
                try self.lowerExpr(resource_expr, locals)
            else
                appendValueOp(
                    self.block,
                    createIntegerConstant(self.parent.context, loc, reprIntegerType(self.parent.context), 0),
                );
            const op = if (is_lock)
                mlir.oraLockOpCreateWithKey(self.parent.context, loc, resource, strRef(key))
            else
                mlir.oraUnlockOpCreateWithKey(self.parent.context, loc, resource, strRef(key));
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            appendOp(self.block, op);
        }

        fn lowerForStmt(self: *FunctionLowerer, statement_id: ast.StmtId, for_stmt: ast.ForStmt, locals: *LocalEnv) anyerror!bool {
            if (try @This().lowerUnrolledFiniteForStmt(self, for_stmt, locals)) |terminated| {
                return terminated;
            }

            const loc = self.parent.location(for_stmt.range);
            const is_range_iterable = for_stmt.range_end != null;
            if (is_range_iterable and !try @This().ensureForRangeItemSignednessResolved(self, for_stmt)) {
                try self.appendUnsupportedControlPlaceholder("ora.for_placeholder", for_stmt.range);
                return false;
            }
            const iterable = try self.lowerExpr(for_stmt.iterable, locals);
            const iterable_type = mlir.oraValueGetType(iterable);
            const has_return = bodyMayReturn(self.parent.file, for_stmt.body);

            if (!is_range_iterable and
                (!mlir.oraTypeIsAMemRef(iterable_type) or
                    mlir.oraShapedTypeGetRank(iterable_type) != 1))
            {
                try self.appendUnsupportedControlPlaceholder("ora.for_placeholder", for_stmt.range);
                return false;
            }
            const created_deferred_return = has_return and self.deferred_return_flag == null;
            if (created_deferred_return) {
                try self.ensureDeferredReturnSlots(for_stmt.range);
            }

            const has_loop_control = bodyContainsLoopControl(self.parent.file, for_stmt.body);
            const break_flag = if (has_loop_control) blk: {
                const break_flag_alloc = mlir.oraMemrefAllocaOpCreate(
                    self.parent.context,
                    loc,
                    support.memRefType(self.parent.context, boolType(self.parent.context)),
                );
                if (mlir.oraOperationIsNull(break_flag_alloc)) return error.MlirOperationCreationFailed;
                const flag = appendValueOp(self.block, break_flag_alloc);

                const break_flag_zero = appendValueOp(
                    self.block,
                    createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0),
                );
                const clear_break = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, break_flag_zero, flag, null, 0);
                if (mlir.oraOperationIsNull(clear_break)) return error.MlirOperationCreationFailed;
                appendOp(self.block, clear_break);
                break :blk flag;
            } else std.mem.zeroes(mlir.MlirValue);
            const continue_flag = if (has_loop_control) blk: {
                const continue_flag_alloc = mlir.oraMemrefAllocaOpCreate(
                    self.parent.context,
                    loc,
                    support.memRefType(self.parent.context, boolType(self.parent.context)),
                );
                if (mlir.oraOperationIsNull(continue_flag_alloc)) return error.MlirOperationCreationFailed;
                const flag = appendValueOp(self.block, continue_flag_alloc);

                const continue_flag_zero = appendValueOp(
                    self.block,
                    createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0),
                );
                const clear_continue = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, continue_flag_zero, flag, null, 0);
                if (mlir.oraOperationIsNull(clear_continue)) return error.MlirOperationCreationFailed;
                appendOp(self.block, clear_continue);
                break :blk flag;
            } else std.mem.zeroes(mlir.MlirValue);

            var carried_locals: LocalIdList = .empty;
            var carried_seen = LocalIdSet.init(self.parent.allocator);
            const carried_supported = try collectLoopCarriedLocals(self.parent.allocator, self.parent.file, for_stmt.body, locals, &carried_locals, &carried_seen);
            if (!carried_supported) {
                try self.appendUnsupportedControlPlaceholder("ora.for_placeholder", for_stmt.range);
                return false;
            }
            carried_locals = try self.filterCarriedLocals(locals, carried_locals.items);

            var init_operands: std.ArrayList(mlir.MlirValue) = .empty;
            for (carried_locals.items) |local_id| {
                const value = try self.materializeCarriedLocalValue(locals, local_id);
                try init_operands.append(self.parent.allocator, value);
            }

            const index_type = mlir.oraIndexTypeCreate(self.parent.context);
            const lower_bound = if (is_range_iterable)
                try @This().convertIndexToIndexType(self, iterable, for_stmt.range)
            else
                appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, index_type, 0));
            const upper_bound = if (is_range_iterable) blk: {
                const range_end = try self.lowerExpr(for_stmt.range_end.?, locals);
                const end_index = try @This().convertIndexToIndexType(self, range_end, for_stmt.range);
                if (!for_stmt.range_inclusive) break :blk end_index;
                const one = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, index_type, 1));
                const add_op = mlir.oraArithAddIOpCreate(self.parent.context, loc, end_index, one);
                if (mlir.oraOperationIsNull(add_op)) {
                    try self.appendUnsupportedControlPlaceholder("ora.for_placeholder", for_stmt.range);
                    return false;
                }
                break :blk appendValueOp(self.block, add_op);
            } else if (mlir.oraShapedTypeHasStaticShape(iterable_type)) blk: {
                const dim_size = mlir.oraShapedTypeGetDimSize(iterable_type, 0);
                break :blk appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, index_type, @intCast(dim_size)));
            } else blk: {
                const dim_index = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, index_type, 0));
                const dim_op = mlir.oraMemrefDimOpCreate(self.parent.context, loc, iterable, dim_index);
                if (mlir.oraOperationIsNull(dim_op)) {
                    try self.appendUnsupportedControlPlaceholder("ora.for_placeholder", for_stmt.range);
                    return false;
                }
                break :blk appendValueOp(self.block, dim_op);
            };
            const step = appendValueOp(self.block, createIntegerConstant(self.parent.context, loc, index_type, 1));

            // Ora source `for` induction and index bindings are u256.  SCF
            // lowers the carrier to MLIR `index`, so retain the source-owned
            // semantic identity explicitly for formal projection.
            const induction_type_id = type_builtin.lookupBuiltinById(.u256).comptime_type_id;

            const for_op = mlir.oraScfForOpCreate(
                self.parent.context,
                loc,
                lower_bound,
                upper_bound,
                step,
                if (init_operands.items.len == 0) null else init_operands.items.ptr,
                init_operands.items.len,
                true,
            );
            if (mlir.oraOperationIsNull(for_op)) return error.MlirOperationCreationFailed;
            mlir.oraOperationSetAttributeByName(
                for_op,
                strRef("ora.induction_compiler_type_id"),
                mlir.oraIntegerAttrCreateI64FromType(
                    reprIntegerType(self.parent.context),
                    @intCast(induction_type_id),
                ),
            );
            appendOp(self.block, for_op);

            const body_block = mlir.oraScfForOpGetBodyBlock(for_op);
            if (mlir.oraBlockIsNull(body_block)) return error.MlirOperationCreationFailed;
            clearKnownTerminator(body_block);

            if (has_loop_control) {
                const continue_flag_zero = appendValueOp(
                    body_block,
                    createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0),
                );
                const clear_continue = mlir.oraMemrefStoreOpCreate(self.parent.context, loc, continue_flag_zero, continue_flag, null, 0);
                if (mlir.oraOperationIsNull(clear_continue)) return error.MlirOperationCreationFailed;
                appendOp(body_block, clear_continue);
            }

            const induction_var = mlir.oraBlockGetArgument(body_block, 0);
            const current_value_op = mlir.oraArithIndexCastUIOpCreate(
                self.parent.context,
                loc,
                induction_var,
                reprIntegerType(self.parent.context),
            );
            if (mlir.oraOperationIsNull(current_value_op)) return error.MlirOperationCreationFailed;
            appendOp(body_block, current_value_op);
            const current_value = mlir.oraOperationGetResult(current_value_op, 0);

            const item_value = if (is_range_iterable) current_value else blk: {
                const item_type = self.parent.lowerSemaType(self.parent.typecheck.pattern_types[for_stmt.item_pattern.index()].type, for_stmt.range);
                // Array iteration uses scf.for's [0, static extent) induction value, so this load is in bounds by construction.
                const item_load = mlir.oraMemrefLoadOpCreate(
                    self.parent.context,
                    loc,
                    iterable,
                    &[_]mlir.MlirValue{induction_var},
                    1,
                    item_type,
                );
                if (mlir.oraOperationIsNull(item_load)) {
                    try self.appendUnsupportedControlPlaceholder("ora.for_placeholder", for_stmt.range);
                    return false;
                }
                appendOp(body_block, item_load);
                break :blk mlir.oraOperationGetResult(item_load, 0);
            };
            const index_value = if (is_range_iterable) blk: {
                const start_value_op = mlir.oraArithIndexCastUIOpCreate(
                    self.parent.context,
                    loc,
                    lower_bound,
                    reprIntegerType(self.parent.context),
                );
                if (mlir.oraOperationIsNull(start_value_op)) return error.MlirOperationCreationFailed;
                appendOp(body_block, start_value_op);
                const start_value = mlir.oraOperationGetResult(start_value_op, 0);
                const sub_op = mlir.oraArithSubIOpCreate(self.parent.context, loc, current_value, start_value);
                if (mlir.oraOperationIsNull(sub_op)) return error.MlirOperationCreationFailed;
                break :blk appendValueOp(body_block, sub_op);
            } else current_value;

            var body_lowerer = self.*;
            body_lowerer.block = body_block;
            var control_manifest: std.ArrayList(LoopControlManifestEntry) = .empty;
            var loop_context = LoopContext{
                .parent = self.loop_context,
                .label = for_stmt.label,
                .source_statement_id = @intCast(statement_id.index()),
                .break_flag = break_flag,
                .continue_flag = continue_flag,
                .induction_value = current_value,
                .carried_locals = carried_locals.items,
                .control_manifest = &control_manifest,
            };
            if (has_loop_control or has_return) {
                body_lowerer.loop_context = &loop_context;
            }
            var body_locals = try self.cloneLocals(locals);
            for (carried_locals.items, 0..) |local_id, index| {
                try body_locals.setValue(local_id, mlir.oraBlockGetArgument(body_block, index + 1));
            }
            try body_lowerer.bindPatternValue(for_stmt.item_pattern, item_value, &body_locals);
            if (for_stmt.index_pattern) |index_pattern| {
                try body_lowerer.bindPatternValue(index_pattern, index_value, &body_locals);
            }

            const has_execution_guard = has_loop_control or has_return;
            if (has_execution_guard) {
                var loop_condition = if (has_loop_control) guard_blk: {
                    const break_flag_value = appendValueOp(body_block, load_blk: {
                        const load = mlir.oraMemrefLoadOpCreate(self.parent.context, loc, break_flag, null, 0, boolType(self.parent.context));
                        if (mlir.oraOperationIsNull(load)) return error.MlirOperationCreationFailed;
                        break :load_blk load;
                    });
                    const break_flag_clear = appendValueOp(
                        body_block,
                        createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0),
                    );
                    const loop_enabled = body_lowerer.createCompareOp(loc, "eq", break_flag_value, break_flag_clear);
                    if (mlir.oraOperationIsNull(loop_enabled)) return error.MlirOperationCreationFailed;
                    break :guard_blk appendValueOp(body_block, loop_enabled);
                } else appendValueOp(
                    body_block,
                    createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 1),
                );

                if (has_return) {
                    const return_flag_value = appendValueOp(body_block, blk: {
                        const load = mlir.oraMemrefLoadOpCreate(self.parent.context, loc, self.deferred_return_flag.?, null, 0, boolType(self.parent.context));
                        if (mlir.oraOperationIsNull(load)) return error.MlirOperationCreationFailed;
                        break :blk load;
                    });
                    const return_flag_clear = appendValueOp(
                        body_block,
                        createIntegerConstant(self.parent.context, loc, boolType(self.parent.context), 0),
                    );
                    const return_enabled = body_lowerer.createCompareOp(loc, "eq", return_flag_value, return_flag_clear);
                    if (mlir.oraOperationIsNull(return_enabled)) return error.MlirOperationCreationFailed;
                    loop_condition = appendValueOp(
                        body_block,
                        mlir.oraArithAndIOpCreate(self.parent.context, loc, loop_condition, appendValueOp(body_block, return_enabled)),
                    );
                }

                const result_types = if (carried_locals.items.len == 0)
                    null
                else
                    (try self.buildCarriedResultTypes(locals, carried_locals.items)) orelse {
                        try self.appendUnsupportedControlPlaceholder("ora.for_placeholder", for_stmt.range);
                        return false;
                    };

                const if_op = mlir.oraScfIfOpCreate(
                    self.parent.context,
                    loc,
                    loop_condition,
                    if (result_types) |types| types.items.ptr else null,
                    if (result_types) |types| types.items.len else 0,
                    true,
                );
                if (mlir.oraOperationIsNull(if_op)) return error.MlirOperationCreationFailed;
                if (has_execution_guard) {
                    mlir.oraOperationSetAttributeByName(
                        if_op,
                        strRef("ora.loop_control_runtime_guard"),
                        namedBoolAttr(self.parent.context, "ora.loop_control_runtime_guard", true).attribute,
                    );
                }
                appendOp(body_block, if_op);

                const then_block = mlir.oraScfIfOpGetThenBlock(if_op);
                const else_block = mlir.oraScfIfOpGetElseBlock(if_op);
                if (mlir.oraBlockIsNull(then_block) or mlir.oraBlockIsNull(else_block)) {
                    return error.MlirOperationCreationFailed;
                }

                var then_lowerer = body_lowerer;
                then_lowerer.block = then_block;
                then_lowerer.current_scf_carried_locals = carried_locals.items;
                if (has_return) {
                    then_lowerer.deferred_return_kind = .scf_yield;
                    then_lowerer.deferred_return_carried_locals = carried_locals.items;
                }
                var then_locals = try self.cloneLocals(&body_locals);
                try @This().lowerStatementInvariants(&then_lowerer, statement_id, &then_locals);
                _ = try then_lowerer.lowerBody(for_stmt.body, &then_locals);
                if (!support.blockEndsWithTerminator(then_block)) {
                    try then_lowerer.appendScfYieldFromLocals(then_block, for_stmt.range, &then_locals, carried_locals.items);
                }

                var else_locals = try self.cloneLocals(&body_locals);
                if (!support.blockEndsWithTerminator(else_block)) {
                    try body_lowerer.appendScfYieldFromLocals(else_block, for_stmt.range, &else_locals, carried_locals.items);
                }

                if (carried_locals.items.len > 0) {
                    try FunctionLowerer.writeBackCarriedLocals(&body_locals, carried_locals.items, if_op);
                    @This().annotateCarriedLocalResults(self, carried_locals.items, if_op);
                }
            } else {
                try @This().lowerStatementInvariants(&body_lowerer, statement_id, &body_locals);
                _ = try body_lowerer.lowerBody(for_stmt.body, &body_locals);
            }
            if (!support.blockEndsWithTerminator(body_block)) {
                try body_lowerer.appendScfYieldFromLocals(body_block, for_stmt.range, &body_locals, carried_locals.items);
            }
            try @This().attachLoopControlManifest(self, for_op, control_manifest.items);
            try FunctionLowerer.writeBackCarriedLocals(locals, carried_locals.items, for_op);
            @This().annotateCarriedLocalResults(self, carried_locals.items, for_op);
            if (has_return and self.deferred_return_flag != null) {
                try self.appendDeferredReturnCheck(for_stmt.range, locals);
            }
            return false;
        }

        fn ensureForRangeItemSignednessResolved(self: *FunctionLowerer, for_stmt: ast.ForStmt) anyerror!bool {
            const item_type = self.parent.typecheck.pattern_types[for_stmt.item_pattern.index()].type;
            const signedness = support.resolvedIntegerSignedness(item_type) catch |err| switch (err) {
                error.MlirOperationCreationFailed => null,
                else => return err,
            };
            if (signedness != null) return true;
            switch (support.unwrapRefinementSemaType(item_type)) {
                .comptime_integer => {},
                else => return true,
            }

            const item_range = source.rangeOf(self.parent.file.pattern(for_stmt.item_pattern).*);
            try self.parent.emitLoweringError(
                item_range,
                "cannot determine signedness for for-range item; range bounds must resolve to a concrete integer type",
                .{},
            );
            return false;
        }

        fn lowerUnrolledFiniteForStmt(self: *FunctionLowerer, for_stmt: ast.ForStmt, locals: *LocalEnv) anyerror!?bool {
            if (for_stmt.invariants.len != 0) return null;
            // The unrolled-loop signal is compile-time control, so only
            // structurally guardable break/continue sites may enter this path.
            // The branch lowerer separately requires every such guard to have
            // a known value for the current synthetic iteration.
            if (bodyContainsLoopControl(self.parent.file, for_stmt.body) and
                !@This().bodyLoopControlHasStaticGuardShape(self.parent.file, for_stmt.body, for_stmt.label)) return null;

            const finite_range = @This().finiteForRange(self, for_stmt, locals) orelse return null;
            if (finite_range.trip_count > runtime_loop_unroll_limit) return null;
            if (finite_range.trip_count == 0) return false;
            if (self.unroll_multiplier > runtime_total_unroll_budget / finite_range.trip_count) return null;

            if (bodyContainsLoopControl(self.parent.file, for_stmt.body)) {
                var simulated_locals = try locals.clone();
                try simulated_locals.bindPatternWithoutValue(self.parent.file, for_stmt.item_pattern);
                if (for_stmt.index_pattern) |index_pattern| {
                    try simulated_locals.bindPatternWithoutValue(self.parent.file, index_pattern);
                }

                var simulated_iteration: u64 = 0;
                var simulated_current = finite_range.start;
                while (simulated_iteration < finite_range.trip_count) : (simulated_iteration += 1) {
                    try simulated_locals.setPatternKnownInt(self.parent.file, for_stmt.item_pattern, simulated_current);
                    if (for_stmt.index_pattern) |index_pattern| {
                        try simulated_locals.setPatternKnownInt(self.parent.file, index_pattern, @intCast(simulated_iteration));
                    }
                    const signal = try FunctionLowerer.simulateUnrolledBody(
                        self,
                        for_stmt.body,
                        &simulated_locals,
                        for_stmt.label,
                    ) orelse return null;
                    switch (signal) {
                        .none, .continue_loop => {},
                        .break_loop => break,
                    }
                    simulated_current += 1;
                }
            }

            var unrolled_loop_context = UnrolledLoopContext{
                .parent = self.unrolled_loop_context,
                .label = for_stmt.label,
            };
            const prev_unrolled_loop_context = self.unrolled_loop_context;
            self.unrolled_loop_context = &unrolled_loop_context;
            defer self.unrolled_loop_context = prev_unrolled_loop_context;
            const prev_unroll_multiplier = self.unroll_multiplier;
            self.unroll_multiplier *= finite_range.trip_count;
            defer self.unroll_multiplier = prev_unroll_multiplier;

            var iteration: u64 = 0;
            var current = finite_range.start;
            while (iteration < finite_range.trip_count) : (iteration += 1) {
                self.parent.pushSyntheticFrame(@intCast(iteration), @intCast(finite_range.trip_count));
                defer self.parent.popSyntheticFrame();

                const loc = self.parent.location(for_stmt.range);
                const item_value = appendValueOp(
                    self.block,
                    createIntegerConstant(self.parent.context, loc, reprIntegerType(self.parent.context), current),
                );
                try self.bindPatternValue(for_stmt.item_pattern, item_value, locals);
                try locals.setPatternKnownInt(self.parent.file, for_stmt.item_pattern, current);
                if (for_stmt.index_pattern) |index_pattern| {
                    const index_value = appendValueOp(
                        self.block,
                        createIntegerConstant(self.parent.context, loc, reprIntegerType(self.parent.context), @intCast(iteration)),
                    );
                    try self.bindPatternValue(index_pattern, index_value, locals);
                    try locals.setPatternKnownInt(self.parent.file, index_pattern, @intCast(iteration));
                }

                const body_terminated = try self.lowerBody(for_stmt.body, locals);
                switch (unrolled_loop_context.signal) {
                    .none => if (body_terminated) return true,
                    .continue_loop => {
                        unrolled_loop_context.signal = .none;
                        current += 1;
                        continue;
                    },
                    .break_loop => {
                        unrolled_loop_context.signal = .none;
                        break;
                    },
                }
                current += 1;
            }

            return false;
        }

        fn bodyLoopControlHasStaticGuardShape(
            file: *const ast.AstFile,
            body_id: ast.BodyId,
            loop_label: ?[]const u8,
        ) bool {
            const body = file.body(body_id).*;
            for (body.statements) |statement_id| {
                if (!@This().statementLoopControlHasStaticGuardShape(file, statement_id, loop_label)) return false;
            }
            return true;
        }

        fn statementLoopControlHasStaticGuardShape(
            file: *const ast.AstFile,
            statement_id: ast.StmtId,
            loop_label: ?[]const u8,
        ) bool {
            return switch (file.statement(statement_id).*) {
                .Break, .Continue => |jump| if (jump.label) |target|
                    loop_label != null and std.mem.eql(u8, target, loop_label.?)
                else
                    true,
                .If => |if_stmt| @This().bodyLoopControlHasStaticGuardShape(file, if_stmt.then_body, loop_label) and
                    (if_stmt.else_body == null or @This().bodyLoopControlHasStaticGuardShape(file, if_stmt.else_body.?, loop_label)),
                .Block => |block_stmt| @This().bodyLoopControlHasStaticGuardShape(file, block_stmt.body, loop_label),
                .LabeledBlock => |block_stmt| @This().bodyLoopControlHasStaticGuardShape(file, block_stmt.body, loop_label),
                else => !analysis.stmtContainsLoopControl(file, statement_id),
            };
        }

        const FiniteForRange = struct {
            start: i64,
            trip_count: u64,
        };

        fn finiteForRange(self: *FunctionLowerer, for_stmt: ast.ForStmt, locals: *const LocalEnv) ?FiniteForRange {
            if (for_stmt.range_end) |range_end| {
                const start = @This().evalKnownIntExpr(self, for_stmt.iterable, locals) orelse
                    @This().constEvalI64(self, for_stmt.iterable) orelse
                    return null;
                const finish = @This().evalKnownIntExpr(self, range_end, locals) orelse
                    @This().constEvalI64(self, range_end) orelse
                    return null;
                if (for_stmt.range_inclusive) {
                    if (start > finish) return .{ .start = start, .trip_count = 0 };
                    return .{ .start = start, .trip_count = @intCast(finish - start + 1) };
                }
                if (start >= finish) return .{ .start = start, .trip_count = 0 };
                return .{ .start = start, .trip_count = @intCast(finish - start) };
            }

            const trip_count = if (@This().evalKnownIntExpr(self, for_stmt.iterable, locals)) |known_trip_count|
                std.math.cast(u64, known_trip_count) orelse return null
            else
                @This().constEvalU64(self, for_stmt.iterable) orelse return null;
            return .{ .start = 0, .trip_count = trip_count };
        }

        fn constEvalI64(self: *FunctionLowerer, expr_id: ast.ExprId) ?i64 {
            const value = self.parent.const_eval.values[expr_id.index()] orelse return null;
            return switch (value) {
                .integer => |integer| integer.toInt(i64) catch null,
                else => null,
            };
        }

        fn constEvalU64(self: *FunctionLowerer, expr_id: ast.ExprId) ?u64 {
            const value = self.parent.const_eval.values[expr_id.index()] orelse return null;
            return switch (value) {
                .integer => |integer| integer.toInt(u64) catch null,
                else => null,
            };
        }

        pub const KnownExprValue = union(enum) {
            integer: i64,
            boolean: bool,
        };

        pub fn evalKnownIntExpr(self: *FunctionLowerer, expr_id: ast.ExprId, locals: *const LocalEnv) ?i64 {
            return switch (@This().evalKnownExprValue(self, expr_id, locals) orelse return null) {
                .integer => |integer| integer,
                else => null,
            };
        }

        pub fn evalKnownBoolExpr(self: *FunctionLowerer, expr_id: ast.ExprId, locals: *const LocalEnv) ?bool {
            return switch (@This().evalKnownExprValue(self, expr_id, locals) orelse return null) {
                .boolean => |boolean| boolean,
                else => null,
            };
        }

        pub fn evalKnownExprValue(self: *FunctionLowerer, expr_id: ast.ExprId, locals: *const LocalEnv) ?KnownExprValue {
            return switch (self.parent.file.expression(expr_id).*) {
                .IntegerLiteral => |literal| .{ .integer = parseI64Literal(literal.text) orelse return null },
                .BoolLiteral => |literal| .{ .boolean = literal.value },
                .Group => |group| @This().evalKnownExprValue(self, group.expr, locals),
                .Name => |name| blk: {
                    const local_id = locals.lookupName(name.name) orelse break :blk null;
                    if (locals.getKnownInt(local_id)) |integer| {
                        break :blk .{ .integer = integer };
                    }
                    if (locals.getKnownBool(local_id)) |boolean| {
                        break :blk .{ .boolean = boolean };
                    }
                    break :blk null;
                },
                .Unary => |unary| blk: {
                    const operand = @This().evalKnownExprValue(self, unary.operand, locals) orelse break :blk null;
                    switch (unary.op) {
                        .neg => switch (operand) {
                            .integer => |integer| break :blk .{ .integer = std.math.negate(integer) catch return null },
                            else => break :blk null,
                        },
                        .not_ => switch (operand) {
                            .boolean => |boolean| break :blk .{ .boolean = !boolean },
                            .integer => |integer| break :blk .{ .boolean = integer == 0 },
                        },
                        else => break :blk null,
                    }
                },
                .Binary => |binary| blk: {
                    const lhs = @This().evalKnownExprValue(self, binary.lhs, locals) orelse break :blk null;
                    const rhs = @This().evalKnownExprValue(self, binary.rhs, locals) orelse break :blk null;
                    switch (binary.op) {
                        .add => switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| break :blk .{ .integer = std.math.add(i64, lhs_int, rhs_int) catch return null },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        .sub => switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| break :blk .{ .integer = std.math.sub(i64, lhs_int, rhs_int) catch return null },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        .mul => switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| break :blk .{ .integer = std.math.mul(i64, lhs_int, rhs_int) catch return null },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        .div => switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| {
                                    if (rhs_int == 0) break :blk null;
                                    break :blk .{ .integer = @divTrunc(lhs_int, rhs_int) };
                                },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        .mod => switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| {
                                    if (rhs_int == 0) break :blk null;
                                    break :blk .{ .integer = @mod(lhs_int, rhs_int) };
                                },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        .eq => break :blk switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| .{ .boolean = lhs_int == rhs_int },
                                else => return null,
                            },
                            .boolean => |lhs_bool| switch (rhs) {
                                .boolean => |rhs_bool| .{ .boolean = lhs_bool == rhs_bool },
                                else => return null,
                            },
                        },
                        .ne => break :blk switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| .{ .boolean = lhs_int != rhs_int },
                                else => return null,
                            },
                            .boolean => |lhs_bool| switch (rhs) {
                                .boolean => |rhs_bool| .{ .boolean = lhs_bool != rhs_bool },
                                else => return null,
                            },
                        },
                        .lt => switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| break :blk .{ .boolean = lhs_int < rhs_int },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        .le => switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| break :blk .{ .boolean = lhs_int <= rhs_int },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        .gt => switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| break :blk .{ .boolean = lhs_int > rhs_int },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        .ge => switch (lhs) {
                            .integer => |lhs_int| switch (rhs) {
                                .integer => |rhs_int| break :blk .{ .boolean = lhs_int >= rhs_int },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        .and_and => switch (lhs) {
                            .boolean => |lhs_bool| switch (rhs) {
                                .boolean => |rhs_bool| break :blk .{ .boolean = lhs_bool and rhs_bool },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        .or_or => switch (lhs) {
                            .boolean => |lhs_bool| switch (rhs) {
                                .boolean => |rhs_bool| break :blk .{ .boolean = lhs_bool or rhs_bool },
                                else => break :blk null,
                            },
                            else => break :blk null,
                        },
                        else => break :blk null,
                    }
                },
                else => null,
            };
        }

        fn convertIndexToIndexType(self: *FunctionLowerer, index: mlir.MlirValue, range: source.TextRange) anyerror!mlir.MlirValue {
            const index_type = mlir.oraIndexTypeCreate(self.parent.context);
            if (mlir.oraTypeEqual(mlir.oraValueGetType(index), index_type)) {
                return index;
            }

            const op = mlir.oraArithIndexCastUIOpCreate(
                self.parent.context,
                self.parent.location(range),
                index,
                index_type,
            );
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            return appendValueOp(self.block, op);
        }

        fn lockResourceExpr(file: *const ast.AstFile, expr_id: ast.ExprId) ?ast.ExprId {
            return switch (file.expression(expr_id).*) {
                .Group => |group| lockResourceExpr(file, group.expr),
                .Index => |index| blk: {
                    const base_expr = switch (file.expression(index.base).*) {
                        .Group => |group| group.expr,
                        else => index.base,
                    };
                    break :blk switch (file.expression(base_expr).*) {
                        .Name => index.index,
                        else => expr_id,
                    };
                },
                else => null,
            };
        }

        fn buildRuntimeLockKey(
            allocator: std.mem.Allocator,
            file: *const ast.AstFile,
            resolution: *const sema.NameResolutionResult,
            expr_id: ast.ExprId,
        ) ?[]const u8 {
            return switch (file.expression(expr_id).*) {
                .Group => |group| buildRuntimeLockKey(allocator, file, resolution, group.expr),
                .Name => |name| if (isStorageFieldName(file, resolution, expr_id))
                    std.fmt.allocPrint(allocator, "{s}", .{name.name}) catch null
                else
                    null,
                .Index => |index| blk: {
                    const base_expr = switch (file.expression(index.base).*) {
                        .Group => |group| group.expr,
                        else => index.base,
                    };
                    switch (file.expression(base_expr).*) {
                        .Name => |name| if (isStorageFieldName(file, resolution, base_expr))
                            break :blk std.fmt.allocPrint(allocator, "{s}[]", .{name.name}) catch null
                        else
                            break :blk null,
                        else => break :blk null,
                    }
                },
                else => null,
            };
        }

        fn isStorageFieldName(file: *const ast.AstFile, resolution: *const sema.NameResolutionResult, expr_id: ast.ExprId) bool {
            const binding = resolution.expr_bindings[expr_id.index()] orelse return false;
            return switch (binding) {
                .item => |item_id| switch (file.item(item_id).*) {
                    .Field => |field| field.storage_class == .storage,
                    else => false,
                },
                else => false,
            };
        }

        pub fn buildCarriedResultTypes(
            self: *FunctionLowerer,
            locals: *const LocalEnv,
            carried_locals: []const LocalId,
        ) anyerror!?std.ArrayList(mlir.MlirType) {
            _ = locals;
            var result_types: std.ArrayList(mlir.MlirType) = .empty;
            for (carried_locals) |local_id| {
                const result_type = try @This().lowerPatternType(self, local_id) orelse return null;
                try result_types.append(self.parent.allocator, result_type);
            }
            return result_types;
        }

        pub fn filterCarriedLocals(
            self: *FunctionLowerer,
            locals: *const LocalEnv,
            carried_locals: []const LocalId,
        ) anyerror!LocalIdList {
            var filtered: LocalIdList = .empty;
            for (carried_locals) |local_id| {
                if (!locals.hasLocal(local_id)) continue;
                if (self.parent.typecheck.pattern_types[local_id.index()].type.kind() == .unknown) continue;
                try filtered.append(self.parent.allocator, local_id);
            }
            return filtered;
        }

        pub fn materializeCarriedLocalValue(
            self: *FunctionLowerer,
            locals: *const LocalEnv,
            local_id: LocalId,
        ) anyerror!mlir.MlirValue {
            if (locals.getValue(local_id)) |value| return value;

            const result_type = try @This().lowerPatternType(self, local_id) orelse return error.MlirOperationCreationFailed;
            try self.parent.emitLoweringError(
                patternRange(self.parent.file, local_id),
                "loop-carried local has no materialized value",
                .{},
            );
            const range = patternRange(self.parent.file, local_id);
            const op = try self.createAggregatePlaceholder(
                "ora.loop_carried_local",
                range,
                &.{},
                result_type,
            );
            return appendValueOp(self.block, op);
        }

        fn appendLoopControlMarker(
            self: *FunctionLowerer,
            statement_id: ast.StmtId,
            range: source.TextRange,
            locals: *const LocalEnv,
            loop_context: *const LoopContext,
            kind: LoopControlKind,
        ) anyerror!void {
            var state: std.ArrayList(mlir.MlirValue) = .empty;
            if (loop_context.induction_value.ptr != null) {
                try state.append(self.parent.allocator, loop_context.induction_value);
            }
            for (loop_context.carried_locals) |local_id| {
                try state.append(
                    self.parent.allocator,
                    try self.materializeCarriedLocalValue(locals, local_id),
                );
            }

            const op = mlir.oraLoopControlOpCreate(
                self.parent.context,
                self.parent.location(range),
                strRef(switch (kind) {
                    .break_loop => "break",
                    .continue_loop => "continue",
                    .function_return => "function_return",
                    .error_return => "error_return",
                }),
                loop_context.source_statement_id,
                @intCast(statement_id.index()),
                if (state.items.len == 0) null else state.items.ptr,
                state.items.len,
            );
            if (mlir.oraOperationIsNull(op)) return error.MlirOperationCreationFailed;
            appendOp(self.block, op);
            try loop_context.control_manifest.append(self.parent.allocator, .{
                .source_statement_id = @intCast(statement_id.index()),
                .kind = kind,
            });
        }

        pub fn attachLoopControlManifest(
            self: *FunctionLowerer,
            loop_op: mlir.MlirOperation,
            entries: []const LoopControlManifestEntry,
        ) !void {
            const attrs = try self.parent.allocator.alloc(mlir.MlirAttribute, entries.len);
            for (entries, attrs) |entry, *attr| {
                const value = try std.fmt.allocPrint(
                    self.parent.allocator,
                    "{s}:{d}",
                    .{
                        switch (entry.kind) {
                            .break_loop => "break",
                            .continue_loop => "continue",
                            .function_return => "function_return",
                            .error_return => "error_return",
                        },
                        entry.source_statement_id,
                    },
                );
                attr.* = mlir.oraStringAttrCreate(self.parent.context, strRef(value));
            }
            mlir.oraOperationSetAttributeByName(
                loop_op,
                strRef("ora.loop_control_manifest"),
                mlir.oraArrayAttrCreate(
                    self.parent.context,
                    @intCast(attrs.len),
                    if (attrs.len == 0) null else attrs.ptr,
                ),
            );
        }

        fn lowerPatternType(self: *FunctionLowerer, pattern_id: ast.PatternId) anyerror!?mlir.MlirType {
            const sema_type = self.parent.typecheck.pattern_types[pattern_id.index()].type;
            if (sema_type.kind() == .unknown) return null;
            // A resolved refinement descriptor retains bounds that an alias name
            // alone cannot carry through the declared MLIR type-expression path.
            if (sema_type.kind() == .refinement)
                return self.parent.lowerSemaType(sema_type, patternRange(self.parent.file, pattern_id));
            if (sema_type.kind() != .anonymous_struct) {
                if (@This().declaredTypeExprForPattern(self, pattern_id)) |type_expr| {
                    return self.parent.lowerTypeExpr(type_expr);
                }
            }
            return self.parent.lowerSemaType(sema_type, patternRange(self.parent.file, pattern_id));
        }

        fn declaredTypeExprForPattern(self: *FunctionLowerer, pattern_id: ast.PatternId) ?ast.TypeExprId {
            if (self.function) |function| {
                for (function.parameters) |parameter| {
                    if (parameter.pattern == pattern_id) return parameter.type_expr;
                }
            }
            for (self.parent.file.bodies) |body| {
                for (body.statements) |statement_id| {
                    switch (self.parent.file.statement(statement_id).*) {
                        .VariableDecl => |decl| {
                            if (decl.pattern == pattern_id) return decl.type_expr;
                        },
                        else => {},
                    }
                }
            }
            return null;
        }

        pub fn appendOraYieldFromLocals(
            self: *FunctionLowerer,
            block: mlir.MlirBlock,
            range: source.TextRange,
            locals: *const LocalEnv,
            carried_locals: []const LocalId,
        ) anyerror!void {
            if (carried_locals.len == 0) {
                try appendEmptyYield(self.parent.context, block, self.parent.location(range));
                return;
            }

            var yielded_values: std.ArrayList(mlir.MlirValue) = .empty;
            for (carried_locals) |local_id| {
                const value = try self.materializeCarriedLocalValue(locals, local_id);
                try yielded_values.append(self.parent.allocator, value);
            }
            try appendOraYieldValues(self.parent.context, block, self.parent.location(range), yielded_values.items);
        }

        pub fn appendScfYieldFromLocals(
            self: *FunctionLowerer,
            block: mlir.MlirBlock,
            range: source.TextRange,
            locals: *const LocalEnv,
            carried_locals: []const LocalId,
        ) anyerror!void {
            if (carried_locals.len == 0) {
                try appendEmptyScfYield(self.parent.context, block, self.parent.location(range));
                return;
            }

            var yielded_values: std.ArrayList(mlir.MlirValue) = .empty;
            for (carried_locals) |local_id| {
                const value = try self.materializeCarriedLocalValue(locals, local_id);
                try yielded_values.append(self.parent.allocator, value);
            }
            try appendScfYieldValues(self.parent.context, block, self.parent.location(range), yielded_values.items);
        }

        pub fn writeBackCarriedLocals(locals: *LocalEnv, carried_locals: []const LocalId, op: mlir.MlirOperation) anyerror!void {
            for (carried_locals, 0..) |local_id, index| {
                try locals.setValue(local_id, mlir.oraOperationGetResult(op, index));
            }
        }

        fn annotatePatternValue(self: *FunctionLowerer, pattern_id: ast.PatternId, value: mlir.MlirValue) void {
            const name = patternName(self.parent.file, pattern_id) orelse return;
            if (std.mem.eql(u8, name, "_")) return;
            @This().annotateValueName(self, name, value);
        }

        fn annotateLocalValue(self: *FunctionLowerer, local_id: LocalId, value: mlir.MlirValue) void {
            const name = patternName(self.parent.file, local_id) orelse return;
            if (std.mem.eql(u8, name, "_")) return;
            @This().annotateValueName(self, name, value);
        }

        pub fn annotateCarriedLocalResults(self: *FunctionLowerer, carried_locals: []const LocalId, op: mlir.MlirOperation) void {
            for (carried_locals, 0..) |local_id, index| {
                if (index >= mlir.oraOperationGetNumResults(op)) break;
                @This().annotateLocalValue(self, local_id, mlir.oraOperationGetResult(op, index));

                const sema_type = support.unwrapRefinementSemaType(
                    self.parent.typecheck.pattern_types[local_id.index()].type,
                );
                const signed = switch (sema_type) {
                    .integer => |integer| integer.signed,
                    else => continue,
                };
                var attr_name_buffer: [64]u8 = undefined;
                const attr_name = std.fmt.bufPrint(
                    &attr_name_buffer,
                    "ora.result_integer_signed_{d}",
                    .{index},
                ) catch continue;
                mlir.oraOperationSetAttributeByName(
                    op,
                    strRef(attr_name),
                    mlir.oraBoolAttrCreate(self.parent.context, signed),
                );
            }
        }

        fn annotateValueName(self: *FunctionLowerer, name: []const u8, value: mlir.MlirValue) void {
            _ = self;
            if (name.len == 0) return;
            if (!mlir.oraValueIsAOpResult(value)) return;

            const owner = mlir.oraOpResultGetOwner(value);
            if (mlir.oraOperationIsNull(owner)) return;

            const num_results = mlir.oraOperationGetNumResults(owner);
            var result_index: usize = 0;
            while (result_index < num_results) : (result_index += 1) {
                const candidate = mlir.oraOperationGetResult(owner, result_index);
                if (!mlir.mlirValueEqual(candidate, value)) continue;
                mlir.oraOperationSetResultName(owner, @intCast(result_index), strRef(name));
                return;
            }
        }
    };
}
