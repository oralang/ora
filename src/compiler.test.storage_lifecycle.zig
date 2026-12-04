const std = @import("std");
const testing = std.testing;
const helpers = @import("compiler.test.helpers.zig");
const mlir = @import("mlir_c_api").c;
const z3 = @import("ora_z3_verification");
const data = @import("formal/storage_lifecycle.zig");
const collector = @import("formal/storage_lifecycle_from_mlir.zig");
const emitter = @import("formal/storage_lifecycle_to_lean.zig");
const canonical_collector = @import("formal/obligation_from_mlir.zig");
const canonical_lean = @import("formal/obligation_to_lean.zig");
const canonical_z3 = @import("formal/obligation_to_z3.zig");
const lifecycle_check = @import("formal/storage_lifecycle_check.zig");
const proof_check = @import("formal/proof_check.zig");
const lifecycle_consume = @import("formal/storage_lifecycle_consume.zig");

test "E2a live caller terms and independent native and kernel lifecycle construction" {
    var compilation = try helpers.compileText(
        "comptime const std = @import(\"std\"); contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(std.msg.sender() != std.constants.ZERO_ADDRESS) { cap = x; } pub fn get() -> MaxValue<u256,100> { return cap; } }",
    );
    defer compilation.deinit();
    const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, module, &pass);
    defer snapshot.deinit();
    var projection = try collector.project(testing.allocator, module, &pass, snapshot.inventory);
    defer projection.deinit();
    const inputs = try collector.proofInputs(&projection);
    try testing.expect(inputs.callers.len > 0);
    for (inputs.callers) |capture| {
        try testing.expect(projection.canonical.set.terms[capture.term_id].invocation_caller.validType());
    }
    var context = try z3.Z3Context.init(testing.allocator);
    defer context.deinit();
    var adapter = canonical_z3.Adapter.init(&context, testing.allocator, projection.canonical.set);
    const queries = adapter.checkLifecycle(inputs, pass.timeout_ms) catch |err| {
        var diagnostic = std.Io.Writer.Allocating.init(testing.allocator);
        defer diagnostic.deinit();
        try canonical_lean.writeCallCustodyModule(&diagnostic.writer, projection.canonical.set, "Ora.Generated.E2aDiagnostic");
        std.debug.print("E2a manifest:\n{s}\n", .{diagnostic.written()});
        std.debug.print("E2a native error: {s}\nterms: {any}\n", .{ context.lastErrorMessage(), projection.canonical.set.terms });
        return err;
    };
    defer testing.allocator.free(queries);
    for (queries) |query| try query.requireSuccess();
    var lean = std.Io.Writer.Allocating.init(testing.allocator);
    defer lean.deinit();
    try emitter.writeProducerTargets(&lean.writer, testing.allocator, inputs, projection.canonical.set);
    try emitter.writeProducerProofs(&lean.writer, testing.allocator, inputs, projection.canonical.set);
    errdefer std.debug.print("E2a generated source\n{s}\n", .{lean.written()});
    try lifecycleDataKernelCheck(lean.written());
    try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var session = (try lifecycle_consume.prepare(testing.allocator, module, &pass, try lifecycleEnviron(arena.allocator()), &lean.writer)) orelse return error.MissingE2aSession;
    defer session.deinit();
    try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
}

test "E2a complete caller occurrence custody rejects named corruptions" {
    const Mutation = enum { absent, omitted, duplicate, operation, result, function, module, owner, term, type, live_u160, live_u256, opcode, detached, stale_module, stale_function, copied_metadata, swapped_requires_body };
    for (std.meta.tags(Mutation)) |mutation| {
        std.debug.print("E2a capture case {s}\n", .{@tagName(mutation)});
        errdefer std.debug.print("E2a capture corruption {s}\n", .{@tagName(mutation)});
        var compilation = try helpers.compileText("comptime const std = @import(\"std\"); contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(std.msg.sender() != std.constants.ZERO_ADDRESS) { cap = x; } pub fn same() -> bool { return std.msg.sender() == std.msg.sender(); } }");
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, module, &pass);
        defer snapshot.deinit();
        var projection = try collector.project(testing.allocator, module, &pass, snapshot.inventory);
        defer projection.deinit();
        const arena = projection.snapshot.arena.allocator();
        const captures = try arena.dupe(canonical_collector.CallerBinding, projection.canonical.caller_bindings);
        try testing.expect(captures.len >= 3);
        projection.canonical.caller_bindings = captures;
        const operation = projection.snapshot.operations[captures[0].operation_ordinal];
        const original_block = mlir.mlirOperationGetBlock(operation);
        const next_operation = mlir.oraOperationGetNextInBlock(operation);
        const live_value = mlir.oraOperationGetResult(operation, 0);
        const live_type = mlir.oraValueGetType(live_value);
        defer if (mutation == .live_u160 or mutation == .live_u256) mlir.mlirValueSetType(live_value, live_type);
        // Reattach after the refusal: destroying a detached result while its
        // users remain live would corrupt the test module during teardown.
        defer if (mutation == .detached) mlir.mlirBlockInsertOwnedOperationBefore(original_block, next_operation, operation);
        if (mutation == .stale_module or mutation == .stale_function) {
            var inventory = projection.snapshot.inventory;
            if (mutation == .stale_module) inventory.module_sha256[0] ^= 1 else {
                const functions = try arena.dupe(data.Function, inventory.functions);
                functions[0].hir_sha256[0] ^= 1;
                inventory.functions = functions;
            }
            try testing.expectError(error.LifecycleInventoryMismatch, collector.checkFresh(testing.allocator, module, &pass, inventory));
            continue;
        }
        const expected: anyerror = switch (mutation) {
            .absent => blk: {
                projection.canonical.caller_bindings = &.{};
                break :blk error.MissingLifecycleCaller;
            },
            .omitted => blk: {
                projection.canonical.caller_bindings = captures[1..];
                break :blk error.MissingLifecycleCaller;
            },
            .duplicate => blk: {
                const duplicate = try arena.alloc(canonical_collector.CallerBinding, captures.len + 1);
                @memcpy(duplicate[0..captures.len], captures);
                duplicate[captures.len] = captures[0];
                projection.canonical.caller_bindings = duplicate;
                break :blk error.DuplicateLifecycleCaller;
            },
            .operation => blk: {
                captures[0].source_op_id = captures[1].source_op_id;
                break :blk error.LifecycleCallerOperationMismatch;
            },
            .result => blk: {
                captures[0].value_id = captures[1].value_id;
                break :blk error.LifecycleCallerResultMismatch;
            },
            .function => blk: {
                captures[0].function_op_id = 0;
                break :blk error.ForeignLifecycleCallerFunction;
            },
            .module => blk: {
                captures[0].module_op_id = 0;
                break :blk error.ForeignLifecycleCallerModule;
            },
            .owner => blk: {
                captures[0].function_id = 999;
                break :blk error.ForeignLifecycleCaller;
            },
            .term => blk: {
                @constCast(projection.canonical.set.terms)[captures[0].term_id].invocation_caller.function_id = 999;
                break :blk error.LifecycleCallerIdentityMismatch;
            },
            .type => blk: {
                @constCast(projection.canonical.set.terms)[captures[0].term_id].invocation_caller.ty = .{ .compiler_type_id = 6 };
                break :blk error.InvalidLifecycleCallerType;
            },
            .live_u160, .live_u256 => blk: {
                mlir.mlirValueSetType(live_value, mlir.mlirIntegerTypeGet(mlir.mlirOperationGetContext(operation), if (mutation == .live_u160) 160 else 256));
                break :blk error.InvalidLifecycleCallerType;
            },
            .swapped_requires_body => blk: {
                const foreign = for (captures) |capture| {
                    if (capture.function_id != captures[0].function_id) break capture;
                } else return error.MissingForeignCallerTest;
                captures[0].term_id = foreign.term_id;
                break :blk error.LifecycleCallerIdentityMismatch;
            },
            .opcode, .copied_metadata => blk: {
                const fake = firstOperation(mlir.oraModuleGetOperation(module), "arith.constant").?;
                if (mutation == .copied_metadata) {
                    const attributes = mlir.mlirOperationGetNumAttributes(operation);
                    for (0..@intCast(attributes)) |i| {
                        const attr = mlir.mlirOperationGetAttribute(operation, @intCast(i));
                        mlir.mlirOperationSetAttributeByName(fake, mlir.mlirIdentifierStr(attr.name), attr.attribute);
                    }
                }
                for (projection.snapshot.operations, 0..) |op, i| if (op.ptr == fake.ptr) {
                    captures[0].operation_ordinal = @intCast(i);
                    break;
                };
                captures[0].source_op_id = @intFromPtr(fake.ptr);
                break :blk error.InvalidLifecycleCallerOperation;
            },
            .detached => blk: {
                mlir.mlirOperationRemoveFromParent(operation);
                break :blk error.ForeignLifecycleCallerFunction;
            },
            else => unreachable,
        };
        try testing.expectError(expected, collector.authenticateCallers(&projection));
        try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
    }
}

test "E2a raw caller term is fixed exact-width before query environment premises" {
    const c = z3.z3_c;
    var compilation = try helpers.compileText("comptime const std = @import(\"std\"); contract C { storage var cap: MaxValue<u256,100>; pub fn same() -> bool { return std.msg.sender() == std.msg.sender(); } }");
    defer compilation.deinit();
    const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, module, &pass);
    defer snapshot.deinit();
    var projection = try collector.project(testing.allocator, module, &pass, snapshot.inventory);
    defer projection.deinit();
    const capture = projection.canonical.caller_bindings[0];
    try testing.expectEqual(@as(usize, 2), projection.canonical.caller_bindings.len);
    try testing.expectEqual(capture.term_id, projection.canonical.caller_bindings[1].term_id);
    var context = try z3.Z3Context.init(testing.allocator);
    defer context.deinit();
    const obligation = @import("formal/obligation.zig");
    const n = projection.canonical.set.terms.len;
    const terms = try testing.allocator.alloc(obligation.Term, n + 3);
    defer testing.allocator.free(terms);
    @memcpy(terms[0..n], projection.canonical.set.terms);
    terms[n] = .{ .int_lit = .{ .value = "0", .ty = terms[capture.term_id].invocation_caller.ty } };
    terms[n + 1] = .{ .binary = .{ .op = .eq, .lhs = capture.term_id, .rhs = @intCast(n) } };
    terms[n + 2] = .{ .binary = .{ .op = .eq, .lhs = capture.term_id, .rhs = capture.term_id } };
    var set = projection.canonical.set;
    set.terms = terms;
    var adapter = canonical_z3.Adapter.init(&context, testing.allocator, set);
    adapter.function_row = projection.canonical.set.function_summaries[0];
    var query_state: @import("formal/canonical_types.zig").CanonicalQueryState = .{};
    adapter.query_state = &query_state;
    const term: @import("formal/obligation.zig").FormulaRef = .{ .term = @intCast(n + 2) };
    try testing.expectError(error.FunctionVCVariableOutOfScope, adapter.encodeFormula(term));
    const sort = c.Z3_mk_bv_sort(context.ctx, 160);
    const caller = c.Z3_mk_const(context.ctx, c.Z3_mk_string_symbol(context.ctx, "invocation_A"), sort);
    const other = c.Z3_mk_const(context.ctx, c.Z3_mk_string_symbol(context.ctx, "invocation_B"), sort);
    adapter.call_scope = 1;
    adapter.caller_context = .{ .owner = capture.function_id, .scope = 1, .value = caller };
    const first = try adapter.encodeFormula(term);
    const second = try adapter.encodeFormula(term);
    try testing.expect(first == second);
    const is_zero = try adapter.encodeFormula(.{ .term = @intCast(n + 1) });
    const relations = [_]c.Z3_ast{
        is_zero,
        c.Z3_mk_not(context.ctx, is_zero),
        c.Z3_mk_eq(context.ctx, caller, other),
        c.Z3_mk_not(context.ctx, c.Z3_mk_eq(context.ctx, caller, other)),
        c.Z3_mk_not(context.ctx, first),
    };
    for (relations, 0..) |relation, i| {
        var solver = try z3.Z3Solver.init(&context, testing.allocator);
        defer solver.deinit();
        try solver.assertChecked(relation);
        try testing.expectEqual(if (i == 4) c.Z3_L_FALSE else c.Z3_L_TRUE, try solver.checkChecked());
    }
    adapter.call_scope = 2;
    try testing.expectError(error.FunctionVCVariableOutOfScope, adapter.encodeFormula(term));
    adapter.call_scope = 1;
    adapter.caller_context.?.owner += 1;
    try testing.expectError(error.FunctionVCVariableOutOfScope, adapter.encodeFormula(term));
    adapter.caller_context.?.owner = capture.function_id;
    adapter.caller_context.?.value = c.Z3_mk_unsigned_int64(context.ctx, 0, c.Z3_mk_bv_sort(context.ctx, 256));
    try testing.expectError(error.TypeMismatch, adapter.encodeFormula(term));
    adapter.caller_context.?.value = c.Z3_mk_true(context.ctx);
    try testing.expectError(error.TypeMismatch, adapter.encodeFormula(term));
}

test "E2a fresh caller and mapping keys serialize only in explicit lifecycle roots" {
    const cases = [_][]const u8{
        "comptime const std = @import(\"std\"); contract C { pub fn caller() -> address { return std.msg.sender(); } }",
        "comptime const std = @import(\"std\"); contract C { pub fn same() -> bool { return std.msg.sender() == std.msg.sender(); } }",
        "contract C { storage balances: map<address,u256>; pub fn get(key: address) -> u256 { return balances[key]; } }",
        "comptime const std = @import(\"std\"); contract C { storage balances: map<address,u256>; pub fn get() -> u256 { return balances[std.msg.sender()]; } }",
    };
    for (cases, 0..) |source, index| {
        errdefer std.debug.print("E2a projection source {d}: {s}\n", .{ index, source });
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, module, &pass);
        defer snapshot.deinit();
        var rows = try canonical_collector.collect(testing.allocator, module, .{ .project_calls = true, .lifecycle_roots = snapshot.function_ops });
        defer rows.deinit();
        for (rows.set.diagnostics) |diagnostic| if (diagnostic.blocks_artifacts)
            std.debug.print("E2a projection diagnostic: {s}\n", .{diagnostic.message});
        try testing.expect(!rows.set.hasBlockingDiagnostic());
        try testing.expectEqual(index != 2, rows.caller_bindings.len != 0);
        var lean = std.Io.Writer.Allocating.init(testing.allocator);
        defer lean.deinit();
        try canonical_lean.writeCallCustodyModule(&lean.writer, rows.set, "Ora.Generated.E2aProjection");
        try lifecycleDataKernelCheck(lean.written());
        var ordinary = try canonical_collector.collect(testing.allocator, module, .{});
        defer ordinary.deinit();
        try testing.expectEqual(@as(usize, 0), ordinary.caller_bindings.len);
        for (ordinary.set.terms) |term| try testing.expect(term != .invocation_caller);
        try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
    }
}

test "E1 fresh requires authenticate exact live runtime mirrors without granting authority" {
    const sources = [_][]const u8{
        "contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x <= 100) { cap = x; } }",
        "contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x >= 1) { cap = x; } }",
        "contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x >= 1) requires(x <= 100) { cap = x; } }",
        "contract C { storage var cap: MaxValue<u256,100>; pub fn get() -> MaxValue<u256,100> requires(cap <= 100) { return cap; } }",
    };
    for (sources) |source| {
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, module, &pass);
        defer snapshot.deinit();
        var projection = try collector.project(testing.allocator, module, &pass, snapshot.inventory);
        defer projection.deinit();
        const row = projection.canonical.set.function_summaries[0];
        const prefix = try collector.authenticateEntry(&projection, row, projection.snapshot.inventory.functions[0]);
        try testing.expect(prefix > 0);
        try testing.expect(projection.canonical.set.function_summaries[0].paths[0].timeline[prefix - 1].payload == .safety_checkpoint);
        _ = try collector.proofInputs(&projection);
        try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
    }
}

test "E1 entry provenance mutations refuse before any assistance" {
    const Mutation = enum { owner, module, role, source_identity, runtime_identity, fact_id, missing_binding, duplicate_binding, missing_producer, duplicate_producer, producer_identity, producer_ordinal, wrong_scope, missing_reference, duplicate_reference, reordered_references, condition, late_check, missing_mirror, pre_entry_write, source_origin };
    for (std.meta.tags(Mutation)) |mutation| {
        errdefer std.debug.print("E1 entry mutation {s}\n", .{@tagName(mutation)});
        var compilation = try helpers.compileText("contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x >= 1) requires(x <= 100) { cap = x; } }");
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        const root = mlir.oraModuleGetOperation(module);
        const semantic = firstOperation(root, "ora.requires") orelse return error.MissingRequiresTest;
        const mirror = mlir.oraOperationGetNextInBlock(semantic);
        defer if (mutation == .missing_mirror) mlir.mlirOperationDestroy(mirror);
        if (mutation == .condition) {
            const guard = firstOperation(root, "ora.refinement_guard") orelse return error.MissingGuardTest;
            const operands = [_]mlir.MlirValue{mlir.oraOperationGetOperand(guard, 0)};
            mlir.mlirOperationSetOperands(mirror, 1, &operands);
        } else if (mutation == .late_check) {
            const write = firstOperation(root, "ora.sstore") orelse return error.MissingWriteTest;
            mlir.mlirOperationMoveAfter(mirror, write);
        } else if (mutation == .missing_mirror) {
            mlir.mlirOperationRemoveFromParent(mirror);
        } else if (mutation == .pre_entry_write) {
            const write = firstOperation(root, "ora.sstore") orelse return error.MissingWriteTest;
            mlir.mlirOperationMoveBefore(write, semantic);
        }
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, module, &pass);
        defer snapshot.deinit();
        var projection = try collector.project(testing.allocator, module, &pass, snapshot.inventory);
        defer projection.deinit();
        if (mutation == .missing_mirror) {
            try testing.expectError(error.UnauthenticatedLifecycleRequires, collector.proofInputs(&projection));
            continue;
        }
        const arena = projection.snapshot.arena.allocator();
        const bindings = try arena.dupe(canonical_collector.SourceFactOpBinding, projection.canonical.source_fact_bindings);
        projection.canonical.source_fact_bindings = bindings;
        const semantic_index = for (bindings, 0..) |binding, index| {
            if (binding.source_op_id == @intFromPtr(semantic.ptr)) break index;
        } else return error.MissingRequiresTest;
        const runtime_index = for (bindings, 0..) |binding, index| {
            if (binding.source_op_id == @intFromPtr(mirror.ptr)) break index;
        } else return error.MissingMirrorTest;
        const producers = try arena.dupe(canonical_collector.RuntimeCheckProducer, projection.canonical.runtime_check_producers);
        projection.canonical.runtime_check_producers = producers;
        const producer_index = for (producers, 0..) |producer, index| {
            if (producer.source_op_id == @intFromPtr(mirror.ptr)) break index;
        } else return error.MissingProducerTest;
        const rows = @constCast(projection.canonical.set.function_summaries);
        const expected: anyerror = switch (mutation) {
            .pre_entry_write => error.LifecycleEntryStoreChanged,
            .source_origin => blk: {
                @constCast(projection.canonical.set.assumptions)[0].origin.mlir_op.ordinal += 1;
                break :blk error.UnauthenticatedLifecycleRequires;
            },
            .wrong_scope => blk: {
                rows[0].entry_scope = "op:999/ora.contract";
                break :blk error.InvalidLifecycleOwner;
            },
            .missing_reference, .duplicate_reference, .reordered_references => blk: {
                const ids = rows[0].assumption_ids;
                rows[0].assumption_ids = switch (mutation) {
                    .missing_reference => ids[0..1],
                    .duplicate_reference => try arena.dupe(u32, &.{ ids[0], ids[0] }),
                    else => try arena.dupe(u32, &.{ ids[1], ids[0] }),
                };
                break :blk error.InvalidDependency;
            },
            else => blk: {
                switch (mutation) {
                    .owner => bindings[semantic_index].owner_key = "module/contract:C/function:foreign",
                    .module => bindings[semantic_index].module_path = "foreign.ora",
                    .role => bindings[runtime_index].roles = &.{"assumption_context"},
                    .source_identity => bindings[semantic_index].source_op_id = @intFromPtr(mirror.ptr),
                    .runtime_identity => bindings[runtime_index].source_op_id = @intFromPtr(semantic.ptr),
                    .fact_id => bindings[runtime_index].source_fact_id += 1,
                    .missing_binding => bindings[runtime_index].roles = &.{},
                    .duplicate_binding => projection.canonical.source_fact_bindings = try std.mem.concat(arena, canonical_collector.SourceFactOpBinding, &.{ bindings, &.{bindings[runtime_index]} }),
                    .missing_producer => projection.canonical.runtime_check_producers = &.{},
                    .duplicate_producer => projection.canonical.runtime_check_producers = try std.mem.concat(arena, canonical_collector.RuntimeCheckProducer, &.{ producers, &.{producers[producer_index]} }),
                    .producer_identity => producers[producer_index].source_op_id = @intFromPtr(semantic.ptr),
                    .producer_ordinal => producers[producer_index].op_ordinal += 1,
                    .condition, .late_check => {},
                    else => unreachable,
                }
                break :blk error.UnauthenticatedLifecycleRequires;
            },
        };
        try testing.expectError(expected, collector.authenticateEntry(&projection, rows[0], projection.snapshot.inventory.functions[0]));
        try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
    }
}

test "E1 producer proves complete entry and failed-entry prefixes independently" {
    for ([_][]const u8{
        "contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x <= 100) { cap = x; } }",
        "contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x >= 1) { cap = x; } }",
        "contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x >= 1) requires(x <= 100) { cap = x; } }",
        "contract C { storage var cap: MaxValue<u256,100>; pub fn get() -> MaxValue<u256,100> requires(cap <= 100) { return cap; } }",
    }, 0..) |source, index| {
        errdefer std.debug.print("E1 producer case {d}\n", .{index});
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, module, &pass);
        defer snapshot.deinit();
        var projection = try collector.project(testing.allocator, module, &pass, snapshot.inventory);
        defer projection.deinit();
        const inputs = try collector.proofInputs(&projection);
        var context = try z3.Z3Context.init(testing.allocator);
        defer context.deinit();
        var adapter = canonical_z3.Adapter.init(&context, testing.allocator, projection.canonical.set);
        const queries = try adapter.checkLifecycle(inputs, pass.timeout_ms);
        defer testing.allocator.free(queries);
        for (queries) |query| try query.requireSuccess();
        var lean = std.Io.Writer.Allocating.init(testing.allocator);
        defer lean.deinit();
        try emitter.writeProducerTargets(&lean.writer, testing.allocator, inputs, projection.canonical.set);
        try emitter.writeProducerProofs(&lean.writer, testing.allocator, inputs, projection.canonical.set);
        try lean.writer.writeAll("\n#print axioms Ora.Generated.Obligations.Lifecycle.lifecycleProof\n");
        errdefer std.debug.print("E1 generated source begin\n{s}\nE1 generated source end\n", .{lean.written()});
        try lifecycleDataKernelCheck(lean.written());
        try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
    }
}

test "E1 contradictory entry false checkpoint and out-of-candidate witness cannot prove" {
    try lifecycleWitnessNegatives(&.{
        "contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x == 0) requires(x == 1) { cap = x; } }",
        "contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x <= 100) { assert(false); cap = x; } }",
        "contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x == 2) { cap = x; } }",
    });
}

test "E2a independent caller nonvacuity and kernel witness failures cannot rescue each other" {
    try lifecycleWitnessNegatives(&.{
        "comptime const std = @import(\"std\"); contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(std.msg.sender() == std.constants.ZERO_ADDRESS) requires(std.msg.sender() != std.constants.ZERO_ADDRESS) { cap = x; } }",
        "comptime const std = @import(\"std\"); contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(std.msg.sender() != std.constants.ZERO_ADDRESS) { assert(false); cap = x; } }",
        "comptime const std = @import(\"std\"); contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(std.msg.sender() != std.constants.ZERO_ADDRESS) requires(x == 2) { cap = x; } }",
    });
}

test "caller environment rejects zero independently in native and Lean lifecycle proofs" {
    try lifecycleWitnessNegatives(&.{
        "comptime const std = @import(\"std\"); contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(std.msg.sender() == std.constants.ZERO_ADDRESS) { cap = x; } }",
    });
}

fn lifecycleWitnessNegatives(sources: []const []const u8) !void {
    for (sources, 0..) |source, index| {
        errdefer std.debug.print("E1 witness negative {d}\n", .{index});
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, module, &pass);
        defer snapshot.deinit();
        var projection = try collector.project(testing.allocator, module, &pass, snapshot.inventory);
        defer projection.deinit();
        const inputs = try collector.proofInputs(&projection);
        var context = try z3.Z3Context.init(testing.allocator);
        defer context.deinit();
        var adapter = canonical_z3.Adapter.init(&context, testing.allocator, projection.canonical.set);
        const queries = try adapter.checkLifecycle(inputs, pass.timeout_ms);
        defer testing.allocator.free(queries);
        const witness = for (queries) |query| {
            if (query.role == .nonvacuity) break query;
        } else return error.MissingNonvacuityTest;
        if (index == 2) {
            try witness.requireSuccess(); // Native existence does not select a Lean candidate.
        } else {
            try testing.expect(witness.status == .unsat);
            try testing.expectError(error.LifecycleQueryVacuous, witness.requireSuccess());
        }
        var lean = std.Io.Writer.Allocating.init(testing.allocator);
        defer lean.deinit();
        try emitter.writeProducerTargets(&lean.writer, testing.allocator, inputs, projection.canonical.set);
        try emitter.writeProducerProofs(&lean.writer, testing.allocator, inputs, projection.canonical.set);
        try testing.expectError(error.TestExpectedEqual, lifecycleDataKernelCheck(lean.written()));
        try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
    }
}

test "E1 refuses every contract invariant rather than filtering selected facts" {
    for ([_][]const u8{ "true", "cap <= 100", "cap >= 1" }) |predicate| {
        const source = try std.fmt.allocPrint(testing.allocator, "contract C {{ storage var cap: MaxValue<u256,100>; invariant {s}; pub fn get() -> MaxValue<u256,100> requires(cap <= 100) {{ return cap; }} }}", .{predicate});
        defer testing.allocator.free(source);
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, module, &pass);
        defer snapshot.deinit();
        var projection = try collector.project(testing.allocator, module, &pass, snapshot.inventory);
        defer projection.deinit();
        try testing.expect(projection.canonical.set.function_summaries[0].entry_invariant_ids.len != 0);
        try testing.expectError(error.UnauthenticatedLifecycleContractInvariant, collector.proofInputs(&projection));
        const rows = @constCast(projection.canonical.set.function_summaries);
        rows[0].entry_invariant_ids = &.{};
        try testing.expectError(error.InvalidDependency, collector.proofInputs(&projection));
        try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
    }
}

test "E1 authenticated entry reaches the complete native and kernel consumer" {
    for ([_][]const u8{
        "comptime const std = @import(\"std\"); contract Requires { storage var cap: MaxValue<u256,0>; pub fn set(x: MaxValue<u256,0>) requires(std.msg.sender() != std.constants.ZERO_ADDRESS) { cap = x; } pub fn get() -> MaxValue<u256,0> { return cap; } }",
        "contract Requires { storage var cap: MaxValue<u256,100>; pub fn get() -> MaxValue<u256,100> requires(cap <= 100) { return cap; } }",
        "contract Requires { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(x >= 1) { cap = x; } pub fn get() -> MaxValue<u256,100> { return cap; } }",
    }) |source| {
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var formal = try helpers.collectFormalQueryBindingsForVerifier(testing.allocator, module);
        defer formal.formal_result.deinit();
        defer testing.allocator.free(formal.z3_bindings);
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        pass.setFormalQueryBindings(formal.z3_bindings);
        pass.setVerifyMode(.Full);
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        var output = std.Io.Writer.Allocating.init(testing.allocator);
        defer output.deinit();
        errdefer std.debug.print("E1 consumer output: {s}\n", .{output.written()});
        var session = (try lifecycle_consume.prepare(testing.allocator, module, &pass, try lifecycleEnviron(arena.allocator()), &output.writer)) orelse return error.MissingE1Session;
        defer session.deinit();
        var consumer: lifecycle_consume.Consumer = .{ .session = &session };
        pass.lifecycle = consumer.provider();
        var before = try pass.collectPreparedQueryManifest(module);
        defer before.deinit();
        try testing.expect(session.uses.?.len != 0);
        var verified = try pass.runVerificationPassPreparedSequential(module);
        defer verified.deinit();
        try testing.expect(verified.success);
        try testing.expectEqual(@as(usize, 0), verified.proven_guard_ids.count());
        try testing.expectEqual(@as(usize, 0), verified.proven_guard_positions.items.len);
        var report = try pass.buildSmtReport(module, "test.ora", &verified);
        defer report.deinit(testing.allocator);
        try testing.expect(!report.blocksTrustedArtifacts());
        const rows = report.query_manifest.?.rows;
        var overlaid = try @import("formal/obligation_from_z3.zig").overlayPreparedQueryResults(testing.allocator, formal.formal_result.set, rows);
        defer overlaid.deinit();
        try consumer.validateRows(rows, overlaid.set, true);
        try testing.expectError(error.LifecycleChecksNotRetained, consumer.validateRows(rows, overlaid.set, false));
        for (before.rows, rows) |original, row| try testing.expectEqual(original.smtlib_hash, row.smtlib_hash);
    }
}

test "E2a authenticated caller reaches the complete production consumer" {
    for ([_][]const u8{
        "comptime const std = @import(\"std\"); contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) requires(std.msg.sender() != std.constants.ZERO_ADDRESS) { cap = x; } pub fn get() -> MaxValue<u256,100> { return cap; } }",
    }) |source| {
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var formal = try helpers.collectFormalQueryBindingsForVerifier(testing.allocator, module);
        defer formal.formal_result.deinit();
        defer testing.allocator.free(formal.z3_bindings);
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        pass.setFormalQueryBindings(formal.z3_bindings);
        pass.setVerifyMode(.Full);
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        var output = std.Io.Writer.Allocating.init(testing.allocator);
        defer output.deinit();
        errdefer std.debug.print("E1 consumer output: {s}\n", .{output.written()});
        var session = (try lifecycle_consume.prepare(testing.allocator, module, &pass, try lifecycleEnviron(arena.allocator()), &output.writer)) orelse return error.MissingE2aSession;
        defer session.deinit();
        var consumer: lifecycle_consume.Consumer = .{ .session = &session };
        pass.lifecycle = consumer.provider();
        var before = try pass.collectPreparedQueryManifest(module);
        defer before.deinit();
        try testing.expect(session.uses.?.len != 0);
        var verified = try pass.runVerificationPassPreparedSequential(module);
        defer verified.deinit();
        try testing.expect(verified.success);
        try testing.expectEqual(@as(usize, 0), verified.proven_guard_ids.count());
        try testing.expectEqual(@as(usize, 0), verified.proven_guard_positions.items.len);
        var report = try pass.buildSmtReport(module, "test.ora", &verified);
        defer report.deinit(testing.allocator);
        try testing.expect(!report.blocksTrustedArtifacts());
        const rows = report.query_manifest.?.rows;
        var overlaid = try @import("formal/obligation_from_z3.zig").overlayPreparedQueryResults(testing.allocator, formal.formal_result.set, rows);
        defer overlaid.deinit();
        try consumer.validateRows(rows, overlaid.set, true);
        try testing.expectError(error.LifecycleChecksNotRetained, consumer.validateRows(rows, overlaid.set, false));
        for (before.rows, rows) |original, row| try testing.expectEqual(original.smtlib_hash, row.smtlib_hash);
    }
}

test "H15 multiple owners refuse assistance before installing any facts" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var compilation = try helpers.compileText("contract A { storage var cap: MaxValue<u256,100>; pub fn get() -> MaxValue<u256,100> { return cap; } } contract B { pub fn echo(x: u256) -> u256 { return x; } }");
    defer compilation.deinit();
    const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var output = std.Io.Writer.Allocating.init(testing.allocator);
    defer output.deinit();
    var session = try lifecycle_consume.prepare(testing.allocator, module, &pass, try lifecycleEnviron(arena.allocator()), &output.writer);
    defer if (session) |*value| value.deinit();
    try testing.expect(session == null);
    try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
    try testing.expectEqualStrings("Storage lifecycle assistance unavailable: LifecycleOwnerUnsupported\n", output.written());
}

test "H15 installed lifecycle native and kernel failures never fall back" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var compilation = try helpers.compileText("contract C { storage var cap: MaxValue<u256,100>; pub fn set(x: MaxValue<u256,100>) { cap = x; } pub fn get() -> MaxValue<u256,100> { return cap; } }");
    defer compilation.deinit();
    const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
    var formal = try helpers.collectFormalQueryBindingsForVerifier(testing.allocator, module);
    defer formal.formal_result.deinit();
    defer testing.allocator.free(formal.z3_bindings);
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    pass.setFormalQueryBindings(formal.z3_bindings);
    var output = std.Io.Writer.Allocating.init(testing.allocator);
    defer output.deinit();
    var session = (try lifecycle_consume.prepare(testing.allocator, module, &pass, try lifecycleEnviron(arena.allocator()), &output.writer)) orelse return error.MissingLifecycleSession;
    defer session.deinit();
    var consumer: lifecycle_consume.Consumer = .{ .session = &session };
    pass.lifecycle = consumer.provider();
    var manifest = try pass.collectPreparedQueryManifest(module);
    defer manifest.deinit();
    try testing.expect(pass.lifecycle_entries.count() > 0 and session.uses.?.len > 0);
    const original = session.receipt.queries[0];
    const proof_hash = session.receipt.lean.proof_sha256;
    const axioms = session.receipt.lean.axioms;
    for ([_]anyerror{ error.LifecycleQueryFailed, error.LifecycleQueryUnknown, error.LifecycleProofMismatch, error.LifecycleAxiomMismatch }) |expected| {
        @constCast(session.receipt.queries)[0] = original;
        session.receipt.lean.proof_sha256 = proof_hash;
        session.receipt.lean.axioms = axioms;
        switch (expected) {
            error.LifecycleQueryFailed => @constCast(session.receipt.queries)[0].status = if (original.role == .nonvacuity) .unsat else .sat,
            error.LifecycleQueryUnknown => @constCast(session.receipt.queries)[0].status = .unknown,
            error.LifecycleProofMismatch => session.receipt.lean.proof_sha256[0] ^= 1,
            error.LifecycleAxiomMismatch => session.receipt.lean.axioms = &.{"sorryAx"},
            else => unreachable,
        }
        try testing.expectError(expected, pass.collectPreparedQueryManifest(module));
        try testing.expect(pass.lifecycle != null);
        try testing.expect(std.mem.indexOf(u8, output.written(), "assistance unavailable") == null);
    }
    @constCast(session.receipt.queries)[0] = original;
    session.receipt.lean.proof_sha256 = proof_hash;
    session.receipt.lean.axioms = axioms;
    try session.validate();
}

test "SL4B structural preflight refuses whole fragments before installing facts" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const environ = try lifecycleEnviron(arena.allocator());
    for ([_][]const u8{
        "contract Plain { pub fn get(x: u256) -> u256 { return x; } }",
        "contract Empty { storage var cap: MaxValue<u256, 100>; }",
        "contract Positive { storage var cap: MinValue<u256, 1>; pub fn get() -> MinValue<u256, 1> { return cap; } }",
        "contract A { storage var cap: MaxValue<u256, 100>; pub fn get() -> MaxValue<u256, 100> { return cap; } } contract B { storage var cap: MaxValue<u256, 100>; pub fn get() -> MaxValue<u256, 100> { return cap; } }",
    }) |source| {
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var output = std.Io.Writer.Allocating.init(testing.allocator);
        defer output.deinit();
        var session = try lifecycle_consume.prepare(testing.allocator, module, &pass, environ, &output.writer);
        defer if (session) |*value| value.deinit();
        try testing.expect(session == null);
        try testing.expect(pass.lifecycle == null and pass.lifecycle_entries.count() == 0);
    }
}

test "SL4B owned session binds actual native entries and the complete grant" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const environ = try lifecycleEnviron(arena.allocator());
    for ([_][]const u8{ "in_range_percentage", "in_range_u8", "max_value_in_function", "max_value_u256", "max_value_u8" }) |name| {
        errdefer std.debug.print("SL4B native entry case {s}\n", .{name});
        const source = try std.fmt.allocPrint(arena.allocator(), "ora-example/corpus/types/refinement/{s}.ora", .{name});
        var compilation = try helpers.compilePackage(source);
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var formal = try helpers.collectFormalQueryBindingsForVerifier(testing.allocator, module);
        defer formal.formal_result.deinit();
        defer testing.allocator.free(formal.z3_bindings);
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        pass.setFormalQueryBindings(formal.z3_bindings);
        pass.setVerifyMode(.Full);
        var output = std.Io.Writer.Allocating.init(testing.allocator);
        defer output.deinit();
        var session = try lifecycle_check.Session.init(testing.allocator, module, &pass, environ, &output.writer);
        defer session.deinit();
        var consumer: lifecycle_consume.Consumer = .{ .session = &session };
        pass.lifecycle = consumer.provider();
        var before = try pass.collectPreparedQueryManifest(module);
        defer before.deinit();
        try testing.expect(session.uses.?.len != 0);
        var verified = try pass.runVerificationPassPreparedSequential(module);
        defer verified.deinit();
        if (!verified.success) for (verified.errors.items) |err| std.debug.print("SL4B native error {any}\n", .{err});
        try testing.expect(verified.success);
        try testing.expectEqual(@as(usize, 0), verified.proven_guard_ids.count());
        try testing.expectEqual(@as(usize, 0), verified.proven_guard_positions.items.len);
        var report = try pass.buildSmtReport(module, source, &verified);
        defer report.deinit(testing.allocator);
        try testing.expect(!report.blocksTrustedArtifacts());
        const rows = report.query_manifest.?.rows;
        try testing.expectEqual(before.rows.len, rows.len);
        for (before.rows, rows) |original, row| {
            try testing.expectEqual(original.smtlib_hash, row.smtlib_hash);
            try testing.expect(std.meta.eql(original.lifecycle_use, row.lifecycle_use));
            if (row.lifecycle_use) |_| try testing.expect(row.result_status != null and row.result_status != .unknown);
        }
        var overlaid = try @import("formal/obligation_from_z3.zig").overlayPreparedQueryResults(testing.allocator, formal.formal_result.set, rows);
        defer overlaid.deinit();
        for (overlaid.set.diagnostics) |diagnostic| if (diagnostic.blocks_artifacts) {
            std.debug.print("SL4B binding diagnostic {s}: {s}\n", .{ @tagName(diagnostic.kind), diagnostic.message });
        };
        try testing.expect(!overlaid.set.hasBlockingDiagnostic());
        try consumer.validateRows(rows, overlaid.set, true);
        try testing.expectError(error.LifecycleChecksNotRetained, consumer.validateRows(rows, overlaid.set, false));
        const target = for (rows, 0..) |row, i| {
            if (row.kind == .GuardViolate and row.lifecycle_use != null and row.result_status == .unsat) break i;
        } else return error.MissingAssistedSafetyTest;
        const changed_rows = try arena.allocator().dupe(z3.PreparedQueryManifestRow, rows);
        const original_row = rows[target];
        for (std.meta.tags(enum { no_use, no_dependency, wrong_hash, wrong_count, wrong_owner, wrong_file, wrong_line, wrong_kind, wrong_formal_id, wrong_accounting_id, no_result, unknown, vacuous, unknown_vacuity, degraded, no_binding, foreign_use, failed_safety })) |mutation| {
            changed_rows[target] = original_row;
            const changed = &changed_rows[target];
            const expected: anyerror = switch (mutation) {
                .no_use => blk: {
                    changed.lifecycle_use = null;
                    break :blk error.MissingLifecycleUse;
                },
                .no_dependency => blk: {
                    changed.lifecycle_dependency = null;
                    break :blk error.LifecycleQueryIdentityMismatch;
                },
                .wrong_hash => blk: {
                    changed.smtlib_hash ^= 1;
                    break :blk error.LifecycleQueryIdentityMismatch;
                },
                .wrong_count => blk: {
                    changed.constraint_count += 1;
                    break :blk error.LifecycleQueryIdentityMismatch;
                },
                .wrong_owner => blk: {
                    changed.function_name = "foreign";
                    break :blk error.ForeignLifecycleFunction;
                },
                .wrong_file => blk: {
                    changed.file = "foreign.ora";
                    break :blk error.LifecycleQueryIdentityMismatch;
                },
                .wrong_line => blk: {
                    changed.line += 1;
                    break :blk error.LifecycleQueryIdentityMismatch;
                },
                .wrong_kind => blk: {
                    changed.kind = .Obligation;
                    break :blk error.LifecycleQueryIdentityMismatch;
                },
                .wrong_formal_id => blk: {
                    changed.formal_query_id = 999999;
                    break :blk error.LifecycleQueryIdentityMismatch;
                },
                .wrong_accounting_id => blk: {
                    changed.accounting_query_id = 999999;
                    break :blk error.LifecycleQueryIdentityMismatch;
                },
                .no_result => blk: {
                    changed.result_status = null;
                    break :blk error.LifecycleQueryMissing;
                },
                .unknown => blk: {
                    changed.result_status = .unknown;
                    break :blk error.LifecycleQueryUnknown;
                },
                .vacuous => blk: {
                    changed.vacuous = true;
                    break :blk error.LifecycleQueryVacuous;
                },
                .unknown_vacuity => blk: {
                    changed.vacuity_unknown = true;
                    break :blk error.LifecycleQueryUnknown;
                },
                .degraded => blk: {
                    changed.verified_with_caveats = true;
                    break :blk error.LifecycleQueryDegraded;
                },
                .no_binding => blk: {
                    changed.formal_match_status = .missing;
                    break :blk error.LifecycleSourceBindingMissing;
                },
                .foreign_use => blk: {
                    changed.lifecycle_use.?.dependency.owner_ordinal += 1;
                    break :blk error.LifecycleUseMismatch;
                },
                .failed_safety => blk: {
                    changed.result_status = .sat;
                    break :blk error.LifecycleQueryIdentityMismatch;
                },
            };
            errdefer std.debug.print("SL4B row {s} {s}\n", .{ name, @tagName(mutation) });
            try testing.expectError(expected, consumer.validateRows(changed_rows, overlaid.set, true));
        }
        const stored = session.uses.?;
        session.uses = stored[1..];
        try testing.expectError(error.LifecycleUseMismatch, session.validate());
        session.uses = stored;
        var no_uses = overlaid.set;
        no_uses.lifecycle_uses = &.{};
        try testing.expectError(error.MissingLifecycleUse, consumer.validateRows(rows, no_uses, true));
        var no_queries = overlaid.set;
        no_queries.queries = &.{};
        try testing.expectError(error.LifecycleSourceBindingMissing, consumer.validateRows(rows, no_queries, true));
        var candidate = overlaid.set;
        candidate.lifecycle_evidence = try consumer.evidence(rows, candidate, true);
        try candidate.validateLifecycleEvidence();
        try testing.expect(candidate.artifactDecision() == .allowed);
        const evidence = candidate.lifecycle_evidence.?;
        for (std.meta.tags(enum { no_custody, no_native, no_uses, no_results, no_checks, wrong_native_digest, wrong_lean_digest, no_proof_hash, sorry, no_functions, no_slots })) |mutation| {
            candidate.lifecycle_evidence = evidence;
            const item = &candidate.lifecycle_evidence.?;
            const expected: anyerror = switch (mutation) {
                .no_custody => blk: {
                    candidate.lifecycle_evidence = null;
                    break :blk error.MissingLifecycleCustody;
                },
                .no_native => blk: {
                    item.native_queries = &.{};
                    break :blk error.MissingLifecycleQuery;
                },
                .no_uses => blk: {
                    item.expected_uses = &.{};
                    break :blk error.MissingLifecycleUse;
                },
                .no_results => blk: {
                    item.checked_uses = &.{};
                    break :blk error.MissingLifecycleUse;
                },
                .no_checks => blk: {
                    item.retained_checks = false;
                    break :blk error.LifecycleChecksNotRetained;
                },
                .wrong_native_digest => blk: {
                    item.native_inputs_sha256[0] ^= 1;
                    break :blk error.LifecycleInputsMismatch;
                },
                .wrong_lean_digest => blk: {
                    item.lean_inputs_sha256[0] ^= 1;
                    break :blk error.LifecycleInputsMismatch;
                },
                .no_proof_hash => blk: {
                    item.proof_sha256 = @splat(0);
                    break :blk error.MissingLifecycleCustody;
                },
                .sorry => blk: {
                    item.axioms = &.{"sorryAx"};
                    break :blk error.LifecycleAxiomMismatch;
                },
                .no_functions => blk: {
                    item.functions = &.{};
                    break :blk error.IncompleteLifecycleProofInputs;
                },
                .no_slots => blk: {
                    item.slots = &.{};
                    break :blk error.IncompleteLifecycleProofInputs;
                },
            };
            errdefer std.debug.print("SL4B evidence {s} {s}\n", .{ name, @tagName(mutation) });
            try testing.expectError(expected, candidate.validateLifecycleEvidence());
            try testing.expectEqual(@import("formal/obligation.zig").lifecycleBlockReason(expected), candidate.artifactDecision().blocked.reason);
        }
        try testing.expectEqual(.lifecycle_custody_missing, overlaid.set.artifactDecision().blocked.reason);
        // Corrupt the captured native facts after the real preflight. Rebuilding
        // a report may not silently bind a different set of solver inputs.
        const entry = pass.lifecycle_entries.get(original_row.function_name) orelse return error.MissingEntryTest;
        try testing.expect(std.meta.eql(entry.dependency, original_row.lifecycle_dependency.?));
        const facts = entry.facts;
        const first_fact = facts[0];
        @constCast(facts)[0] = z3.z3_c.Z3_mk_true(pass.context.ctx);
        if (pass.buildSmtReport(module, source, &verified)) |accepted| {
            var unexpected = accepted;
            unexpected.deinit(testing.allocator);
            @constCast(facts)[0] = first_fact;
            return error.CorruptedLifecycleInputsAccepted;
        } else |err| try testing.expectEqual(error.LifecycleUseMismatch, err);
        @constCast(facts)[0] = first_fact;
        try session.validate();
        const slot = session.inputs.slots[0];
        const claim = session.inputs.inventory.claims[0];
        const global = session.projection.snapshot.operations[slot.global_ordinal];
        const attribute = mlir.oraOperationGetAttributeByName(global, mlir.oraStringRefCreate("type", 4));
        const ty = mlir.oraTypeAttrGetValue(attribute);
        const width = @import("ora_types").builtin.integerInfoByComptimeTypeId(claim.type_id.?).?.width;
        pass.encoder.resetFunctionState();
        try testing.expectError(error.LifecycleEntrySortMismatch, pass.encoder.lifecycleEntry(claim.root, ty, if (width == 256) 255 else 256, 0, 100));
        try testing.expectError(error.LifecycleEntryBoundsMismatch, pass.encoder.lifecycleEntry(claim.root, ty, width, 101, 100));
        _ = try pass.encoder.lifecycleEntry(claim.root, ty, width, 0, 100);
        try testing.expectError(error.LifecycleEntryAlreadyBound, pass.encoder.lifecycleEntry(claim.root, ty, width, 0, 100));
    }
}

test "SL4B every native obligation and kernel custody corruption blocks by name" {
    try lifecycleCustodyCorruptions("contract Guarded { storage var cap: MaxValue<u256, 100>; pub fn put(x: MaxValue<u256, 100>) { cap = x; } pub fn get() -> MaxValue<u256, 100> { return cap; } }");
}

test "E2a every native obligation and kernel custody corruption blocks by name" {
    try lifecycleCustodyCorruptions("comptime const std = @import(\"std\"); contract Guarded { storage var cap: MaxValue<u256, 100>; pub fn put(x: MaxValue<u256, 100>) requires(std.msg.sender() != std.constants.ZERO_ADDRESS) { cap = x; } pub fn get() -> MaxValue<u256, 100> { return cap; } }");
}

fn lifecycleCustodyCorruptions(source: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var compilation = try helpers.compileText(source);
    defer compilation.deinit();
    const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var output = std.Io.Writer.Allocating.init(testing.allocator);
    defer output.deinit();
    var session = try lifecycle_check.Session.init(testing.allocator, module, &pass, try lifecycleEnviron(arena.allocator()), &output.writer);
    defer session.deinit();
    const originals = try arena.allocator().dupe(data.NativeQuery, session.receipt.queries);
    if (session.inputs.callers.len != 0) {
        const captures = session.inputs.callers;
        const changed = try arena.allocator().dupe(data.CallerBinding, captures);
        session.inputs.callers = changed;
        for (0..4) |mutation| {
            @memcpy(changed, captures);
            switch (mutation) {
                0 => changed[0].hir_sha256[0] ^= 1,
                1 => changed[0].term_id += 1,
                2 => changed[0].operation_ordinal += 1,
                3 => session.inputs.callers = &.{},
                else => unreachable,
            }
            try testing.expectError(error.LifecycleNativeInputsMismatch, session.validate());
            session.inputs.callers = changed;
        }
        session.inputs.callers = captures;
    }
    const writable = @constCast(session.receipt.queries);
    for (originals, 0..) |original, index| {
        for (std.meta.tags(enum { failed, unknown, unknown_base, vacuous, no_hash, no_constraints, foreign_claim, foreign_function, foreign_event, foreign_digest, changed_hash })) |mutation| {
            writable[index] = original;
            defer writable[index] = original;
            const expected: anyerror = switch (mutation) {
                .failed => blk: {
                    writable[index].status = if (original.role == .nonvacuity) .unsat else .sat;
                    break :blk error.LifecycleQueryFailed;
                },
                .unknown => blk: {
                    writable[index].status = .unknown;
                    break :blk error.LifecycleQueryUnknown;
                },
                .unknown_base => blk: {
                    writable[index].base_status = .unknown;
                    break :blk error.LifecycleQueryUnknown;
                },
                .vacuous => blk: {
                    writable[index].base_status = .unsat;
                    break :blk error.LifecycleQueryVacuous;
                },
                .no_hash => blk: {
                    writable[index].smtlib_hash = 0;
                    break :blk error.LifecycleQueryMissing;
                },
                .no_constraints => blk: {
                    writable[index].constraint_count = 0;
                    break :blk error.LifecycleQueryMissing;
                },
                .foreign_claim => blk: {
                    writable[index].claim_index += 100;
                    break :blk error.ForeignLifecycleQuery;
                },
                .foreign_function => blk: {
                    writable[index].function_id = 10000;
                    break :blk error.ForeignLifecycleQuery;
                },
                .foreign_event => blk: {
                    writable[index].event_id = 10000;
                    break :blk error.ForeignLifecycleQuery;
                },
                .foreign_digest => blk: {
                    writable[index].function_vc_sha256 = @splat(99);
                    break :blk error.ForeignLifecycleQuery;
                },
                .changed_hash => blk: {
                    writable[index].smtlib_hash ^= 1;
                    break :blk error.LifecycleNativeCustodyMismatch;
                },
            };
            errdefer std.debug.print("SL4B native {d} {s} {s}\n", .{ index, @tagName(original.role), @tagName(mutation) });
            try testing.expectError(expected, session.validate());
        }
    }
    const query_slice = session.receipt.queries;
    session.receipt.queries = query_slice[1..];
    try testing.expectError(error.MissingLifecycleQuery, session.validate());
    session.receipt.queries = query_slice;
    writable[1] = writable[0];
    try testing.expectError(error.DuplicateLifecycleQuery, session.validate());
    writable[1] = originals[1];
    inline for (.{ "inputs_sha256", "targets_sha256", "proof_sha256", "checker_sha256" }, .{ error.LifecycleInputsMismatch, error.LifecycleTargetsMismatch, error.LifecycleProofMismatch, error.LifecycleCheckerMismatch }) |field, expected| {
        const original = @field(session.receipt.lean, field);
        @field(session.receipt.lean, field)[0] ^= 1;
        try testing.expectError(expected, session.validate());
        @field(session.receipt.lean, field) = original;
    }
    const native_digest = session.receipt.native_inputs_sha256;
    session.receipt.native_inputs_sha256[0] ^= 1;
    try testing.expectError(error.LifecycleNativeInputsMismatch, session.validate());
    session.receipt.native_inputs_sha256 = native_digest;
    var other = try helpers.compileText("contract Foreign { storage var cap: MaxValue<u256, 100>; pub fn get() -> MaxValue<u256, 100> { return cap; } }");
    defer other.deinit();
    session.module = (try other.db.lowerToHir(other.root_module_id)).module.raw_module;
    try testing.expectError(error.ForeignLifecycleCompilation, session.validate());
    session.module = module;
    const axioms = session.receipt.lean.axioms;
    session.receipt.lean.axioms = &.{"sorryAx"};
    try testing.expectError(error.LifecycleAxiomMismatch, session.validate());
    session.receipt.lean.axioms = axioms;
    const checker = session.receipt.lean.checker_source;
    session.receipt.lean.checker_source = "foreign checker";
    try testing.expectError(error.ForeignLifecycleCustody, session.validate());
    session.receipt.lean.checker_source = checker;
    try session.validate();
}

fn lifecycleEnviron(allocator: std.mem.Allocator) !std.process.Environ {
    var map = std.process.Environ.Map.init(allocator);
    defer map.deinit();
    const home = std.mem.span(std.c.getenv("HOME") orelse return error.LeanHomeMissing);
    try map.put("HOME", home);
    const inherited = if (std.c.getenv("PATH")) |path| std.mem.span(path) else "/usr/bin:/bin";
    const path = try std.fmt.allocPrint(allocator, "{s}/.elan/bin:{s}", .{ home, inherited });
    defer allocator.free(path);
    try map.put("PATH", path);
    return .{ .block = try map.createPosixBlock(allocator, .{}) };
}

test "SL4A producer returns independent queries and fresh kernel custody without authority" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const environ = try lifecycleEnviron(arena.allocator());
    for ([_][]const u8{ "in_range_percentage", "in_range_u8", "max_value_in_function", "max_value_u256", "max_value_u8" }) |name| {
        const source = try std.fmt.allocPrint(arena.allocator(), "ora-example/corpus/types/refinement/{s}.ora", .{name});
        var compilation = try helpers.compilePackage(source);
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var output = std.Io.Writer.Allocating.init(testing.allocator);
        defer output.deinit();
        var receipt = lifecycle_check.produce(testing.allocator, module, &pass, environ, &output.writer) catch |err| {
            std.debug.print("SL4A producer {s}: {s}\n{s}\n", .{ name, @errorName(err), output.written() });
            return err;
        };
        defer receipt.deinit();
        try testing.expect(receipt.queries.len != 0);
        for (receipt.queries) |query| try query.requireSuccess();
        for (receipt.lean.axioms) |axiom| try testing.expect(std.mem.eql(u8, axiom, "propext") or std.mem.eql(u8, axiom, "Quot.sound"));
        try testing.expect(!std.mem.allEqual(u8, &receipt.lean.inputs_sha256, 0));
        try testing.expect(!std.mem.allEqual(u8, &receipt.lean.checker_sha256, 0));
        var snapshot = try collector.collect(testing.allocator, module, &pass);
        defer snapshot.deinit();
        var projection = try collector.project(testing.allocator, module, &pass, snapshot.inventory);
        defer projection.deinit();
        try testing.expect(projection.canonical.set.artifactDecision() == .blocked);
    }
}

test "SL4A proof inputs bind every direct fragment root and retained guard" {
    const names = [_][]const u8{ "in_range_percentage", "in_range_u8", "max_value_in_function", "max_value_u256", "max_value_u8" };
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var roots: usize = 0;
    var claims: usize = 0;
    for (names) |name| {
        const source = try std.fmt.allocPrint(testing.allocator, "ora-example/corpus/types/refinement/{s}.ora", .{name});
        defer testing.allocator.free(source);
        var compilation = try helpers.compilePackage(source);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer snapshot.deinit();
        var projection = try collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory);
        defer projection.deinit();
        const inputs = collector.proofInputs(&projection) catch |err| {
            for (projection.snapshot.inventory.functions) |function| for (function.events) |event|
                std.debug.print("SL4A effect {s} {s} {d} {s}\n", .{ function.symbol, event.operation, event.ordinal, event.target orelse "?" });
            for (projection.canonical.set.function_summaries) |row| for (row.paths) |path| for (path.timeline) |event|
                std.debug.print("SL4A canonical {s} {s}\n", .{ row.owner.function.name, event.structural_key });
            return err;
        };
        try testing.expect(inputs.guards.len != 0);
        var context = try z3.Z3Context.init(testing.allocator);
        defer context.deinit();
        var adapter = canonical_z3.Adapter.init(&context, testing.allocator, projection.canonical.set);
        const queries = try adapter.checkLifecycle(inputs, pass.timeout_ms);
        defer testing.allocator.free(queries);
        try testing.expect(queries.len >= inputs.functions.len * inputs.slots.len * 2 + inputs.slots.len);
        for (queries) |query| try query.requireSuccess();
        roots += inputs.functions.len;
        claims += inputs.slots.len;
        try collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, inputs.inventory);
        try testing.expect(!std.mem.allEqual(u8, &(try inputs.sha256(testing.allocator)), 0));
        var changed = inputs;
        changed.slots = inputs.slots[1..];
        try testing.expectError(error.IncompleteLifecycleProofInputs, changed.sha256(testing.allocator));
        changed = inputs;
        changed.guards = &.{ inputs.guards[0], inputs.guards[0] };
        try testing.expectError(error.DuplicateLifecycleGuard, changed.sha256(testing.allocator));
        var targets = std.Io.Writer.Allocating.init(testing.allocator);
        defer targets.deinit();
        try emitter.writeProducerTargets(&targets.writer, testing.allocator, inputs, projection.canonical.set);
        try emitter.writeProducerProofs(&targets.writer, testing.allocator, inputs, projection.canonical.set);
        try targets.writer.writeAll("\n#print axioms Ora.Generated.Obligations.Lifecycle.lifecycleProof\n");
        lifecycleDataKernelCheck(targets.written()) catch |err| {
            const start = std.mem.indexOf(u8, targets.written(), "def root :") orelse 0;
            std.debug.print("SL4A target excerpt:\n{s}\n", .{targets.written()[start..@min(start + 900, targets.written().len)]});
            return err;
        };
    }
    try testing.expectEqual(@as(usize, 30), roots);
    try testing.expectEqual(@as(usize, 6), claims);
}

test "SL4A successful-prefix inputs leave unconditional setter safety failed" {
    var compilation = try helpers.compileText("contract Guarded { storage var cap: MaxValue<u256, 100>; pub fn put(x: MaxValue<u256, 100>) { cap = x; } }");
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    try testing.expect(hir.diagnostics.isEmpty());
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer snapshot.deinit();
    var projection = try collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory);
    defer projection.deinit();
    const inputs = try collector.proofInputs(&projection);
    try testing.expectEqual(@as(usize, 1), inputs.guards.len);
    var context = try z3.Z3Context.init(testing.allocator);
    defer context.deinit();
    var adapter = canonical_z3.Adapter.init(&context, testing.allocator, projection.canonical.set);
    const binding = inputs.functions[0];
    const checked = try adapter.checkFunctionSafety(binding.function_id, binding.function_vc_sha256, 100005);
    try testing.expectEqual(.failed, checked.query.result.?.status);
    try testing.expect(!checked.query.result.?.vacuous and !checked.query.result.?.vacuity_unknown);
    try testing.expect(checked.query.smtlib_hash != null and checked.query.smtlib_hash.? != 0);
    try testing.expectEqualSlices(u8, &binding.function_vc_sha256, &checked.function_vc_sha256);
    try testing.expect(projection.canonical.set.artifactDecision() == .blocked);
}

test "SL4A native failures stay named without any production fault injection" {
    const good: data.NativeQuery = .{ .role = .prefix, .claim_index = 0, .status = .unsat, .base_status = .sat, .smtlib_hash = 1, .constraint_count = 1 };
    try good.requireSuccess();
    const errors = [_]anyerror{ error.LifecycleQueryMissing, error.LifecycleQueryMissing, error.LifecycleQueryUnknown, error.LifecycleQueryUnknown, error.LifecycleQueryVacuous, error.LifecycleQueryFailed, error.LifecycleQueryFailed };
    for (errors, 0..) |expected, index| {
        var query = good;
        switch (index) {
            0 => query.smtlib_hash = 0,
            1 => query.constraint_count = 0,
            2 => query.status = .unknown,
            3 => query.base_status = .unknown,
            4 => query.base_status = .unsat,
            5 => query.status = .sat,
            6 => query.role = .nonvacuity,
            else => unreachable,
        }
        try testing.expectError(expected, query.requireSuccess());
    }
}

test "SL4A reached bad writes cannot be rescued by a later guard repair or false suffix" {
    const Mutation = enum { remove_guard, late_guard, changed_guard, repair, false_suffix };
    for ([_]Mutation{ .remove_guard, .late_guard, .changed_guard, .repair, .false_suffix }) |mutation| {
        const source = switch (mutation) {
            .repair => "contract Guarded { storage var cap: MaxValue<u256,100>; pub fn put(x: MaxValue<u256,100>) { cap = x; cap = 0; } }",
            .false_suffix => "contract Guarded { storage var cap: MaxValue<u256,100>; pub fn put(x: MaxValue<u256,100>) { cap = x; assert(false); } }",
            else => "contract Guarded { storage var cap: MaxValue<u256,100>; pub fn put(x: MaxValue<u256,100>) { cap = x; } }",
        };
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        const root = mlir.oraModuleGetOperation(hir.module.raw_module);
        const guard = firstOperation(root, "ora.refinement_guard") orelse return error.TestUnexpectedResult;
        const write = firstOperation(root, "ora.sstore") orelse return error.TestUnexpectedResult;
        if (mutation == .changed_guard) {
            const comparison = mlir.mlirOpResultGetOwner(mlir.oraOperationGetOperand(guard, 0));
            try testing.expectEqual(@as(usize, 2), mlir.oraOperationGetNumOperands(comparison));
            const reversed = [_]mlir.MlirValue{ mlir.oraOperationGetOperand(comparison, 1), mlir.oraOperationGetOperand(comparison, 0) };
            mlir.mlirOperationSetOperands(comparison, 2, &reversed);
        } else if (mutation == .late_guard) mlir.mlirOperationMoveAfter(guard, write) else mlir.mlirOperationRemoveFromParent(guard);
        defer if (mutation != .late_guard and mutation != .changed_guard) mlir.mlirOperationDestroy(guard);
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer snapshot.deinit();
        var projection = try collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory);
        defer projection.deinit();
        const inputs = try collector.proofInputs(&projection);
        var context = try z3.Z3Context.init(testing.allocator);
        defer context.deinit();
        var adapter = canonical_z3.Adapter.init(&context, testing.allocator, projection.canonical.set);
        const queries = try adapter.checkLifecycle(inputs, pass.timeout_ms);
        defer testing.allocator.free(queries);
        var bad_prefixes: usize = 0;
        for (queries) |query| {
            if (query.role != .prefix or query.status != .sat) continue;
            try testing.expectEqual(.sat, query.base_status);
            try testing.expectError(error.LifecycleQueryFailed, query.requireSuccess());
            try testing.expect(query.smtlib_hash != 0 and query.constraint_count != 0);
            bad_prefixes += 1;
        }
        try testing.expect(bad_prefixes != 0);
        var target = std.Io.Writer.Allocating.init(testing.allocator);
        defer target.deinit();
        if (mutation == .changed_guard) {
            // Fresh metadata cannot rescue a proof over the wrong guard body.
            try emitter.writeProducerTargets(&target.writer, testing.allocator, inputs, projection.canonical.set);
            var proof = std.Io.Writer.Allocating.init(testing.allocator);
            defer proof.deinit();
            try emitter.writeProducerProofs(&proof.writer, testing.allocator, inputs, projection.canonical.set);
            var arena = std.heap.ArenaAllocator.init(testing.allocator);
            defer arena.deinit();
            var output = std.Io.Writer.Allocating.init(testing.allocator);
            defer output.deinit();
            try testing.expectError(error.LeanProofCheckFailed, proof_check.checkLifecycleCustody(testing.allocator, hir.module.raw_module, &pass, .{
                .inputs_sha256 = try inputs.sha256(testing.allocator),
                .targets_sha256 = data.hash(target.written()),
                .proof_source = proof.written(),
                .theorem_name = "Ora.Generated.Obligations.Lifecycle.lifecycleProof",
            }, try lifecycleEnviron(arena.allocator()), &output.writer));
        } else try testing.expectError(error.UnsupportedLifecycleWriter, emitter.writeProducerTargets(&target.writer, testing.allocator, inputs, projection.canonical.set));
        try testing.expect(projection.canonical.set.artifactDecision() == .blocked);
    }
}

test "SL4A structural refusal never drops an unsupported root" {
    const Case = struct { source: []const u8, expected: anyerror };
    const cases = [_]Case{
        .{ .source = "contract C { storage var cap: MaxValue<u256,100>; pub fn init() { cap = 0; } pub fn get() -> u256 { return cap; } }", .expected = error.UnsupportedLifecycleRoot },
        .{ .source = "contract C { storage var cap: MaxValue<u256,100>; fn hidden() -> u256 { return cap; } pub fn get() -> u256 { return hidden(); } }", .expected = error.UnsupportedLifecycleEffect },
        .{ .source = "contract C { storage var cap: MinValue<u256,1>; pub fn get() -> u256 { return cap; } }", .expected = error.InvalidLifecycleBootstrap },
        .{ .source = "contract C { storage var cap: MaxValue<u256,100>; storage var values: map[u256,u256]; pub fn put(k:u256,x:u256) { values[k]=x; } }", .expected = error.LifecycleProjectionUnsupported },
    };
    for (cases) |case| {
        var compilation = try helpers.compileText(case.source);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer snapshot.deinit();
        if (case.expected == error.LifecycleProjectionUnsupported) {
            try testing.expectError(case.expected, collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory));
            continue;
        }
        var projection = try collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory);
        defer projection.deinit();
        try testing.expectEqual(projection.bindings.len, projection.canonical.set.function_summaries.len);
        try testing.expectError(case.expected, collector.proofInputs(&projection));
    }
}

test "SL4A false complete witness fails actual Z3 nonvacuity" {
    var compilation = try helpers.compileText("contract C { storage var cap: MaxValue<u256,100>; pub fn get() -> u256 { assert(false); return cap; } }");
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    try testing.expect(hir.diagnostics.isEmpty());
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer snapshot.deinit();
    var projection = try collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory);
    defer projection.deinit();
    const inputs = try collector.proofInputs(&projection);
    try testing.expectEqual(@as(usize, 0), inputs.guards.len); // An assertion is not a retained refinement guard.
    var context = try z3.Z3Context.init(testing.allocator);
    defer context.deinit();
    var adapter = canonical_z3.Adapter.init(&context, testing.allocator, projection.canonical.set);
    const queries = try adapter.checkLifecycle(inputs, pass.timeout_ms);
    defer testing.allocator.free(queries);
    var witnesses: usize = 0;
    for (queries) |query| if (query.role == .nonvacuity) {
        witnesses += 1;
        try testing.expectEqual(.unsat, query.status);
        try testing.expectError(error.LifecycleQueryVacuous, query.requireSuccess());
    };
    try testing.expectEqual(@as(usize, 1), witnesses);
}

test "SL4A absent return and unknown effect cannot enter the producer" {
    for ([_]bool{ false, true }) |unknown| {
        var compilation = try helpers.compileText("contract C { storage var cap: MaxValue<u8,100>; pub fn put(x:MaxValue<u8,100>) { cap=x; } }");
        defer compilation.deinit();
        const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
        const root = mlir.oraModuleGetOperation(module);
        const terminal = firstOperation(root, "ora.return") orelse return error.TestUnexpectedResult;
        if (unknown) {
            var state = mlir.mlirOperationStateGet(mlir.oraStringRefCreate("ora.unknown_effect", 18), mlir.mlirOperationGetLocation(terminal));
            const operation = mlir.mlirOperationCreate(&state);
            try testing.expect(!mlir.oraOperationIsNull(operation));
            mlir.mlirBlockInsertOwnedOperationBefore(mlir.mlirOperationGetBlock(terminal), terminal, operation);
        } else {
            mlir.mlirOperationRemoveFromParent(terminal);
            mlir.mlirOperationDestroy(terminal);
        }
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, module, &pass);
        defer snapshot.deinit();
        try testing.expectError(error.LifecycleProjectionUnsupported, collector.project(testing.allocator, module, &pass, snapshot.inventory));
    }
}

test "SL4A fresh target custody rejects stale identities wrong bodies and forbidden axioms" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const environ = try lifecycleEnviron(allocator);
    var compilation = try helpers.compileText("contract C { storage var cap: MaxValue<u8,100>; pub fn get() -> u8 { return cap; } }");
    defer compilation.deinit();
    const module = (try compilation.db.lowerToHir(compilation.root_module_id)).module.raw_module;
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, module, &pass);
    defer snapshot.deinit();
    var projection = try collector.project(testing.allocator, module, &pass, snapshot.inventory);
    defer projection.deinit();
    const inputs = try collector.proofInputs(&projection);
    var targets = std.Io.Writer.Allocating.init(allocator);
    try emitter.writeProducerTargets(&targets.writer, allocator, inputs, projection.canonical.set);
    var proof = std.Io.Writer.Allocating.init(allocator);
    try emitter.writeProducerProofs(&proof.writer, allocator, inputs, projection.canonical.set);
    const good: proof_check.LifecycleCustodyInput = .{ .inputs_sha256 = try inputs.sha256(allocator), .targets_sha256 = data.hash(targets.written()), .proof_source = proof.written(), .theorem_name = "Ora.Generated.Obligations.Lifecycle.lifecycleProof" };
    var output = std.Io.Writer.Allocating.init(allocator);
    var checked = try proof_check.checkLifecycleCustody(testing.allocator, module, &pass, good, environ, &output.writer);
    defer checked.deinit();
    try testing.expectEqualSlices(u8, &good.targets_sha256, &checked.targets_sha256);
    try testing.expectEqualSlices(u8, &data.hash(good.proof_source), &checked.proof_sha256);
    const Case = enum { inputs_digest, targets_digest, absent, wrong_body, sorry, axiom, missing_theorem, duplicate, transplant };
    for ([_]Case{ .inputs_digest, .targets_digest, .absent, .wrong_body, .sorry, .axiom, .missing_theorem, .duplicate, .transplant }) |case| {
        var input = good;
        var expected: anyerror = error.LeanProofCheckFailed;
        switch (case) {
            .inputs_digest => {
                input.inputs_sha256[0] ^= 1;
                expected = error.LifecycleInputsMismatch;
            },
            .targets_digest => {
                input.targets_sha256[0] ^= 1;
                expected = error.LifecycleTargetsMismatch;
            },
            .absent => {
                input.proof_source = "";
                expected = error.LifecycleProofMissing;
            },
            .wrong_body => input.proof_source = "theorem wrong : True := True.intro\n",
            .sorry => input.proof_source = "theorem wrong : Ora.Generated.Obligations.Lifecycle.emittedLifecycle := by sorry\n",
            .axiom => input.proof_source = "axiom untrusted : Ora.Generated.Obligations.Lifecycle.emittedLifecycle\ntheorem wrong : Ora.Generated.Obligations.Lifecycle.emittedLifecycle := untrusted\n",
            .missing_theorem => input.theorem_name = "absentProof",
            .duplicate => input.proof_source = try std.fmt.allocPrint(allocator, "{s}\n{s}", .{ good.proof_source, good.proof_source }),
            .transplant => input.proof_source = "namespace Foreign\ndef emittedLifecycle := True\ntheorem wrong : emittedLifecycle := True.intro\nend Foreign\n",
        }
        if (case == .wrong_body or case == .sorry or case == .axiom) input.theorem_name = "wrong";
        if (case == .transplant) input.theorem_name = "Foreign.wrong";
        const result = proof_check.checkLifecycleCustody(testing.allocator, module, &pass, input, environ, &output.writer);
        if (result) |receipt_value| {
            var receipt = receipt_value;
            receipt.deinit();
            return error.TestUnexpectedResult;
        } else |err| {
            if (err != expected) std.debug.print("SL4A custody {s}: expected {s}, got {s}\n{s}\n", .{ @tagName(case), @errorName(expected), @errorName(err), output.written() });
            try testing.expectEqual(expected, err);
        }
    }
}

test "SL1 lifecycle inventory records all eight goal sources without a grant" {
    const sources = [_][]const u8{
        "ora-example/corpus/types/refinement/in_range_percentage.ora",
        "ora-example/corpus/types/refinement/in_range_u8.ora",
        "ora-example/corpus/types/refinement/max_value_in_function.ora",
        "ora-example/corpus/types/refinement/max_value_u256.ora",
        "ora-example/corpus/types/refinement/max_value_u8.ora",
        "ora-example/refinements/dispatcher_refinement_e2e.ora",
        "ora-example/refinements/patterns/supply_cap.ora",
        "ora-example/corpus/patterns/kitchen_sink.ora",
    };
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    for (sources, 0..) |source, index| {
        var compilation = try helpers.compilePackage(source);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        var snapshot = collector.collect(testing.allocator, hir.module.raw_module, &pass) catch |err| {
            std.debug.print("SL1 inventory {s}: {s}\n", .{ source, @errorName(err) });
            return err;
        };
        defer snapshot.deinit();
        const inv = snapshot.inventory;
        try testing.expect(inv.functions.len != 0);
        if (index == sources.len - 1) {
            try testing.expectEqual(@as(usize, 0), inv.claims.len);
        } else {
            try testing.expect(inv.claims.len != 0);
            var supported: usize = 0;
            for (inv.claims, 0..) |claim, claim_index| {
                if (claim.refusal != null) continue;
                supported += 1;
                try testing.expect(claim.zero_base);
                var module = std.Io.Writer.Allocating.init(testing.allocator);
                defer module.deinit();
                try emitter.writeClaim(&module.writer, testing.allocator, inv, claim_index);
                try testing.expect(std.mem.indexOf(u8, module.written(), "candidateClaim") != null);
                try testing.expect(std.mem.indexOf(u8, module.written(), "theorem") == null);
            }
            try testing.expect(supported != 0);
        }
        try collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, inv);
    }
}

test "SL1 lifecycle inventory compares submitted rows against fresh HIR" {
    var compilation = try helpers.compileText(
        "contract Census { storage var cap: MaxValue<u256, 100>; pub fn init() { cap = 5; } fn hidden(x: MaxValue<u256, 100>) { if (x > 0) { cap = x; } } pub fn put(x: MaxValue<u256, 100>) { hidden(x); } pub fn get() -> u256 { return cap; } }",
    );
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    try testing.expect(hir.diagnostics.isEmpty());
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer snapshot.deinit();
    const original = snapshot.inventory;
    try testing.expectEqual(@as(usize, 1), original.claims.len);
    try testing.expectEqual(@as(u256, 100), original.claims[0].bounds.?.maximum);
    var constructors: usize = 0;
    var writes: usize = 0;
    var hidden_runtime = false;
    for (original.functions) |function| {
        if (function.constructor) constructors += 1;
        if (std.mem.eql(u8, function.symbol, "hidden") and function.runtime) hidden_runtime = true;
        for (function.events) |event| {
            if (std.mem.eql(u8, event.operation, "ora.sstore")) {
                writes += 1;
                try testing.expectEqualStrings("cap", event.target.?);
            }
        }
    }
    try testing.expectEqual(@as(usize, 1), constructors);
    try testing.expect(writes >= 2);
    try testing.expect(hidden_runtime);
    var changed = original;
    changed.functions = original.functions[1..];
    try testing.expectError(error.LifecycleInventoryMismatch, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, changed));
    changed = original;
    var claim = original.claims[0];
    claim.bounds.?.maximum = 101;
    changed.claims = &.{claim};
    try testing.expectError(error.LifecycleInventoryMismatch, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, changed));
    claim = original.claims[0];
    claim.owner = "module/contract:Foreign";
    changed.claims = &.{claim};
    try testing.expectError(error.LifecycleInventoryMismatch, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, changed));
    changed.claims = &.{ original.claims[0], original.claims[0] };
    try testing.expectError(error.DuplicateLifecycleClaim, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, changed));
    changed = original;
    const functions = try testing.allocator.dupe(data.Function, original.functions);
    defer testing.allocator.free(functions);
    changed.functions = functions;
    functions[0].events = &.{};
    functions[0].hir_sha256[0] ^= 1;
    try testing.expectError(error.LifecycleInventoryMismatch, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, changed));
    // Each completeness field fails independently; a body hash cannot cover a
    // forged owner, omitted nested effect, or a changed constructor flag.
    const writer = found: {
        for (original.functions, 0..) |function, i| {
            for (function.events) |event| if (std.mem.eql(u8, event.operation, "ora.sstore")) break :found i;
        }
        return error.TestUnexpectedResult;
    };
    for (0..7) |mutation| {
        @memcpy(functions, original.functions);
        var events = try testing.allocator.dupe(data.Event, functions[writer].events);
        defer testing.allocator.free(events);
        switch (mutation) {
            0 => functions[writer].owner = "foreign/owner",
            1 => functions[writer].runtime = !functions[writer].runtime,
            2 => functions[writer].constructor = !functions[writer].constructor,
            3 => functions[writer].events = &.{},
            4 => functions[writer].hir_sha256[0] ^= 1,
            5 => {
                events[0].hir_sha256[0] ^= 1;
                functions[writer].events = events;
            },
            6 => {
                events[0].target = "foreign_slot";
                functions[writer].events = events;
            },
            else => unreachable,
        }
        try testing.expectError(error.LifecycleInventoryMismatch, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, changed));
    }
    changed = original;
    changed.functions = &.{ original.functions[0], original.functions[0] };
    try testing.expectError(error.AmbiguousLifecycleFunction, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, changed));
    changed.functions = &.{};
    changed.claims = &.{};
    try testing.expectError(error.LifecycleInventoryMismatch, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, changed));
    try testing.expectError(error.MissingLifecycleModule, collector.collect(testing.allocator, .{ .ptr = null }, &pass));
    pass.filter_function_name = "get";
    try testing.expectError(error.IncompleteRuntimeInventory, collector.collect(testing.allocator, hir.module.raw_module, &pass));
}

fn firstOperation(op: mlir.MlirOperation, expected: []const u8) ?mlir.MlirOperation {
    const name = mlir.oraOperationGetName(op);
    defer if (name.data != null) mlir.oraStringRefFree(name);
    if (name.data == null) return null;
    if (std.mem.eql(u8, name.data[0..name.length], expected)) return op;
    for (0..@intCast(mlir.oraOperationGetNumRegions(op))) |i| {
        var block = mlir.oraRegionGetFirstBlock(mlir.oraOperationGetRegion(op, i));
        while (!mlir.oraBlockIsNull(block)) : (block = mlir.oraBlockGetNextInRegion(block)) {
            var child = mlir.oraBlockGetFirstOperation(block);
            while (!mlir.oraOperationIsNull(child)) : (child = mlir.oraOperationGetNextInBlock(child)) {
                if (firstOperation(child, expected)) |found| return found;
            }
        }
    }
    return null;
}

test "SL1 live HIR mutations invalidate census and preserve unresolved-call refusal" {
    var compilation = try helpers.compileText("contract Fresh { storage var cap: MaxValue<u8, 100>; fn hidden(x: u8) { cap = x; } pub fn put(x: u8) { hidden(x); } }");
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    try testing.expect(hir.diagnostics.isEmpty());
    const root = mlir.oraModuleGetOperation(hir.module.raw_module);
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var before = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer before.deinit();
    const call = firstOperation(root, "func.call") orelse return error.TestUnexpectedResult;
    const context = mlir.mlirOperationGetContext(call);
    mlir.oraOperationSetAttributeByName(call, mlir.oraStringRefCreate("callee", 6), mlir.mlirFlatSymbolRefAttrGet(context, mlir.oraStringRefCreate("missing", 7)));
    try testing.expectError(error.LifecycleInventoryMismatch, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, before.inventory));
    var changed = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer changed.deinit();
    var unresolved = false;
    for (changed.inventory.functions) |function| {
        if (std.mem.eql(u8, function.symbol, "hidden")) try testing.expect(!function.runtime);
        for (function.events) |event| if (event.kind == .call) {
            try testing.expectEqual(.unresolved_call, event.refusal.?);
            unresolved = true;
        };
    }
    try testing.expect(unresolved);
    const global = firstOperation(root, "ora.global") orelse return error.TestUnexpectedResult;
    const integer_type = mlir.mlirIntegerTypeGet(context, 256);
    mlir.oraOperationSetAttributeByName(global, mlir.oraStringRefCreate("ora.compiler_type_id", 20), mlir.mlirIntegerAttrGet(integer_type, 6));
    var wrong_width = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer wrong_width.deinit();
    try testing.expectEqual(data.Refusal.width_mismatch, wrong_width.inventory.claims[0].refusal.?);
    mlir.oraOperationSetAttributeByName(global, mlir.oraStringRefCreate("ora.compiler_type_id", 20), mlir.mlirIntegerAttrGet(integer_type, 1));
    mlir.oraOperationSetAttributeByName(global, mlir.oraStringRefCreate("init", 4), mlir.mlirIntegerAttrGet(integer_type, 5));
    var initializer = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer initializer.deinit();
    try testing.expectEqual(data.Refusal.unsupported_initialization, initializer.inventory.claims[0].refusal.?);
    _ = mlir.mlirOperationRemoveAttributeByName(global, mlir.oraStringRefCreate("ora.compiler_type_id", 20));
    var missing = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer missing.deinit();
    try testing.expectEqual(data.Refusal.missing_type, missing.inventory.claims[0].refusal.?);
    _ = mlir.mlirOperationRemoveAttributeByName(global, mlir.oraStringRefCreate("type", 4));
    try testing.expectError(error.InvalidLifecycleType, collector.collect(testing.allocator, hir.module.raw_module, &pass));
}

test "SL1 imported callee cannot be omitted and external effects are not frames" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "dep.ora", .data = "pub fn helper(x: u256) -> u256 { return x; }" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "main.ora", .data = "comptime const dep = @import(\"./dep.ora\"); contract Imported { storage var cap: MaxValue<u256,100>; pub fn put(x:u256) { cap = dep.helper(x); } }" });
    const path = try tmp.dir.realPathFileAlloc(testing.io, "main.ora", testing.allocator);
    defer testing.allocator.free(path);
    var compilation = try helpers.compilePackage(path);
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    try testing.expect(hir.diagnostics.isEmpty());
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer snapshot.deinit();
    const imported = for (snapshot.inventory.functions, 0..) |function, i| {
        if (std.mem.endsWith(u8, function.module_path, "dep.ora") and function.runtime) break i;
    } else return error.TestUnexpectedResult;
    const functions = try testing.allocator.dupe(data.Function, snapshot.inventory.functions);
    defer testing.allocator.free(functions);
    functions[imported].events = &.{};
    functions[imported].owner = "invented";
    var forged = snapshot.inventory;
    forged.functions = functions;
    try testing.expectError(error.LifecycleInventoryMismatch, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, forged));

    var external = try helpers.compilePackage("ora-example/smt/modifies/pass_staticcall_modifies_empty_frame.ora");
    defer external.deinit();
    const external_hir = try external.db.lowerToHir(external.root_module_id);
    try testing.expect(external_hir.diagnostics.isEmpty());
    var external_inventory = try collector.collect(testing.allocator, external_hir.module.raw_module, &pass);
    defer external_inventory.deinit();
    var refused = false;
    for (external_inventory.inventory.functions) |function| for (function.events) |event| {
        if (std.mem.eql(u8, event.operation, "ora.external_call")) {
            try testing.expectEqual(.external_interference, event.refusal.?);
            refused = true;
        }
        if (event.kind == .unknown) try testing.expectEqual(.unknown_effect, event.refusal.?);
    };
    try testing.expect(refused);
}

test "SL1 exact wide signed and unsupported type data is never widened" {
    const source = "contract Types { storage var wide: InRange<u256, 25108406941546723056364004793593481054836439088298861789185, 50216813883093446113068291954107900573173146272176910893061>; storage var narrow: MaxValue<i128, 100>; storage var unsupported: NonZeroAddress; pub fn raw() -> u256 { return wide; } }";
    var compilation = try helpers.compileText(source);
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    try testing.expect(hir.diagnostics.isEmpty());
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer snapshot.deinit();
    try testing.expectEqual(@as(usize, 3), snapshot.inventory.claims.len);
    try testing.expectEqual(@as(u256, 25108406941546723056364004793593481054836439088298861789185), snapshot.inventory.claims[0].bounds.?.minimum);
    try testing.expectEqual(@as(u256, 50216813883093446113068291954107900573173146272176910893061), snapshot.inventory.claims[0].bounds.?.maximum);
    try testing.expectEqual(data.Refusal.unsupported_type, snapshot.inventory.claims[2].refusal.?);
    var output = std.Io.Writer.Allocating.init(testing.allocator);
    defer output.deinit();
    try emitter.writeClaim(&output.writer, testing.allocator, snapshot.inventory, 1);
    try testing.expect(std.mem.indexOf(u8, output.written(), ".signed .w128") != null);
    try testing.expect(std.mem.indexOf(u8, output.written(), "module/contract:Types/slot:narrow") != null);
}

test "SL1 lifecycle inventory refuses unresolved types and keeps actual initialization" {
    const source = "contract Initial { storage var slot: MinValue<u256, 1> = 5; pub fn raw() -> u256 { return slot; } }";
    var compilation = try helpers.compileText(source);
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    try testing.expect(hir.diagnostics.isEmpty());
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer snapshot.deinit();
    try testing.expect(snapshot.inventory.claims[0].zero_base);
    try testing.expectEqual(@as(u256, 1), snapshot.inventory.claims[0].bounds.?.minimum);
    var changed = snapshot.inventory;
    var claim = changed.claims[0];
    claim.type_id = 0;
    changed.claims = &.{claim};
    try testing.expectError(error.InvalidLifecycleType, changed.validate());
    claim = snapshot.inventory.claims[0];
    claim.refusal = .unsupported_type;
    changed.claims = &.{claim};
    var output = std.Io.Writer.Allocating.init(testing.allocator);
    defer output.deinit();
    try testing.expectError(error.UnsupportedLifecycleClaim, emitter.writeClaim(&output.writer, testing.allocator, changed, 0));
}

test "SL1 emitted exact claim data kernel checks and invalid zero does not" {
    for ([_]bool{ false, true }) |bad| {
        const source = if (bad)
            "contract KernelClaim { storage var cap: MinValue<u8, 1>; pub fn get() -> u8 { return cap; } }"
        else
            "contract KernelClaim { storage var cap: MaxValue<u8, 100>; pub fn get() -> u8 { return cap; } }";
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer snapshot.deinit();
        var output = std.Io.Writer.Allocating.init(testing.allocator);
        defer output.deinit();
        try emitter.writeClaim(&output.writer, testing.allocator, snapshot.inventory, 0);
        try output.writer.writeAll(
            "open Ora.Generated.LifecycleInputs\n" ++
                "theorem zero_check : candidateClaim.holds zeroAtClaim := by\n",
        );
        try output.writer.writeAll(if (bad) "  change (1 : Nat) ≤ 0\n  decide\n" else "  change (0 : Nat) ≤ 100\n  decide\n");
        if (!bad) try output.writer.writeAll("#print axioms zero_check\n");
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "claim.lean", .data = output.written() });
        const path = try tmp.dir.realPathFileAlloc(testing.io, "claim.lean", testing.allocator);
        defer testing.allocator.free(path);
        const home = std.c.getenv("HOME") orelse return error.LeanHomeMissing;
        const inherited_path = std.c.getenv("PATH") orelse return error.LeanPathMissing;
        const path_env = try std.fmt.allocPrint(testing.allocator, "PATH={s}/.elan/bin:{s}", .{ std.mem.span(home), std.mem.span(inherited_path) });
        defer testing.allocator.free(path_env);
        var io = std.Io.Threaded.init(testing.allocator, .{ .async_limit = .nothing, .concurrent_limit = .nothing });
        defer io.deinit();
        const run = try std.process.run(testing.allocator, io.io(), .{
            .argv = &.{ "/usr/bin/env", path_env, "lake", "env", "lean", path },
            .cwd = .{ .path = "formal" },
            .stdout_limit = .limited(1024 * 1024),
            .stderr_limit = .limited(1024 * 1024),
        });
        defer testing.allocator.free(run.stdout);
        defer testing.allocator.free(run.stderr);
        errdefer std.debug.print("SL1 kernel bad={}\n{s}\n{s}", .{ bad, run.stdout, run.stderr });
        try testing.expect(run.term == .exited);
        try testing.expectEqual(@as(u8, if (bad) 1 else 0), run.term.exited);
        if (bad) {
            try testing.expect(std.mem.indexOf(u8, run.stdout, "false") != null);
        } else {
            try testing.expect(std.mem.indexOf(u8, run.stdout, "zero_check") != null);
            try testing.expect(std.mem.indexOf(u8, run.stdout, "sorryAx") == null);
            try testing.expect(std.mem.indexOf(u8, run.stdout, "Classical") == null);
        }
    }
}

test "SL2A explicit fresh roots bind refined storage bodies without granting authority" {
    for ([_][]const u8{ "u8", "u256" }) |width| {
        const source = try std.fmt.allocPrint(
            testing.allocator,
            "contract Roots {{ storage var cap: MaxValue<{s}, 100>; pub fn init() {{ cap = 5; }} pub fn put(x: MaxValue<{s}, 100>) {{ cap = x; }} pub fn get() -> MaxValue<{s}, 100> {{ return cap; }} }}",
            .{ width, width, width },
        );
        defer testing.allocator.free(source);
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer snapshot.deinit();
        var projected = try collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory);
        defer projected.deinit();
        try testing.expectEqual(@as(usize, 3), projected.bindings.len);
        try testing.expect(projected.canonical.set.artifactDecision() == .blocked);
        try testing.expectEqualStrings("cap", projected.snapshot.inventory.claims[0].root);
        var output = std.Io.Writer.Allocating.init(testing.allocator);
        defer output.deinit();
        try emitter.writeProjection(&output.writer, testing.allocator, projected.snapshot.inventory, projected.canonical.set, projected.bindings);
        for (projected.bindings) |binding| {
            const digest = try canonical_lean.functionVcSha256(projected.canonical.set, binding.function_id);
            try testing.expectEqualSlices(u8, &digest, &binding.function_vc_sha256);
            try testing.expect(std.mem.indexOf(u8, output.written(), &std.fmt.bytesToHex(digest, .lower)) != null);
        }
        try testing.expect(std.mem.indexOf(u8, output.written(), "lifecycleInventorySha256") != null);
        try testing.expect(std.mem.indexOf(u8, output.written(), "def emittedCallCustody_1") != null);
        try testing.expect(std.mem.indexOf(u8, output.written(), "sorry") == null);
        var ordinary = try canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true });
        defer ordinary.deinit();
        try testing.expectEqual(@as(usize, 0), ordinary.set.function_summaries.len);
        try lifecycleDataKernelCheck(output.written());
    }
}

fn lifecycleDataKernelCheck(source: []const u8) !void {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "projection.lean", .data = source });
    const path = try tmp.dir.realPathFileAlloc(testing.io, "projection.lean", testing.allocator);
    defer testing.allocator.free(path);
    const home = std.c.getenv("HOME") orelse return error.LeanHomeMissing;
    const executable = try std.fmt.allocPrint(testing.allocator, "{s}/.elan/bin/lake", .{std.mem.span(home)});
    defer testing.allocator.free(executable);
    var io = std.Io.Threaded.init(testing.allocator, .{ .async_limit = .nothing, .concurrent_limit = .nothing });
    defer io.deinit();
    const run = try std.process.run(testing.allocator, io.io(), .{ .argv = &.{ executable, "env", "lean", path }, .cwd = .{ .path = "formal" }, .stdout_limit = .limited(1024 * 1024), .stderr_limit = .limited(1024 * 1024) });
    defer testing.allocator.free(run.stdout);
    defer testing.allocator.free(run.stderr);
    errdefer std.debug.print("SL2A emitted data kernel check:\n{s}\n{s}", .{ run.stdout, run.stderr });
    try testing.expect(run.term == .exited);
    try testing.expectEqual(@as(u8, 0), run.term.exited);
}

test "SL2A roots reject absent duplicate foreign and cross-owner selection" {
    var compilation = try helpers.compileText("contract Owner { storage var cap: MaxValue<u8, 100>; pub fn put(x: MaxValue<u8, 100>) { cap = x; } pub fn get() -> u8 { return cap; } }");
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer snapshot.deinit();
    const op = snapshot.function_ops[0];
    try testing.expectError(error.MissingLifecycleRoots, canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = &.{} }));
    try testing.expectError(error.MissingLifecycleRoots, canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .lifecycle_roots = &.{op} }));
    try testing.expectError(error.DuplicateLifecycleRoot, canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = &.{ op, op } }));
    try testing.expectError(error.ForeignLifecycleRoot, canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = &.{.{ .ptr = null }} }));
    var foreign = try helpers.compileText("contract Foreign { pub fn get() -> u8 { return 0; } }");
    defer foreign.deinit();
    const foreign_hir = try foreign.db.lowerToHir(foreign.root_module_id);
    const foreign_op = firstOperation(mlir.oraModuleGetOperation(foreign_hir.module.raw_module), "func.func").?;
    try testing.expectError(error.ForeignLifecycleRoot, canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = &.{foreign_op} }));
    var ambiguous = try helpers.compileText("contract A { storage var cap: MaxValue<u8, 100>; pub fn a() -> u8 { return cap; } } contract B { storage var cap: MaxValue<u8, 100>; pub fn b() -> u8 { return cap; } }");
    defer ambiguous.deinit();
    const ambiguous_hir = try ambiguous.db.lowerToHir(ambiguous.root_module_id);
    var ambiguous_snapshot = try collector.collect(testing.allocator, ambiguous_hir.module.raw_module, &pass);
    defer ambiguous_snapshot.deinit();
    try testing.expectError(error.LifecycleOwnerUnsupported, collector.project(testing.allocator, ambiguous_hir.module.raw_module, &pass, ambiguous_snapshot.inventory));
}

test "SL2A fresh inventory and semantic digest both reject binding mutations" {
    var compilation = try helpers.compileText("contract Bound { storage var cap: MaxValue<u8, 100>; pub fn put(x: MaxValue<u8, 100>) { cap = x; } pub fn get() -> u8 { return cap; } }");
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer snapshot.deinit();
    var projected = try collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory);
    defer projected.deinit();
    var omitted = snapshot.inventory;
    omitted.functions = omitted.functions[1..];
    try testing.expectError(error.LifecycleInventoryMismatch, collector.project(testing.allocator, hir.module.raw_module, &pass, omitted));
    const functions = try testing.allocator.dupe(data.Function, snapshot.inventory.functions);
    defer testing.allocator.free(functions);
    var changed = snapshot.inventory;
    changed.functions = functions;
    for (0..4) |mutation| {
        @memcpy(functions, snapshot.inventory.functions);
        switch (mutation) {
            0 => functions[0].owner = "module/contract:Foreign/function:put",
            1 => functions[0].runtime = false,
            2 => functions[0].hir_sha256[0] ^= 1,
            3 => functions[0].events = &.{},
            else => unreachable,
        }
        try testing.expectError(error.LifecycleInventoryMismatch, collector.project(testing.allocator, hir.module.raw_module, &pass, changed));
    }
    try testing.expectError(error.MissingLifecycleBinding, data.validateBindings(snapshot.inventory, projected.bindings[1..]));
    const bindings = try testing.allocator.dupe(data.FunctionBinding, projected.bindings);
    defer testing.allocator.free(bindings);
    var output = std.Io.Writer.Allocating.init(testing.allocator);
    defer output.deinit();
    bindings[0].function_vc_sha256[0] ^= 1;
    try testing.expectError(error.LifecycleDigestMismatch, emitter.writeProjection(&output.writer, testing.allocator, projected.snapshot.inventory, projected.canonical.set, bindings));
    try testing.expectEqual(@as(usize, 0), output.written().len);
    @memcpy(bindings, projected.bindings);
    bindings[1].function_id = bindings[0].function_id;
    try testing.expectError(error.DuplicateLifecycleBinding, data.validateBindings(snapshot.inventory, bindings));
    @memcpy(bindings, projected.bindings);
    bindings[0].function_ordinal = std.math.maxInt(u32);
    try testing.expectError(error.ForeignLifecycleBinding, data.validateBindings(snapshot.inventory, bindings));
    pass.filter_function_name = "get";
    try testing.expectError(error.IncompleteRuntimeInventory, collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory));
}

test "SL2A storage metadata is exact and stale HIR cannot reuse a binding" {
    var compilation = try helpers.compileText("contract Metadata { storage var cap: MaxValue<u8, 100>; pub fn get() -> u8 { return cap; } }");
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    const root = mlir.oraModuleGetOperation(hir.module.raw_module);
    const global = firstOperation(root, "ora.global").?;
    const context = mlir.mlirOperationGetContext(global);
    const attr_name = mlir.oraStringRefCreate("ora.compiler_type_id", 20);
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var original = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer original.deinit();
    for ([_]u32{ 6, 0 }) |id| {
        if (id == 0) {
            try testing.expect(mlir.mlirOperationRemoveAttributeByName(global, attr_name));
        } else mlir.oraOperationSetAttributeByName(global, attr_name, mlir.mlirIntegerAttrGet(mlir.mlirIntegerTypeGet(context, 256), id));
        try testing.expectError(error.LifecycleInventoryMismatch, collector.project(testing.allocator, hir.module.raw_module, &pass, original.inventory));
        var fresh = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer fresh.deinit();
        try testing.expectEqual(if (id == 0) data.Refusal.missing_type else data.Refusal.width_mismatch, fresh.inventory.claims[0].refusal.?);
        try testing.expectError(error.LifecycleProjectionUnsupported, collector.project(testing.allocator, hir.module.raw_module, &pass, fresh.inventory));
        var rows = try canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = fresh.function_ops });
        defer rows.deinit();
        const reason = if (id == 0) "LifecycleStorageTypeMissing" else "LifecycleStorageWidthMismatch";
        const named = for (rows.set.diagnostics) |diagnostic| {
            if (std.mem.indexOf(u8, diagnostic.message, reason) != null) break true;
        } else false;
        try testing.expect(named);
    }
}

test "SL2A private and imported dependencies remain in the fresh binding set" {
    for ([_]bool{ false, true }) |imported| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "dep.ora", .data = "pub fn helper(x: u256) -> u256 { return x; }" });
        const source = if (imported)
            "comptime const dep = @import(\"./dep.ora\"); contract Imported { storage var cap: MaxValue<u256,100>; pub fn put(x:u256) { cap = dep.helper(x); } }"
        else
            "contract Private { storage var cap: MaxValue<u256,100>; fn helper(x: MaxValue<u256,100>) -> u256 { cap = x; return x; } pub fn put(x:MaxValue<u256,100>) -> u256 { return helper(x); } }";
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "main.ora", .data = source });
        const path = try tmp.dir.realPathFileAlloc(testing.io, "main.ora", testing.allocator);
        defer testing.allocator.free(path);
        var compilation = try helpers.compilePackage(path);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer snapshot.deinit();
        var projected = try collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory);
        defer projected.deinit();
        const helper = for (snapshot.inventory.functions) |function| {
            if (std.mem.eql(u8, function.symbol, "helper") or std.mem.endsWith(u8, function.module_path, "dep.ora")) break function;
        } else return error.TestUnexpectedResult;
        try testing.expect(helper.runtime);
        const bound = for (projected.bindings) |binding| {
            if (binding.function_ordinal == helper.ordinal) break true;
        } else false;
        try testing.expect(bound);
        try testing.expect(projected.canonical.set.artifactDecision() == .blocked);
    }
}

test "SL3A and E2a unchanged source census pins exact caller projection without authority" {
    const sources = [_][]const u8{
        "ora-example/corpus/types/refinement/in_range_percentage.ora",
        "ora-example/corpus/types/refinement/in_range_u8.ora",
        "ora-example/corpus/types/refinement/max_value_in_function.ora",
        "ora-example/corpus/types/refinement/max_value_u256.ora",
        "ora-example/corpus/types/refinement/max_value_u8.ora",
        "ora-example/refinements/dispatcher_refinement_e2e.ora",
        "ora-example/refinements/patterns/supply_cap.ora",
    };
    var total: usize = 0;
    var projected_count: usize = 0;
    var boolean_count: usize = 0;
    var whole_count: usize = 0;
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    for (sources) |source| {
        var compilation = try helpers.compilePackage(source);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer snapshot.deinit();
        for (snapshot.inventory.functions, snapshot.function_ops) |function, op| {
            if (!function.runtime and !function.constructor) continue;
            total += 1;
            var rows = canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = &.{op} }) catch |err| {
                std.debug.print("SL2A_CENSUS {s} {s} REFUSED {s}\n", .{ source, function.symbol, @errorName(err) });
                continue;
            };
            defer rows.deinit();
            if (rows.set.hasBlockingDiagnostic()) {
                for (rows.set.diagnostics) |diagnostic| if (diagnostic.blocks_artifacts)
                    std.debug.print("SL2A_CENSUS {s} {s} REFUSED {s}\n", .{ source, function.symbol, diagnostic.message });
            } else {
                try testing.expect(rows.set.function_summaries.len != 0);
                var output = std.Io.Writer.Allocating.init(testing.allocator);
                defer output.deinit();
                canonical_lean.writeCallCustodyModule(&output.writer, rows.set, "Ora.Generated.SL2ACensus") catch |err| {
                    std.debug.print("SL2A_CENSUS {s} {s} EMISSION_REFUSED {s}\n", .{ source, function.symbol, @errorName(err) });
                    continue;
                };
                projected_count += 1;
                const row = rows.set.function_summaries[0];
                if (row.outcomes[0].types.len == 1 and row.outcomes[0].types[0] == .spelling and std.mem.eql(u8, row.outcomes[0].types[0].spelling, "bool")) {
                    boolean_count += 1;
                    try lifecycleDataKernelCheck(output.written());
                }
                std.debug.print("SL2B_CENSUS {s} {s} PROJECTED\n", .{ source, function.symbol });
            }
            try testing.expect(rows.set.artifactDecision() == .blocked);
        }
        if (collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory)) |value| {
            whole_count += 1;
            var projection = value;
            defer projection.deinit();
            try testing.expect(projection.canonical.set.artifactDecision() == .blocked);
            std.debug.print("SL2A_WHOLE {s} PROJECTED_NO_AUTHORITY\n", .{source});
        } else |err| std.debug.print("SL2A_WHOLE {s} REFUSED {s}\n", .{ source, @errorName(err) });
    }
    try testing.expectEqual(@as(usize, 39), total);
    // E2a adds dispatcher.deposit and supply.burn; all other 37 rows retain
    // their projection. This is representation only, not lifecycle authority.
    try testing.expectEqual(@as(usize, 39), projected_count);
    try testing.expectEqual(@as(usize, 6), boolean_count);
    try testing.expectEqual(@as(usize, 7), whole_count);
}

test "SL2B Boolean payload relation binds the emitted digest and rejects the wrong result" {
    var compilation = try helpers.compileText("contract BooleanResult { pub fn below(x: u8) -> bool { return x < 10; } }");
    defer compilation.deinit();
    const hir = try compilation.db.lowerToHir(compilation.root_module_id);
    try testing.expect(hir.diagnostics.isEmpty());
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
    defer snapshot.deinit();
    var projection = try collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory);
    defer projection.deinit();
    const set = projection.canonical.set;
    try testing.expectEqual(@as(usize, 1), set.function_summaries.len);
    const row = set.function_summaries[0];
    const digest = try canonical_lean.functionVcSha256(set, row.id);
    try testing.expectEqualSlices(u8, &digest, &projection.bindings[0].function_vc_sha256);
    var output = std.Io.Writer.Allocating.init(testing.allocator);
    defer output.deinit();
    try emitter.writeProjection(&output.writer, testing.allocator, projection.snapshot.inventory, set, projection.bindings);
    try testing.expect(std.mem.indexOf(u8, output.written(), &std.fmt.bytesToHex(digest, .lower)) != null);
    try lifecycleDataKernelCheck(output.written());
    var context = try z3.Z3Context.init(testing.allocator);
    defer context.deinit();
    var adapter = canonical_z3.Adapter.init(&context, testing.allocator, set);
    const checked = try adapter.checkFunctionSafety(row.id, digest, 100001);
    try testing.expectEqual(@as(@TypeOf(checked.query.result.?.status), .proved), checked.query.result.?.status);
    try testing.expect(!checked.query.result.?.vacuous and !checked.query.result.?.vacuity_unknown);
    try testing.expect(checked.query.smtlib_hash != null and checked.query.smtlib_hash.? != 0);
    const vc = try adapter.encodeFunctionVC(row.id, digest);
    try testing.expectEqualSlices(u8, &digest, &vc.function_vc_sha256);
    const c = z3.z3_c;
    const payload = try adapter.functionOutput(row.id, "arm0.value0", c.Z3_mk_bool_sort(context.ctx));
    const input_id = row.parameters[0].id.?;
    const input_name = try std.fmt.allocPrintSentinel(testing.allocator, "$ora.loop.f{d}.p{d}", .{ input_id.file_id, input_id.pattern_id }, 0);
    defer testing.allocator.free(input_name);
    const parameter = c.Z3_mk_const(context.ctx, c.Z3_mk_string_symbol(context.ctx, input_name), c.Z3_mk_bv_sort(context.ctx, 8));
    for ([_]u8{ 0, 9, 10, 255 }) |input| {
        for ([_]bool{ false, true }) |answer| {
            var solver = try z3.Z3Solver.initForLogic(&context, testing.allocator, "QF_AUFBV");
            defer solver.deinit();
            try solver.assertChecked(vc.entry);
            try solver.assertChecked(vc.joint);
            try solver.assertChecked(c.Z3_mk_eq(context.ctx, parameter, c.Z3_mk_unsigned_int64(context.ctx, input, c.Z3_mk_bv_sort(context.ctx, 8))));
            try solver.assertChecked(if (answer) payload else c.Z3_mk_not(context.ctx, payload));
            try testing.expectEqual(if (answer == (input < 10)) c.Z3_L_TRUE else c.Z3_L_FALSE, try solver.checkChecked());
        }
    }
    var changed_digest = digest;
    changed_digest[0] ^= 1;
    try testing.expectError(error.FunctionVCDigestMismatch, adapter.encodeFunctionVC(row.id, changed_digest));
    try testing.expect(set.artifactDecision() == .blocked);
}

test "SL3A address results and map aliasing bind real joint queries to emitted data" {
    const sources = [_][]const u8{
        "contract AddressResult { pub fn identity(x: address) -> address { return x; } }",
        "contract AddressStore { storage var owner: address; pub fn put(x: address) -> address { owner = x; return owner; } }",
        "contract AddressMap { storage var balances: map<address,u256>; pub fn put(key: address, other: address) -> u256 { balances[other] = 9; balances[key] = 7; return balances[other]; } }",
    };
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    for (sources, 0..) |source, shape| {
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer snapshot.deinit();
        var projection = try collector.project(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory);
        defer projection.deinit();
        const set = projection.canonical.set;
        try testing.expectEqual(@as(usize, 1), set.function_summaries.len);
        const row = set.function_summaries[0];
        const digest = try canonical_lean.functionVcSha256(set, row.id);
        try testing.expectEqualSlices(u8, &digest, &projection.bindings[0].function_vc_sha256);
        var output = std.Io.Writer.Allocating.init(testing.allocator);
        defer output.deinit();
        try emitter.writeProjection(&output.writer, testing.allocator, projection.snapshot.inventory, set, projection.bindings);
        try testing.expect(std.mem.indexOf(u8, output.written(), &std.fmt.bytesToHex(digest, .lower)) != null);
        try lifecycleDataKernelCheck(output.written());
        var context = try z3.Z3Context.init(testing.allocator);
        defer context.deinit();
        var adapter = canonical_z3.Adapter.init(&context, testing.allocator, set);
        const checked = try adapter.checkFunctionSafety(row.id, digest, 100002);
        try testing.expectEqual(.proved, checked.query.result.?.status);
        try testing.expect(!checked.query.result.?.vacuous and !checked.query.result.?.vacuity_unknown);
        try testing.expect(checked.query.smtlib_hash != null and checked.query.smtlib_hash.? != 0);
        const vc = try adapter.encodeFunctionVC(row.id, digest);
        try testing.expectEqualSlices(u8, &digest, &vc.function_vc_sha256);
        const c = z3.z3_c;
        const sort = c.Z3_mk_bv_sort(context.ctx, if (shape == 2) 256 else 160);
        const payload = try adapter.functionOutput(row.id, "arm0.value0", sort);
        for ([_]bool{ false, true }) |aliases| {
            const expected: u64 = if (shape == 2) (if (aliases) 7 else 9) else 1;
            for ([_]bool{ false, true }) |correct| {
                var solver = try z3.Z3Solver.initForLogic(&context, testing.allocator, "QF_AUFBV");
                defer solver.deinit();
                try solver.assertChecked(vc.entry);
                try solver.assertChecked(vc.joint);
                for (row.parameters, 0..) |parameter, index| {
                    try testing.expectEqual(@as(u32, 14), parameter.ty.compiler_type_id);
                    const id = parameter.id.?;
                    const name = try std.fmt.allocPrintSentinel(testing.allocator, "$ora.loop.f{d}.p{d}", .{ id.file_id, id.pattern_id }, 0);
                    defer testing.allocator.free(name);
                    const address_sort = c.Z3_mk_bv_sort(context.ctx, 160);
                    const input = c.Z3_mk_const(context.ctx, c.Z3_mk_string_symbol(context.ctx, name), address_sort);
                    try solver.assertChecked(c.Z3_mk_eq(context.ctx, input, c.Z3_mk_unsigned_int64(context.ctx, if (index == 0 or aliases) 1 else 2, address_sort)));
                }
                try solver.assertChecked(c.Z3_mk_eq(context.ctx, payload, c.Z3_mk_unsigned_int64(context.ctx, if (correct) expected else expected + 1, sort)));
                try testing.expectEqual(if (correct) c.Z3_L_TRUE else c.Z3_L_FALSE, try solver.checkChecked());
            }
        }
        var bad_digest = digest;
        bad_digest[0] ^= 1;
        try testing.expectError(error.FunctionVCDigestMismatch, adapter.encodeFunctionVC(row.id, bad_digest));
        try testing.expect(set.artifactDecision() == .blocked);
    }
}

test "SL3A unchanged static address roots retain guards and real canonical queries" {
    const cases = [_]struct { source: []const u8, symbol: []const u8 }{
        .{ .source = "ora-example/refinements/dispatcher_refinement_e2e.ora", .symbol = "init" },
        .{ .source = "ora-example/refinements/dispatcher_refinement_e2e.ora", .symbol = "setOwner" },
        .{ .source = "ora-example/refinements/patterns/supply_cap.ora", .symbol = "mint" },
    };
    var pass = try z3.VerificationPass.init(testing.allocator);
    defer pass.deinit();
    for (cases) |case| {
        var compilation = try helpers.compilePackage(case.source);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer snapshot.deinit();
        const root = for (snapshot.inventory.functions, snapshot.function_ops) |function, op| {
            if (std.mem.eql(u8, function.symbol, case.symbol)) break op;
        } else return error.TestUnexpectedResult;
        var projection = try canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = &.{root} });
        defer projection.deinit();
        const set = projection.set;
        try testing.expect(!set.hasBlockingDiagnostic());
        const row = set.function_summaries[0];
        const digest = try canonical_lean.functionVcSha256(set, row.id);
        var output = std.Io.Writer.Allocating.init(testing.allocator);
        defer output.deinit();
        try canonical_lean.writeCallCustodyModule(&output.writer, set, "Ora.Generated.SL3AStatic");
        try testing.expect(std.mem.indexOf(u8, output.written(), &std.fmt.bytesToHex(digest, .lower)) != null);
        try lifecycleDataKernelCheck(output.written());
        var checkpoints: usize = 0;
        for (row.paths) |path| for (path.timeline) |event| {
            if (event.payload == .safety_checkpoint) checkpoints += 1;
        };
        try testing.expect(checkpoints != 0);
        var context = try z3.Z3Context.init(testing.allocator);
        defer context.deinit();
        var adapter = canonical_z3.Adapter.init(&context, testing.allocator, set);
        const checked = try adapter.checkFunctionSafety(row.id, digest, 100003);
        try testing.expect(checked.query.result.?.status == .proved or checked.query.result.?.status == .failed);
        try testing.expect(!checked.query.result.?.vacuous and !checked.query.result.?.vacuity_unknown);
        try testing.expect(checked.query.smtlib_hash != null and checked.query.smtlib_hash.? != 0);
        try testing.expectEqualSlices(u8, &digest, &checked.function_vc_sha256);
        try testing.expect(set.artifactDecision() == .blocked);
        std.debug.print("SL3A_QUERY {s} checkpoints={d} status={s} digest={s}\n", .{ case.symbol, checkpoints, @tagName(checked.query.result.?.status), std.fmt.bytesToHex(digest, .lower) });
    }
}

test "SL3A address conversion guards remain real failing obligations without a precondition" {
    for ([_][]const u8{ "address", "NonZeroAddress" }) |parameter_type| {
        const source = try std.fmt.allocPrint(testing.allocator, "contract Guarded {{ storage var owner: NonZeroAddress; pub fn put(x: {s}) {{ owner = x; }} }}", .{parameter_type});
        defer testing.allocator.free(source);
        var compilation = try helpers.compileText(source);
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        const root = mlir.oraModuleGetOperation(hir.module.raw_module);
        try testing.expect(firstOperation(root, "ora.refinement_guard") != null);
        const function = firstOperation(root, "func.func") orelse return error.TestUnexpectedResult;
        var projection = try canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = &.{function} });
        defer projection.deinit();
        try testing.expect(!projection.set.hasBlockingDiagnostic());
        const row = projection.set.function_summaries[0];
        const digest = try canonical_lean.functionVcSha256(projection.set, row.id);
        var context = try z3.Z3Context.init(testing.allocator);
        defer context.deinit();
        var adapter = canonical_z3.Adapter.init(&context, testing.allocator, projection.set);
        const query = (try adapter.checkFunctionSafety(row.id, digest, 100004)).query;
        // Recovering a base carrier never assumes that a refinement guard has succeeded.
        try testing.expectEqual(.failed, query.result.?.status);
        try testing.expect(!query.result.?.vacuous and !query.result.?.vacuity_unknown);
        try testing.expect(query.smtlib_hash != null and query.smtlib_hash.? != 0);
        try testing.expect(projection.set.artifactDecision() == .blocked);
        const global = firstOperation(root, "ora.global") orelse return error.TestUnexpectedResult;
        const mlir_context = mlir.mlirOperationGetContext(global);
        mlir.oraOperationSetAttributeByName(global, mlir.oraStringRefCreate("ora.compiler_type_id", 20), mlir.mlirIntegerAttrGet(mlir.mlirIntegerTypeGet(mlir_context, 256), 14));
        // Integer-only metadata cannot impersonate the nominal carrier's identity.
        try testing.expectError(error.LifecycleStorageTypeMissing, canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = &.{function} }));
    }
}

test "SL3A address mutations reject foreign inventory missing bindings and wrong storage carriers" {
    const Mutation = enum { owner, omitted_writer, digest, binding, key, value };
    for ([_]Mutation{ .owner, .omitted_writer, .digest, .binding, .key, .value }) |mutation| {
        errdefer std.debug.print("SL3A mutation {s}\n", .{@tagName(mutation)});
        var compilation = try helpers.compileText("contract Keys { storage var owner: address; storage var balances: map<address,u256>; pub fn put(key: address, wrong: u256) { owner = key; balances[key] = 1; } }");
        defer compilation.deinit();
        const hir = try compilation.db.lowerToHir(compilation.root_module_id);
        try testing.expect(hir.diagnostics.isEmpty());
        var pass = try z3.VerificationPass.init(testing.allocator);
        defer pass.deinit();
        var snapshot = try collector.collect(testing.allocator, hir.module.raw_module, &pass);
        defer snapshot.deinit();
        const root = mlir.oraModuleGetOperation(hir.module.raw_module);
        const function = firstOperation(root, "func.func") orelse return error.TestUnexpectedResult;
        const writer = for (snapshot.inventory.functions, 0..) |row, i| {
            if (std.mem.eql(u8, row.symbol, "put")) break i;
        } else return error.TestUnexpectedResult;
        if (mutation == .owner or mutation == .omitted_writer or mutation == .digest) {
            var changed = snapshot.inventory;
            const rows = try testing.allocator.dupe(data.Function, changed.functions);
            defer testing.allocator.free(rows);
            changed.functions = rows;
            switch (mutation) {
                .owner => rows[writer].owner = "foreign/owner",
                .omitted_writer => rows[writer].events = &.{},
                .digest => rows[writer].hir_sha256[0] ^= 1,
                else => unreachable,
            }
            try testing.expectError(error.LifecycleInventoryMismatch, collector.project(testing.allocator, hir.module.raw_module, &pass, changed));
            continue;
        }
        if (mutation == .binding) {
            const context = mlir.mlirOperationGetContext(function);
            mlir.oraOperationSetAttributeByName(function, mlir.oraStringRefCreate("ora.param_binding_ids", 21), mlir.oraArrayAttrCreate(context, 0, null));
            try testing.expectError(error.InvalidCallSignature, canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = &.{function} }));
            continue;
        }
        const wrong = mlir.oraBlockGetArgument(mlir.oraRegionGetFirstBlock(mlir.oraOperationGetRegion(function, 0)), 1);
        const store = firstOperation(function, if (mutation == .key) "ora.map_store" else "ora.sstore") orelse return error.TestUnexpectedResult;
        var operands: [3]mlir.MlirValue = undefined;
        const count = mlir.oraOperationGetNumOperands(store);
        for (0..count) |i| operands[i] = mlir.oraOperationGetOperand(store, i);
        operands[if (mutation == .key) @as(usize, 1) else 0] = wrong;
        mlir.mlirOperationSetOperands(store, @intCast(count), &operands);
        try testing.expectError(error.LifecycleInventoryMismatch, collector.checkFresh(testing.allocator, hir.module.raw_module, &pass, snapshot.inventory));
        var projection = try canonical_collector.collect(testing.allocator, hir.module.raw_module, .{ .project_calls = true, .lifecycle_roots = &.{function} });
        defer projection.deinit();
        try testing.expect(projection.set.hasBlockingDiagnostic());
        try testing.expect(projection.set.artifactDecision() == .blocked);
    }
}
