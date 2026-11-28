const std = @import("std");
const testing = std.testing;
const ora_root = @import("ora_root");
const compiler = ora_root.compiler;
const mlir = @import("mlir_c_api").c;
const z3_verification = @import("ora_z3_verification");

const h = @import("compiler.test.helpers.zig");
const compileText = h.compileText;
const renderHirTextForSource = h.renderHirTextForSource;
const renderOraMlirForSource = h.renderOraMlirForSource;
const renderSirTextForModule = h.renderSirTextForModule;
const compilePackage = h.compilePackage;
const expectOraToSirConverts = h.expectOraToSirConverts;
const expectNoResidualOraRuntimeOps = h.expectNoResidualOraRuntimeOps;
const VerificationProbeSummary = h.VerificationProbeSummary;
const expectVerificationProbeEquivalent = h.expectVerificationProbeEquivalent;
const verifyExampleWithoutDegradation = h.verifyExampleWithoutDegradation;
const verifyTextWithoutDegradation = h.verifyTextWithoutDegradation;
const verifyTextWithoutDegradationWithTimeout = h.verifyTextWithoutDegradationWithTimeout;
const firstChildNodeOfKind = h.firstChildNodeOfKind;
const nthChildNodeOfKind = h.nthChildNodeOfKind;
const containsNodeOfKind = h.containsNodeOfKind;
const findVariablePatternByName = h.findVariablePatternByName;
const diagnosticMessagesContain = h.diagnosticMessagesContain;
const countDiagnosticMessages = h.countDiagnosticMessages;
const DiagnosticProbePhase = h.DiagnosticProbePhase;
const expectDiagnosticProbeContains = h.expectDiagnosticProbeContains;
const containsEffectSlot = h.containsEffectSlot;
const containsFieldEffectSlot = h.containsFieldEffectSlot;
const containsKeyedEffectSlot = h.containsKeyedEffectSlot;
const nthDescendantNodeOfKind = h.nthDescendantNodeOfKind;
const nthDescendantNodeOfKindInner = h.nthDescendantNodeOfKindInner;

fn expectEffectSlotPath(slot: compiler.sema.EffectSlot, expected: []const u8) !void {
    const path = try compiler.sema.formatEffectSlotPath(testing.allocator, slot);
    defer testing.allocator.free(path);
    try testing.expectEqualStrings(expected, path);
}

fn firstContract(ast_file: *const compiler.ast.AstFile) !compiler.ast.ContractItem {
    for (ast_file.root_items) |item_id| {
        switch (ast_file.item(item_id).*) {
            .Contract => |contract| return contract,
            else => {},
        }
    }
    return error.TestUnexpectedResult;
}

const EffectQueryProbe = struct {
    db: *compiler.CompilerDb,
    calls: usize = 0,
    fail_at: ?usize = null,
    failure: anyerror = error.EffectQueryFailed,

    fn next(context: *anyopaque) !*EffectQueryProbe {
        const self: *EffectQueryProbe = @ptrCast(@alignCast(context));
        const index = self.calls;
        self.calls += 1;
        if (self.fail_at == index) return self.failure;
        return self;
    }

    fn astFile(context: *anyopaque, module_id: compiler.ModuleId) anyerror!*const compiler.ast.AstFile {
        const self = try next(context);
        return self.db.astFile(self.db.sources.module(module_id).file_id);
    }

    fn modulePath(context: *anyopaque, module_id: compiler.ModuleId) anyerror![]const u8 {
        const self = try next(context);
        return self.db.sources.file(self.db.sources.module(module_id).file_id).path;
    }

    fn itemIndex(context: *anyopaque, module_id: compiler.ModuleId) anyerror!*const compiler.sema.ItemIndexResult {
        const self = try next(context);
        return self.db.itemIndex(module_id);
    }

    fn resolution(context: *anyopaque, module_id: compiler.ModuleId) anyerror!*const compiler.sema.NameResolutionResult {
        const self = try next(context);
        return self.db.resolveNames(module_id);
    }

    fn moduleTypeCheck(context: *anyopaque, module_id: compiler.ModuleId) anyerror!*const compiler.sema.TypeCheckResult {
        const self = try next(context);
        return self.db.moduleTypeCheck(module_id);
    }

    fn lookupItem(context: *anyopaque, module_id: compiler.ModuleId, name: []const u8) anyerror!?compiler.ast.ItemId {
        const self = try next(context);
        return (try self.db.itemIndex(module_id)).lookup(name);
    }

    fn resolveImportAlias(context: *anyopaque, module_id: compiler.ModuleId, alias: []const u8) anyerror!?compiler.ModuleId {
        const self = try next(context);
        const graph = try self.db.moduleGraph(self.db.sources.module(module_id).package_id);
        for (graph.modules) |module| {
            if (module.module_id != module_id) continue;
            for (module.imports) |import| {
                const name = import.alias orelse std.fs.path.stem(std.fs.path.basename(import.path));
                if (std.mem.eql(u8, name, alias)) return import.target_module_id;
            }
        }
        return null;
    }

    fn check(self: *EffectQueryProbe, module_id: compiler.ModuleId, expected_write: []const u8) !void {
        const file = try self.db.astFile(self.db.sources.module(module_id).file_id);
        const index = try self.db.itemIndex(module_id);
        const names = try self.db.resolveNames(module_id);
        const constants = try self.db.constEval(module_id);
        const contract_id = index.lookup("Vault") orelse return error.TestUnexpectedResult;
        var checked = try compiler.sema.typeCheck(testing.allocator, module_id, file.file_id, file, index, names, constants, .{ .item = contract_id }, .{
            .context = self,
            .ast_file = astFile,
            .module_path = modulePath,
            .item_index = itemIndex,
            .resolution = resolution,
            .module_typecheck = moduleTypeCheck,
            .lookup_item = lookupItem,
            .resolve_import_alias = resolveImportAlias,
        }, false);
        defer checked.deinit();
        try testing.expect(checked.diagnostics.isEmpty());
        var found = false;
        for (file.item(contract_id).Contract.members) |item| {
            if (file.item(item).* != .Function or !std.mem.eql(u8, file.item(item).Function.name, "run")) continue;
            const writes = checked.itemEffect(item).writeSlots();
            try testing.expectEqual(@as(usize, 1), writes.len);
            try expectEffectSlotPath(writes[0], expected_write);
            found = true;
        }
        try testing.expect(found);
    }
};

fn checkEffectQueryFailures(source_text: []const u8, expected_write: []const u8) !void {
    var compilation = try compileText(source_text);
    defer compilation.deinit();
    const helper_file = try compilation.db.addSourceFile("effect_helper.ora",
        \\pub fn slot(owner: address) -> StorageSlot {
        \\    return @storageDerive("query", owner);
        \\}
        \\pub fn range(owner: address) -> StorageRange {
        \\    return @storageRange(@storageDerive("query", owner), 2);
        \\}
    );
    _ = try compilation.db.addModule(compilation.package_id, helper_file, "effect_helper");
    var probe = EffectQueryProbe{ .db = &compilation.db };
    try probe.check(compilation.root_module_id, expected_write);
    const count = probe.calls;
    try testing.expect(count > 0);
    // Fail each query exactly once, including queries made after successful
    // callee resolution. A later fallback/retry must not hide the original error.
    for ([_]anyerror{ error.EffectQueryFailed, error.OutOfMemory }) |failure| {
        for (0..count) |fail_at| {
            probe = .{ .db = &compilation.db, .fail_at = fail_at, .failure = failure };
            try testing.expectError(failure, probe.check(compilation.root_module_id, expected_write));
            try testing.expectEqual(fail_at + 1, probe.calls);
        }
    }
}

test "compiler propagates computed storage derive query failures" {
    try checkEffectQueryFailures(
        \\comptime const std_storage = @import("std/storage");
        \\contract Vault {
        \\    pub fn run(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("query", owner), 2)
        \\    {
        \\        @storageWordStore(std_storage.derive("query", owner), 1, value);
        \\    }
        \\}
    , "$computed_storage[query][param#0][1]");
}

test "compiler propagates computed storage range query failures" {
    try checkEffectQueryFailures(
        \\comptime const std_storage = @import("std/storage");
        \\contract Vault {
        \\    pub fn run(owner: address)
        \\        modifies @storageRange(@storageDerive("query", owner), 2)
        \\    {
        \\        @storageRangeErase(std_storage.range(@storageDerive("query", owner), 2));
        \\    }
        \\}
    , "$computed_storage[query][param#0][0..2]");
}

test "compiler propagates imported computed slot return query failures" {
    try checkEffectQueryFailures(
        \\comptime const helper = @import("./effect_helper.ora");
        \\contract Vault {
        \\    pub fn run(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("query", owner), 2)
        \\    {
        \\        @storageWordStore(helper.slot(owner), 1, value);
        \\    }
        \\}
    , "$computed_storage[query][param#0][1]");
}

test "compiler propagates imported computed range return query failures" {
    try checkEffectQueryFailures(
        \\comptime const helper = @import("./effect_helper.ora");
        \\contract Vault {
        \\    pub fn run(owner: address)
        \\        modifies @storageRange(@storageDerive("query", owner), 2)
        \\    {
        \\        @storageRangeErase(helper.range(owner));
        \\    }
        \\}
    , "$computed_storage[query][param#0][0..2]");
}

test "compiler propagates fixed data effect specialization query failures" {
    try checkEffectQueryFailures(
        \\comptime const fixed = @import("std/storage/fixed_size_data");
        \\contract Vault {
        \\    pub fn run(owner: address)
        \\        modifies @storageRange(@storageDerive("query", owner), 2)
        \\    {
        \\        fixed.erase(@storageDerive("query", owner), 2);
        \\    }
        \\}
    , "$computed_storage[query][param#0][0..2]");
}

fn checkEffectAllocationFailures(source_text: []const u8) !void {
    var compilation = try compileText(source_text);
    defer compilation.deinit();
    const module = compilation.db.sources.module(compilation.root_module_id);
    const file = try compilation.db.astFile(module.file_id);
    const index = try compilation.db.itemIndex(compilation.root_module_id);
    const resolution = try compilation.db.resolveNames(compilation.root_module_id);
    const const_eval = try compilation.db.constEval(compilation.root_module_id);
    const Probe = struct {
        fn run(allocator: std.mem.Allocator, module_id: compiler.source.ModuleId, ast_file: *const compiler.ast.AstFile, items: *const compiler.sema.ItemIndexResult, names: *const compiler.sema.NameResolutionResult, constants: *const compiler.sema.ConstEvalResult) !void {
            for (ast_file.root_items) |item| {
                if (ast_file.item(item).* != .Contract) continue;
                var checked = try compiler.sema.typeCheck(allocator, module_id, ast_file.file_id, ast_file, items, names, constants, .{ .item = item }, null, false);
                defer checked.deinit();
                try testing.expect(checked.diagnostics.isEmpty());
            }
        }
    };
    var observed_failure = false;
    for (0..256) |fail_index| {
        var backing_arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer backing_arena.deinit();
        var failing = testing.FailingAllocator.init(backing_arena.allocator(), .{ .fail_index = fail_index });
        if (Probe.run(failing.allocator(), compilation.root_module_id, file, index, resolution, const_eval)) |_| {
            if (failing.has_induced_failure) {
                const trace = failing.getStackTrace();
                std.debug.dumpStackTrace(&trace);
                return error.SwallowedOutOfMemoryError;
            }
            try testing.expect(observed_failure);
            return;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            try testing.expect(failing.has_induced_failure);
            observed_failure = true;
        }
    }
    return error.AllocationFailureSweepIncomplete;
}

test "compiler propagates slot-builder OOM through named map and field effects" {
    try checkEffectAllocationFailures(
        \\contract Slots {
        \\    struct Config { value: u256 }
        \\    storage config: Config;
        \\    storage m: map<u256, map<u256, u256>>;
        \\    pub fn write(a: u256, b: u256, value: u256)
        \\        modifies m[a][b], config.value
        \\    {
        \\        m[a][b] = value;
        \\        config.value = m[a][b];
        \\    }
        \\}
    );
}

test "compiler propagates slot-builder OOM without dropping deep map writes" {
    for (1..33) |depth| {
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(testing.allocator);
        try text.appendSlice(testing.allocator, "contract Slots { storage m: ");
        for (0..depth) |_| try text.appendSlice(testing.allocator, "map<u256, ");
        try text.appendSlice(testing.allocator, "u256");
        for (0..depth) |_| try text.append(testing.allocator, '>');
        try text.appendSlice(testing.allocator, "; pub fn write(value: u256) modifies m { m");
        for (0..depth) |_| try text.appendSlice(testing.allocator, "[0]");
        try text.appendSlice(testing.allocator, " = value; } }");
        try checkEffectAllocationFailures(text.items);
    }
}

test "compiler propagates slot-builder OOM through computed storage effects" {
    try checkEffectAllocationFailures(
        \\contract Slots {
        \\    fn write(slot: StorageSlot, value: u256) {
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\    pub fn run(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("oom.slots", owner), 2)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("oom.slots", owner);
        \\        write(slot, value);
        \\        @storageWordStore(slot, 1, @storageWordLoad(slot, 0));
        \\        @storageRangeErase(@storageRange(slot, 2));
        \\    }
        \\}
    );
}

test "compiler propagates slot-builder OOM through lock and resource effects" {
    try checkEffectAllocationFailures(
        \\resource Token = u256;
        \\contract Slots {
        \\    storage balances: map<address, u256>;
        \\    storage pending: map<address, Resource<Token>>;
        \\    storage settled: map<address, Resource<Token>>;
        \\    pub fn run(from: address, to: address, amount: Token) {
        \\        @lock(balances[from]);
        \\        let value = balances[from];
        \\        @unlock(balances[from]);
        \\        balances[from] = value;
        \\        @move(pending[from], settled[to], amount);
        \\    }
        \\}
    );
}

test "compiler lowers ensures on implicit void returns" {
    const source_text =
        \\contract Counter {
        \\    storage var total: u256 = 0;
        \\
        \\    pub fn bump() ensures total >= 1 {
        \\        total = 1;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    const hir_text = try hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    const ensures_index = std.mem.indexOf(u8, hir_text, "ora.ensures ") orelse return error.TestUnexpectedResult;
    const return_index = std.mem.indexOf(u8, hir_text, "ora.return ") orelse return error.TestUnexpectedResult;
    try testing.expect(ensures_index < return_index);
}

test "compiler accepts v1 modifies storage paths" {
    const source_text =
        \\comptime const std_storage = @import("std/storage");
        \\
        \\contract Vault {
        \\    struct Config {
        \\        owner: address,
        \\    }
        \\
        \\    storage total: u256 = 0;
        \\    storage config: Config;
        \\    storage balances: map<address, u256>;
        \\    storage buckets: map<u256, u256>;
        \\    storage allowances: map<address, map<address, u256>>;
        \\
        \\    pub fn run(owner: address, spender: address, value: u256)
        \\        modifies total
        \\        modifies config.owner
        \\        modifies balances[owner]
        \\        modifies balances[std.msg.sender()]
        \\        modifies balances[std.tx.origin()]
        \\        modifies buckets[42]
        \\        modifies allowances[owner][spender]
        \\        modifies std_storage.range(std_storage.derive("ora.test.modifies.computed", std.msg.sender(), value), 4)
        \\        ensures total == value
        \\    {
        \\        total = value;
        \\    }
        \\
        \\    pub fn comma(owner: address)
        \\        modifies balances[owner], total
        \\    {
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());
}

test "compiler rejects unsupported modifies map keys fail closed" {
    const source_text =
        \\contract Vault {
        \\    storage balances: map<address, u256>;
        \\    storage users: map<u256, address>;
        \\
        \\    pub fn complex(i: u256)
        \\        modifies balances[users[i]]
        \\    {
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "`modifies` map keys must be literals, function parameters, `std.msg.sender()`, or `std.tx.origin()` in v1"));
}

test "compiler rejects bare environment keys in modifies paths" {
    const source_text =
        \\contract Vault {
        \\    storage balances: map<address, u256>;
        \\
        \\    pub fn sender()
        \\        modifies balances[msg.sender]
        \\    {
        \\    }
        \\
        \\    pub fn origin()
        \\        modifies balances[tx.origin]
        \\    {
        \\    }
        \\
        \\    pub fn tx_sender_call()
        \\        modifies balances[std.tx.sender()]
        \\    {
        \\    }
        \\
        \\    pub fn sender_without_call()
        \\        modifies balances[std.msg.sender]
        \\    {
        \\    }
        \\
        \\    pub fn tx_origin_without_call()
        \\        modifies balances[std.tx.origin]
        \\    {
        \\    }
        \\
        \\    pub fn tx_sender_without_call()
        \\        modifies balances[std.tx.sender]
        \\    {
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "`modifies` map keys must be literals, function parameters, `std.msg.sender()`, or `std.tx.origin()` in v1"));
}

test "compiler rejects mixed indexed-field modifies paths fail closed" {
    const source_text =
        \\contract Vault {
        \\    struct User {
        \\        balance: u256,
        \\    }
        \\
        \\    storage users: map<address, User>;
        \\
        \\    pub fn unsupported(owner: address)
        \\        modifies users[owner].balance
        \\    {
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "`modifies` v1 does not support mixed indexed-field storage paths such as `users[user].balance`"));
}

test "compiler rejects external storage modifies paths fail closed" {
    const source_text =
        \\contract Vault {
        \\    pub fn external_name(owner: address)
        \\        modifies caller_storage[owner]
        \\    {
        \\    }
        \\
        \\    pub fn callee_name(owner: address)
        \\        modifies callee_storage[owner]
        \\    {
        \\    }
        \\
        \\    pub fn external_storage_name(owner: address)
        \\        modifies external_storage[owner]
        \\    {
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expectEqual(@as(usize, 3), countDiagnosticMessages(&typecheck.diagnostics, "`modifies` v1 only supports current-contract storage paths such as `total`, `config.owner`, `balances[user]`, or `allowances[owner][spender]`"));
}

test "compiler enforces modifies declarations against storage writes" {
    const source_text =
        \\contract Vault {
        \\    struct Config {
        \\        owner: address,
        \\        admin: address,
        \\    }
        \\
        \\    storage total: u256 = 0;
        \\    storage config: Config;
        \\    storage balances: map<address, u256>;
        \\
        \\    pub fn ok(owner: address, value: u256)
        \\        modifies balances[owner], total, config.owner
        \\    {
        \\        balances[owner] = value;
        \\        total = value;
        \\        config.owner = owner;
        \\    }
        \\
        \\    pub fn wrong_param(owner: address, other: address, value: u256)
        \\        modifies balances[owner]
        \\    {
        \\        balances[other] = value;
        \\    }
        \\
        \\    pub fn wrong_sender_origin(value: u256)
        \\        modifies balances[std.msg.sender()]
        \\    {
        \\        balances[std.tx.origin()] = value;
        \\    }
        \\
        \\    pub fn wrong_field(next_admin: address)
        \\        modifies config.owner
        \\    {
        \\        config.admin = next_admin;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const contract = try firstContract(ast_file);
    var wrong_param: ?compiler.ast.ItemId = null;
    var wrong_sender_origin: ?compiler.ast.ItemId = null;
    var wrong_field: ?compiler.ast.ItemId = null;
    for (contract.members) |member_id| {
        switch (ast_file.item(member_id).*) {
            .Function => |function| {
                if (std.mem.eql(u8, function.name, "wrong_param")) wrong_param = member_id;
                if (std.mem.eql(u8, function.name, "wrong_sender_origin")) wrong_sender_origin = member_id;
                if (std.mem.eql(u8, function.name, "wrong_field")) wrong_field = member_id;
            },
            else => {},
        }
    }
    const other_key = [_]compiler.sema.KeySegment{.{ .parameter = 1 }};
    const tx_origin_key = [_]compiler.sema.KeySegment{.{ .tx_origin = {} }};
    const admin_field = [_][]const u8{"admin"};

    switch (typecheck.itemEffect(wrong_param.?)) {
        .reads_writes => |effect| try testing.expect(containsKeyedEffectSlot(effect.writes, "balances", .storage, &other_key)),
        else => return error.TestUnexpectedResult,
    }
    switch (typecheck.itemEffect(wrong_sender_origin.?)) {
        .reads_writes => |effect| try testing.expect(containsKeyedEffectSlot(effect.writes, "balances", .storage, &tx_origin_key)),
        else => return error.TestUnexpectedResult,
    }
    switch (typecheck.itemEffect(wrong_field.?)) {
        .writes => |effect| try testing.expect(containsFieldEffectSlot(effect.slots, "config", .storage, &admin_field)),
        else => return error.TestUnexpectedResult,
    }

    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to 'balances[other]' is not covered by this function's `modifies` clause"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to 'balances[tx.origin]' is not covered by this function's `modifies` clause"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to 'config.admin' is not covered by this function's `modifies` clause"));
}

test "compiler accepts aggregate modifies roots for fixed-array elements" {
    const source_text =
        \\contract Arrays {
        \\    storage var values: [u256; 4];
        \\    storage var balances: [u256; 4];
        \\
        \\    pub fn update(index: u256, value: u256)
        \\        modifies values
        \\    {
        \\        values[index] = value;
        \\    }
        \\
        \\    pub fn wrongRoot(index: u256, value: u256)
        \\        modifies values
        \\    {
        \\        balances[index] = value;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expectEqual(@as(usize, 1), typecheck.diagnostics.items.items.len);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to 'balances[index]' is not covered by this function's `modifies` clause"));
}

test "compiler matches modifies environment keys through direct uses and stable let or const local aliases" {
    const source_text =
        \\contract Vault {
        \\    storage balances: map<address, u256>;
        \\    storage allowances: map<address, map<address, u256>>;
        \\
        \\    pub fn direct(value: u256)
        \\        modifies balances[std.msg.sender()]
        \\    {
        \\        balances[std.msg.sender()] = value;
        \\    }
        \\
        \\    pub fn aliased(value: u256)
        \\        modifies balances[std.msg.sender()]
        \\    {
        \\        let sender: address = std.msg.sender();
        \\        balances[sender] = value;
        \\    }
        \\
        \\    pub fn nested(spender: address, value: u256)
        \\        modifies allowances[std.msg.sender()][spender]
        \\    {
        \\        let owner: address = std.msg.sender();
        \\        allowances[owner][spender] = value;
        \\    }
        \\
        \\    pub fn origin(value: u256)
        \\        modifies balances[std.tx.origin()]
        \\    {
        \\        const origin: address = std.tx.origin();
        \\        balances[origin] = value;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());
}

test "compiler rejects assignment to let and const local bindings" {
    const source_text =
        \\contract Vault {
        \\    pub fn bad_let() -> u256 {
        \\        let fixed: u256 = 1;
        \\        fixed = 2;
        \\        return fixed;
        \\    }
        \\
        \\    pub fn bad_const() -> u256 {
        \\        const fixed: u256 = 1;
        \\        fixed += 2;
        \\        return fixed;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "cannot assign to local 'fixed' declared with 'let'"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "cannot assign to local 'fixed' declared with 'const'"));
}

test "compiler permits var local reassignment" {
    const source_text =
        \\contract Vault {
        \\    pub fn ok() -> u256 {
        \\        var mutable: u256 = 1;
        \\        mutable = 2;
        \\        mutable += 1;
        \\        return mutable;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());
}

test "compiler rejects assignment to non-var storage fields" {
    const source_text =
        \\struct Config {
        \\    value: u256,
        \\}
        \\
        \\contract Vault {
        \\    storage let fixed: u256;
        \\    storage const capped: u256 = 1;
        \\    storage let config: Config;
        \\    storage let balances: map<address, u256>;
        \\    tstore let scratch: u256;
        \\
        \\    pub fn bad_direct(next: u256) {
        \\        fixed = next;
        \\    }
        \\
        \\    pub fn bad_const(next: u256) {
        \\        capped = next;
        \\    }
        \\
        \\    pub fn bad_field(next: u256) {
        \\        config.value = next;
        \\    }
        \\
        \\    pub fn bad_index(who: address, next: u256) {
        \\        balances[who] = next;
        \\    }
        \\
        \\    pub fn bad_transient(next: u256) {
        \\        scratch = next;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "cannot assign to storage variable 'fixed' declared with 'let'"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "cannot assign to storage variable 'capped' declared with 'const'"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "cannot assign to storage variable 'config' declared with 'let'"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "cannot assign to storage variable 'balances' declared with 'let'"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "cannot assign to transient variable 'scratch' declared with 'let'"));
}

test "compiler permits storage var assignment" {
    const source_text =
        \\struct Config {
        \\    value: u256,
        \\}
        \\
        \\contract Vault {
        \\    storage var fixed: u256;
        \\    storage var config: Config;
        \\    storage var balances: map<address, u256>;
        \\
        \\    pub fn ok(who: address, next: u256) {
        \\        fixed = next;
        \\        config.value = next;
        \\        balances[who] = next;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());
}

test "compiler rejects reassigned stable modifies aliases" {
    const source_text =
        \\contract Vault {
        \\    storage balances: map<address, u256>;
        \\
        \\    pub fn bad(other: address, value: u256)
        \\        modifies balances[std.msg.sender()]
        \\    {
        \\        let sender: address = std.msg.sender();
        \\        sender = other;
        \\        balances[sender] = value;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "cannot assign to local 'sender' declared with 'let'"));
}

test "compiler does not match modifies environment keys through mutable local aliases" {
    const source_text =
        \\contract Vault {
        \\    storage balances: map<address, u256>;
        \\
        \\    pub fn bad(value: u256)
        \\        modifies balances[std.msg.sender()]
        \\    {
        \\        var sender: address = std.msg.sender();
        \\        balances[sender] = value;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to 'balances[?]' is not covered by this function's `modifies` clause"));
}

test "compiler records computed storage builtins as read and write effects" {
    const source_text =
        \\contract Vault {
        \\    pub fn load(owner: address, offset: u256) -> u256 {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        return @storageWordLoad(slot, offset);
        \\    }
        \\
        \\    pub fn store(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.v1", owner), 3)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        @storageWordStore(slot, 1, value);
        \\    }
        \\
        \\    pub fn clear(owner: address)
        \\        modifies @storageRange(@storageDerive("fixed.v1", owner), 3)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        let range: StorageRange = @storageRange(slot, 3);
        \\        @storageRangeErase(range);
        \\    }
        \\
        \\    fn opaque(slot: StorageSlot, value: u256) {
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());
    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const contract = try firstContract(ast_file);

    var load: ?compiler.ast.ItemId = null;
    var store: ?compiler.ast.ItemId = null;
    var clear: ?compiler.ast.ItemId = null;
    var opaque_fn: ?compiler.ast.ItemId = null;
    for (contract.members) |member_id| {
        switch (ast_file.item(member_id).*) {
            .Function => |function| {
                if (std.mem.eql(u8, function.name, "load")) load = member_id;
                if (std.mem.eql(u8, function.name, "store")) store = member_id;
                if (std.mem.eql(u8, function.name, "clear")) clear = member_id;
                if (std.mem.eql(u8, function.name, "opaque")) opaque_fn = member_id;
            },
            else => {},
        }
    }

    switch (typecheck.itemEffect(load.?)) {
        .reads => |effect| {
            try testing.expectEqual(@as(usize, 1), effect.slots.len);
            try expectEffectSlotPath(effect.slots[0], "$computed_storage[fixed.v1][param#0][param#1]");
        },
        else => return error.TestUnexpectedResult,
    }
    switch (typecheck.itemEffect(store.?)) {
        .writes => |effect| {
            try testing.expectEqual(@as(usize, 1), effect.slots.len);
            try expectEffectSlotPath(effect.slots[0], "$computed_storage[fixed.v1][param#0][1]");
        },
        else => return error.TestUnexpectedResult,
    }
    switch (typecheck.itemEffect(clear.?)) {
        .writes => |effect| {
            try testing.expectEqual(@as(usize, 1), effect.slots.len);
            try expectEffectSlotPath(effect.slots[0], "$computed_storage[fixed.v1][param#0][0..3]");
        },
        else => return error.TestUnexpectedResult,
    }
    switch (typecheck.itemEffect(opaque_fn.?)) {
        .writes => |effect| {
            try testing.expect(containsEffectSlot(effect.slots, "$computed_storage", .storage));
            try testing.expectEqual(@as(usize, 1), effect.slots.len);
            try expectEffectSlotPath(effect.slots[0], "$computed_storage[param#0][0]");
        },
        else => return error.TestUnexpectedResult,
    }
}

test "compiler rejects computed storage writes not covered by modifies" {
    const source_text =
        \\contract Vault {
        \\    storage total: u256 = 0;
        \\
        \\    pub fn wrong(owner: address, value: u256)
        \\        modifies total
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to '$computed_storage"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "is not covered by this function's `modifies` clause"));
}

test "compiler rejects public computed storage writes without modifies" {
    const source_text =
        \\contract Vault {
        \\    pub fn missing(owner: address, value: u256) {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\
        \\    fn private_helper(owner: address, value: u256) {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\
        \\    pub fn ok(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.v1", owner), 1)
        \\    {
        \\        private_helper(owner, value);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "computed storage write to '$computed_storage"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "requires a `modifies` computed storage range"));
    try testing.expectEqual(@as(usize, 1), countDiagnosticMessages(&typecheck.diagnostics, "computed storage write to '$computed_storage[fixed.v1][owner][0]' requires a `modifies` computed storage range"));
}

test "compiler supports bounded computed storage modifies ranges" {
    const source_text =
        \\comptime const std_storage = @import("std/storage");
        \\
        \\contract Vault {
        \\    pub fn ok(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.v1", owner), 1)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\
        \\    pub fn ok_std(owner: address, value: u256)
        \\        modifies std_storage.range(std_storage.derive("fixed.std", owner), 2)
        \\    {
        \\        let slot: StorageSlot = std_storage.derive("fixed.std", owner);
        \\        std_storage.words.store(slot, 1, value);
        \\    }
        \\
        \\    pub fn wrong_namespace(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.other", owner), 1)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\
        \\    pub fn unbounded(owner: address, len: u256, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.v1", owner), len)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\
        \\    pub fn unbounded_std(owner: address, len: u256, value: u256)
        \\        modifies std_storage.range(std_storage.derive("fixed.std", owner), len)
        \\    {
        \\        let slot: StorageSlot = std_storage.derive("fixed.std", owner);
        \\        std_storage.words.store(slot, 0, value);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const contract = try firstContract(ast_file);

    var ok: ?compiler.ast.ItemId = null;
    var ok_std: ?compiler.ast.ItemId = null;
    for (contract.members) |member_id| {
        switch (ast_file.item(member_id).*) {
            .Function => |function| {
                if (std.mem.eql(u8, function.name, "ok")) ok = member_id;
                if (std.mem.eql(u8, function.name, "ok_std")) ok_std = member_id;
            },
            else => {},
        }
    }

    switch (typecheck.itemEffect(ok.?)) {
        .writes => |effect| {
            try testing.expectEqual(@as(usize, 1), effect.slots.len);
            try expectEffectSlotPath(effect.slots[0], "$computed_storage[fixed.v1][param#0][0]");
        },
        else => return error.TestUnexpectedResult,
    }
    switch (typecheck.itemEffect(ok_std.?)) {
        .writes => |effect| {
            try testing.expectEqual(@as(usize, 1), effect.slots.len);
            try expectEffectSlotPath(effect.slots[0], "$computed_storage[fixed.std][param#0][1]");
        },
        else => return error.TestUnexpectedResult,
    }

    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to '$computed_storage"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "is not covered by this function's `modifies` clause"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "`modifies` computed storage ranges require a literal bounded word count in v1"));
}

test "compiler rejects computed storage writes outside declared bounded range" {
    const source_text =
        \\contract Vault {
        \\    pub fn wrong(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.v1", owner), 1)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        @storageWordStore(slot, 1, value);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to '$computed_storage"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "[1]' is not covered by this function's `modifies` clause"));
}

test "compiler rejects computed storage writes with unknown offsets under bounded ranges" {
    const source_text =
        \\contract Vault {
        \\    pub fn wrong(owner: address, offset: u256, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.v1", owner), 1)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        @storageWordStore(slot, offset + 1, value);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to '$computed_storage"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "[?]' is not covered by this function's `modifies` clause"));
}

test "compiler rejects unknown declared range tails instead of covering arbitrary offsets" {
    const source_text =
        \\comptime const std_storage = @import("std/storage");
        \\contract Vault {
        \\    pub fn builtin(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("range.unknown", owner), 2)
        \\    {
        \\        @storageWordStore(@storageDerive("range.unknown", owner), 7, value);
        \\    }
        \\    pub fn library(owner: address, value: u256)
        \\        modifies std_storage.range(std_storage.derive("range.unknown", owner), 2)
        \\    {
        \\        std_storage.words.store(std_storage.derive("range.unknown", owner), 7, value);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();
    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    // Inject an unparseable range literal after parsing, so this exercises
    // coverage's unknown-tail refusal rather than stopping at a lexer error.
    var corrupted: usize = 0;
    for (ast_file.expressions) |*expr| {
        if (expr.* == .IntegerLiteral and std.mem.eql(u8, expr.IntegerLiteral.text, "2")) {
            expr.IntegerLiteral.text = "0x";
            corrupted += 1;
        }
    }
    try testing.expectEqual(@as(usize, 2), corrupted);
    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expectEqual(@as(usize, 2), countDiagnosticMessages(&typecheck.diagnostics, "storage write to '$computed_storage[range.unknown][owner][7]' is not covered by this function's `modifies` clause"));
}

test "compiler rejects fixed size data helper writes outside declared bounded range" {
    const source_text =
        \\comptime const std_storage = @import("std/storage");
        \\comptime const fixed = @import("std/storage/fixed_size_data");
        \\
        \\contract Vault {
        \\    pub fn wrong(owner: address, first: u256, second: u256, third: u256)
        \\        modifies std_storage.range(std_storage.derive("fixed.v1", owner), 2)
        \\    {
        \\        let slot: StorageSlot = std_storage.derive("fixed.v1", owner);
        \\        let data: [u256; 3] = [first, second, third];
        \\        fixed.store(slot, data);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to '$computed_storage"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "[0..3]' is not covered by this function's `modifies` clause"));
}

test "compiler substitutes named storage helper effects and rejects the wrong forwarded frame" {
    var wrong = try compilePackage("tests/negative/modifies_helper_wrong_forwarded_key.ora");
    defer wrong.deinit();
    const wrong_typecheck = try wrong.db.moduleTypeCheck(wrong.root_module_id);
    try testing.expect(diagnosticMessagesContain(&wrong_typecheck.diagnostics, "storage write to 'm[b]' is not covered by this function's `modifies` clause"));

    const source_text =
        \\contract CorrectForwardedKey {
        \\    storage m: map<u256, u256>;
        \\    fn leaf(k: u256) -> u256 modifies m[k] { m[k] = 1; return 0; }
        \\    pub fn relay(a: u256, b: u256) -> u256
        \\        requires a != b
        \\        modifies m[b]
        \\    { return leaf(b); }
        \\}
    ;
    var correct = try compileText(source_text);
    defer correct.deinit();
    const correct_typecheck = try correct.db.moduleTypeCheck(correct.root_module_id);
    try testing.expect(correct_typecheck.diagnostics.isEmpty());
    _ = try correct.db.lowerToHir(correct.root_module_id);
}

test "compiler substitutes named storage helper effects for literals forwarding and nested keys" {
    const source_text =
        \\contract Effects {
        \\    storage m: map<u256, u256>;
        \\    storage nested: map<u256, map<u256, u256>>;
        \\    fn lookup(k: u256) -> u256 { return m[k]; }
        \\    fn write(k: u256) modifies m[k] { m[k] = 1; }
        \\    fn pair(x: u256, y: u256) modifies nested[x][y] { nested[x][y] = 1; }
        \\    fn middle(x: u256, y: u256) modifies m[y] { write(y); }
        \\    pub fn literal() -> u256 { return lookup(7); }
        \\    pub fn forward(a: u256, b: u256) -> u256 { return lookup(b); }
        \\    pub fn aligned(k: u256) -> u256 { return lookup(k); }
        \\    pub fn writeLiteral() modifies m[7] { write(7); }
        \\    pub fn writeForward(a: u256, b: u256) modifies m[b] { write(b); }
        \\    pub fn writeAligned(k: u256) modifies m[k] { write(k); }
        \\    pub fn writeTwice(a: u256, b: u256) modifies m[a] { middle(b, a); }
        \\    pub fn writePair(a: u256, b: u256) modifies nested[b][a] { pair(b, a); }
        \\}
    ;
    var compilation = try compileText(source_text);
    defer compilation.deinit();
    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());
    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const contract = try firstContract(ast_file);
    const expectations = .{
        .{ "literal", "m[7]", false },
        .{ "forward", "m[param#1]", false },
        .{ "aligned", "m[param#0]", false },
        .{ "writeLiteral", "m[7]", true },
        .{ "writeForward", "m[param#1]", true },
        .{ "writeAligned", "m[param#0]", true },
        .{ "writeTwice", "m[param#0]", true },
        .{ "writePair", "nested[param#1][param#0]", true },
    };
    inline for (expectations) |expected| {
        var found = false;
        for (contract.members) |member| {
            const item = ast_file.item(member);
            if (item.* != .Function or !std.mem.eql(u8, item.Function.name, expected[0])) continue;
            const effect = typecheck.itemEffect(member);
            const slots = if (expected[2]) effect.writeSlots() else effect.readSlots();
            try testing.expectEqual(@as(usize, 1), slots.len);
            try expectEffectSlotPath(slots[0], expected[1]);
            found = true;
        }
        try testing.expect(found);
    }
}

test "compiler substitutes named storage helper effects with unknown arguments conservatively" {
    const source_text =
        \\contract Effects {
        \\    storage m: map<u256, u256>;
        \\    fn write(k: u256) modifies m[k] { m[k] = 1; }
        \\    pub fn wrong(a: u256) modifies m[a] { write(a +% 1); }
        \\    pub fn broad(a: u256) modifies m { write(a +% 1); }
        \\}
    ;
    var compilation = try compileText(source_text);
    defer compilation.deinit();
    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expectEqual(@as(usize, 1), countDiagnosticMessages(&typecheck.diagnostics, "storage write to 'm[?]' is not covered by this function's `modifies` clause"));
    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const contract = try firstContract(ast_file);
    for (contract.members) |member| {
        const item = ast_file.item(member);
        if (item.* != .Function or std.mem.eql(u8, item.Function.name, "write")) continue;
        const slots = typecheck.itemEffect(member).writeSlots();
        try testing.expectEqual(@as(usize, 1), slots.len);
        try expectEffectSlotPath(slots[0], "m[?]");
    }
}

test "compiler substitutes named storage helper effects with environment keys" {
    const source_text =
        \\contract Effects {
        \\    storage balances: map<address, u256>;
        \\    fn write(owner: address) modifies balances[owner] { balances[owner] = 1; }
        \\    pub fn caller() modifies balances[std.msg.sender()] { write(std.msg.sender()); }
        \\    pub fn origin() modifies balances[std.tx.origin()] { write(std.tx.origin()); }
        \\}
    ;
    var compilation = try compileText(source_text);
    defer compilation.deinit();
    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());
}

test "compiler substitutes computed storage slot arguments through helper effects" {
    const source_text =
        \\contract Vault {
        \\    fn write(slot: StorageSlot, value: u256) {
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\
        \\    pub fn ok(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.v1", owner), 1)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        write(slot, value);
        \\    }
        \\
        \\    pub fn wrong(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.other", owner), 1)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        write(slot, value);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const contract = try firstContract(ast_file);

    var ok: ?compiler.ast.ItemId = null;
    for (contract.members) |member_id| {
        switch (ast_file.item(member_id).*) {
            .Function => |function| {
                if (std.mem.eql(u8, function.name, "ok")) ok = member_id;
            },
            else => {},
        }
    }

    switch (typecheck.itemEffect(ok.?)) {
        .writes => |effect| {
            try testing.expectEqual(@as(usize, 1), effect.slots.len);
            try expectEffectSlotPath(effect.slots[0], "$computed_storage[fixed.v1][param#0][0]");
        },
        else => return error.TestUnexpectedResult,
    }
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to '$computed_storage"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "is not covered by this function's `modifies` clause"));
}

test "compiler substitutes imported computed storage helper effects" {
    const source_text =
        \\comptime const std_storage = @import("std/storage");
        \\
        \\contract Vault {
        \\    pub fn ok(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.v1", owner), 1)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        std_storage.words.store(slot, 0, value);
        \\    }
        \\
        \\    pub fn clear(owner: address)
        \\        modifies @storageRange(@storageDerive("fixed.v1", owner), 2)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        let range: StorageRange = std_storage.range(slot, 2);
        \\        std_storage.words.erase(range);
        \\    }
        \\
        \\    pub fn wrong(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.other", owner), 1)
        \\    {
        \\        let slot: StorageSlot = @storageDerive("fixed.v1", owner);
        \\        std_storage.words.store(slot, 0, value);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const contract = try firstContract(ast_file);

    var ok: ?compiler.ast.ItemId = null;
    var clear: ?compiler.ast.ItemId = null;
    for (contract.members) |member_id| {
        switch (ast_file.item(member_id).*) {
            .Function => |function| {
                if (std.mem.eql(u8, function.name, "ok")) ok = member_id;
                if (std.mem.eql(u8, function.name, "clear")) clear = member_id;
            },
            else => {},
        }
    }

    switch (typecheck.itemEffect(ok.?)) {
        .writes => |effect| {
            try testing.expectEqual(@as(usize, 1), effect.slots.len);
            try expectEffectSlotPath(effect.slots[0], "$computed_storage[fixed.v1][param#0][0]");
        },
        else => return error.TestUnexpectedResult,
    }
    switch (typecheck.itemEffect(clear.?)) {
        .writes => |effect| {
            try testing.expectEqual(@as(usize, 1), effect.slots.len);
            try expectEffectSlotPath(effect.slots[0], "$computed_storage[fixed.v1][param#0][0..2]");
        },
        else => return error.TestUnexpectedResult,
    }
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to '$computed_storage"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "is not covered by this function's `modifies` clause"));
}

test "compiler preserves computed storage slots returned by private helpers in effects" {
    const source_text =
        \\contract Vault {
        \\    fn slotFor(owner: address) -> StorageSlot {
        \\        let slot: StorageSlot = @storageDerive("fixed.helper", owner);
        \\        return slot;
        \\    }
        \\
        \\    pub fn ok(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.helper", owner), 1)
        \\    {
        \\        let slot: StorageSlot = slotFor(owner);
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\
        \\    pub fn wrong(owner: address, value: u256)
        \\        modifies @storageRange(@storageDerive("fixed.other", owner), 1)
        \\    {
        \\        let slot: StorageSlot = slotFor(owner);
        \\        @storageWordStore(slot, 0, value);
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const contract = try firstContract(ast_file);

    var ok: ?compiler.ast.ItemId = null;
    for (contract.members) |member_id| {
        switch (ast_file.item(member_id).*) {
            .Function => |function| {
                if (std.mem.eql(u8, function.name, "ok")) ok = member_id;
            },
            else => {},
        }
    }

    switch (typecheck.itemEffect(ok.?)) {
        .writes => |effect| {
            try testing.expectEqual(@as(usize, 1), effect.slots.len);
            try expectEffectSlotPath(effect.slots[0], "$computed_storage[fixed.helper][param#0][0]");
        },
        else => return error.TestUnexpectedResult,
    }
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to '$computed_storage"));
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "is not covered by this function's `modifies` clause"));
}

test "compiler treats modifies empty form as no storage writes" {
    const source_text =
        \\contract Vault {
        \\    storage total: u256 = 0;
        \\    storage balances: map<address, u256>;
        \\
        \\    pub fn ok(user: address) -> u256
        \\        modifies()
        \\    {
        \\        return balances[user];
        \\    }
        \\
        \\    pub fn bad(value: u256)
        \\        modifies()
        \\    {
        \\        total = value;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, "storage write to 'total' is not covered by this function's `modifies` clause"));
}

test "compiler propagates inline storage writes into caller modifies checks" {
    const accepted_source =
        \\contract Vault {
        \\    storage total: u256 = 0;
        \\
        \\    inline fn writeTotal(value: u256) {
        \\        total = value;
        \\    }
        \\
        \\    pub fn ok(value: u256)
        \\        modifies total
        \\    {
        \\        writeTotal(value);
        \\    }
        \\}
    ;

    var accepted = try compileText(accepted_source);
    defer accepted.deinit();

    const accepted_typecheck = try accepted.db.moduleTypeCheck(accepted.root_module_id);
    try testing.expect(accepted_typecheck.diagnostics.isEmpty());

    const rejected_source =
        \\contract Vault {
        \\    storage total: u256 = 0;
        \\
        \\    inline fn writeTotal(value: u256) {
        \\        total = value;
        \\    }
        \\
        \\    pub fn missing(value: u256)
        \\        modifies()
        \\    {
        \\        writeTotal(value);
        \\    }
        \\}
    ;

    var rejected = try compileText(rejected_source);
    defer rejected.deinit();

    const rejected_typecheck = try rejected.db.moduleTypeCheck(rejected.root_module_id);
    try testing.expect(diagnosticMessagesContain(&rejected_typecheck.diagnostics, "storage write to 'total' is not covered by this function's `modifies` clause"));
}

test "compiler rejects modifies empty form combined with non-empty clauses" {
    const source_text =
        \\contract Vault {
        \\    storage total: u256 = 0;
        \\
        \\    pub fn bad(value: u256)
        \\        modifies()
        \\        modifies total
        \\    {
        \\        total = value;
        \\    }
        \\
        \\    pub fn also_bad(value: u256)
        \\        modifies total
        \\        modifies()
        \\    {
        \\        total = value;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expectEqual(@as(usize, 2), countDiagnosticMessages(&typecheck.diagnostics, "`modifies()` cannot be combined with non-empty `modifies` clauses"));
}

test "compiler lowers checked modifies declarations into HIR metadata" {
    const source_text =
        \\contract Vault {
        \\    struct Config {
        \\        owner: address,
        \\        admin: address,
        \\    }
        \\
        \\    storage config: Config;
        \\    storage balances: map<address, u256>;
        \\    storage allowances: map<address, map<address, u256>>;
        \\
        \\    fn touch(owner: address, spender: address, value: u256)
        \\        modifies config.owner, balances[owner], allowances[owner][spender]
        \\    {
        \\        config.owner = owner;
        \\        balances[owner] = value;
        \\        allowances[owner][spender] = value;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const contract_id = ast_file.root_items[0];
    const contract = ast_file.item(contract_id).Contract;
    var function_id: ?compiler.ast.ItemId = null;
    for (contract.members) |member_id| {
        if (ast_file.item(member_id).* == .Function) {
            function_id = member_id;
            break;
        }
    }
    try testing.expect(function_id != null);

    const function_facts = try compilation.db.verificationFacts(compilation.root_module_id, .{ .item = function_id.? });
    try testing.expectEqual(@as(usize, 1), function_facts.facts.len);
    try testing.expectEqual(compiler.sema.VerificationFactKind.modifies, function_facts.facts[0].kind);
    try testing.expectEqual(function_id.?, function_facts.facts[0].owner.itemId().?);

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    const hir_text = try hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, hir_text, "ora.modifies_slots = [\"config.owner\", \"balances[param#0]\", \"allowances[param#0][param#1]\"]"));
}

test "compiler corpus covers modifies sema matrix" {
    const Probe = struct {
        path: []const u8,
        expected_diagnostic: []const u8 = "",
    };

    const probes = [_]Probe{
        .{ .path = "ora-example/corpus/modifies/pass_supported_paths.ora" },
        .{ .path = "ora-example/corpus/modifies/pass_empty_no_writes.ora" },
        .{
            .path = "ora-example/corpus/modifies/fail_unsupported_map_key.ora",
            .expected_diagnostic = "`modifies` map keys must be literals, function parameters, `std.msg.sender()`, or `std.tx.origin()` in v1",
        },
        .{
            .path = "ora-example/corpus/modifies/fail_mixed_indexed_field_path.ora",
            .expected_diagnostic = "`modifies` v1 does not support mixed indexed-field storage paths such as `users[user].balance`",
        },
        .{
            .path = "ora-example/corpus/modifies/fail_external_storage_path.ora",
            .expected_diagnostic = "`modifies` v1 only supports current-contract storage paths such as `total`, `config.owner`, `balances[user]`, or `allowances[owner][spender]`",
        },
        .{
            .path = "ora-example/corpus/modifies/fail_write_outside_declared.ora",
            .expected_diagnostic = "is not covered by this function's `modifies` clause",
        },
        .{
            .path = "ora-example/corpus/modifies/fail_empty_with_write.ora",
            .expected_diagnostic = "storage write to 'total' is not covered by this function's `modifies` clause",
        },
        .{
            .path = "ora-example/corpus/modifies/fail_empty_mixed.ora",
            .expected_diagnostic = "`modifies()` cannot be combined with non-empty `modifies` clauses",
        },
    };

    for (probes) |probe| {
        var compilation = try compilePackage(probe.path);
        defer compilation.deinit();

        const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
        if (probe.expected_diagnostic.len == 0) {
            try testing.expect(typecheck.diagnostics.isEmpty());
        } else {
            try testing.expect(diagnosticMessagesContain(&typecheck.diagnostics, probe.expected_diagnostic));
        }
    }
}

test "compiler extracts verification facts and lowers HIR handles" {
    const source_text =
        \\contract Counter {
        \\    invariant total >= 0;
        \\    storage var total: u256;
        \\
        \\    pub fn set(next: u256) -> u256
        \\        requires next >= 0;
        \\        ensures result >= 0;
        \\    {
        \\        total = next;
        \\        return total;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const contract_id = ast_file.root_items[0];
    const facts = try compilation.db.verificationFacts(compilation.root_module_id, .{ .item = contract_id });
    try testing.expect(facts.facts.len >= 1);

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    try testing.expect(hir_result.items.len >= 2);
    try testing.expect(hir_result.module.raw_module.ptr != null);

    const hir_text = try hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.contract"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "func.func @set"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.global"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.requires"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.ensures"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.sstore"));
}

test "compiler verification facts include guard clauses" {
    const source_text =
        \\pub fn keep(next: u256) -> bool
        \\    requires next >= 0
        \\    guard next < 10
        \\    ensures result
        \\{
        \\    return true;
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const function_id = ast_file.root_items[0];

    const function_facts = try compilation.db.verificationFacts(compilation.root_module_id, .{ .item = function_id });
    const body_facts = try compilation.db.verificationFacts(compilation.root_module_id, .{ .body = ast_file.item(function_id).Function.body });

    try testing.expectEqual(@as(usize, 3), function_facts.facts.len);
    try testing.expectEqual(compiler.sema.VerificationFactKind.requires, function_facts.facts[0].kind);
    try testing.expectEqual(compiler.sema.VerificationFactKind.guard, function_facts.facts[1].kind);
    try testing.expectEqual(compiler.sema.VerificationFactKind.ensures, function_facts.facts[2].kind);

    try testing.expectEqual(@as(usize, 3), body_facts.facts.len);
    try testing.expectEqual(compiler.sema.VerificationFactKind.requires, body_facts.facts[0].kind);
    try testing.expectEqual(compiler.sema.VerificationFactKind.guard, body_facts.facts[1].kind);
    try testing.expectEqual(compiler.sema.VerificationFactKind.ensures, body_facts.facts[2].kind);
}

test "compiler lowers guard clauses through runtime assert and assume" {
    const source_text =
        \\pub fn safe_add(amount: u256) -> bool
        \\    guard amount < 10;
        \\{
        \\    return true;
        \\}
    ;

    const hir_text = try renderHirTextForSource(source_text);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.assert"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.assume"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "\"guard_clause\""));
}

test "compiler keeps guard lowering even when function already starts with same filter" {
    const source_text =
        \\pub fn safe_add(amount: u256) -> bool
        \\    guard amount < 10;
        \\{
        \\    if (!(amount < 10)) {
        \\        return false;
        \\    }
        \\    return true;
        \\}
    ;

    const hir_text = try renderHirTextForSource(source_text);
    defer testing.allocator.free(hir_text);

    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, hir_text, "\"guard violation path: amount < 10\""));
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, hir_text, "\"guard_clause\""));
}

test "compiler does not erase guard-clause obligations after verification cleanup" {
    const source_text =
        \\pub fn safe_add(amount: u256) -> bool
        \\    requires amount < 10;
        \\    guard amount < 10;
        \\{
        \\    return true;
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);

    var verifier = try z3_verification.VerificationPass.init(testing.allocator);
    defer verifier.deinit();
    var formal_bindings = try h.collectFormalQueryBindingsForVerifier(testing.allocator, hir_result.module.raw_module);
    defer {
        formal_bindings.formal_result.deinit();
        testing.allocator.free(formal_bindings.z3_bindings);
    }
    verifier.setFormalQueryBindings(formal_bindings.z3_bindings);

    var vr = try verifier.runVerificationPass(hir_result.module.raw_module);
    defer vr.deinit();

    try testing.expect(vr.success);
    try testing.expectEqual(@as(usize, 0), vr.proven_guard_ids.count());

    const mutable_hir_result = @constCast(hir_result);
    try mutable_hir_result.cleanupRefinementGuards(testing.allocator, &vr.proven_guard_ids);
    const hir_text = try mutable_hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, hir_text, "\"guard_clause\""));
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, hir_text, "cf.assert"));
}

test "compiler verification facts respect item and body keys" {
    const source_text =
        \\contract Counter {
        \\    invariant total >= 0;
        \\    storage var total: u256;
        \\
        \\    pub fn set(next: u256) -> u256
        \\        requires next >= 0;
        \\        ensures result >= 0;
        \\    {
        \\        return next;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const module = compilation.db.sources.module(compilation.root_module_id);
    const ast_file = try compilation.db.astFile(module.file_id);
    const contract_id = ast_file.root_items[0];
    const contract = ast_file.item(contract_id).Contract;

    var function_id: ?compiler.ast.ItemId = null;
    for (contract.members) |member_id| {
        if (ast_file.item(member_id).* == .Function) {
            function_id = member_id;
            break;
        }
    }
    try testing.expect(function_id != null);

    const function = ast_file.item(function_id.?).Function;
    const contract_facts = try compilation.db.verificationFacts(compilation.root_module_id, .{ .item = contract_id });
    const function_facts = try compilation.db.verificationFacts(compilation.root_module_id, .{ .item = function_id.? });
    const body_facts = try compilation.db.verificationFacts(compilation.root_module_id, .{ .body = function.body });

    try testing.expectEqual(@as(usize, 1), contract_facts.facts.len);
    try testing.expectEqual(compiler.sema.VerificationFactKind.contract_invariant, contract_facts.facts[0].kind);
    try testing.expectEqual(compiler.sema.VerificationContext.contract, contract_facts.facts[0].context);

    try testing.expectEqual(@as(usize, 2), function_facts.facts.len);
    try testing.expectEqual(compiler.sema.VerificationFactKind.requires, function_facts.facts[0].kind);
    try testing.expectEqual(compiler.sema.VerificationFactKind.ensures, function_facts.facts[1].kind);

    try testing.expectEqual(@as(usize, 2), body_facts.facts.len);
    try testing.expectEqual(compiler.sema.VerificationFactKind.requires, body_facts.facts[0].kind);
    try testing.expectEqual(compiler.sema.VerificationFactKind.ensures, body_facts.facts[1].kind);
}

test "compiler verification facts include loop invariants and havoc targets" {
    const source_text =
        \\pub fn run(limit: u256) {
        \\    let total = 0;
        \\    while (total < limit)
        \\        invariant total <= limit;
        \\    {
        \\        havoc total;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const module = compilation.db.sources.module(compilation.root_module_id);
    const ast_file = try compilation.db.astFile(module.file_id);
    const function_id = ast_file.root_items[0];
    const function = ast_file.item(function_id).Function;
    const body = ast_file.body(function.body);
    const while_stmt_id = body.statements[1];
    const while_stmt = ast_file.statement(while_stmt_id).While;
    const havoc_stmt_id = ast_file.body(while_stmt.body).statements[0];

    const facts = try compilation.db.verificationFacts(compilation.root_module_id, .{ .item = function_id });
    try testing.expectEqual(@as(usize, 2), facts.facts.len);
    try testing.expectEqual(compiler.sema.VerificationFactKind.loop_invariant, facts.facts[0].kind);
    try testing.expectEqual(compiler.sema.VerificationContext.loop, facts.facts[0].context);
    try testing.expect(facts.facts[0].expr != null);
    try testing.expect(facts.facts[0].target_name == null);
    const loop_owner = facts.facts[0].owner.statementOwner().?;
    try testing.expectEqual(function_id, loop_owner.item);
    try testing.expectEqual(while_stmt_id, loop_owner.stmt);

    try testing.expectEqual(compiler.sema.VerificationFactKind.havoc, facts.facts[1].kind);
    try testing.expect(facts.facts[1].expr == null);
    try testing.expectEqualStrings("total", facts.facts[1].target_name.?);
    const havoc_owner = facts.facts[1].owner.statementOwner().?;
    try testing.expectEqual(function_id, havoc_owner.item);
    try testing.expectEqual(havoc_stmt_id, havoc_owner.stmt);

    const statement_facts = try compilation.db.verificationFacts(compilation.root_module_id, .{
        .statement = .{ .item = function_id, .stmt = while_stmt_id },
    });
    try testing.expectEqual(@as(usize, 1), statement_facts.facts.len);
    try testing.expectEqual(compiler.sema.VerificationFactKind.loop_invariant, statement_facts.facts[0].kind);
}

test "compiler inserts parameter refinement guards in HIR" {
    const source_text =
        \\pub fn guarded(
        \\    bounded: MinValue<u256, 100>,
        \\    bounded_max: MaxValue<u256, 200>,
        \\    bounded_range: InRange<u256, 50, 150>,
        \\    rate: BasisPoints<u256>,
        \\    amount: NonZero<u256>,
        \\    target: NonZeroAddress,
        \\) -> u256 {
        \\    return bounded;
        \\}
    ;

    const hir_text = try renderHirTextForSource(source_text);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.refinement_guard"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "parameter_refinement"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "MinValue"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "MaxValue"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "InRange"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "BasisPoints"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "NonZero"));
    // Runtime guard messages are pinned to refinement_semantics.expectationText.
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "expected MinValue value >= 100"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "expected MaxValue value <= 200"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "expected InRange value between 50 and 150"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "expected BasisPoints value between 0 and 10000"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "expected NonZero value != 0"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "expected NonZeroAddress value != 0"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.refinement_to_base"));
}

test "compiler inserts refinement flow conversions in HIR" {
    const source_text =
        \\pub fn promote(value: u256) -> MinValue<u256, 100> {
        \\    return @cast(MinValue<u256, 100>, value);
        \\}
    ;

    const hir_text = try renderHirTextForSource(source_text);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.base_to_refinement"));
}

test "compiler inserts refinement call conversions in HIR" {
    const source_text =
        \\fn take_base(value: u256) -> u256 {
        \\    return value;
        \\}
        \\
        \\fn take_refined(value: MinValue<u256, 100>) -> MinValue<u256, 100> {
        \\    return value;
        \\}
        \\
        \\pub fn bridge(
        \\    raw: u256,
        \\    bounded: MinValue<u256, 100>,
        \\) -> u256 {
        \\    let left = take_base(bounded);
        \\    let right = take_refined(raw);
        \\    return left;
        \\}
    ;

    const hir_text = try renderHirTextForSource(source_text);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 2, "ora.refinement_to_base"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.base_to_refinement"));
}

test "compiler inserts refinement conversions for struct field construction" {
    const source_text =
        \\struct Box {
        \\    value: MinValue<u256, 10>;
        \\}
        \\
        \\pub fn read(raw: u256) -> u256 {
        \\    let box = Box { value: raw };
        \\    return box.value;
        \\}
    ;

    const hir_text = try renderHirTextForSource(source_text);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.base_to_refinement"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.struct_instantiate"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.refinement_to_base"));
}

test "compiler accepts guardable refinement flows into ADT variant payloads" {
    const source_text =
        \\enum MaybeAmount {
        \\    None,
        \\    Value(MinValue<u256, 10>),
        \\}
        \\
        \\pub fn read(raw: u256) -> u256 {
        \\    let maybe = MaybeAmount.Value(raw);
        \\    return match (maybe) {
        \\        MaybeAmount.Value(value) => value,
        \\        MaybeAmount.None => 0,
        \\    };
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    const hir_text = try hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.base_to_refinement"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.adt.construct"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.refinement_to_base"));
}

test "compiler cleans refinement guards to cf.assert" {
    const source_text =
        \\pub fn guarded(
        \\    bounded: MinValue<u256, 100>,
        \\) -> u256 {
        \\    return bounded;
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    const mutable_hir_result = @constCast(hir_result);
    var empty_guards = std.StringHashMap(void).init(testing.allocator);
    defer empty_guards.deinit();

    try mutable_hir_result.cleanupRefinementGuards(testing.allocator, &empty_guards);
    const hir_text = try mutable_hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expect(!std.mem.containsAtLeast(u8, hir_text, 1, "ora.refinement_guard"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "cf.assert"));
}

test "compiler lowers for invariants through ora.invariant" {
    const source_text =
        \\pub fn scan(values: slice[u256]) {
        \\    for (values) |value, index|
        \\        invariant value >= index;
        \\    {
        \\        assert(value >= index, "ordered");
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    const hir_text = try hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "scf.for"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.invariant"));
    try testing.expect(!std.mem.containsAtLeast(u8, hir_text, 1, "ora.for_placeholder"));
}

test "compiler lowers named contract invariants through ora.invariant" {
    const source_text =
        \\contract Counter {
        \\    storage var value: u256;
        \\    invariant value_nonnegative(value >= 0);
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    const hir_text = try hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.invariant"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "arith.cmpi"));
    try testing.expect(!std.mem.containsAtLeast(u8, hir_text, 1, "\"ora.call\""));
}

test "compiler lowers unsigned requires comparisons with unsigned predicates" {
    const source_text =
        \\comptime const std = @import("std");
        \\
        \\contract Counter {
        \\    storage var value: u256;
        \\
        \\    pub fn bump()
        \\        requires (value < std.constants.U256_MAX)
        \\    {
        \\        value = value + 1;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    const hir_text = try hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "arith.cmpi ult"));
    try testing.expect(!std.mem.containsAtLeast(u8, hir_text, 1, "arith.cmpi slt"));
}

test "compiler rejects base integer flow into exact and scaled refinements" {
    const exact_source =
        \\pub fn exactFromBase(x: u256) {
        \\    let exact_x: Exact<u256> = x;
        \\}
    ;

    var exact_compilation = try compileText(exact_source);
    defer exact_compilation.deinit();

    const exact_root = exact_compilation.db.sources.module(exact_compilation.root_module_id);
    const exact_ast = try exact_compilation.db.astFile(exact_root.file_id);
    const exact_typecheck = try exact_compilation.db.typeCheck(exact_compilation.root_module_id, .{ .item = exact_ast.root_items[0] });
    try testing.expect(diagnosticMessagesContain(&exact_typecheck.diagnostics, "declaration expects type 'Exact"));

    const scaled_source =
        \\pub fn scaledFromBase(x: u256) {
        \\    let scaled_x: Scaled<u256, 18> = x;
        \\}
    ;

    var scaled_compilation = try compileText(scaled_source);
    defer scaled_compilation.deinit();

    const scaled_root = scaled_compilation.db.sources.module(scaled_compilation.root_module_id);
    const scaled_ast = try scaled_compilation.db.astFile(scaled_root.file_id);
    const scaled_typecheck = try scaled_compilation.db.typeCheck(scaled_compilation.root_module_id, .{ .item = scaled_ast.root_items[0] });
    try testing.expect(diagnosticMessagesContain(&scaled_typecheck.diagnostics, "declaration expects type 'Scaled"));
}

test "compiler lowers ghost items into ghost AST nodes" {
    const source_text =
        \\contract Spec {
        \\    ghost const LIMIT: u256 = 1;
        \\    ghost storage var hidden: u256;
        \\    ghost fn helper() -> u256 {
        \\        return LIMIT;
        \\    }
        \\    ghost {
        \\        let shadow = hidden;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const module = compilation.db.sources.module(compilation.root_module_id);
    const ast_file = try compilation.db.astFile(module.file_id);
    const contract = try firstContract(ast_file);
    try testing.expectEqual(@as(usize, 4), contract.members.len);

    const ghost_const = ast_file.item(contract.members[0]).Constant;
    try testing.expect(ghost_const.is_ghost);

    const ghost_field = ast_file.item(contract.members[1]).Field;
    try testing.expect(ghost_field.is_ghost);

    const ghost_fn = ast_file.item(contract.members[2]).Function;
    try testing.expect(ghost_fn.is_ghost);

    const ghost_block = ast_file.item(contract.members[3]).GhostBlock;
    const ghost_body = ast_file.body(ghost_block.body);
    try testing.expectEqual(@as(usize, 1), ghost_body.statements.len);
    try testing.expect(ast_file.statement(ghost_body.statements[0]).* == .VariableDecl);

    const facts = try compilation.db.verificationFacts(compilation.root_module_id, .{ .item = ast_file.root_items[0] });
    try testing.expectEqual(@as(usize, 4), facts.facts.len);
    try testing.expectEqual(compiler.sema.VerificationFactKind.ghost_constant, facts.facts[0].kind);
    try testing.expectEqual(compiler.sema.VerificationFactKind.ghost_field, facts.facts[1].kind);
    try testing.expectEqual(compiler.sema.VerificationFactKind.ghost_function, facts.facts[2].kind);
    try testing.expectEqual(compiler.sema.VerificationFactKind.ghost_block, facts.facts[3].kind);
    try testing.expectEqual(contract.members[0], facts.facts[0].owner.itemId().?);
    try testing.expectEqual(contract.members[1], facts.facts[1].owner.itemId().?);
    try testing.expectEqual(contract.members[2], facts.facts[2].owner.itemId().?);
    try testing.expectEqual(contract.members[3], facts.facts[3].owner.itemId().?);
}

test "compiler lowers ghost declarations into verification HIR" {
    const source_text =
        \\contract Spec {
        \\    ghost const LIMIT: u256 = 1;
        \\    ghost storage var hidden: u256;
        \\    ghost fn helper() -> u256 {
        \\        assert(true, "fn");
        \\        return LIMIT;
        \\    }
        \\    ghost {
        \\        assert(hidden == LIMIT, "block");
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    const hir_text = try hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.ghost = true"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.formal = true"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ghost_function"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ghost_variable"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ghost_constant"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ghost_assertion"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "ora.assert"));
}

test "compiler preserves nested while continue by guarding later statements" {
    const source_text =
        \\pub fn count(limit: u256) -> u256 {
        \\    let sum: u256 = 0;
        \\    let i: u256 = 0;
        \\    while (i < limit) {
        \\        i = i + 1;
        \\        if (i == 2) {
        \\            continue;
        \\        }
        \\        sum = sum + i;
        \\    }
        \\    return sum;
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    const hir_text = try hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 2, "memref.alloca() : memref<i1>"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 2, "memref.store %false"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "scf.if %"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "-> (i256, i256)"));
    try testing.expect(!std.mem.containsAtLeast(u8, hir_text, 1, "ora.while_placeholder"));
}

test "compiler lowers while invariants through ora.invariant" {
    const source_text =
        \\pub fn count(limit: u256) -> u256 {
        \\    let sum = 0;
        \\    let i = 0;
        \\    while (i < limit)
        \\        invariant(i <= limit)
        \\        invariant(sum <= limit)
        \\    {
        \\        i = i + 1;
        \\        sum = sum + 1;
        \\    }
        \\    return sum;
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const hir_result = try compilation.db.lowerToHir(compilation.root_module_id);
    const hir_text = try hir_result.renderText(testing.allocator);
    defer testing.allocator.free(hir_text);

    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 2, "ora.invariant"));
    try testing.expect(std.mem.containsAtLeast(u8, hir_text, 1, "scf.while"));
}

test "compiler accepts identical refinement types across calls and assignments" {
    const source_text =
        \\contract Probe {
        \\    fn same(x: MinValue<u256, 1>) -> bool {
        \\        return ok(x);
        \\    }
        \\    fn ok(x: MinValue<u256, 1>) -> bool {
        \\        return true;
        \\    }
        \\    storage var max_ltv: InRange<u256, 0, 10000> = 7500;
        \\    pub fn set(new_ltv: InRange<u256, 0, 10000>) {
        \\        max_ltv = new_ltv;
        \\    }
        \\}
    ;

    var compilation = try compileText(source_text);
    defer compilation.deinit();

    const ast_file = try compilation.db.astFile(compilation.db.sources.module(compilation.root_module_id).file_id);
    const typecheck = try compilation.db.typeCheck(compilation.root_module_id, .{ .item = ast_file.root_items[0] });
    try testing.expect(typecheck.diagnostics.isEmpty());
}

test "compiler accepts valid refinement subtyping example package" {
    var compilation = try compilePackage("ora-example/type-system/refinements/refinement_subtyping.ora");
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());
}

test "compiler accepts valid refinement coercion example package" {
    var compilation = try compilePackage("ora-example/type-system/refinements/refinement_coercion.ora");
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());
}

test "compiler accepts valid refinement in functions example package" {
    var compilation = try compilePackage("ora-example/type-system/refinements/refinement_in_functions.ora");
    defer compilation.deinit();

    const typecheck = try compilation.db.moduleTypeCheck(compilation.root_module_id);
    try testing.expect(typecheck.diagnostics.isEmpty());
}
