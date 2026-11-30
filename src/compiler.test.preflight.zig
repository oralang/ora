const std = @import("std");
const testing = std.testing;
const compiler_test_options = @import("compiler_test_options");

/// Exact `ora` artifact produced by the build graph compiling this test suite.
/// Formal CLI tests use this path instead of trusting the install prefix.
pub const ora_binary_path = compiler_test_options.ora_binary_path;

const installed_ora_binary_path = "zig-out/bin/ora";

fn fileSha256(path: []const u8) ![std.crypto.hash.sha2.Sha256.digest_length]u8 {
    var file = try std.Io.Dir.cwd().openFile(testing.io, path, .{});
    defer file.close(testing.io);

    var read_buffer: [64 * 1024]u8 = undefined;
    var chunk: [64 * 1024]u8 = undefined;
    var reader = file.reader(testing.io, &read_buffer);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    while (true) {
        const count = try reader.interface.readSliceShort(&chunk);
        hasher.update(chunk[0..count]);
        if (count != chunk.len) return hasher.finalResult();
    }
}

fn requireCurrentInstalledBinary(expected: [32]u8, installed: [32]u8) !void {
    if (!std.mem.eql(u8, &expected, &installed))
        return error.StaleInstalledOraBinary;
}

test "formal CLI binary matches the current build graph artifact" {
    if (std.mem.eql(u8, ora_binary_path, installed_ora_binary_path))
        return error.FormalCliBinaryPathNotBuildArtifact;
    const expected = try fileSha256(ora_binary_path);
    const installed = fileSha256(installed_ora_binary_path) catch |err| switch (err) {
        error.FileNotFound => return error.InstalledOraBinaryMissing,
        else => return err,
    };
    try requireCurrentInstalledBinary(expected, installed);
}

test "formal CLI preflight rejects a different installed artifact" {
    try testing.expectError(
        error.StaleInstalledOraBinary,
        requireCurrentInstalledBinary(@as([32]u8, @splat(0)), @as([32]u8, @splat(1))),
    );
}

test "build artifact cleanup preserves exact dotted stems" {
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{
        .sub_path = "price.ora",
        .data = "contract Price { pub fn quote(n: u256) -> u256 requires(n < 10) { return n + 7; } }",
    });
    try tmp.dir.writeFile(testing.io, .{
        .sub_path = "price.v2.ora",
        .data = "contract PriceV2 { pub fn quote(n: u256) -> u256 requires(n < 10) { return n + 8; } }",
    });
    const neighbors = [_][]const u8{ "out/bin/price.v2.hex", "out/abi/price.v2.abi.json", "out/sir/price.v2.sir" };
    for (neighbors) |path| {
        try tmp.dir.createDirPath(testing.io, std.fs.path.dirname(path).?);
        try tmp.dir.writeFile(testing.io, .{ .sub_path = path, .data = "neighbor artifact\n" });
    }
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(root);
    const output = try std.fs.path.join(allocator, &.{ root, "out" });
    defer allocator.free(output);
    var first_hex: ?[]u8 = null;
    defer if (first_hex) |bytes| allocator.free(bytes);
    var second_hex: ?[]u8 = null;
    defer if (second_hex) |bytes| allocator.free(bytes);
    const stems = [_][]const u8{ "price", "price.v2", "price" };
    for (stems, 0..) |stem, phase| {
        if (phase == 2) try tmp.dir.writeFile(testing.io, .{ .sub_path = "out/bin/price.hex", .data = "stale" });
        const source = try std.fmt.allocPrint(allocator, "{s}/{s}.ora", .{ root, stem });
        defer allocator.free(source);
        const result = try std.process.run(allocator, testing.io, .{
            .argv = &.{ ora_binary_path, "build", source, "--out-dir", output },
            .stdout_limit = .limited(4 * 1024 * 1024),
            .stderr_limit = .limited(4 * 1024 * 1024),
        });
        defer allocator.free(result.stdout);
        defer allocator.free(result.stderr);
        if (result.term != .exited or result.term.exited != 0) {
            std.debug.print("build {s}: {any}\n{s}\n{s}\n", .{ stem, result.term, result.stdout, result.stderr });
            return error.TestUnexpectedResult;
        }
        const hex = try tmp.dir.readFileAlloc(testing.io, "out/bin/price.hex", allocator, .limited(1024 * 1024));
        defer allocator.free(hex);
        try testing.expect(hex.len > 0);
        if (phase == 0) {
            first_hex = try allocator.dupe(u8, hex);
            for (neighbors) |path| {
                const bytes = try tmp.dir.readFileAlloc(testing.io, path, allocator, .limited(1024));
                defer allocator.free(bytes);
                try testing.expectEqualStrings("neighbor artifact\n", bytes);
            }
        } else {
            try testing.expectEqualStrings(first_hex.?, hex);
            const neighbor = try tmp.dir.readFileAlloc(testing.io, neighbors[0], allocator, .limited(1024 * 1024));
            defer allocator.free(neighbor);
            if (phase == 1) second_hex = try allocator.dupe(u8, neighbor) else try testing.expectEqualStrings(second_hex.?, neighbor);
        }
    }
}
