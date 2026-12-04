const std = @import("std");
const builtin = @import("builtin");
const runner = @import("default_test_runner");
const shard = @import("formal_shard");
pub const std_options = runner.std_options;
pub const fuzz = runner.fuzz;

pub fn main(init: std.process.Init.Minimal) !void {
    // Zig has already applied compiler-test-filter to this inventory.
    const all = builtin.test_functions;
    const selected = try std.heap.page_allocator.alloc(std.builtin.TestFn, (all.len + 5) / 6);
    defer std.heap.page_allocator.free(selected);
    var count: usize = 0;
    for (all, 0..) |test_fn, index| {
        if (index % 6 != shard.index) continue;
        selected[count] = test_fn;
        count += 1;
    }
    builtin.test_functions = selected[0..count];
    defer builtin.test_functions = all;
    runner.main(init);
}
