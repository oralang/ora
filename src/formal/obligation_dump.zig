//! Deterministic text dump for `formal.obligation`.
//!
//! This module serializes an already-built obligation manifest. It does not
//! gather compiler facts, walk MLIR, build SMT, emit Lean, or simplify terms.

const std = @import("std");
const obligation = @import("obligation.zig");
const obligation_to_lean = @import("obligation_to_lean.zig");
const obligation_to_z3 = @import("obligation_to_z3.zig");

pub const Format = enum(u8) {
    json_lines,
};

pub fn write(writer: anytype, set: obligation.ObligationSet, comptime format: Format) !void {
    switch (format) {
        .json_lines => try writeJsonLines(writer, set),
    }
}

pub fn writeJsonLines(writer: anytype, set: obligation.ObligationSet) !void {
    try writeArtifactDecisionRecord(writer, set);
    try writeCoverageSummaryRecord(writer, set);
    if (set.lifecycle_uses.len != 0 or set.lifecycle_evidence != null) {
        try writer.writeAll("{\"record\":\"lifecycle_evidence\"");
        try writeSchemaVersionField(writer);
        try writer.writeAll(",\"uses\":");
        try std.json.Stringify.value(set.lifecycle_uses, .{}, writer);
        try writer.writeAll(",\"evidence\":");
        try std.json.Stringify.value(set.lifecycle_evidence, .{}, writer);
        try writer.writeAll("}\n");
    }

    if (set.loop_summaries.len != 0) try writeLoopSummaryCoverageRecord(writer, set);

    for (set.loop_summaries) |item| {
        try writer.writeAll("{\"record\":\"loop_summary\"");
        try writeSchemaVersionField(writer);
        try writeIdField(writer, "id", item.id);
        try writeOwnerField(writer, item.owner);
        try writeSourceField(writer, item.source);
        try writeStringField(writer, "phase", @tagName(item.phase));
        try writeOriginField(writer, item.origin);
        try writeOptionalNumberField(writer, "loop_source_op_id", item.loop_source_op_id);
        try writeStringField(writer, "loop_kind", @tagName(item.loop_kind));
        try writeLoopVariableListField(writer, "context_variables", item.context_variables);
        try writeLoopVariableListField(writer, "variables", item.variables);
        try writeFormulaListField(writer, "init_formulas", item.init_formulas);
        try writeFormulaListField(writer, "invariant_formulas", item.invariant_formulas);
        try writeLoopHeaderFactsField(writer, item.header_facts);
        try writeLoopTimelineFieldNamed(writer, "preheader_timeline", item.preheader_timeline);
        try writeBoolField(writer, "preheader_projection_complete", item.preheader_projection_complete);
        try writeLoopEdgeListField(writer, item.edges);
        try writeStringField(writer, "projection_completeness", @tagName(item.projection_completeness));
        try writeFormulaListField(writer, "post_formulas", item.post_formulas);
        try writeLoopQueryIdsField(writer, item.query_ids);
        try writeBoolField(writer, "projection_supported", item.projectionSupported());
        try writeEnumListField(writer, "unsupported_reasons", obligation.LoopUnsupportedReason, item.unsupported_reasons);
        try writer.writeAll("}\n");
    }

    for (set.function_summaries) |row| {
        try writer.writeAll("{\"record\":\"function_summary\"");
        try writeSchemaVersionField(writer);
        try writeIdField(writer, "id", row.id);
        try writeOwnerField(writer, row.owner);
        try writeSourceField(writer, row.source);
        try writeOriginField(writer, row.origin);
        try writeStringField(writer, "structural_key", row.structural_key);
        try writeOptionalSha256Field(writer, "function_vc_sha256", obligation_to_lean.functionVcSha256(set, row.id) catch null);
        try writeLoopVariableListField(writer, "parameters", row.parameters);
        try writer.writeAll(",\"outcomes\":[");
        for (row.outcomes, 0..) |outcome, index| {
            if (index != 0) try writer.writeByte(',');
            try writer.writeByte('{');
            try writer.writeAll("\"outcome\":");
            try writeCallOutcomeObject(writer, outcome.outcome);
            try writer.writeAll(",\"types\":[");
            for (outcome.types, 0..) |ty, type_index| {
                if (type_index != 0) try writer.writeByte(',');
                try writeTypeRefObject(writer, ty);
            }
            try writer.writeAll("]}");
        }
        try writer.writeByte(']');
        try writeIdListField(writer, "assumption_ids", row.assumption_ids);
        try writeOptionalStringField(writer, "entry_scope", row.entry_scope);
        try writeIdListField(writer, "entry_invariant_ids", row.entry_invariant_ids);
        try writer.writeAll(",\"paths\":[");
        for (row.paths, 0..) |path, index| {
            if (index != 0) try writer.writeByte(',');
            try writer.print("{{\"id\":{d}", .{path.id});
            try writeStringField(writer, "structural_key", path.structural_key);
            try writeLoopTimelineField(writer, path.timeline);
            try writeFieldPrefix(writer, "returns");
            try writeCallReturnExprObject(writer, path.returns);
            try writer.writeByte('}');
        }
        try writer.writeByte(']');
        try writePlaceListField(writer, "write_footprint", row.write_footprint);
        try writeBoolField(writer, "write_footprint_complete", row.write_footprint_complete);
        try writeStringField(writer, "projection_completeness", @tagName(row.projection_completeness));
        try writer.writeAll(",\"query_ids\":{\"safety\":[");
        try writeBareIdList(writer, row.query_ids.safety);
        try writer.writeByte(']');
        try writeOptionalNumberField(writer, "certificate", row.query_ids.certificate);
        try writer.writeAll("}}\n");
    }

    for (set.assumptions) |item| {
        try writer.writeAll("{\"record\":\"assumption\"");
        try writeSchemaVersionField(writer);
        try writeIdField(writer, "id", item.id);
        try writeOwnerField(writer, item.owner);
        try writeSourceField(writer, item.source);
        try writeStringField(writer, "phase", @tagName(item.phase));
        try writeOriginField(writer, item.origin);
        try writeStringField(writer, "kind", @tagName(item.kind));
        if (item.formula) |formula| try writeFormulaField(writer, formula);
        try writer.writeAll("}\n");
    }

    for (set.obligations) |item| {
        try writer.writeAll("{\"record\":\"obligation\"");
        try writeSchemaVersionField(writer);
        try writeIdField(writer, "id", item.id);
        try writeOwnerField(writer, item.owner);
        try writeSourceField(writer, item.source);
        try writeStringField(writer, "phase", @tagName(item.phase));
        try writeOriginField(writer, item.origin);
        try writeKindField(writer, item.kind);
        try writeStringField(writer, "artifact_policy", @tagName(item.artifact_policy));
        try writeIdListField(writer, "dependencies", item.dependencies);
        try writeIdListField(writer, "derived_from", item.derived_from);
        try writer.writeAll("}\n");
    }

    for (set.proof_artifacts) |item| {
        try writer.writeAll("{\"record\":\"proof_artifact\"");
        try writeSchemaVersionField(writer);
        try writeIdField(writer, "id", item.id);
        try writeOwnerField(writer, item.owner);
        try writeSourceField(writer, item.source);
        try writeStringField(writer, "kind", @tagName(item.kind));
        try writeStringField(writer, "module_name", item.module_name);
        try writeStringField(writer, "theorem_name", item.theorem_name);
        try writeOptionalStringField(writer, "path", item.path);
        try writeOptionalNumberField(writer, "content_hash", item.content_hash);
        try writeIdListField(writer, "obligation_ids", item.obligation_ids);
        try writer.writeAll("}\n");
    }

    for (set.queries) |item| {
        try writer.writeAll("{\"record\":\"query\"");
        try writeSchemaVersionField(writer);
        try writeIdField(writer, "id", item.id);
        try writeOwnerField(writer, item.owner);
        try writeSourceField(writer, item.source);
        try writeStringField(writer, "phase", @tagName(item.phase));
        try writeOriginField(writer, item.origin);
        try writeStringField(writer, "artifact_policy", @tagName(item.artifact_policy));
        try writeStringField(writer, "proof_requirement", @tagName(item.proof_requirement));
        try writeStringField(writer, "backend", @tagName(item.backend));
        try writeStringField(writer, "kind", @tagName(item.kind));
        try writeOptionalEnumField(writer, "logical_role", obligation.LogicalRole, item.logical_role);
        try writeOptionalStringField(writer, "guard_id", item.guard_id);
        try writeIdListField(writer, "obligation_ids", item.obligation_ids);
        try writeIdListField(writer, "assumption_ids", item.assumption_ids);
        try writeStringField(writer, "fragment", @tagName(item.fragment));
        try writeStringField(writer, "solver_logic", @tagName(item.solver_logic));
        try writeNumberField(writer, "constraint_count", item.constraint_count);
        try writeOptionalNumberField(writer, "smtlib_hash", item.smtlib_hash);
        try writeOptionalNumberField(writer, "proof_artifact_id", item.proof_artifact_id);
        try writeOptionalNumberField(writer, "loop_summary_id", item.loop_summary_id);
        try writeOptionalNumberField(writer, "loop_edge_id", item.loop_edge_id);
        try writeOptionalSha256Field(writer, "loop_vc_sha256", item.loop_vc_sha256);
        try writeOptionalNumberField(writer, "function_summary_id", item.function_summary_id);
        try writeOptionalSha256Field(writer, "function_vc_sha256", item.function_vc_sha256);
        if (item.lifecycle_use) |use| {
            try writer.writeAll(",\"lifecycle_use\":");
            try std.json.Stringify.value(use, .{}, writer);
        }

        if (item.result) |result| try writeQueryResultField(writer, result);
        try writer.writeAll("}\n");
    }

    for (set.diagnostics) |item| {
        try writer.writeAll("{\"record\":\"diagnostic\"");
        try writeSchemaVersionField(writer);
        try writeStringField(writer, "kind", @tagName(item.kind));
        try writeSourceField(writer, item.source);
        try writeStringField(writer, "message", item.message);
        try writeBoolField(writer, "blocks_artifacts", item.blocks_artifacts);
        try writer.writeAll("}\n");
    }

    for (set.terms, 0..) |item, index| {
        try writer.writeAll("{\"record\":\"term\"");
        try writeSchemaVersionField(writer);
        try writeIdField(writer, "id", @intCast(index));
        try writeTermField(writer, item);
        try writer.writeAll("}\n");
    }
}

fn writeOptionalSha256Field(writer: anytype, name: []const u8, digest: ?[32]u8) !void {
    try writer.writeAll(",\"");
    try writer.writeAll(name);
    try writer.writeAll("\":");
    if (digest) |value| {
        const hex = std.fmt.bytesToHex(value, .lower);
        try writer.writeByte('"');
        try writer.writeAll(&hex);
        try writer.writeByte('"');
    } else {
        try writer.writeAll("null");
    }
}

/// Machine-readable user boundary for scalar-loop induction classification.
/// Every excluded row must carry at least one named reason; absence is a
/// compiler defect and fails the producer instead of emitting an ambiguous
/// report.
pub fn writeLoopInductionReport(writer: anytype, set: obligation.ObligationSet) !void {
    var required: u32 = 0;
    var excluded: u32 = 0;
    for (set.loop_summaries) |summary| {
        const query = loopInductionQueryForSummary(set, summary.id);
        if (query != null and
            query.?.artifact_policy == .blocks_verified_artifacts and
            query.?.proof_requirement == .lean_certificate)
        {
            required +|= 1;
        } else {
            if (summary.unsupported_reasons.len == 0) return error.LoopClassificationMissingReason;
            excluded +|= 1;
        }
    }

    try writer.writeAll("{\"schema_version\":1,\"record\":\"loop_induction_report\"");
    try writeStringField(writer, "verification_boundary", obligation.loop_verification_boundary);
    try writeNumberField(writer, "total", saturatedLen(set.loop_summaries));
    try writeNumberField(writer, "certificate_required", required);
    try writeNumberField(writer, "excluded", excluded);
    try writer.writeAll(",\"loops\":[");
    for (set.loop_summaries, 0..) |summary, index| {
        if (index != 0) try writer.writeByte(',');
        const query = loopInductionQueryForSummary(set, summary.id);
        const certificate_required = query != null and
            query.?.artifact_policy == .blocks_verified_artifacts and
            query.?.proof_requirement == .lean_certificate;
        try writer.writeAll("{\"id\":");
        try writer.print("{d}", .{summary.id});
        try writeOwnerField(writer, summary.owner);
        try writeSourceField(writer, summary.source);
        try writeOptionalNumberField(writer, "loop_source_op_id", summary.loop_source_op_id);
        try writeStringField(writer, "loop_kind", @tagName(summary.loop_kind));
        try writeStringField(writer, "projection_completeness", @tagName(summary.projection_completeness));
        try writeStringField(writer, "status", if (certificate_required) "lean_certificate_required" else "excluded");
        if (!certificate_required and std.mem.indexOfScalar(obligation.LoopUnsupportedReason, summary.unsupported_reasons, .loop_has_call) != null) {
            try writeStringField(writer, "verification_status", "not_verified");
            try writeStringField(writer, "verification_reason", "unsupported_call_in_loop");
        }
        try writeBoolField(writer, "certificate_required", certificate_required);
        try writeOptionalNumberField(writer, "induction_query_id", if (query) |item| item.id else null);
        try writeEnumListField(
            writer,
            "excluded_by",
            obligation.LoopUnsupportedReason,
            summary.unsupported_reasons,
        );
        try writer.writeByte('}');
    }
    try writer.writeAll("]}\n");
}

fn loopInductionQueryForSummary(
    set: obligation.ObligationSet,
    summary_id: obligation.Id,
) ?obligation.VerificationQuery {
    for (set.queries) |query| {
        if (query.kind == .loop_induction and query.loop_summary_id == summary_id) return query;
    }
    return null;
}

fn writeArtifactDecisionRecord(writer: anytype, set: obligation.ObligationSet) !void {
    try writer.writeAll("{\"record\":\"artifact_decision\"");
    try writeSchemaVersionField(writer);
    const decision = set.artifactDecision();
    switch (decision) {
        .allowed => {
            try writeStringField(writer, "status", "allowed");
            try writeOptionalStringField(writer, "reason", null);
        },
        .blocked => |reason| {
            try writeStringField(writer, "status", "blocked");
            try writeOptionalStringField(writer, "reason", @tagName(reason.reason));
        },
    }
    try writer.writeAll("}\n");
}

const CoverageSummary = struct {
    assumptions: u32 = 0,
    obligations: u32 = 0,
    queries: u32 = 0,
    proof_artifacts: u32 = 0,
    diagnostics: u32 = 0,
    terms: u32 = 0,
    query_obligation_links: u32 = 0,
    proof_obligation_links: u32 = 0,
    obligation_kinds: [enumFieldCount(obligation.KindTag)]u32 = @as([enumFieldCount(obligation.KindTag)]u32, @splat(0)),
    formula_projection_by_kind: [enumFieldCount(obligation.KindTag)]FormulaProjectionCounts = @as([enumFieldCount(obligation.KindTag)]FormulaProjectionCounts, @splat(.{})),
    query_backends: [enumFieldCount(obligation.VerificationBackend)]u32 = @as([enumFieldCount(obligation.VerificationBackend)]u32, @splat(0)),
    query_results: [enumFieldCount(obligation.VerificationQueryStatus)]u32 = @as([enumFieldCount(obligation.VerificationQueryStatus)]u32, @splat(0)),
    query_results_missing: u32 = 0,
    canonical_z3_coverage: CanonicalZ3Coverage = .{},

    fn from(set: obligation.ObligationSet) CoverageSummary {
        var summary: CoverageSummary = .{
            .assumptions = saturatedLen(set.assumptions),
            .obligations = saturatedLen(set.obligations),
            .queries = saturatedLen(set.queries),
            .proof_artifacts = saturatedLen(set.proof_artifacts),
            .diagnostics = saturatedLen(set.diagnostics),
            .terms = saturatedLen(set.terms),
        };

        for (set.obligations) |item| {
            summary.obligation_kinds[@backingInt(std.meta.activeTag(item.kind))] += 1;
            summary.addFormulaProjection(item.kind);
        }
        for (set.queries) |query| {
            summary.query_backends[@backingInt(query.backend)] += 1;
            summary.query_obligation_links +|= saturatedLen(query.obligation_ids);
            if (query.result) |result| {
                summary.query_results[@backingInt(result.status)] += 1;
            } else {
                summary.query_results_missing +|= 1;
            }
            summary.canonical_z3_coverage.add(set, query);
        }
        for (set.proof_artifacts) |artifact| {
            summary.proof_obligation_links +|= saturatedLen(artifact.obligation_ids);
        }

        return summary;
    }

    fn addFormulaProjection(self: *CoverageSummary, kind: obligation.Kind) void {
        const index = @backingInt(std.meta.activeTag(kind));
        switch (kind) {
            .logical => |logical| self.formula_projection_by_kind[index].add(logical.formula),
            .runtime_guard => |guard| self.formula_projection_by_kind[index].add(guard.formula),
            .resource => |resource| if (resource.amount) |amount| {
                self.formula_projection_by_kind[index].add(amount);
            },
            .type_wf,
            .type_relation,
            .region_relation,
            .effect_frame,
            .quantifier,
            .filtered_input,
            .backend_fact,
            => {},
        }
    }
};

const CanonicalZ3Coverage = struct {
    lean_supported: u32 = 0,
    canonical_supported_for_lean: u32 = 0,
    canonical_supported_total: u32 = 0,
    required: u32 = 0,

    fn add(self: *CanonicalZ3Coverage, set: obligation.ObligationSet, query: obligation.VerificationQuery) void {
        const lean_supported = switch (obligation_to_lean.querySemanticSupport(set, query)) {
            .supported => true,
            .unsupported => false,
        };
        const canonical_supported = switch (obligation_to_z3.queryCanonicalSupport(set, query)) {
            .supported => true,
            .unsupported => false,
        };

        if (lean_supported) self.lean_supported +|= 1;
        if (canonical_supported) self.canonical_supported_total +|= 1;
        if (lean_supported and canonical_supported) self.canonical_supported_for_lean +|= 1;
        if (obligation_to_z3.queryCanonicalRequiredModePromoted(set, query)) self.required +|= 1;
    }

    fn ratioBasisPoints(self: CanonicalZ3Coverage) u32 {
        if (self.lean_supported == 0) return 0;
        return @intCast((@as(u64, self.canonical_supported_for_lean) * 10_000) / @as(u64, self.lean_supported));
    }
};

const FormulaProjectionCounts = struct {
    term: u32 = 0,
    origin_value: u32 = 0,

    fn add(self: *FormulaProjectionCounts, formula: obligation.FormulaRef) void {
        switch (formula) {
            .term => self.term +|= 1,
            .origin_value => self.origin_value +|= 1,
        }
    }

    fn total(self: FormulaProjectionCounts) u32 {
        return self.term +| self.origin_value;
    }

    fn termRatioBasisPoints(self: FormulaProjectionCounts) u32 {
        const denominator = self.total();
        if (denominator == 0) return 0;
        return @intCast((@as(u64, self.term) * 10_000) / @as(u64, denominator));
    }
};

fn writeCoverageSummaryRecord(writer: anytype, set: obligation.ObligationSet) !void {
    const summary = CoverageSummary.from(set);
    try writer.writeAll("{\"record\":\"coverage_summary\"");
    try writeSchemaVersionField(writer);
    try writeNumberField(writer, "assumptions", summary.assumptions);
    try writeNumberField(writer, "obligations", summary.obligations);
    try writeNumberField(writer, "queries", summary.queries);
    try writeNumberField(writer, "proof_artifacts", summary.proof_artifacts);
    try writeNumberField(writer, "diagnostics", summary.diagnostics);
    try writeNumberField(writer, "terms", summary.terms);
    try writeNumberField(writer, "query_obligation_links", summary.query_obligation_links);
    try writeNumberField(writer, "proof_obligation_links", summary.proof_obligation_links);
    try writeEnumCountObjectField(writer, "obligation_kinds", obligation.KindTag, &summary.obligation_kinds);
    try writeFormulaProjectionObjectField(writer, "formula_projection_by_kind", &summary.formula_projection_by_kind);
    try writeCanonicalZ3CoverageField(writer, summary.canonical_z3_coverage);
    try writeEnumCountObjectField(writer, "query_backends", obligation.VerificationBackend, &summary.query_backends);
    try writeQueryResultCountObjectField(writer, summary.query_results_missing, &summary.query_results);
    try writer.writeAll("}\n");
}

fn writeLoopSummaryCoverageRecord(writer: anytype, set: obligation.ObligationSet) !void {
    var supported: u32 = 0;
    var unsupported: u32 = 0;
    var reason_counts = @as([enumFieldCount(obligation.LoopUnsupportedReason)]u32, @splat(0));
    for (set.loop_summaries) |loop| {
        if (loop.projectionSupported()) {
            supported +|= 1;
        } else {
            unsupported +|= 1;
        }
        for (loop.unsupported_reasons) |reason| reason_counts[@backingInt(reason)] +|= 1;
    }

    try writer.writeAll("{\"record\":\"loop_summary_coverage\"");
    try writeSchemaVersionField(writer);
    try writeNumberField(writer, "total", saturatedLen(set.loop_summaries));
    try writeNumberField(writer, "supported", supported);
    try writeNumberField(writer, "unsupported", unsupported);
    try writeEnumCountObjectField(writer, "unsupported_reasons", obligation.LoopUnsupportedReason, &reason_counts);
    try writer.writeAll("}\n");
}

fn writeCanonicalZ3CoverageField(writer: anytype, coverage: CanonicalZ3Coverage) !void {
    try writeFieldPrefix(writer, "canonical_z3_coverage");
    try writer.writeAll("{\"lean_supported\":");
    try writer.print("{d}", .{coverage.lean_supported});
    try writer.writeAll(",\"canonical_supported_for_lean\":");
    try writer.print("{d}", .{coverage.canonical_supported_for_lean});
    try writer.writeAll(",\"canonical_supported_total\":");
    try writer.print("{d}", .{coverage.canonical_supported_total});
    try writer.writeAll(",\"required\":");
    try writer.print("{d}", .{coverage.required});
    try writer.writeAll(",\"canonical_supported_ratio_basis_points\":");
    try writer.print("{d}", .{coverage.ratioBasisPoints()});
    try writer.writeByte('}');
}

fn writeEnumCountObjectField(
    writer: anytype,
    comptime name: []const u8,
    comptime T: type,
    counts: *const [enumFieldCount(T)]u32,
) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('{');
    inline for (@typeInfo(T).@"enum".field_names, 0..) |field, index| {
        if (index != 0) try writer.writeByte(',');
        try writeJsonString(writer, field);
        try writer.writeByte(':');
        try writer.print("{d}", .{counts[index]});
    }
    try writer.writeByte('}');
}

fn writeFormulaProjectionObjectField(
    writer: anytype,
    comptime name: []const u8,
    counts: *const [enumFieldCount(obligation.KindTag)]FormulaProjectionCounts,
) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('{');
    inline for (@typeInfo(obligation.KindTag).@"enum".field_names, 0..) |field, index| {
        if (index != 0) try writer.writeByte(',');
        try writeJsonString(writer, field);
        try writer.writeAll(":{\"term\":");
        try writer.print("{d}", .{counts[index].term});
        try writer.writeAll(",\"origin_value\":");
        try writer.print("{d}", .{counts[index].origin_value});
        try writer.writeAll(",\"total\":");
        try writer.print("{d}", .{counts[index].total()});
        try writer.writeAll(",\"term_ratio_basis_points\":");
        try writer.print("{d}", .{counts[index].termRatioBasisPoints()});
        try writer.writeByte('}');
    }
    try writer.writeByte('}');
}

fn writeQueryResultCountObjectField(
    writer: anytype,
    missing_count: u32,
    counts: *const [enumFieldCount(obligation.VerificationQueryStatus)]u32,
) !void {
    try writeFieldPrefix(writer, "query_results");
    try writer.writeAll("{\"missing\":");
    try writer.print("{d}", .{missing_count});
    inline for (@typeInfo(obligation.VerificationQueryStatus).@"enum".field_names, 0..) |field, index| {
        try writer.writeByte(',');
        try writeJsonString(writer, field);
        try writer.writeByte(':');
        try writer.print("{d}", .{counts[index]});
    }
    try writer.writeByte('}');
}

fn enumFieldCount(comptime T: type) comptime_int {
    return @typeInfo(T).@"enum".field_names.len;
}

fn saturatedLen(items: anytype) u32 {
    return std.math.cast(u32, items.len) orelse std.math.maxInt(u32);
}

fn writeIdField(writer: anytype, comptime name: []const u8, value: obligation.Id) !void {
    try writeNumberField(writer, name, value);
}

fn writeNumberField(writer: anytype, comptime name: []const u8, value: anytype) !void {
    try writeFieldPrefix(writer, name);
    try writer.print("{d}", .{value});
}

fn writeBoolField(writer: anytype, comptime name: []const u8, value: bool) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeAll(if (value) "true" else "false");
}

fn writeStringField(writer: anytype, comptime name: []const u8, value: []const u8) !void {
    try writeFieldPrefix(writer, name);
    try writeJsonString(writer, value);
}

fn writeOptionalStringField(writer: anytype, comptime name: []const u8, value: ?[]const u8) !void {
    try writeFieldPrefix(writer, name);
    if (value) |text| {
        try writeJsonString(writer, text);
    } else {
        try writer.writeAll("null");
    }
}

fn writeOptionalNumberField(writer: anytype, comptime name: []const u8, value: anytype) !void {
    try writeFieldPrefix(writer, name);
    if (value) |number| {
        try writer.print("{d}", .{number});
    } else {
        try writer.writeAll("null");
    }
}

fn writeOptionalEnumField(writer: anytype, comptime name: []const u8, comptime T: type, value: ?T) !void {
    try writeFieldPrefix(writer, name);
    if (value) |tag| {
        try writeJsonString(writer, @tagName(tag));
    } else {
        try writer.writeAll("null");
    }
}

fn writeFieldPrefix(writer: anytype, comptime name: []const u8) !void {
    try writer.writeAll(",\"" ++ name ++ "\":");
}

fn writeSchemaVersionField(writer: anytype) !void {
    try writeNumberField(writer, "schema_version", obligation.obligation_dump_schema_version);
}

fn writeTaggedFieldPrefix(writer: anytype, comptime name: []const u8, tag: []const u8) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeAll("{\"tag\":");
    try writeJsonString(writer, tag);
}

fn writeTaggedObjectPrefix(writer: anytype, tag: []const u8) !void {
    try writer.writeAll("{\"tag\":");
    try writeJsonString(writer, tag);
}

fn writeJsonString(writer: anytype, value: []const u8) !void {
    try writer.writeByte('"');
    var start: usize = 0;
    for (value, 0..) |byte, index| {
        switch (byte) {
            '"', '\\', '\n', '\r', '\t', 0x00...0x08, 0x0b...0x0c, 0x0e...0x1f => {
                if (start < index) try writer.writeAll(value[start..index]);
                switch (byte) {
                    '"' => try writer.writeAll("\\\""),
                    '\\' => try writer.writeAll("\\\\"),
                    '\n' => try writer.writeAll("\\n"),
                    '\r' => try writer.writeAll("\\r"),
                    '\t' => try writer.writeAll("\\t"),
                    else => try writeControlEscape(writer, byte),
                }
                start = index + 1;
            },
            else => {},
        }
    }
    if (start < value.len) try writer.writeAll(value[start..]);
    try writer.writeByte('"');
}

fn writeControlEscape(writer: anytype, byte: u8) !void {
    const hex = "0123456789abcdef";
    try writer.writeAll("\\u00");
    try writer.writeByte(hex[byte >> 4]);
    try writer.writeByte(hex[byte & 0x0f]);
}

fn writeOwnerField(writer: anytype, owner: obligation.Owner) !void {
    try writeTaggedFieldPrefix(writer, "owner", @tagName(owner));
    switch (owner) {
        .module => |name| try writeStringField(writer, "name", name),
        .contract => |name| try writeStringField(writer, "name", name),
        .function => |function| {
            try writeOptionalStringField(writer, "module", function.module);
            try writeOptionalStringField(writer, "contract", function.contract);
            try writeStringField(writer, "name", function.name);
        },
        .trait_method => |method| {
            try writeStringField(writer, "trait_name", method.trait_name);
            try writeStringField(writer, "method_name", method.method_name);
            try writeOptionalStringField(writer, "impl_name", method.impl_name);
        },
        .statement => |statement| {
            try writeStringField(writer, "function_name", statement.function_name);
            try writeNumberField(writer, "ordinal", statement.ordinal);
        },
        .backend => |backend| {
            try writeStringField(writer, "component", @tagName(backend.component));
            try writeStringField(writer, "name", backend.name);
        },
    }
    try writer.writeByte('}');
}

fn writeSourceField(writer: anytype, source: obligation.SourceRef) !void {
    try writer.writeAll(",\"source\":{");
    try writer.writeAll("\"file\":");
    if (source.file) |file| {
        try writeJsonString(writer, file);
    } else {
        try writer.writeAll("null");
    }
    try writeNumberField(writer, "line", source.line);
    try writeNumberField(writer, "column", source.column);
    try writeNumberField(writer, "byte_start", source.byte_start);
    try writeNumberField(writer, "byte_end", source.byte_end);
    try writer.writeByte('}');
}

fn writeOriginField(writer: anytype, origin: obligation.Origin) !void {
    try writeTaggedFieldPrefix(writer, "origin", @tagName(origin));
    switch (origin) {
        .source => {},
        .sema_fact => |fact| {
            try writeStringField(writer, "kind", fact.kind);
            try writeNumberField(writer, "ordinal", fact.ordinal);
        },
        .mlir_op => |op| {
            try writeStringField(writer, "op_name", op.op_name);
            try writeOptionalStringField(writer, "symbol", op.symbol);
            try writeNumberField(writer, "ordinal", op.ordinal);
        },
        .effect_slot => |effect| {
            try writeStringField(writer, "access", @tagName(effect.access));
            try writePlaceFieldNamed(writer, "slot", effect.slot);
        },
        .resource_op => |resource| {
            try writeStringField(writer, "op", @tagName(resource.op));
            try writeStringField(writer, "domain", resource.domain);
            try writeNumberField(writer, "ordinal", resource.ordinal);
        },
        .backend_fact => |fact| {
            try writeStringField(writer, "component", @tagName(fact.component));
            try writeStringField(writer, "fact", fact.fact);
            try writeNumberField(writer, "ordinal", fact.ordinal);
        },
    }
    try writer.writeByte('}');
}

fn writeKindField(writer: anytype, kind: obligation.Kind) !void {
    try writeTaggedFieldPrefix(writer, "kind", @tagName(kind));
    switch (kind) {
        .logical => |logical| {
            try writeStringField(writer, "role", @tagName(logical.role));
            if (logical.arithmetic_safety) |safety| {
                try writeStringField(writer, "arithmetic_safety", @tagName(safety));
            }
            try writeFormulaField(writer, logical.formula);
        },
        .runtime_guard => |guard| {
            try writeStringField(writer, "guard_id", guard.guard_id);
            try writeFormulaField(writer, guard.formula);
            try writeStringField(writer, "erasure", @tagName(guard.erasure));
        },
        .type_wf => |type_wf| try writeTypeRefField(writer, "ty", type_wf.ty),
        .type_relation => |relation| {
            try writeStringField(writer, "relation", @tagName(relation.relation));
            try writeTypeRefField(writer, "lhs", relation.lhs);
            try writeTypeRefField(writer, "rhs", relation.rhs);
        },
        .region_relation => |relation| {
            try writeStringField(writer, "relation", @tagName(relation.relation));
            try writeStringField(writer, "from", @tagName(relation.from));
            try writeStringField(writer, "to", @tagName(relation.to));
        },
        .effect_frame => |effect| {
            try writeStringField(writer, "relation", @tagName(effect.relation));
            try writePlaceListField(writer, "declared", effect.declared);
            try writePlaceListField(writer, "actual", effect.actual);
            try writeKeyDisjointEvidenceListField(writer, "evidence", effect.evidence);
        },
        .resource => |resource| {
            try writeStringField(writer, "op", @tagName(resource.op));
            try writeStringField(writer, "domain", resource.domain);
            if (resource.source) |place| try writePlaceFieldNamed(writer, "source", place);
            if (resource.destination) |place| try writePlaceFieldNamed(writer, "destination", place);
            if (resource.amount) |amount| try writeFormulaFieldNamed(writer, "amount", amount);
            try writeStringField(writer, "property", @tagName(resource.property));
        },
        .quantifier => |quantifier| {
            try writeStringField(writer, "quantifier", @tagName(quantifier.quantifier));
            try writeStringField(writer, "variable", quantifier.variable);
            try writeTypeRefField(writer, "binder_type", quantifier.binder_type);
            try writeStringField(writer, "binder_sort", @tagName(quantifier.binder_sort));
            try writeStringField(writer, "fragment", @tagName(quantifier.fragment));
            try writeStringField(writer, "pattern_status", @tagName(quantifier.pattern_status));
            try writeOptionalEnumField(writer, "degradation", obligation.QuantifierDegradation, quantifier.degradation);
        },
        .filtered_input => |filtered| {
            try writeVarRefField(writer, "value", filtered.value);
            try writePlaceFieldNamed(writer, "sink", filtered.sink);
            try writeIdListField(writer, "accepted_by", filtered.accepted_by);
        },
        .backend_fact => |fact| {
            try writeStringField(writer, "component", @tagName(fact.component));
            try writeStringField(writer, "property", @tagName(fact.property));
        },
    }
    try writer.writeByte('}');
}

fn writeFormulaField(writer: anytype, formula: obligation.FormulaRef) !void {
    try writeFormulaFieldNamed(writer, "formula", formula);
}

fn writeFormulaFieldNamed(writer: anytype, comptime name: []const u8, formula: obligation.FormulaRef) !void {
    try writeFieldPrefix(writer, name);
    try writeFormulaObject(writer, formula);
}

fn writeFormulaObject(writer: anytype, formula: obligation.FormulaRef) !void {
    try writeTaggedObjectPrefix(writer, @tagName(formula));
    switch (formula) {
        .origin_value => |value| {
            try writeOriginField(writer, value.origin);
            try writeStringField(writer, "value_kind", @tagName(value.kind));
            try writeNumberField(writer, "index", value.index);
        },
        .term => |term_id| try writeIdField(writer, "id", term_id),
    }
    try writer.writeByte('}');
}

fn writeOptionalFormulaField(
    writer: anytype,
    comptime name: []const u8,
    formula: ?obligation.FormulaRef,
) !void {
    if (formula) |value| {
        try writeFormulaFieldNamed(writer, name, value);
    } else {
        try writeFieldPrefix(writer, name);
        try writer.writeAll("null");
    }
}

fn writeFormulaListField(
    writer: anytype,
    comptime name: []const u8,
    formulas: []const obligation.FormulaRef,
) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('[');
    for (formulas, 0..) |formula, index| {
        if (index != 0) try writer.writeByte(',');
        try writeTaggedObjectPrefix(writer, @tagName(formula));
        switch (formula) {
            .origin_value => |value| {
                try writeOriginField(writer, value.origin);
                try writeStringField(writer, "value_kind", @tagName(value.kind));
                try writeNumberField(writer, "index", value.index);
            },
            .term => |term_id| try writeIdField(writer, "id", term_id),
        }
        try writer.writeByte('}');
    }
    try writer.writeByte(']');
}

fn writeLoopVariableListField(
    writer: anytype,
    comptime name: []const u8,
    variables: []const obligation.LoopVariable,
) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('[');
    for (variables, 0..) |variable, index| {
        if (index != 0) try writer.writeByte(',');
        try writer.writeAll("{\"index\":");
        try writer.print("{d}", .{variable.index});
        try writeFieldPrefix(writer, "id");
        if (variable.id) |id| {
            try writeFreeVarIdObject(writer, id);
        } else {
            try writer.writeAll("null");
        }
        try writeOptionalStringField(writer, "name", variable.name);
        try writeTypeRefField(writer, "ty", variable.ty);
        try writer.writeByte('}');
    }
    try writer.writeByte(']');
}

fn writeLoopHeaderFactsField(writer: anytype, rows: []const obligation.LoopHeaderFactRow) !void {
    try writeFieldPrefix(writer, "header_facts");
    try writer.writeByte('[');
    for (rows, 0..) |row, index| {
        if (index != 0) try writer.writeByte(',');
        try writer.writeAll("{\"id\":");
        try writer.print("{d}", .{row.id});
        try writeStringField(writer, "structural_key", row.structural_key);
        try writeFormulaFieldNamed(writer, "formula", row.formula);
        try writeStringField(writer, "source_kind", @tagName(row.source_kind));
        try writeStringField(writer, "source_structural_key", row.source.structural_key);
        try writeStringField(writer, "source_block_key", row.source.block_key);
        try writeNumberField(writer, "source_position", row.source.position);
        try writeStringField(writer, "target_structural_key", row.target.structural_key);
        try writeStringField(writer, "target_block_key", row.target.block_key);
        try writeNumberField(writer, "target_position", row.target.position);
        try writeFieldPrefix(writer, "stable_values");
        try writer.writeByte('[');
        for (row.stable_values, 0..) |value, value_index| {
            if (value_index != 0) try writer.writeByte(',');
            try writer.writeAll("{\"id\":");
            try writeFreeVarIdObject(writer, value.id);
            try writeTypeRefField(writer, "ty", value.ty);
            try writer.writeByte('}');
        }
        try writer.writeByte(']');
        try writeOptionalNumberField(writer, "assumption_id", row.assumption_id);
        try writer.writeByte('}');
    }
    try writer.writeByte(']');
}

fn writeLoopStepAssignmentListField(
    writer: anytype,
    assignments: []const obligation.LoopStepAssignment,
) !void {
    try writeFieldPrefix(writer, "next_state");
    try writeLoopStepAssignments(writer, assignments);
}

fn writeLoopStepAssignments(
    writer: anytype,
    assignments: []const obligation.LoopStepAssignment,
) !void {
    try writer.writeByte('[');
    for (assignments, 0..) |assignment, index| {
        if (index != 0) try writer.writeByte(',');
        try writer.writeAll("{\"variable_index\":");
        try writer.print("{d}", .{assignment.variable_index});
        try writeFieldPrefix(writer, "target");
        if (assignment.target) |target| {
            try writeFreeVarIdObject(writer, target);
        } else {
            try writer.writeAll("null");
        }
        try writeStringField(writer, "source_key", assignment.source_key);
        try writeFormulaFieldNamed(writer, "value", assignment.value);
        try writeFreeVarIdListFieldNamed(writer, "read_results", assignment.read_results);
        try writer.writeByte('}');
    }
    try writer.writeByte(']');
}

fn writeLoopEdgeListField(
    writer: anytype,
    edges: []const obligation.LoopEdgeRow,
) !void {
    try writeFieldPrefix(writer, "edges");
    try writer.writeByte('[');
    for (edges, 0..) |edge, index| {
        if (index != 0) try writer.writeByte(',');
        try writer.writeAll("{\"id\":");
        try writer.print("{d}", .{edge.id});
        try writeStringField(writer, "structural_key", edge.structural_key);
        try writeLoopTimelineField(writer, edge.timeline);
        try writeLoopStepAssignmentListField(writer, edge.next_state);
        try writeOptionalStringField(writer, "target", if (edge.target) |target| @tagName(target) else null);
        try writeFormulaListField(writer, "target_formulas", edge.target_formulas);
        try writeFieldPrefix(writer, "return_value");
        if (edge.return_value) |value| try writeCallReturnExprObject(writer, value) else try writer.writeAll("null");
        try writer.writeByte('}');
    }
    try writer.writeByte(']');
}

fn writeFreeVarIdListFieldNamed(
    writer: anytype,
    comptime name: []const u8,
    ids: []const obligation.FreeVarId,
) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('[');
    for (ids, 0..) |id, index| {
        if (index != 0) try writer.writeByte(',');
        try writeFreeVarIdObject(writer, id);
    }
    try writer.writeByte(']');
}

fn writeLoopFormulaExprObject(writer: anytype, expression: obligation.LoopFormulaExpr) !void {
    try writer.writeAll("{\"formula\":");
    try writeFormulaObject(writer, expression.formula);
    try writeFreeVarIdListFieldNamed(writer, "read_results", expression.read_results);
    try writer.writeByte('}');
}

fn writeLoopFormulaExprListField(
    writer: anytype,
    comptime name: []const u8,
    expressions: []const obligation.LoopFormulaExpr,
) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('[');
    for (expressions, 0..) |expression, index| {
        if (index != 0) try writer.writeByte(',');
        try writeLoopFormulaExprObject(writer, expression);
    }
    try writer.writeByte(']');
}

fn writeLoopTypedFormulaObject(writer: anytype, expression: obligation.LoopTypedFormula) !void {
    try writer.writeAll("{\"value\":");
    try writeLoopFormulaExprObject(writer, expression.value);
    try writeTypeRefField(writer, "ty", expression.ty);
    try writer.writeByte('}');
}

fn writeLoopStorageLocationObject(
    writer: anytype,
    location: obligation.LoopStorageLocationExpr,
) !void {
    try writer.writeAll("{\"root\":");
    try writeJsonString(writer, location.root);
    try writer.writeAll(",\"projections\":[");
    for (location.projections, 0..) |projection, index| {
        if (index != 0) try writer.writeByte(',');
        try writeTaggedObjectPrefix(writer, @tagName(projection));
        switch (projection) {
            .field => |field| try writeStringField(writer, "field", field),
            .fixed_index => |fixed| {
                try writeFieldPrefix(writer, "index");
                try writeLoopTypedFormulaObject(writer, fixed.index);
                try writeNumberField(writer, "extent", fixed.extent);
            },
            .mapping_key => |value| {
                try writeFieldPrefix(writer, "value");
                try writeLoopTypedFormulaObject(writer, value);
            },
        }
        try writer.writeByte('}');
    }
    try writer.writeByte(']');
    try writeTypeRefField(writer, "value_ty", location.value_ty);
    try writer.writeByte('}');
}

fn writeLoopSummaryDependencyObject(
    writer: anytype,
    dependency: obligation.LoopSummaryDependency,
) !void {
    try writer.writeAll("{\"id\":");
    try writer.print("{d}", .{dependency.id});
    try writeStringField(writer, "structural_key", dependency.structural_key);
    try writeNumberField(writer, "summary_id", dependency.summary_id);
    try writeOptionalSha256Field(writer, "loop_vc_sha256", dependency.loop_vc_sha256);
    try writeStringField(writer, "target", @tagName(dependency.target));
    try writePlaceListField(writer, "write_footprint", dependency.write_footprint);
    try writeBoolField(writer, "write_footprint_complete", dependency.write_footprint_complete);
    if (dependency.result_bindings) |bindings| {
        try writeLoopVariableListField(writer, "result_bindings", bindings);
    } else {
        try writeFieldPrefix(writer, "result_bindings");
        try writer.writeAll("null");
    }
    try writer.writeByte('}');
}

fn writeCallOutcomeObject(writer: anytype, outcome: obligation.CallOutcome) !void {
    try writeTaggedObjectPrefix(writer, @tagName(outcome));
    if (outcome == .error_return) try writeNumberField(writer, "error_id", outcome.error_return);
    try writer.writeByte('}');
}

fn writeTypedFormulaListField(writer: anytype, comptime name: []const u8, values: []const obligation.LoopTypedFormula) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('[');
    for (values, 0..) |value, index| {
        if (index != 0) try writer.writeByte(',');
        try writeLoopTypedFormulaObject(writer, value);
    }
    try writer.writeByte(']');
}

fn writeCallReturnExprObject(writer: anytype, value: obligation.CallReturnExpr) !void {
    try writeTaggedObjectPrefix(writer, @tagName(value));
    if (value == .direct) {
        try writeFieldPrefix(writer, "outcome");
        try writeCallOutcomeObject(writer, value.direct.outcome);
        try writeTypedFormulaListField(writer, "values", value.direct.values);
    }
    try writer.writeByte('}');
}

fn writeLoopTimelineField(
    writer: anytype,
    events: []const obligation.LoopTimelineEvent,
) !void {
    try writeLoopTimelineFieldNamed(writer, "timeline", events);
}

fn writeLoopTimelineFieldNamed(
    writer: anytype,
    comptime name: []const u8,
    events: []const obligation.LoopTimelineEvent,
) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('[');
    for (events, 0..) |event, index| {
        if (index != 0) try writer.writeByte(',');
        try writer.writeAll("{\"id\":");
        try writer.print("{d}", .{event.id});
        try writeStringField(writer, "structural_key", event.structural_key);
        try writeStringField(writer, "tag", @tagName(event.payload));
        switch (event.payload) {
            .path_assumption => |formula_event| {
                try writeLoopFormulaExprListField(writer, "formulas", formula_event.formulas);
            },
            .safety_checkpoint => |checkpoint| {
                try writeLoopFormulaExprListField(writer, "formulas", checkpoint.formulas);
                if (checkpoint.dynamic_index_bounds) {
                    try writeBoolField(writer, "dynamic_index_bounds", true);
                }
            },
            .storage_read => |read| {
                try writeFreeVarIdNamedField(writer, "result", read.result);
                try writeFieldPrefix(writer, "location");
                try writeLoopStorageLocationObject(writer, read.location);
            },
            .indexed_region_read => |read| {
                try writeFreeVarIdNamedField(writer, "result", read.result);
                try writeStringField(writer, "region", @tagName(read.region));
                try writeFreeVarIdNamedField(writer, "owner", read.owner);
                try writeFieldPrefix(writer, "index");
                try writeLoopFormulaExprObject(writer, read.index);
                try writeTypeRefField(writer, "element_ty", read.element_ty);
                try writeStringField(writer, "checkpoint_structural_key", read.checkpoint_structural_key);
            },
            .storage_write => |storage_write| {
                try writeFieldPrefix(writer, "location");
                try writeLoopStorageLocationObject(writer, storage_write.location);
                try writeFieldPrefix(writer, "value");
                try writeLoopFormulaExprObject(writer, storage_write.value);
            },
            .summary_dependency => |dependency| {
                try writeFieldPrefix(writer, "dependency");
                try writeLoopSummaryDependencyObject(writer, dependency);
            },
            .call => |call| {
                try writeIdField(writer, "callee_summary_id", call.callee_summary_id);
                try writeOptionalSha256Field(writer, "callee_vc_sha256", call.callee_vc_sha256);
                try writeTypedFormulaListField(writer, "arguments", call.arguments);
                try writeFieldPrefix(writer, "outcome");
                try writeCallOutcomeObject(writer, call.outcome);
                try writeLoopVariableListField(writer, "results", call.results);
            },
        }
        try writer.writeByte('}');
    }
    try writer.writeByte(']');
}

fn writeLoopQueryIdsField(writer: anytype, ids: obligation.LoopQueryIds) !void {
    try writeFieldPrefix(writer, "query_ids");
    try writer.writeAll("{\"induction\":[");
    try writeBareIdList(writer, ids.induction);
    try writer.writeAll("],\"base\":[");
    try writeBareIdList(writer, ids.base);
    try writer.writeAll("],\"step\":[");
    try writeBareIdList(writer, ids.step);
    try writer.writeAll("],\"body_safety\":[");
    try writeBareIdList(writer, ids.body_safety);
    try writer.writeAll("],\"post\":[");
    try writeBareIdList(writer, ids.post);
    try writer.writeAll("]}");
}

fn writeBareIdList(writer: anytype, ids: []const obligation.Id) !void {
    for (ids, 0..) |id, index| {
        if (index != 0) try writer.writeByte(',');
        try writer.print("{d}", .{id});
    }
}

fn writeEnumListField(
    writer: anytype,
    comptime name: []const u8,
    comptime T: type,
    values: []const T,
) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('[');
    for (values, 0..) |value, index| {
        if (index != 0) try writer.writeByte(',');
        try writeJsonString(writer, @tagName(value));
    }
    try writer.writeByte(']');
}

fn writeTypeRefField(writer: anytype, comptime name: []const u8, ty: obligation.TypeRef) !void {
    try writeFieldPrefix(writer, name);
    try writeTypeRefObject(writer, ty);
}

fn writeTypeRefObject(writer: anytype, ty: obligation.TypeRef) !void {
    try writeTaggedObjectPrefix(writer, @tagName(ty));
    switch (ty) {
        .spelling => |text| try writeStringField(writer, "value", text),
        .compiler_type_id => |id| try writeNumberField(writer, "value", id),
    }
    try writer.writeByte('}');
}

fn writeVarRefField(writer: anytype, comptime name: []const u8, value: obligation.VarRef) !void {
    try writeFieldPrefix(writer, name);
    switch (value) {
        .free => |free| {
            try writer.writeAll("{\"tag\":\"free\"");
            try writeFreeVarIdField(writer, free.id);
            try writeStringField(writer, "name", free.name);
            if (free.ty) |ty| try writeTypeRefField(writer, "ty", ty);
            if (free.region) |region| try writeStringField(writer, "region", @tagName(region));
        },
        .bound => |bound| {
            try writer.writeAll("{\"tag\":\"bound\"");
            try writeNumberField(writer, "index", bound.index);
            try writeStringField(writer, "name", bound.name);
            if (bound.ty) |ty| try writeTypeRefField(writer, "ty", ty);
            if (bound.region) |region| try writeStringField(writer, "region", @tagName(region));
        },
    }
    try writer.writeByte('}');
}

fn writeFreeVarIdField(writer: anytype, value: obligation.FreeVarId) !void {
    try writeFieldPrefix(writer, "id");
    try writeFreeVarIdObject(writer, value);
}

fn writeFreeVarIdNamedField(writer: anytype, comptime name: []const u8, value: obligation.FreeVarId) !void {
    try writeFieldPrefix(writer, name);
    try writeFreeVarIdObject(writer, value);
}

fn writeFreeVarIdObject(writer: anytype, value: obligation.FreeVarId) !void {
    try writer.print("{{\"file_id\":{d},\"pattern_id\":{d}}}", .{
        value.file_id,
        value.pattern_id,
    });
}

fn writeBinderRefField(writer: anytype, comptime name: []const u8, value: obligation.BinderRef) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeAll("{\"name\":");
    try writeJsonString(writer, value.name);
    if (value.ty) |ty| try writeTypeRefField(writer, "ty", ty);
    if (value.region) |region| try writeStringField(writer, "region", @tagName(region));
    try writer.writeByte('}');
}

fn writePlaceFieldNamed(writer: anytype, comptime name: []const u8, place: obligation.PlaceRef) !void {
    try writeFieldPrefix(writer, name);
    try writePlaceObject(writer, place);
}

fn writePlaceListField(writer: anytype, comptime name: []const u8, places: []const obligation.PlaceRef) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('[');
    for (places, 0..) |place, index| {
        if (index != 0) try writer.writeByte(',');
        try writePlaceObject(writer, place);
    }
    try writer.writeByte(']');
}

fn writeKeyDisjointEvidenceListField(
    writer: anytype,
    comptime name: []const u8,
    evidence: []const obligation.KeyDisjointEvidence,
) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('[');
    for (evidence, 0..) |item, index| {
        if (index != 0) try writer.writeByte(',');
        try writeKeyDisjointEvidenceObject(writer, item);
    }
    try writer.writeByte(']');
}

fn writeKeyDisjointEvidenceObject(writer: anytype, evidence: obligation.KeyDisjointEvidence) !void {
    try writer.writeAll("{\"kind\":");
    try writeJsonString(writer, @tagName(evidence.kind));
    try writeIdField(writer, "assumption_id", evidence.assumption_id);
    try writeFreeVarIdNamedField(writer, "lhs", evidence.lhs);
    try writeFreeVarIdNamedField(writer, "rhs", evidence.rhs);
    try writePlaceFieldNamed(writer, "read", evidence.read);
    try writePlaceFieldNamed(writer, "write", evidence.write);
    try writeNumberField(writer, "key_index", evidence.key_index);
    try writer.writeByte('}');
}

fn writePlaceObject(writer: anytype, place: obligation.PlaceRef) !void {
    try writer.writeAll("{\"root\":");
    try writeJsonString(writer, place.root);
    try writeStringField(writer, "region", @tagName(place.region));
    try writer.writeAll(",\"fields\":[");
    for (place.fields, 0..) |field, index| {
        if (index != 0) try writer.writeByte(',');
        try writeJsonString(writer, field);
    }
    try writer.writeByte(']');
    if (place.projection_domain != .mapping) {
        try writeStringField(writer, "projection_domain", "fixed_index");
    }
    try writer.writeAll(",\"keys\":[");
    for (place.keys, 0..) |key, index| {
        if (index != 0) try writer.writeByte(',');
        try writePlaceKeyObject(writer, key);
    }
    try writer.writeAll("]}");
}

fn writePlaceKeyObject(writer: anytype, key: obligation.PlaceKey) !void {
    try writeTaggedObjectPrefix(writer, @tagName(key));
    switch (key) {
        .parameter => |id| try writeFreeVarIdField(writer, id),
        .comptime_parameter, .comptime_range_parameter => |index| try writeNumberField(writer, "index", index),
        .constant => |value| try writeStringField(writer, "value", value),
        .msg_sender, .tx_origin, .unknown => {},
    }
    try writer.writeByte('}');
}

fn writeTermField(writer: anytype, term: obligation.Term) !void {
    try writeTaggedFieldPrefix(writer, "term", @tagName(term));
    switch (term) {
        .bool_lit => |value| try writeBoolField(writer, "value", value),
        .int_lit => |literal| {
            try writeStringField(writer, "value", literal.value);
            if (literal.ty) |ty| try writeTypeRefField(writer, "ty", ty);
        },
        .variable => |value| try writeVarRefField(writer, "value", value),
        .old => |id| try writeIdField(writer, "operand", id),
        .result => {},
        .invocation_caller => |caller| {
            try writer.print(",\"function_id\":{d}", .{caller.function_id});
            try writeTypeRefField(writer, "ty", caller.ty);
        },
        .place_read => |place| try writePlaceFieldNamed(writer, "place", place),
        .unary => |unary| {
            try writeStringField(writer, "op", @tagName(unary.op));
            try writeIdField(writer, "operand", unary.operand);
        },
        .binary => |binary| {
            try writeStringField(writer, "op", @tagName(binary.op));
            try writeIdField(writer, "lhs", binary.lhs);
            try writeIdField(writer, "rhs", binary.rhs);
            if (binary.ty) |ty| try writeTypeRefField(writer, "ty", ty);
        },
        .refinement_predicate => |predicate| {
            try writeStringField(writer, "name", predicate.name);
            try writeIdField(writer, "value", predicate.value);
            try writeIdListField(writer, "args", predicate.args);
        },
        .quantified => |quantified| {
            try writeStringField(writer, "quantifier", @tagName(quantified.quantifier));
            try writeBinderRefField(writer, "binder", quantified.binder);
            if (quantified.condition) |condition| try writeIdField(writer, "condition", condition);
            try writeIdField(writer, "body", quantified.body);
        },
    }
    try writer.writeByte('}');
}

fn writeIdListField(writer: anytype, comptime name: []const u8, ids: []const obligation.Id) !void {
    try writeFieldPrefix(writer, name);
    try writer.writeByte('[');
    for (ids, 0..) |id, index| {
        if (index != 0) try writer.writeByte(',');
        try writer.print("{d}", .{id});
    }
    try writer.writeByte(']');
}

fn writeQueryResultField(writer: anytype, result: obligation.VerificationQueryResult) !void {
    try writeTaggedFieldPrefix(writer, "result", @tagName(result.status));
    try writeBoolField(writer, "vacuous", result.vacuous);
    try writeBoolField(writer, "vacuity_unknown", result.vacuity_unknown);
    try writeBoolField(writer, "degraded", result.degraded);
    try writer.writeByte('}');
}

fn dumpToOwnedString(allocator: std.mem.Allocator, set: obligation.ObligationSet) ![]u8 {
    var buffer = std.Io.Writer.Allocating.init(allocator);
    errdefer buffer.deinit();
    try writeJsonLines(&buffer.writer, set);
    return try buffer.toOwnedSlice();
}

const formula_projection_zero =
    "\"formula_projection_by_kind\":{\"logical\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"runtime_guard\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"type_wf\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"type_relation\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"region_relation\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"effect_frame\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"resource\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"quantifier\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"filtered_input\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"backend_fact\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0}}";

const formula_projection_logical_origin =
    "\"formula_projection_by_kind\":{\"logical\":{\"term\":0,\"origin_value\":1,\"total\":1,\"term_ratio_basis_points\":0},\"runtime_guard\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"type_wf\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"type_relation\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"region_relation\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"effect_frame\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"resource\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"quantifier\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"filtered_input\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"backend_fact\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0}}";

const formula_projection_logical_term =
    "\"formula_projection_by_kind\":{\"logical\":{\"term\":1,\"origin_value\":0,\"total\":1,\"term_ratio_basis_points\":10000},\"runtime_guard\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"type_wf\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"type_relation\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"region_relation\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"effect_frame\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"resource\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"quantifier\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"filtered_input\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"backend_fact\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0}}";

const formula_projection_logical_mixed =
    "\"formula_projection_by_kind\":{\"logical\":{\"term\":1,\"origin_value\":1,\"total\":2,\"term_ratio_basis_points\":5000},\"runtime_guard\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"type_wf\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"type_relation\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"region_relation\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"effect_frame\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"resource\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"quantifier\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"filtered_input\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0},\"backend_fact\":{\"term\":0,\"origin_value\":0,\"total\":0,\"term_ratio_basis_points\":0}}";

const canonical_z3_coverage_zero =
    "\"canonical_z3_coverage\":{\"lean_supported\":0,\"canonical_supported_for_lean\":0,\"canonical_supported_total\":0,\"required\":0,\"canonical_supported_ratio_basis_points\":0}";

const coverage_zero =
    "{\"record\":\"coverage_summary\",\"schema_version\":12,\"assumptions\":0,\"obligations\":0,\"queries\":0,\"proof_artifacts\":0,\"diagnostics\":0,\"terms\":0,\"query_obligation_links\":0,\"proof_obligation_links\":0,\"obligation_kinds\":{\"logical\":0,\"runtime_guard\":0,\"type_wf\":0,\"type_relation\":0,\"region_relation\":0,\"effect_frame\":0,\"resource\":0,\"quantifier\":0,\"filtered_input\":0,\"backend_fact\":0}," ++
    formula_projection_zero ++
    "," ++ canonical_z3_coverage_zero ++
    ",\"query_backends\":{\"unspecified\":0,\"z3\":0,\"lean\":0},\"query_results\":{\"missing\":0,\"sat\":0,\"unsat\":0,\"unknown\":0,\"proved\":0,\"failed\":0}}\n";

const coverage_one_logical =
    "{\"record\":\"coverage_summary\",\"schema_version\":12,\"assumptions\":0,\"obligations\":1,\"queries\":0,\"proof_artifacts\":0,\"diagnostics\":0,\"terms\":0,\"query_obligation_links\":0,\"proof_obligation_links\":0,\"obligation_kinds\":{\"logical\":1,\"runtime_guard\":0,\"type_wf\":0,\"type_relation\":0,\"region_relation\":0,\"effect_frame\":0,\"resource\":0,\"quantifier\":0,\"filtered_input\":0,\"backend_fact\":0}," ++
    formula_projection_logical_origin ++
    "," ++ canonical_z3_coverage_zero ++
    ",\"query_backends\":{\"unspecified\":0,\"z3\":0,\"lean\":0},\"query_results\":{\"missing\":0,\"sat\":0,\"unsat\":0,\"unknown\":0,\"proved\":0,\"failed\":0}}\n";

const coverage_one_logical_one_term =
    "{\"record\":\"coverage_summary\",\"schema_version\":12,\"assumptions\":0,\"obligations\":1,\"queries\":0,\"proof_artifacts\":0,\"diagnostics\":0,\"terms\":1,\"query_obligation_links\":0,\"proof_obligation_links\":0,\"obligation_kinds\":{\"logical\":1,\"runtime_guard\":0,\"type_wf\":0,\"type_relation\":0,\"region_relation\":0,\"effect_frame\":0,\"resource\":0,\"quantifier\":0,\"filtered_input\":0,\"backend_fact\":0}," ++
    formula_projection_logical_term ++
    "," ++ canonical_z3_coverage_zero ++
    ",\"query_backends\":{\"unspecified\":0,\"z3\":0,\"lean\":0},\"query_results\":{\"missing\":0,\"sat\":0,\"unsat\":0,\"unknown\":0,\"proved\":0,\"failed\":0}}\n";

const coverage_one_logical_three_terms =
    "{\"record\":\"coverage_summary\",\"schema_version\":12,\"assumptions\":0,\"obligations\":1,\"queries\":0,\"proof_artifacts\":0,\"diagnostics\":0,\"terms\":3,\"query_obligation_links\":0,\"proof_obligation_links\":0,\"obligation_kinds\":{\"logical\":1,\"runtime_guard\":0,\"type_wf\":0,\"type_relation\":0,\"region_relation\":0,\"effect_frame\":0,\"resource\":0,\"quantifier\":0,\"filtered_input\":0,\"backend_fact\":0}," ++
    formula_projection_logical_term ++
    "," ++ canonical_z3_coverage_zero ++
    ",\"query_backends\":{\"unspecified\":0,\"z3\":0,\"lean\":0},\"query_results\":{\"missing\":0,\"sat\":0,\"unsat\":0,\"unknown\":0,\"proved\":0,\"failed\":0}}\n";

const coverage_one_diagnostic =
    "{\"record\":\"coverage_summary\",\"schema_version\":12,\"assumptions\":0,\"obligations\":0,\"queries\":0,\"proof_artifacts\":0,\"diagnostics\":1,\"terms\":0,\"query_obligation_links\":0,\"proof_obligation_links\":0,\"obligation_kinds\":{\"logical\":0,\"runtime_guard\":0,\"type_wf\":0,\"type_relation\":0,\"region_relation\":0,\"effect_frame\":0,\"resource\":0,\"quantifier\":0,\"filtered_input\":0,\"backend_fact\":0}," ++
    formula_projection_zero ++
    "," ++ canonical_z3_coverage_zero ++
    ",\"query_backends\":{\"unspecified\":0,\"z3\":0,\"lean\":0},\"query_results\":{\"missing\":0,\"sat\":0,\"unsat\":0,\"unknown\":0,\"proved\":0,\"failed\":0}}\n";

const coverage_one_backend_fact =
    "{\"record\":\"coverage_summary\",\"schema_version\":12,\"assumptions\":0,\"obligations\":1,\"queries\":0,\"proof_artifacts\":0,\"diagnostics\":0,\"terms\":0,\"query_obligation_links\":0,\"proof_obligation_links\":0,\"obligation_kinds\":{\"logical\":0,\"runtime_guard\":0,\"type_wf\":0,\"type_relation\":0,\"region_relation\":0,\"effect_frame\":0,\"resource\":0,\"quantifier\":0,\"filtered_input\":0,\"backend_fact\":1}," ++
    formula_projection_zero ++
    "," ++ canonical_z3_coverage_zero ++
    ",\"query_backends\":{\"unspecified\":0,\"z3\":0,\"lean\":0},\"query_results\":{\"missing\":0,\"sat\":0,\"unsat\":0,\"unknown\":0,\"proved\":0,\"failed\":0}}\n";

const coverage_one_z3_unknown_query =
    "{\"record\":\"coverage_summary\",\"schema_version\":12,\"assumptions\":0,\"obligations\":0,\"queries\":1,\"proof_artifacts\":0,\"diagnostics\":0,\"terms\":0,\"query_obligation_links\":1,\"proof_obligation_links\":0,\"obligation_kinds\":{\"logical\":0,\"runtime_guard\":0,\"type_wf\":0,\"type_relation\":0,\"region_relation\":0,\"effect_frame\":0,\"resource\":0,\"quantifier\":0,\"filtered_input\":0,\"backend_fact\":0}," ++
    formula_projection_zero ++
    "," ++ canonical_z3_coverage_zero ++
    ",\"query_backends\":{\"unspecified\":0,\"z3\":1,\"lean\":0},\"query_results\":{\"missing\":0,\"sat\":0,\"unsat\":0,\"unknown\":1,\"proved\":0,\"failed\":0}}\n";

const coverage_one_proof_artifact =
    "{\"record\":\"coverage_summary\",\"schema_version\":12,\"assumptions\":0,\"obligations\":0,\"queries\":0,\"proof_artifacts\":1,\"diagnostics\":0,\"terms\":0,\"query_obligation_links\":0,\"proof_obligation_links\":1,\"obligation_kinds\":{\"logical\":0,\"runtime_guard\":0,\"type_wf\":0,\"type_relation\":0,\"region_relation\":0,\"effect_frame\":0,\"resource\":0,\"quantifier\":0,\"filtered_input\":0,\"backend_fact\":0}," ++
    formula_projection_zero ++
    "," ++ canonical_z3_coverage_zero ++
    ",\"query_backends\":{\"unspecified\":0,\"z3\":0,\"lean\":0},\"query_results\":{\"missing\":0,\"sat\":0,\"unsat\":0,\"unknown\":0,\"proved\":0,\"failed\":0}}\n";

const coverage_one_z3_unsat_proof =
    "{\"record\":\"coverage_summary\",\"schema_version\":12,\"assumptions\":0,\"obligations\":1,\"queries\":1,\"proof_artifacts\":0,\"diagnostics\":0,\"terms\":0,\"query_obligation_links\":1,\"proof_obligation_links\":0,\"obligation_kinds\":{\"logical\":1,\"runtime_guard\":0,\"type_wf\":0,\"type_relation\":0,\"region_relation\":0,\"effect_frame\":0,\"resource\":0,\"quantifier\":0,\"filtered_input\":0,\"backend_fact\":0}," ++
    formula_projection_logical_origin ++
    "," ++ canonical_z3_coverage_zero ++
    ",\"query_backends\":{\"unspecified\":0,\"z3\":1,\"lean\":0},\"query_results\":{\"missing\":0,\"sat\":0,\"unsat\":1,\"unknown\":0,\"proved\":0,\"failed\":0}}\n";

test "json-lines dump of empty manifest is empty" {
    const actual = try dumpToOwnedString(std.testing.allocator, .{});
    defer std.testing.allocator.free(actual);
    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"allowed\",\"reason\":null}\n" ++
            coverage_zero,
        actual,
    );
}

test "json-lines dump of mlir-origin logical obligation" {
    const item: obligation.Obligation = .{
        .id = 1,
        .owner = .{ .function = .{ .contract = "Token", .name = "transfer" } },
        .source = .{ .file = "erc20.ora", .line = 10, .column = 5, .byte_start = 100, .byte_end = 120 },
        .phase = .ora_mlir,
        .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "transfer", .ordinal = 2 } },
        .kind = .{ .logical = .{
            .role = .ensures,
            .formula = .{ .origin_value = .{
                .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "transfer", .ordinal = 2 } },
            } },
        } },
    };
    const set: obligation.ObligationSet = .{ .obligations = &.{item} };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"blocked\",\"reason\":\"missing_proof\"}\n" ++
            coverage_one_logical ++
            "{\"record\":\"obligation\",\"schema_version\":12,\"id\":1,\"owner\":{\"tag\":\"function\",\"module\":null,\"contract\":\"Token\",\"name\":\"transfer\"},\"source\":{\"file\":\"erc20.ora\",\"line\":10,\"column\":5,\"byte_start\":100,\"byte_end\":120},\"phase\":\"ora_mlir\",\"origin\":{\"tag\":\"mlir_op\",\"op_name\":\"ora.ensures\",\"symbol\":\"transfer\",\"ordinal\":2},\"kind\":{\"tag\":\"logical\",\"role\":\"ensures\",\"formula\":{\"tag\":\"origin_value\",\"origin\":{\"tag\":\"mlir_op\",\"op_name\":\"ora.ensures\",\"symbol\":\"transfer\",\"ordinal\":2},\"value_kind\":\"result\",\"index\":0}},\"artifact_policy\":\"blocks_verified_artifacts\",\"dependencies\":[],\"derived_from\":[]}\n",
        actual,
    );
}

test "json-lines dump of arithmetic safety subtype" {
    const item: obligation.Obligation = .{
        .id = 2,
        .owner = .{ .function = .{ .name = "pow" } },
        .source = .generated(),
        .phase = .ora_mlir,
        .origin = .{ .mlir_op = .{ .op_name = "ora.assert", .symbol = "pow", .ordinal = 4 } },
        .kind = .{ .logical = .{
            .role = .arithmetic_safety,
            .arithmetic_safety = .power_overflow,
            .formula = .{ .origin_value = .{
                .origin = .{ .mlir_op = .{ .op_name = "ora.assert", .symbol = "pow", .ordinal = 4 } },
                .kind = .operand,
            } },
        } },
    };
    const set: obligation.ObligationSet = .{ .obligations = &.{item} };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"blocked\",\"reason\":\"missing_proof\"}\n" ++
            coverage_one_logical ++
            "{\"record\":\"obligation\",\"schema_version\":12,\"id\":2,\"owner\":{\"tag\":\"function\",\"module\":null,\"contract\":null,\"name\":\"pow\"},\"source\":{\"file\":null,\"line\":0,\"column\":0,\"byte_start\":0,\"byte_end\":0},\"phase\":\"ora_mlir\",\"origin\":{\"tag\":\"mlir_op\",\"op_name\":\"ora.assert\",\"symbol\":\"pow\",\"ordinal\":4},\"kind\":{\"tag\":\"logical\",\"role\":\"arithmetic_safety\",\"arithmetic_safety\":\"power_overflow\",\"formula\":{\"tag\":\"origin_value\",\"origin\":{\"tag\":\"mlir_op\",\"op_name\":\"ora.assert\",\"symbol\":\"pow\",\"ordinal\":4},\"value_kind\":\"operand\",\"index\":0}},\"artifact_policy\":\"blocks_verified_artifacts\",\"dependencies\":[],\"derived_from\":[]}\n",
        actual,
    );
}

test "json-lines dump of canonical refinement predicate terms" {
    const args = [_]obligation.TermId{1};
    const terms = [_]obligation.Term{
        .{ .variable = .{ .free = .{ .id = .{ .file_id = 0, .pattern_id = 0 }, .name = "amount", .ty = .{ .spelling = "u256" } } } },
        .{ .int_lit = .{ .value = "1", .ty = .{ .spelling = "u256" } } },
        .{ .refinement_predicate = .{ .name = "MinValue", .value = 0, .args = &args } },
    };
    const item: obligation.Obligation = .{
        .id = 4,
        .owner = .{ .function = .{ .name = "deposit" } },
        .source = .generated(),
        .phase = .sema,
        .origin = .{ .sema_fact = .{ .kind = "refinement_guard", .ordinal = 0 } },
        .kind = .{ .logical = .{
            .role = .refinement,
            .formula = .{ .term = 2 },
        } },
    };
    const set: obligation.ObligationSet = .{ .obligations = &.{item}, .terms = &terms };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"blocked\",\"reason\":\"missing_proof\"}\n" ++
            coverage_one_logical_three_terms ++
            "{\"record\":\"obligation\",\"schema_version\":12,\"id\":4,\"owner\":{\"tag\":\"function\",\"module\":null,\"contract\":null,\"name\":\"deposit\"},\"source\":{\"file\":null,\"line\":0,\"column\":0,\"byte_start\":0,\"byte_end\":0},\"phase\":\"sema\",\"origin\":{\"tag\":\"sema_fact\",\"kind\":\"refinement_guard\",\"ordinal\":0},\"kind\":{\"tag\":\"logical\",\"role\":\"refinement\",\"formula\":{\"tag\":\"term\",\"id\":2}},\"artifact_policy\":\"blocks_verified_artifacts\",\"dependencies\":[],\"derived_from\":[]}\n" ++
            "{\"record\":\"term\",\"schema_version\":12,\"id\":0,\"term\":{\"tag\":\"variable\",\"value\":{\"tag\":\"free\",\"id\":{\"file_id\":0,\"pattern_id\":0},\"name\":\"amount\",\"ty\":{\"tag\":\"spelling\",\"value\":\"u256\"}}}}\n" ++
            "{\"record\":\"term\",\"schema_version\":12,\"id\":1,\"term\":{\"tag\":\"int_lit\",\"value\":\"1\",\"ty\":{\"tag\":\"spelling\",\"value\":\"u256\"}}}\n" ++
            "{\"record\":\"term\",\"schema_version\":12,\"id\":2,\"term\":{\"tag\":\"refinement_predicate\",\"name\":\"MinValue\",\"value\":0,\"args\":[1]}}\n",
        actual,
    );
}

test "json-lines dump of parameter place key uses free variable id" {
    const keys = [_]obligation.PlaceKey{.{ .parameter = .{ .file_id = 77, .pattern_id = 1 } }};
    const terms = [_]obligation.Term{
        .{ .place_read = .{
            .root = "balances",
            .region = .storage,
            .keys = &keys,
        } },
    };
    const item: obligation.Obligation = .{
        .id = 5,
        .owner = .{ .function = .{ .name = "balance_of" } },
        .source = .generated(),
        .phase = .ora_mlir,
        .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "balance_of", .ordinal = 0 } },
        .kind = .{ .logical = .{
            .role = .ensures,
            .formula = .{ .term = 0 },
        } },
    };
    const set: obligation.ObligationSet = .{ .obligations = &.{item}, .terms = &terms };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"blocked\",\"reason\":\"missing_proof\"}\n" ++
            coverage_one_logical_one_term ++
            "{\"record\":\"obligation\",\"schema_version\":12,\"id\":5,\"owner\":{\"tag\":\"function\",\"module\":null,\"contract\":null,\"name\":\"balance_of\"},\"source\":{\"file\":null,\"line\":0,\"column\":0,\"byte_start\":0,\"byte_end\":0},\"phase\":\"ora_mlir\",\"origin\":{\"tag\":\"mlir_op\",\"op_name\":\"ora.ensures\",\"symbol\":\"balance_of\",\"ordinal\":0},\"kind\":{\"tag\":\"logical\",\"role\":\"ensures\",\"formula\":{\"tag\":\"term\",\"id\":0}},\"artifact_policy\":\"blocks_verified_artifacts\",\"dependencies\":[],\"derived_from\":[]}\n" ++
            "{\"record\":\"term\",\"schema_version\":12,\"id\":0,\"term\":{\"tag\":\"place_read\",\"place\":{\"root\":\"balances\",\"region\":\"storage\",\"fields\":[],\"keys\":[{\"tag\":\"parameter\",\"id\":{\"file_id\":77,\"pattern_id\":1}}]}}}\n",
        actual,
    );
}

test "json-lines dump pins fixed-index place serialization" {
    const keys = [_]obligation.PlaceKey{.{ .parameter = .{ .file_id = 77, .pattern_id = 1 } }};
    const terms = [_]obligation.Term{
        .{ .place_read = .{
            .root = "values",
            .region = .storage,
            .projection_domain = .fixed_index,
            .keys = &keys,
        } },
    };
    const item: obligation.Obligation = .{
        .id = 5,
        .owner = .{ .function = .{ .name = "read_at" } },
        .source = .generated(),
        .phase = .ora_mlir,
        .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "read_at", .ordinal = 0 } },
        .kind = .{ .logical = .{
            .role = .ensures,
            .formula = .{ .term = 0 },
        } },
    };
    const set: obligation.ObligationSet = .{ .obligations = &.{item}, .terms = &terms };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"blocked\",\"reason\":\"missing_proof\"}\n" ++
            coverage_one_logical_one_term ++
            "{\"record\":\"obligation\",\"schema_version\":12,\"id\":5,\"owner\":{\"tag\":\"function\",\"module\":null,\"contract\":null,\"name\":\"read_at\"},\"source\":{\"file\":null,\"line\":0,\"column\":0,\"byte_start\":0,\"byte_end\":0},\"phase\":\"ora_mlir\",\"origin\":{\"tag\":\"mlir_op\",\"op_name\":\"ora.ensures\",\"symbol\":\"read_at\",\"ordinal\":0},\"kind\":{\"tag\":\"logical\",\"role\":\"ensures\",\"formula\":{\"tag\":\"term\",\"id\":0}},\"artifact_policy\":\"blocks_verified_artifacts\",\"dependencies\":[],\"derived_from\":[]}\n" ++
            "{\"record\":\"term\",\"schema_version\":12,\"id\":0,\"term\":{\"tag\":\"place_read\",\"place\":{\"root\":\"values\",\"region\":\"storage\",\"fields\":[],\"projection_domain\":\"fixed_index\",\"keys\":[{\"tag\":\"parameter\",\"id\":{\"file_id\":77,\"pattern_id\":1}}]}}}\n",
        actual,
    );
}

test "coverage summary counts term and origin_value formulas by obligation kind" {
    const terms = [_]obligation.Term{
        .{ .bool_lit = true },
    };
    const projected: obligation.Obligation = .{
        .id = 1,
        .owner = .{ .function = .{ .name = "projected" } },
        .source = .generated(),
        .phase = .ora_mlir,
        .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "projected", .ordinal = 0 } },
        .kind = .{ .logical = .{
            .role = .ensures,
            .formula = .{ .term = 0 },
        } },
    };
    const opaque_obligation: obligation.Obligation = .{
        .id = 2,
        .owner = .{ .function = .{ .name = "opaque" } },
        .source = .generated(),
        .phase = .ora_mlir,
        .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "opaque", .ordinal = 0 } },
        .kind = .{ .logical = .{
            .role = .ensures,
            .formula = .{ .origin_value = .{
                .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "opaque", .ordinal = 0 } },
            } },
        } },
    };
    const set: obligation.ObligationSet = .{
        .obligations = &.{ projected, opaque_obligation },
        .terms = &terms,
    };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expect(std.mem.containsAtLeast(u8, actual, 1, formula_projection_logical_mixed));
}

test "coverage summary reports canonical Z3 parity coverage" {
    const terms = [_]obligation.Term{
        .{ .bool_lit = true },
    };
    const item: obligation.Obligation = .{
        .id = 1,
        .owner = .{ .function = .{ .name = "checked" } },
        .source = .generated(),
        .phase = .ora_mlir,
        .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "checked", .ordinal = 0 } },
        .kind = .{ .logical = .{
            .role = .ensures,
            .formula = .{ .term = 0 },
        } },
    };
    const ids = [_]obligation.Id{1};
    const query: obligation.VerificationQuery = .{
        .id = 2,
        .owner = .{ .function = .{ .name = "checked" } },
        .source = .generated(),
        .phase = .report,
        .origin = .source,
        .backend = .z3,
        .kind = .obligation,
        .logical_role = .ensures,
        .obligation_ids = &ids,
        .canonical_smt_crosscheck_required = true,
        .canonical_smt_annotation_pure = true,
    };
    const set: obligation.ObligationSet = .{
        .obligations = &.{item},
        .queries = &.{query},
        .terms = &terms,
    };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expect(std.mem.containsAtLeast(
        u8,
        actual,
        1,
        "\"canonical_z3_coverage\":{\"lean_supported\":1,\"canonical_supported_for_lean\":1,\"canonical_supported_total\":1,\"required\":1,\"canonical_supported_ratio_basis_points\":10000}",
    ));
}

test "json-lines dump of blocking diagnostic" {
    const diagnostic: obligation.ObligationDiagnostic = .{
        .kind = .unsupported,
        .source = .{ .file = "test.ora", .line = 3, .column = 9 },
        .message = "unsupported quantified binder",
    };
    const set: obligation.ObligationSet = .{ .diagnostics = &.{diagnostic} };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"blocked\",\"reason\":\"blocking_diagnostic\"}\n" ++
            coverage_one_diagnostic ++
            "{\"record\":\"diagnostic\",\"schema_version\":12,\"kind\":\"unsupported\",\"source\":{\"file\":\"test.ora\",\"line\":3,\"column\":9,\"byte_start\":0,\"byte_end\":0},\"message\":\"unsupported quantified binder\",\"blocks_artifacts\":true}\n",
        actual,
    );
}

test "json-lines dump of derived backend fact" {
    const derived = [_]obligation.Id{ 1, 2 };
    const item: obligation.Obligation = .{
        .id = 3,
        .owner = .{ .backend = .{ .component = .dispatcher, .name = "erc20" } },
        .source = .generated(),
        .phase = .sinora,
        .origin = .{ .backend_fact = .{ .component = .dispatcher, .fact = "selector_table_complete" } },
        .kind = .{ .backend_fact = .{
            .component = .dispatcher,
            .property = .complete,
        } },
        .derived_from = &derived,
    };
    const set: obligation.ObligationSet = .{ .obligations = &.{item} };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"blocked\",\"reason\":\"invalid_dependency\"}\n" ++
            coverage_one_backend_fact ++
            "{\"record\":\"obligation\",\"schema_version\":12,\"id\":3,\"owner\":{\"tag\":\"backend\",\"component\":\"dispatcher\",\"name\":\"erc20\"},\"source\":{\"file\":null,\"line\":0,\"column\":0,\"byte_start\":0,\"byte_end\":0},\"phase\":\"sinora\",\"origin\":{\"tag\":\"backend_fact\",\"component\":\"dispatcher\",\"fact\":\"selector_table_complete\",\"ordinal\":0},\"kind\":{\"tag\":\"backend_fact\",\"component\":\"dispatcher\",\"property\":\"complete\"},\"artifact_policy\":\"blocks_verified_artifacts\",\"dependencies\":[],\"derived_from\":[1,2]}\n",
        actual,
    );
}

test "json-lines dump of projected verifier query" {
    const ids = [_]obligation.Id{7};
    const item: obligation.VerificationQuery = .{
        .id = 8,
        .owner = .{ .function = .{ .name = "transfer" } },
        .source = .generated(),
        .phase = .report,
        .origin = .{ .mlir_op = .{ .op_name = "ora.refinement_guard", .symbol = "transfer", .ordinal = 4 } },
        .backend = .z3,
        .kind = .guard_violate,
        .guard_id = "guard:transfer:amount",
        .obligation_ids = &ids,
        .fragment = .qf_bv_array,
        .solver_logic = .qf_aufbv,
        .constraint_count = 5,
        .smtlib_hash = 1234,
        .result = .{ .status = .unknown, .vacuity_unknown = true },
    };
    const set: obligation.ObligationSet = .{ .queries = &.{item} };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"blocked\",\"reason\":\"invalid_dependency\"}\n" ++
            coverage_one_z3_unknown_query ++
            "{\"record\":\"query\",\"schema_version\":12,\"id\":8,\"owner\":{\"tag\":\"function\",\"module\":null,\"contract\":null,\"name\":\"transfer\"},\"source\":{\"file\":null,\"line\":0,\"column\":0,\"byte_start\":0,\"byte_end\":0},\"phase\":\"report\",\"origin\":{\"tag\":\"mlir_op\",\"op_name\":\"ora.refinement_guard\",\"symbol\":\"transfer\",\"ordinal\":4},\"artifact_policy\":\"blocks_verified_artifacts\",\"proof_requirement\":\"backend_result\",\"backend\":\"z3\",\"kind\":\"guard_violate\",\"logical_role\":null,\"guard_id\":\"guard:transfer:amount\",\"obligation_ids\":[7],\"assumption_ids\":[],\"fragment\":\"qf_bv_array\",\"solver_logic\":\"qf_aufbv\",\"constraint_count\":5,\"smtlib_hash\":1234,\"proof_artifact_id\":null,\"loop_summary_id\":null,\"loop_edge_id\":null,\"loop_vc_sha256\":null,\"function_summary_id\":null,\"function_vc_sha256\":null,\"result\":{\"tag\":\"unknown\",\"vacuous\":false,\"vacuity_unknown\":true,\"degraded\":false}}\n",
        actual,
    );
}

test "json-lines dump of userland proof artifact attachment" {
    const ids = [_]obligation.Id{7};
    const item: obligation.ProofArtifact = .{
        .id = 9,
        .owner = .{ .function = .{ .name = "transfer" } },
        .source = .{ .file = "proofs/ERC20/Transfer.lean", .line = 1 },
        .module_name = "ERC20.Transfer",
        .theorem_name = "transfer_preserves_supply",
        .path = "proofs/ERC20/Transfer.lean",
        .content_hash = 0x1234,
        .obligation_ids = &ids,
    };
    const set: obligation.ObligationSet = .{ .proof_artifacts = &.{item} };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"blocked\",\"reason\":\"invalid_dependency\"}\n" ++
            coverage_one_proof_artifact ++
            "{\"record\":\"proof_artifact\",\"schema_version\":12,\"id\":9,\"owner\":{\"tag\":\"function\",\"module\":null,\"contract\":null,\"name\":\"transfer\"},\"source\":{\"file\":\"proofs/ERC20/Transfer.lean\",\"line\":1,\"column\":0,\"byte_start\":0,\"byte_end\":0},\"kind\":\"userland_lean\",\"module_name\":\"ERC20.Transfer\",\"theorem_name\":\"transfer_preserves_supply\",\"path\":\"proofs/ERC20/Transfer.lean\",\"content_hash\":4660,\"obligation_ids\":[7]}\n",
        actual,
    );
}

test "json-lines summary shows checker coverage for allowed artifacts" {
    const ids = [_]obligation.Id{1};
    const item: obligation.Obligation = .{
        .id = 1,
        .owner = .{ .function = .{ .name = "transfer" } },
        .source = .generated(),
        .phase = .ora_mlir,
        .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "transfer" } },
        .kind = .{ .logical = .{
            .role = .ensures,
            .formula = .{ .origin_value = .{
                .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "transfer" } },
            } },
        } },
    };
    const query: obligation.VerificationQuery = .{
        .id = 2,
        .owner = .{ .function = .{ .name = "transfer" } },
        .source = .generated(),
        .phase = .report,
        .origin = .{ .mlir_op = .{ .op_name = "ora.ensures", .symbol = "transfer" } },
        .backend = .z3,
        .kind = .obligation,
        .logical_role = .ensures,
        .obligation_ids = &ids,
        .fragment = .qf_bv,
        .solver_logic = .qf_aufbv,
        .constraint_count = 3,
        .result = .{ .status = .unsat },
    };
    const set: obligation.ObligationSet = .{ .obligations = &.{item}, .queries = &.{query} };
    const actual = try dumpToOwnedString(std.testing.allocator, set);
    defer std.testing.allocator.free(actual);

    try std.testing.expectEqualStrings(
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"allowed\",\"reason\":null}\n" ++
            coverage_one_z3_unsat_proof ++
            "{\"record\":\"obligation\",\"schema_version\":12,\"id\":1,\"owner\":{\"tag\":\"function\",\"module\":null,\"contract\":null,\"name\":\"transfer\"},\"source\":{\"file\":null,\"line\":0,\"column\":0,\"byte_start\":0,\"byte_end\":0},\"phase\":\"ora_mlir\",\"origin\":{\"tag\":\"mlir_op\",\"op_name\":\"ora.ensures\",\"symbol\":\"transfer\",\"ordinal\":0},\"kind\":{\"tag\":\"logical\",\"role\":\"ensures\",\"formula\":{\"tag\":\"origin_value\",\"origin\":{\"tag\":\"mlir_op\",\"op_name\":\"ora.ensures\",\"symbol\":\"transfer\",\"ordinal\":0},\"value_kind\":\"result\",\"index\":0}},\"artifact_policy\":\"blocks_verified_artifacts\",\"dependencies\":[],\"derived_from\":[]}\n" ++
            "{\"record\":\"query\",\"schema_version\":12,\"id\":2,\"owner\":{\"tag\":\"function\",\"module\":null,\"contract\":null,\"name\":\"transfer\"},\"source\":{\"file\":null,\"line\":0,\"column\":0,\"byte_start\":0,\"byte_end\":0},\"phase\":\"report\",\"origin\":{\"tag\":\"mlir_op\",\"op_name\":\"ora.ensures\",\"symbol\":\"transfer\",\"ordinal\":0},\"artifact_policy\":\"blocks_verified_artifacts\",\"proof_requirement\":\"backend_result\",\"backend\":\"z3\",\"kind\":\"obligation\",\"logical_role\":\"ensures\",\"guard_id\":null,\"obligation_ids\":[1],\"assumption_ids\":[],\"fragment\":\"qf_bv\",\"solver_logic\":\"qf_aufbv\",\"constraint_count\":3,\"smtlib_hash\":null,\"proof_artifact_id\":null,\"loop_summary_id\":null,\"loop_edge_id\":null,\"loop_vc_sha256\":null,\"function_summary_id\":null,\"function_vc_sha256\":null,\"result\":{\"tag\":\"unsat\",\"vacuous\":false,\"vacuity_unknown\":false,\"degraded\":false}}\n",
        actual,
    );
}

test "json-lines dump pins owner-scoped loop summary schema without authorizing artifacts" {
    const variables = [_]obligation.LoopVariable{.{
        .index = 0,
        .name = "i",
        .ty = .{ .spelling = "u256" },
    }};
    const reasons = [_]obligation.LoopUnsupportedReason{
        .loop_identity_missing,
        .loop_query_not_owner_scoped,
    };
    const header_facts = [_]obligation.LoopHeaderFactRow{.{
        .id = 0,
        .structural_key = "header-fact:0",
        .formula = .{ .term = 0 },
        .source_kind = .path_assume,
        .source = .{ .structural_key = "op:2/ora.assume", .block_key = "block:0", .position = 2 },
        .target = .{ .structural_key = "op:7/scf.while", .block_key = "block:0", .position = 7 },
    }};
    const row: obligation.LoopSummaryRow = .{
        .id = 1,
        .owner = .{ .statement = .{ .function_name = "count", .ordinal = 7 } },
        .source = .{ .file = "loops.ora", .line = 12, .column = 9 },
        .phase = .report,
        .origin = .{ .mlir_op = .{ .op_name = "scf.while", .symbol = "count", .ordinal = 4 } },
        .loop_source_op_id = 7,
        .loop_kind = .scf_while,
        .variables = &variables,
        .header_facts = &header_facts,
        .query_ids = .{},
        .unsupported_reasons = &reasons,
    };
    const actual = try dumpToOwnedString(std.testing.allocator, .{
        .terms = &.{.{ .bool_lit = true }},
        .loop_summaries = &.{row},
    });
    defer std.testing.allocator.free(actual);

    try std.testing.expect(std.mem.startsWith(
        u8,
        actual,
        "{\"record\":\"artifact_decision\",\"schema_version\":12,\"status\":\"allowed\",\"reason\":null}\n",
    ));
    try std.testing.expect(std.mem.containsAtLeast(
        u8,
        actual,
        1,
        "{\"record\":\"loop_summary_coverage\",\"schema_version\":12,\"total\":1,\"supported\":0,\"unsupported\":1",
    ));
    try std.testing.expect(std.mem.containsAtLeast(
        u8,
        actual,
        1,
        "{\"record\":\"loop_summary\",\"schema_version\":12,\"id\":1,\"owner\":{\"tag\":\"statement\",\"function_name\":\"count\",\"ordinal\":7}",
    ));
    try std.testing.expect(std.mem.containsAtLeast(u8, actual, 1, "\"query_ids\":{\"induction\":[],\"base\":[],\"step\":[],\"body_safety\":[],\"post\":[]}"));
    try std.testing.expect(std.mem.containsAtLeast(
        u8,
        actual,
        1,
        "\"header_facts\":[{\"id\":0,\"structural_key\":\"header-fact:0\",\"formula\":{\"tag\":\"term\",\"id\":0},\"source_kind\":\"path_assume\",\"source_structural_key\":\"op:2/ora.assume\",\"source_block_key\":\"block:0\",\"source_position\":2,\"target_structural_key\":\"op:7/scf.while\",\"target_block_key\":\"block:0\",\"target_position\":7,\"stable_values\":[],\"assumption_id\":null}]",
    ));
    try std.testing.expect(std.mem.containsAtLeast(
        u8,
        actual,
        1,
        "\"projection_supported\":false,\"unsupported_reasons\":[\"loop_identity_missing\",\"loop_query_not_owner_scoped\"]",
    ));

    const edge: obligation.LoopEdgeRow = .{
        .id = 0,
        .structural_key = "body/straight-line-yield",
        .timeline = &.{.{
            .id = 0,
            .structural_key = "body/path",
            .payload = .{ .path_assumption = .{
                .formulas = &.{.{ .formula = .{ .term = 0 } }},
            } },
        }},
        .target = .backedge,
    };
    var edge_json = std.Io.Writer.Allocating.init(std.testing.allocator);
    defer edge_json.deinit();
    try writeLoopEdgeListField(&edge_json.writer, &.{edge});
    try std.testing.expectEqualStrings(
        ",\"edges\":[{\"id\":0,\"structural_key\":\"body/straight-line-yield\"," ++
            "\"timeline\":[{\"id\":0,\"structural_key\":\"body/path\",\"tag\":\"path_assumption\"," ++
            "\"formulas\":[{\"formula\":{\"tag\":\"term\",\"id\":0},\"read_results\":[]}]}]," ++
            "\"next_state\":[]," ++
            "\"target\":\"backedge\",\"target_formulas\":[],\"return_value\":null}]",
        edge_json.written(),
    );

    const checked_timeline = [_]obligation.LoopTimelineEvent{.{
        .id = 0,
        .structural_key = "body/check",
        .payload = .{ .safety_checkpoint = .{
            .formulas = &.{.{ .formula = .{ .term = 2 } }},
            .dynamic_index_bounds = true,
        } },
    }};
    var checked_json = std.Io.Writer.Allocating.init(std.testing.allocator);
    defer checked_json.deinit();
    try writeLoopTimelineField(&checked_json.writer, &checked_timeline);
    try std.testing.expect(std.mem.containsAtLeast(
        u8,
        checked_json.written(),
        1,
        "\"dynamic_index_bounds\":true",
    ));

    const indexed_timeline = [_]obligation.LoopTimelineEvent{ checked_timeline[0], .{
        .id = 1,
        .structural_key = "body/read",
        .payload = .{ .indexed_region_read = .{
            .result = .{ .file_id = 7, .pattern_id = 8 },
            .region = .calldata,
            .owner = .{ .file_id = 7, .pattern_id = 3 },
            .index = .{ .formula = .{ .term = 4 } },
            .element_ty = .{ .compiler_type_id = 6 },
            .checkpoint_structural_key = "body/check",
        } },
    } };
    var indexed_json = std.Io.Writer.Allocating.init(std.testing.allocator);
    defer indexed_json.deinit();
    try writeLoopTimelineField(&indexed_json.writer, &indexed_timeline);
    try std.testing.expect(std.mem.containsAtLeast(
        u8,
        indexed_json.written(),
        1,
        "{\"id\":1,\"structural_key\":\"body/read\",\"tag\":\"indexed_region_read\"," ++
            "\"result\":{\"file_id\":7,\"pattern_id\":8},\"region\":\"calldata\"," ++
            "\"owner\":{\"file_id\":7,\"pattern_id\":3},\"index\":{\"formula\":{\"tag\":\"term\",\"id\":4}," ++
            "\"read_results\":[]},\"element_ty\":{\"tag\":\"compiler_type_id\",\"value\":6}," ++
            "\"checkpoint_structural_key\":\"body/check\"}",
    ));
}
