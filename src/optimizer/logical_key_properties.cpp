//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/logical_key_properties.cpp
//
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/logical_column_flow.hpp"

#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/unordered_set.hpp"
#include "duckdb/optimizer/declared_scan_identity.hpp"
#include "duckdb/optimizer/logical_column_flow_policy.hpp"
#include "duckdb/parser/constraints/not_null_constraint.hpp"
#include "duckdb/parser/constraints/unique_constraint.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_join.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_window.hpp"

namespace duckdb {

namespace {

//! STRICT keys compare NULLs as equal and are therefore safe GROUP BY keys.
//! EQUALITY keys use ordinary SQL equality, where NULL never matches NULL.
enum class LogicalKeyMode : uint8_t { STRICT, EQUALITY };

bool LogicalKeyCanProve(ClientContext &context, LogicalOperator &op, const vector<ColumnBinding> &bindings,
                        LogicalKeyMode mode);

bool LogicalKeyContainsBinding(const vector<ColumnBinding> &bindings, const ColumnBinding &binding) {
	for (auto &candidate : bindings) {
		if (candidate == binding) {
			return true;
		}
	}
	return false;
}

bool LogicalKeyOutputsBinding(LogicalOperator &op, const ColumnBinding &binding) {
	return LogicalKeyContainsBinding(op.GetColumnBindings(), binding);
}

bool LogicalKeyOutputsBindings(LogicalOperator &op, const vector<ColumnBinding> &bindings) {
	auto outputs = op.GetColumnBindings();
	for (auto &binding : bindings) {
		if (!LogicalKeyContainsBinding(outputs, binding)) {
			return false;
		}
	}
	return true;
}

void LogicalKeyAppendUnique(vector<ColumnBinding> &bindings, const ColumnBinding &binding) {
	if (!LogicalKeyContainsBinding(bindings, binding)) {
		bindings.push_back(binding);
	}
}

bool LogicalGetHasUniqueConstraint(LogicalGet &get, const vector<ColumnBinding> &source_bindings, LogicalKeyMode mode) {
	auto table = get.GetTable();
	if (!table) {
		return false;
	}

	// LogicalGet column identifiers are catalog logical indexes. Keep this set
	// in the same index space: physical indexes can diverge after ALTER TABLE.
	unordered_set<idx_t> logical_columns;
	for (auto &binding : source_bindings) {
		if (binding.table_index != get.table_index || binding.column_index >= get.GetColumnIds().size()) {
			continue;
		}
		auto &column_id = get.GetColumnIds()[binding.column_index];
		if (column_id.HasPrimaryIndex() && !column_id.IsVirtualColumn() && !column_id.HasChildren()) {
			logical_columns.insert(column_id.GetPrimaryIndex());
		}
	}

	unordered_set<idx_t> not_null_columns;
	if (mode == LogicalKeyMode::STRICT) {
		for (auto &constraint : table->GetConstraints()) {
			if (constraint->type == ConstraintType::NOT_NULL) {
				not_null_columns.insert(constraint->Cast<NotNullConstraint>().index.index);
			}
		}
	}

	for (auto &constraint : table->GetConstraints()) {
		if (constraint->type != ConstraintType::UNIQUE) {
			continue;
		}
		auto &unique = constraint->Cast<UniqueConstraint>();
		auto logical_indexes = unique.GetLogicalIndexes(table->GetColumns());
		if (logical_indexes.empty()) {
			continue;
		}
		bool covered = true;
		for (auto logical_index : logical_indexes) {
			auto &column = table->GetColumn(logical_index);
			if (column.Generated() || logical_columns.find(logical_index.index) == logical_columns.end()) {
				covered = false;
				break;
			}
		}
		if (covered && mode == LogicalKeyMode::STRICT && !unique.IsPrimaryKey()) {
			for (auto logical_index : logical_indexes) {
				if (not_null_columns.find(logical_index.index) == not_null_columns.end()) {
					covered = false;
					break;
				}
			}
		}
		if (covered) {
			return true;
		}
	}
	return false;
}

bool LogicalAggregateGroupsAreKey(LogicalAggregate &aggregate, const vector<ColumnBinding> &bindings) {
	// Distinct grouping sets can emit the same all-key tuple through NULL
	// rollups, so only one full ordinary grouping set is certified.
	if (aggregate.grouping_sets.size() > 1 || !aggregate.grouping_functions.empty()) {
		return false;
	}
	if (aggregate.grouping_sets.size() == 1 && aggregate.grouping_sets[0].size() != aggregate.groups.size()) {
		return false;
	}
	vector<bool> found_groups(aggregate.groups.size(), false);
	for (auto &binding : bindings) {
		if (binding.table_index == aggregate.group_index && binding.column_index < aggregate.groups.size()) {
			found_groups[binding.column_index] = true;
		}
	}
	for (auto found : found_groups) {
		if (!found) {
			return false;
		}
	}
	return true;
}

bool LogicalJoinNullExtendsChild(JoinType join_type, idx_t child_idx) {
	if (child_idx == 0) {
		return join_type == JoinType::RIGHT || join_type == JoinType::OUTER;
	}
	if (child_idx == 1) {
		return join_type == JoinType::LEFT || join_type == JoinType::OUTER || join_type == JoinType::SINGLE;
	}
	return true;
}

bool LogicalComparisonJoinPreservesChild(ClientContext &context, LogicalOperator &op, idx_t child_idx) {
	if (op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN || op.children.size() != 2 || child_idx >= 2) {
		return false;
	}
	auto &join = op.Cast<LogicalComparisonJoin>();
	auto other_idx = 1 - child_idx;
	vector<ColumnBinding> other_keys;
	for (auto &condition : join.conditions) {
		if (!condition.IsComparison() || condition.GetComparisonType() != ExpressionType::COMPARE_EQUAL ||
		    condition.GetLHS().GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
		    condition.GetRHS().GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
			continue;
		}
		auto left = condition.GetLHS().Cast<BoundColumnRefExpression>().Binding();
		auto right = condition.GetRHS().Cast<BoundColumnRefExpression>().Binding();
		if (LogicalKeyOutputsBinding(*op.children[child_idx], left) &&
		    LogicalKeyOutputsBinding(*op.children[other_idx], right)) {
			LogicalKeyAppendUnique(other_keys, right);
		} else if (LogicalKeyOutputsBinding(*op.children[child_idx], right) &&
		           LogicalKeyOutputsBinding(*op.children[other_idx], left)) {
			LogicalKeyAppendUnique(other_keys, left);
		}
	}
	return !other_keys.empty() &&
	       LogicalKeyCanProve(context, *op.children[other_idx], other_keys, LogicalKeyMode::EQUALITY);
}

bool LogicalJoinPreservesChildKey(ClientContext &context, LogicalOperator &op, idx_t child_idx,
                                  const vector<ColumnBinding> &child_bindings, LogicalKeyMode mode) {
	if (!LogicalKeyCanProve(context, *op.children[child_idx], child_bindings, mode)) {
		return false;
	}
	auto &join = op.Cast<LogicalJoin>();
	if (join.join_type == JoinType::INVALID) {
		return false;
	}
	if (mode == LogicalKeyMode::STRICT && LogicalJoinNullExtendsChild(join.join_type, child_idx)) {
		return false;
	}
	return LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(context, op, child_idx);
}

bool LogicalJoinCanProveKey(ClientContext &context, LogicalOperator &op, const vector<ColumnBinding> &bindings,
                            LogicalKeyMode mode) {
	if (op.children.size() != 2) {
		return false;
	}
	vector<ColumnBinding> child_bindings[2];
	for (auto &binding : bindings) {
		idx_t owner_count = 0;
		for (idx_t child_idx = 0; child_idx < 2; child_idx++) {
			if (LogicalKeyOutputsBinding(*op.children[child_idx], binding)) {
				owner_count++;
				LogicalKeyAppendUnique(child_bindings[child_idx], binding);
			}
		}
		if (owner_count > 1) {
			return false;
		}
	}
	// A key from either child makes the complete requested binding set a key.
	// Cross-child functional dependencies are deliberately not inferred.
	for (idx_t child_idx = 0; child_idx < 2; child_idx++) {
		if (!child_bindings[child_idx].empty() &&
		    LogicalJoinPreservesChildKey(context, op, child_idx, child_bindings[child_idx], mode)) {
			return true;
		}
	}
	return false;
}

bool LogicalProjectionCanProveKey(ClientContext &context, LogicalProjection &projection,
                                  const vector<ColumnBinding> &bindings, LogicalKeyMode mode) {
	if (projection.children.size() != 1) {
		return false;
	}
	vector<ColumnBinding> child_bindings;
	for (auto &binding : bindings) {
		D_ASSERT(binding.table_index == projection.table_index);
		D_ASSERT(binding.column_index < projection.expressions.size());
		auto &expr = *projection.expressions[binding.column_index];
		if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
			LogicalKeyAppendUnique(child_bindings, expr.Cast<BoundColumnRefExpression>().Binding());
		}
	}
	return !child_bindings.empty() && LogicalKeyCanProve(context, *projection.children[0], child_bindings, mode);
}

bool LogicalWindowCanProveKey(ClientContext &context, LogicalWindow &window, const vector<ColumnBinding> &bindings,
                              LogicalKeyMode mode) {
	if (window.children.size() != 1) {
		return false;
	}
	vector<ColumnBinding> child_bindings;
	for (auto &binding : bindings) {
		if (LogicalKeyOutputsBinding(*window.children[0], binding)) {
			LogicalKeyAppendUnique(child_bindings, binding);
		}
	}
	return !child_bindings.empty() && LogicalKeyCanProve(context, *window.children[0], child_bindings, mode);
}

bool LogicalKeyCanProve(ClientContext &context, LogicalOperator &op, const vector<ColumnBinding> &bindings,
                        LogicalKeyMode mode) {
	if (bindings.empty() || !LogicalKeyOutputsBindings(op, bindings)) {
		return false;
	}
	switch (op.type) {
	case LogicalOperatorType::LOGICAL_GET: {
		auto &get = op.Cast<LogicalGet>();
		if (LogicalGetHasUniqueConstraint(get, bindings, mode)) {
			return true;
		}
		auto identity = DeclaredScanIdentity::TryGet(context, get);
		return identity && identity->CoversBindings(get, bindings);
	}
	case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		return LogicalAggregateGroupsAreKey(op.Cast<LogicalAggregate>(), bindings);
	case LogicalOperatorType::LOGICAL_PROJECTION:
		return LogicalProjectionCanProveKey(context, op.Cast<LogicalProjection>(), bindings, mode);
	case LogicalOperatorType::LOGICAL_WINDOW:
		return LogicalWindowCanProveKey(context, op.Cast<LogicalWindow>(), bindings, mode);
	case LogicalOperatorType::LOGICAL_FILTER:
	case LogicalOperatorType::LOGICAL_LIMIT:
	case LogicalOperatorType::LOGICAL_ORDER_BY:
	case LogicalOperatorType::LOGICAL_TOP_N:
	case LogicalOperatorType::LOGICAL_SAMPLE:
	case LogicalOperatorType::LOGICAL_DISTINCT:
		return op.children.size() == 1 && LogicalKeyCanProve(context, *op.children[0], bindings, mode);
	case LogicalOperatorType::LOGICAL_JOIN:
	case LogicalOperatorType::LOGICAL_DELIM_JOIN:
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
	case LogicalOperatorType::LOGICAL_ANY_JOIN:
	case LogicalOperatorType::LOGICAL_ASOF_JOIN:
	case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		return LogicalJoinCanProveKey(context, op, bindings, mode);
	default:
		// UNNEST, set operations, cross products, CTE materialization, and
		// unclassified operators deliberately terminate the proof.
		return false;
	}
}

} // namespace

bool LogicalColumnFlow::CanProveStrictKey(ClientContext &context, LogicalOperator &op,
                                          const vector<ColumnBinding> &bindings) {
	return LogicalKeyCanProve(context, op, bindings, LogicalKeyMode::STRICT);
}

bool LogicalColumnFlow::CanProveEqualityKey(ClientContext &context, LogicalOperator &op,
                                            const vector<ColumnBinding> &bindings) {
	return LogicalKeyCanProve(context, op, bindings, LogicalKeyMode::EQUALITY);
}

bool LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(ClientContext &context, LogicalOperator &op, idx_t child_idx) {
	if (child_idx >= op.children.size() || !OperatorOutputsChildBindings(op, child_idx)) {
		return false;
	}
	if (ColumnFlowGetOperatorPolicy(op.type).Fanout() != ColumnFlowFanoutPolicy::JOIN) {
		return false;
	}
	auto &join = op.Cast<LogicalJoin>();
	if (join.join_type == JoinType::INVALID) {
		return false;
	}
	return !ColumnFlowJoinCanFanOutChild(op.type, join.join_type, child_idx) ||
	       LogicalComparisonJoinPreservesChild(context, op, child_idx);
}

} // namespace duckdb
