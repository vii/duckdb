//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/logical_column_visibility.cpp
//
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/logical_column_flow.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_join.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

namespace duckdb {

namespace {

bool ColumnVisibilityFindBindingIndex(LogicalOperator &op, const ColumnBinding &binding, idx_t &index) {
	auto bindings = op.GetColumnBindings();
	for (idx_t i = 0; i < bindings.size(); i++) {
		if (bindings[i] == binding) {
			index = i;
			return true;
		}
	}
	return false;
}

bool ColumnVisibilitySubtreeReferencesBinding(LogicalOperator &op, const ColumnBinding &binding) {
	bool can_fan_out;
	return LogicalColumnFlow::TryCanFanOutBinding(op, binding, can_fan_out);
}

void ColumnVisibilityAppendProjectionIndex(vector<ProjectionIndex> &projection_map, idx_t index) {
	for (auto &existing : projection_map) {
		if (existing == ProjectionIndex(index)) {
			return;
		}
	}
	projection_map.push_back(ProjectionIndex(index));
}

void ColumnVisibilityExposeGetColumn(LogicalGet &get, idx_t column_idx) {
	if (!get.projection_ids.empty()) {
		ColumnVisibilityAppendProjectionIndex(get.projection_ids, column_idx);
	}
}

bool ColumnVisibilityEnsureChildBinding(LogicalOperator &op, idx_t child_idx, const ColumnBinding &child_binding) {
	if (!op.HasProjectionMap()) {
		return true;
	}
	if (child_idx >= op.children.size()) {
		return false;
	}
	idx_t child_binding_idx;
	if (!ColumnVisibilityFindBindingIndex(*op.children[child_idx], child_binding, child_binding_idx)) {
		return false;
	}

	switch (op.type) {
	case LogicalOperatorType::LOGICAL_FILTER:
		if (child_idx != 0) {
			return false;
		}
		ColumnVisibilityAppendProjectionIndex(op.Cast<LogicalFilter>().projection_map, child_binding_idx);
		return true;
	case LogicalOperatorType::LOGICAL_ORDER_BY:
		if (child_idx != 0) {
			return false;
		}
		ColumnVisibilityAppendProjectionIndex(op.Cast<LogicalOrder>().projection_map, child_binding_idx);
		return true;
	case LogicalOperatorType::LOGICAL_JOIN:
	case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
	case LogicalOperatorType::LOGICAL_ASOF_JOIN:
	case LogicalOperatorType::LOGICAL_DELIM_JOIN:
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
	case LogicalOperatorType::LOGICAL_ANY_JOIN: {
		auto &join = op.Cast<LogicalJoin>();
		if (child_idx == 0) {
			if (!join.left_projection_map.empty()) {
				ColumnVisibilityAppendProjectionIndex(join.left_projection_map, child_binding_idx);
			}
			return true;
		}
		if (child_idx == 1) {
			if (!join.right_projection_map.empty()) {
				ColumnVisibilityAppendProjectionIndex(join.right_projection_map, child_binding_idx);
			}
			return true;
		}
		return false;
	}
	default:
		return false;
	}
}

enum class ColumnVisibilityAction : uint8_t { EXISTING, EXPOSE_GET, APPEND_PROJECTION, PROPAGATE_CHILD };

struct ColumnVisibilityPlan {
	ColumnVisibilityAction action = ColumnVisibilityAction::EXISTING;
	ColumnBinding visible;
	LogicalType type;
	idx_t child_idx = DConstants::INVALID_INDEX;
	idx_t get_column_idx = DConstants::INVALID_INDEX;
	column_t get_source_column = DConstants::INVALID_INDEX;
	bool append_get_column = false;
	unique_ptr<ColumnVisibilityPlan> child;
};

bool PlanColumnVisibility(LogicalOperator &op, const ColumnBinding &source, ColumnVisibilityPlan &plan);

bool PlanExistingColumnVisibility(LogicalOperator &op, const ColumnBinding &source, ColumnVisibilityPlan &plan) {
	ColumnBinding visible;
	if (!LogicalColumnFlow::FindVisibleBindingForSource(op, source, visible)) {
		return false;
	}
	LogicalType type;
	if (!LogicalColumnFlow::GetOutputBindingType(op, visible, type)) {
		throw InternalException("Visible binding %s has no output type", visible.ToString());
	}
	plan.action = ColumnVisibilityAction::EXISTING;
	plan.visible = visible;
	plan.type = std::move(type);
	return true;
}

bool PlanGetColumnVisibility(LogicalGet &get, const ColumnBinding &source, ColumnVisibilityPlan &plan) {
	if (source.table_index != get.table_index) {
		return false;
	}
	auto &column_ids = get.GetColumnIds();
	idx_t column_idx = DConstants::INVALID_INDEX;
	if (source.column_index < column_ids.size() && column_ids[source.column_index].IsVirtualColumn()) {
		column_idx = source.column_index;
	} else {
		if (source.column_index >= get.returned_types.size()) {
			return false;
		}
		for (idx_t i = 0; i < column_ids.size(); i++) {
			if (!column_ids[i].IsVirtualColumn() && column_ids[i].GetPrimaryIndex() == source.column_index) {
				column_idx = i;
				break;
			}
		}
	}
	plan.action = ColumnVisibilityAction::EXPOSE_GET;
	plan.append_get_column = column_idx == DConstants::INVALID_INDEX;
	plan.get_column_idx = plan.append_get_column ? column_ids.size() : column_idx;
	plan.get_source_column = static_cast<column_t>(source.column_index);
	plan.visible = ColumnBinding(get.table_index, ProjectionIndex(plan.get_column_idx));
	plan.type = plan.append_get_column ? get.returned_types[source.column_index]
	                                   : get.GetColumnType(column_ids[plan.get_column_idx]);
	return true;
}

bool PlanProjectionColumnVisibility(LogicalProjection &projection, const ColumnBinding &source,
	                                ColumnVisibilityPlan &plan) {
	if (projection.children.size() != 1) {
		return false;
	}
	auto child_plan = make_uniq<ColumnVisibilityPlan>();
	if (!PlanColumnVisibility(*projection.children[0], source, *child_plan)) {
		return false;
	}
	for (idx_t i = 0; i < projection.expressions.size(); i++) {
		if (LogicalColumnFlow::ExpressionIsColumnRefTo(*projection.expressions[i], child_plan->visible)) {
			plan.action = ColumnVisibilityAction::EXISTING;
			plan.visible = ColumnBinding(projection.table_index, ProjectionIndex(i));
			plan.type = child_plan->type;
			return true;
		}
	}
	plan.action = ColumnVisibilityAction::APPEND_PROJECTION;
	plan.visible = ColumnBinding(projection.table_index, ProjectionIndex(projection.expressions.size()));
	plan.type = child_plan->type;
	plan.child_idx = 0;
	plan.child = std::move(child_plan);
	return true;
}

bool PlanColumnVisibility(LogicalOperator &op, const ColumnBinding &source, ColumnVisibilityPlan &plan) {
	if (PlanExistingColumnVisibility(op, source, plan)) {
		return true;
	}
	if (op.type == LogicalOperatorType::LOGICAL_GET) {
		return PlanGetColumnVisibility(op.Cast<LogicalGet>(), source, plan);
	}
	if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
		return PlanProjectionColumnVisibility(op.Cast<LogicalProjection>(), source, plan);
	}

	idx_t matches = 0;
	for (idx_t child_idx = 0; child_idx < op.children.size(); child_idx++) {
		if (!LogicalColumnFlow::OperatorCanPropagateHiddenBinding(op, child_idx)) {
			continue;
		}
		auto candidate = make_uniq<ColumnVisibilityPlan>();
		if (!PlanColumnVisibility(*op.children[child_idx], source, *candidate)) {
			continue;
		}
		matches++;
		plan.action = ColumnVisibilityAction::PROPAGATE_CHILD;
		plan.visible = candidate->visible;
		plan.type = candidate->type;
		plan.child_idx = child_idx;
		plan.child = std::move(candidate);
	}
	return matches == 1;
}

void ApplyColumnVisibilityPlan(unique_ptr<LogicalOperator> &op, ColumnVisibilityPlan &plan) {
	switch (plan.action) {
	case ColumnVisibilityAction::EXISTING:
		return;
	case ColumnVisibilityAction::EXPOSE_GET: {
		auto &get = op->Cast<LogicalGet>();
		if (plan.append_get_column) {
			get.GetMutableColumnIds().emplace_back(plan.get_source_column);
		}
		ColumnVisibilityExposeGetColumn(get, plan.get_column_idx);
		return;
	}
	case ColumnVisibilityAction::APPEND_PROJECTION:
		D_ASSERT(plan.child && plan.child_idx == 0 && op->type == LogicalOperatorType::LOGICAL_PROJECTION);
		ApplyColumnVisibilityPlan(op->children[0], *plan.child);
		op->Cast<LogicalProjection>().expressions.push_back(
		    make_uniq<BoundColumnRefExpression>(plan.type, plan.child->visible));
		return;
	case ColumnVisibilityAction::PROPAGATE_CHILD:
		D_ASSERT(plan.child && plan.child_idx < op->children.size());
		ApplyColumnVisibilityPlan(op->children[plan.child_idx], *plan.child);
		if (!ColumnVisibilityEnsureChildBinding(*op, plan.child_idx, plan.child->visible)) {
			throw InternalException("Column visibility plan became invalid while updating logical operator %s",
			                        LogicalOperatorToString(op->type));
		}
		return;
	}
}

} // namespace

bool LogicalColumnFlow::FindVisibleBindingForSource(LogicalOperator &op, const ColumnBinding &source,
	                                                ColumnBinding &visible) {
	op.ResolveOperatorTypes();
	for (auto &binding : op.GetColumnBindings()) {
		if (binding == source) {
			visible = binding;
			return true;
		}
		auto resolved = ResolveBinding(binding, op);
		if (resolved && ExpressionCopiesBinding(op, *resolved, source)) {
			visible = binding;
			return true;
		}
	}
	return false;
}

bool LogicalColumnFlow::FindHiddenBindingBarrier(LogicalOperator &op, const ColumnBinding &source,
	                                             string &barrier) {
	op.ResolveOperatorTypes();
	for (idx_t child_idx = 0; child_idx < op.children.size(); child_idx++) {
		if (!ColumnVisibilitySubtreeReferencesBinding(*op.children[child_idx], source)) {
			continue;
		}
		if (FindHiddenBindingBarrier(*op.children[child_idx], source, barrier)) {
			return true;
		}
		if (OperatorIsHiddenBindingBarrier(op, child_idx)) {
			barrier = LogicalOperatorToString(op.type);
			return true;
		}
	}
	return false;
}

bool LogicalColumnFlow::MakeBindingVisible(unique_ptr<LogicalOperator> &op, const ColumnBinding &source,
	                                       ColumnBinding &visible) {
	ColumnVisibilityPlan plan;
	if (!PlanColumnVisibility(*op, source, plan)) {
		visible = ColumnBinding();
		return false;
	}
	ApplyColumnVisibilityPlan(op, plan);
	visible = plan.visible;
	return true;
}

} // namespace duckdb
