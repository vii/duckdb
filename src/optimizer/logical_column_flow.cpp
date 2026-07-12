//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/logical_column_flow.cpp
//
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/logical_column_flow.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/optimizer/logical_column_flow_policy.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_join.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"

namespace duckdb {

namespace {

bool ColumnFlowJoinOutputsChildBindings(LogicalOperator &op, idx_t child_idx) {
	auto &join = op.Cast<LogicalJoin>();
	if (child_idx == 0) {
		return join.join_type != JoinType::RIGHT_SEMI && join.join_type != JoinType::RIGHT_ANTI;
	}
	if (child_idx == 1) {
		return join.join_type != JoinType::SEMI && join.join_type != JoinType::ANTI && join.join_type != JoinType::MARK;
	}
	return false;
}

bool ColumnFlowExpressionReferencesBinding(const Expression &expr, const ColumnBinding &binding) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		return expr.Cast<BoundColumnRefExpression>().Binding() == binding;
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(const_cast<Expression &>(expr), [&](Expression &child) {
		if (ColumnFlowExpressionReferencesBinding(child, binding)) {
			found = true;
		}
	});
	return found;
}

void ColumnFlowCollectExpressionBindings(const Expression &expr, vector<ColumnBinding> &result) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		auto binding = expr.Cast<BoundColumnRefExpression>().Binding();
		for (auto &existing : result) {
			if (existing == binding) {
				return;
			}
		}
		result.push_back(binding);
		return;
	}
	ExpressionIterator::EnumerateChildren(const_cast<Expression &>(expr),
	                                      [&](Expression &child) { ColumnFlowCollectExpressionBindings(child, result); });
}

bool ColumnFlowOperatorReferencesBinding(LogicalOperator &op, const ColumnBinding &binding) {
	op.ResolveOperatorTypes();
	for (auto &op_binding : op.GetColumnBindings()) {
		if (op_binding == binding) {
			return true;
		}
	}
	bool found = false;
	LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr) {
		if (ColumnFlowExpressionReferencesBinding(**expr, binding)) {
			found = true;
		}
	});
	return found;
}

bool ColumnFlowSubtreeReferencesBinding(LogicalOperator &op, const ColumnBinding &binding) {
	if (ColumnFlowOperatorReferencesBinding(op, binding)) {
		return true;
	}
	for (auto &child : op.children) {
		if (ColumnFlowSubtreeReferencesBinding(*child, binding)) {
			return true;
		}
	}
	return false;
}

bool ColumnFlowSubtreeContainsOperator(LogicalOperator &op, bool (*predicate)(LogicalOperatorType)) {
	if (predicate(op.type)) {
		return true;
	}
	for (auto &child : op.children) {
		if (ColumnFlowSubtreeContainsOperator(*child, predicate)) {
			return true;
		}
	}
	return false;
}

} // namespace

bool LogicalColumnFlow::OperatorHasOutputType(LogicalOperator &op, LogicalTypeId type_id) {
	// Callers resolve types once at the plan root; re-resolving per node would
	// make a full-plan scan quadratic.
	for (auto &type : op.types) {
		if (type.id() == type_id) {
			return true;
		}
	}
	return false;
}

bool LogicalColumnFlow::OperatorOutputsChildBindings(LogicalOperator &op, idx_t child_idx) {
	auto policy = ColumnFlowGetOperatorPolicy(op.type);
	switch (policy.ChildBindingFlow()) {
	case ColumnFlowChildBindingFlow::FIRST_CHILD:
		return child_idx == 0;
	case ColumnFlowChildBindingFlow::ALL_CHILDREN:
		return child_idx < op.children.size();
	case ColumnFlowChildBindingFlow::PROJECTED_JOIN:
		return ColumnFlowJoinOutputsChildBindings(op, child_idx);
	case ColumnFlowChildBindingFlow::NONE:
		return false;
	}
	return false;
}

bool LogicalColumnFlow::OperatorCanPropagateHiddenBinding(LogicalOperator &op, idx_t child_idx) {
	// Operators that compare whole output rows are stricter than operators that
	// merely expose child bindings: adding a hidden column could change results.
	auto policy = ColumnFlowGetOperatorPolicy(op.type);
	return policy.HiddenBindingSafe() && OperatorOutputsChildBindings(op, child_idx);
}

bool LogicalColumnFlow::OperatorIsHiddenBindingBarrier(LogicalOperator &op, idx_t child_idx) {
	auto policy = ColumnFlowGetOperatorPolicy(op.type);
	if (op.type == LogicalOperatorType::LOGICAL_GET) {
		return false;
	}
	if (op.type == LogicalOperatorType::LOGICAL_UNION) {
		return !op.Cast<LogicalSetOperation>().setop_all;
	}
	// Projection and UNION ALL need an explicit output remap, but are safe for
	// the visibility layer to extend.
	if (policy.HiddenBindingSafe() && policy.ChildBindingFlow() == ColumnFlowChildBindingFlow::NONE) {
		return false;
	}
	return !OperatorCanPropagateHiddenBinding(op, child_idx);
}

bool LogicalColumnFlow::TryCanFanOutBinding(LogicalOperator &op, const ColumnBinding &binding, bool &can_fan_out) {
	if (!ColumnFlowSubtreeReferencesBinding(op, binding)) {
		return false;
	}
	can_fan_out = CanFanOutBinding(op, binding);
	return true;
}

bool LogicalColumnFlow::CanFanOutBinding(LogicalOperator &op, const ColumnBinding &binding) {
	if (!ColumnFlowSubtreeReferencesBinding(op, binding)) {
		return false;
	}

	auto policy = ColumnFlowGetOperatorPolicy(op.type);
	switch (policy.Fanout()) {
	case ColumnFlowFanoutPolicy::NONE:
		return false;
	case ColumnFlowFanoutPolicy::PASSTHROUGH_FIRST_CHILD: {
		if (op.children.size() != 1) {
			return true;
		}
		if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
			auto &projection = op.Cast<LogicalProjection>();
			if (binding.table_index == projection.table_index) {
				if (binding.column_index >= projection.expressions.size()) {
					return true;
				}
				vector<ColumnBinding> child_bindings;
				ColumnFlowCollectExpressionBindings(*projection.expressions[binding.column_index], child_bindings);
				for (auto &child_binding : child_bindings) {
					if (CanFanOutBinding(*op.children[0], child_binding)) {
						return true;
					}
				}
				return false;
			}
		}
		return CanFanOutBinding(*op.children[0], binding);
	}
	case ColumnFlowFanoutPolicy::JOIN: {
		auto &join = op.Cast<LogicalJoin>();
		bool found = false;
		for (idx_t child_idx = 0; child_idx < op.children.size(); child_idx++) {
			if (!ColumnFlowSubtreeReferencesBinding(*op.children[child_idx], binding)) {
				continue;
			}
			found = true;
			if (ColumnFlowJoinCanFanOutChild(op.type, join.join_type, child_idx) ||
			    CanFanOutBinding(*op.children[child_idx], binding)) {
				return true;
			}
		}
		return !found;
	}
	case ColumnFlowFanoutPolicy::POSITIONAL_JOIN:
		for (auto &child : op.children) {
			if (CanFanOutBinding(*child, binding)) {
				return true;
			}
		}
		return false;
	case ColumnFlowFanoutPolicy::ALWAYS:
	case ColumnFlowFanoutPolicy::SET_OPERATION:
		return true;
	case ColumnFlowFanoutPolicy::CONSERVATIVE:
		// Unknown operators are allowed to add protection, never to remove it.
		for (auto &child : op.children) {
			if (ColumnFlowSubtreeReferencesBinding(*child, binding)) {
				return true;
			}
		}
		return false;
	}
	return true;
}

bool LogicalColumnFlow::OperatorIsSetOperation(LogicalOperatorType type) {
	return ColumnFlowOperatorIsSetOperation(type);
}

bool LogicalColumnFlow::ContainsSetOperation(LogicalOperator &op) {
	return ColumnFlowSubtreeContainsOperator(op, LogicalColumnFlow::OperatorIsSetOperation);
}

bool LogicalColumnFlow::OperatorIsCorrelated(LogicalOperatorType type) {
	return ColumnFlowOperatorIsCorrelated(type);
}

bool LogicalColumnFlow::ContainsCorrelatedOperator(LogicalOperator &op) {
	return ColumnFlowSubtreeContainsOperator(op, LogicalColumnFlow::OperatorIsCorrelated);
}

string LogicalColumnFlow::HiddenBindingBarrierHint() {
	return "Operators that change row identity or compare whole rows (for example DISTINCT, ordinary aggregates, "
	       "PIVOT, materialized CTEs, UNION DISTINCT, EXCEPT, and INTERSECT) cannot receive hidden optimizer "
	       "columns without changing query semantics.";
}

string LogicalColumnFlow::FormatHiddenBindingBarrierError(const string &hidden_binding, const string &barrier) {
	return StringUtil::Format("%s reaches logical operator %s, which is not classified as safe for hidden binding "
	                          "propagation",
	                          hidden_binding, barrier);
}

string LogicalColumnFlow::FormatHiddenBindingExposeError(const string &hidden_bindings, LogicalOperatorType type,
	                                                       const string &action) {
	return StringUtil::Format("Could not expose %s through logical operator %s %s. This operator has not been "
	                          "classified as safe for hidden binding propagation.",
	                          hidden_bindings, LogicalOperatorToString(type), action);
}

string LogicalColumnFlow::FormatHiddenBindingPropagationError(const string &hidden_bindings,
	                                                            LogicalOperatorType type, const string &action) {
	return StringUtil::Format("Could not propagate %s through logical operator %s %s. This operator outputs child "
	                          "columns but is not classified as safe for hidden binding propagation.",
	                          hidden_bindings, LogicalOperatorToString(type), action);
}

} // namespace duckdb
