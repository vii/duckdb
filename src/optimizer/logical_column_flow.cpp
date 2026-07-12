//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/logical_column_flow.cpp
//
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/logical_column_flow.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/optimizer/logical_column_flow_policy.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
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

bool ColumnFlowAppendUniqueBinding(vector<ColumnBinding> &bindings, const ColumnBinding &binding) {
	for (auto &existing : bindings) {
		if (existing == binding) {
			return false;
		}
	}
	bindings.push_back(binding);
	return true;
}

bool ColumnFlowFindBindingIndex(LogicalOperator &op, const ColumnBinding &binding, idx_t &index) {
	auto bindings = op.GetColumnBindings();
	for (idx_t i = 0; i < bindings.size(); i++) {
		if (bindings[i] == binding) {
			index = i;
			return true;
		}
	}
	return false;
}

bool ColumnFlowCanInlineResolvedExpression(const Expression &expr) {
	switch (expr.GetExpressionClass()) {
	case ExpressionClass::BETWEEN:
	case ExpressionClass::BOUND_CASE:
	case ExpressionClass::BOUND_CAST:
	case ExpressionClass::BOUND_COLUMN_REF:
	case ExpressionClass::COMPARISON:
	case ExpressionClass::BOUND_CONJUNCTION:
	case ExpressionClass::BOUND_CONSTANT:
	case ExpressionClass::BOUND_FUNCTION:
	case ExpressionClass::BOUND_OPERATOR:
	case ExpressionClass::BOUND_PARAMETER:
		break;
	default:
		// Plan-owned aggregates, subqueries, windows, and unnests cannot be
		// copied into an arbitrary evaluator expression.
		return false;
	}
	if (expr.IsVolatile()) {
		// Re-evaluating a volatile projection would not reproduce its value.
		return false;
	}
	bool result = true;
	ExpressionIterator::EnumerateChildren(const_cast<Expression &>(expr), [&](Expression &child) {
		if (!ColumnFlowCanInlineResolvedExpression(child)) {
			result = false;
		}
	});
	return result;
}

bool ColumnFlowCanInlineProjectionExpression(LogicalOperator &child, const Expression &expr) {
	if (!ColumnFlowCanInlineResolvedExpression(expr)) {
		return false;
	}
	vector<ColumnBinding> referenced_bindings;
	LogicalColumnFlow::CollectExpressionBindings(expr, referenced_bindings);
	for (auto &binding : referenced_bindings) {
		idx_t child_binding_idx;
		if (!ColumnFlowFindBindingIndex(child, binding, child_binding_idx)) {
			return false;
		}
	}
	return true;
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

bool LogicalColumnFlow::ExpressionIsColumnRefTo(const Expression &expr, const ColumnBinding &binding) {
	return expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
	       expr.Cast<BoundColumnRefExpression>().Binding() == binding;
}

void LogicalColumnFlow::CollectExpressionBindings(const Expression &expr, vector<ColumnBinding> &result) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		ColumnFlowAppendUniqueBinding(result, expr.Cast<BoundColumnRefExpression>().Binding());
		return;
	}
	ExpressionIterator::EnumerateChildren(const_cast<Expression &>(expr),
	                                      [&](Expression &child) { CollectExpressionBindings(child, result); });
}

void LogicalColumnFlow::CollectExpressionBindingInfos(const Expression &expr,
	                                                   vector<LogicalColumnFlowBinding> &result) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		auto &col_ref = expr.Cast<BoundColumnRefExpression>();
		auto name = col_ref.GetName().GetIdentifierName();
		for (auto &existing : result) {
			if (existing.Matches(col_ref.Binding())) {
				existing.FillMissingName(std::move(name));
				return;
			}
		}
		result.emplace_back(col_ref.Binding(), std::move(name), col_ref.GetReturnType());
		return;
	}
	ExpressionIterator::EnumerateChildren(const_cast<Expression &>(expr),
	                                      [&](Expression &child) { CollectExpressionBindingInfos(child, result); });
}

void LogicalColumnFlow::AppendUniqueBindings(vector<ColumnBinding> &target, const vector<ColumnBinding> &source) {
	for (auto &binding : source) {
		ColumnFlowAppendUniqueBinding(target, binding);
	}
}

const LogicalColumnFlowBinding *LogicalColumnFlow::FindBindingInfo(const vector<LogicalColumnFlowBinding> &infos,
	                                                               const ColumnBinding &binding) {
	for (auto &info : infos) {
		if (info.Matches(binding)) {
			return &info;
		}
	}
	return nullptr;
}

void LogicalColumnFlow::RemapExpressionBindings(Expression &expr, const BindingMap &binding_map) {
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		auto &col_ref = expr.Cast<BoundColumnRefExpression>();
		col_ref.BindingMutable() = RemapBinding(col_ref.Binding(), binding_map);
	}
	ExpressionIterator::EnumerateChildren(expr,
	                                      [&](Expression &child) { RemapExpressionBindings(child, binding_map); });
}

unique_ptr<Expression> LogicalColumnFlow::CopyWithRemappedBindings(const Expression &expr,
	                                                               const BindingMap &binding_map) {
	auto copy = expr.Copy();
	RemapExpressionBindings(*copy, binding_map);
	return copy;
}

ColumnBinding LogicalColumnFlow::RemapBinding(const ColumnBinding &binding, const BindingMap &binding_map) {
	auto table_it = binding_map.find(binding.table_index);
	if (table_it == binding_map.end()) {
		return binding;
	}
	auto column_it = table_it->second.find(binding.column_index);
	return column_it == table_it->second.end() ? binding : column_it->second;
}

void LogicalColumnFlow::RemapCollectedBindings(vector<ColumnBinding> &bindings, const BindingMap &binding_map) {
	vector<ColumnBinding> remapped;
	for (auto &binding : bindings) {
		ColumnFlowAppendUniqueBinding(remapped, RemapBinding(binding, binding_map));
	}
	bindings = std::move(remapped);
}

void LogicalColumnFlow::RemapOperatorExpressionsAbove(LogicalOperator &op, LogicalOperator &stop,
	                                                   const BindingMap &binding_map) {
	if (&op == &stop) {
		return;
	}
	LogicalOperatorVisitor::EnumerateExpressions(
	    op, [&](unique_ptr<Expression> *expr) { RemapExpressionBindings(**expr, binding_map); });
	for (auto &child : op.children) {
		RemapOperatorExpressionsAbove(*child, stop, binding_map);
	}
}

bool LogicalColumnFlow::GetOutputBindingType(LogicalOperator &op, const ColumnBinding &binding, LogicalType &type) {
	try {
		op.ResolveOperatorTypes();
	} catch (InternalException &ex) {
		throw InternalException("LogicalColumnFlow could not resolve output binding types for logical operator %s "
		                        "while looking up binding %s: %s",
		                        LogicalOperatorToString(op.type), binding.ToString(), ex.what());
	}
	auto bindings = op.GetColumnBindings();
	if (bindings.size() != op.types.size()) {
		throw InternalException("LogicalColumnFlow expected logical operator %s to expose the same number of output "
		                        "bindings and types, but found %llu binding(s) and %llu type(s)",
		                        LogicalOperatorToString(op.type), static_cast<unsigned long long>(bindings.size()),
		                        static_cast<unsigned long long>(op.types.size()));
	}
	for (idx_t i = 0; i < bindings.size(); i++) {
		if (bindings[i] == binding) {
			type = op.types[i];
			return true;
		}
	}
	return false;
}

unique_ptr<Expression> LogicalColumnFlow::ResolveBinding(ColumnBinding binding, LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
		auto &projection = op.Cast<LogicalProjection>();
		if (binding.table_index == projection.table_index && binding.column_index < projection.expressions.size()) {
			auto &expr = *projection.expressions[binding.column_index];
			if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF && !op.children.empty()) {
				return ResolveBinding(expr.Cast<BoundColumnRefExpression>().Binding(), *op.children[0]);
			}
			if (op.children.empty() || !ColumnFlowCanInlineProjectionExpression(*op.children[0], expr)) {
				return make_uniq<BoundColumnRefExpression>(expr.GetName(), expr.GetReturnType(), binding);
			}
			return expr.Copy();
		}
	}

	if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		auto &aggregate = op.Cast<LogicalAggregate>();
		if (binding.table_index == aggregate.group_index && binding.column_index < aggregate.groups.size()) {
			auto &expr = *aggregate.groups[binding.column_index];
			if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF && !op.children.empty()) {
				return ResolveBinding(expr.Cast<BoundColumnRefExpression>().Binding(), *op.children[0]);
			}
			return expr.Copy();
		}
		if (binding.table_index == aggregate.aggregate_index && binding.column_index < aggregate.expressions.size()) {
			return aggregate.expressions[binding.column_index]->Copy();
		}
	}

	if (op.type == LogicalOperatorType::LOGICAL_GET) {
		auto &get = op.Cast<LogicalGet>();
		if (binding.table_index == get.table_index && binding.column_index < get.GetColumnIds().size()) {
			auto &column_id = get.GetColumnIds()[binding.column_index];
			return make_uniq<BoundColumnRefExpression>(get.GetColumnType(column_id), binding);
		}
	}

	if (op.type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE || op.type == LogicalOperatorType::LOGICAL_CTE_REF) {
		op.ResolveOperatorTypes();
		auto bindings = op.GetColumnBindings();
		for (idx_t i = 0; i < bindings.size(); i++) {
			if (bindings[i] == binding) {
				return make_uniq<BoundColumnRefExpression>(op.types[i], binding);
			}
		}
	}

	for (idx_t child_idx = 0; child_idx < op.children.size(); child_idx++) {
		if (!OperatorOutputsChildBindings(op, child_idx)) {
			continue;
		}
		auto result = ResolveBinding(binding, *op.children[child_idx]);
		if (result) {
			return result;
		}
	}
	return nullptr;
}

void LogicalColumnFlow::ResolveExpressionBindings(unique_ptr<Expression> &expr, LogicalOperator &op) {
	if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		auto &col_ref = expr->Cast<BoundColumnRefExpression>();
		auto resolved = ResolveBinding(col_ref.Binding(), op);
		if (!resolved || (resolved->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
		                  resolved->Cast<BoundColumnRefExpression>().Binding() == col_ref.Binding())) {
			return;
		}
		expr = std::move(resolved);
		ResolveExpressionBindings(expr, op);
		return;
	}
	ExpressionIterator::EnumerateChildren(*expr,
	                                      [&](unique_ptr<Expression> &child) { ResolveExpressionBindings(child, op); });
}

bool LogicalColumnFlow::TraceBindingLineage(LogicalOperator &op, const ColumnBinding &binding,
	                                         ColumnBinding &source) {
	if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
		auto &projection = op.Cast<LogicalProjection>();
		if (binding.table_index == projection.table_index) {
			if (binding.column_index >= projection.expressions.size() || op.children.size() != 1) {
				return false;
			}
			auto &expression = *projection.expressions[binding.column_index];
			if (expression.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
				source = binding;
				return true;
			}
			return TraceBindingLineage(*op.children[0], expression.Cast<BoundColumnRefExpression>().Binding(), source);
		}
	}

	idx_t matching_child = DConstants::INVALID_INDEX;
	idx_t matches = 0;
	for (idx_t child_idx = 0; child_idx < op.children.size(); child_idx++) {
		if (!OperatorOutputsChildBindings(op, child_idx) ||
		    !ColumnFlowSubtreeReferencesBinding(*op.children[child_idx], binding)) {
			continue;
		}
		matching_child = child_idx;
		matches++;
	}
	if (matches == 1) {
		return TraceBindingLineage(*op.children[matching_child], binding, source);
	}
	if (matches > 1) {
		return false;
	}

	op.ResolveOperatorTypes();
	for (auto &output : op.GetColumnBindings()) {
		if (output == binding) {
			source = binding;
			return true;
		}
	}
	return false;
}

bool LogicalColumnFlow::ExpressionCopiesBinding(LogicalOperator &op, const Expression &expr,
	                                             const ColumnBinding &source, idx_t depth) {
	if (depth > 16) {
		return false;
	}
	if (ExpressionIsColumnRefTo(expr, source)) {
		return true;
	}
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		auto &col_ref = expr.Cast<BoundColumnRefExpression>();
		auto resolved = ResolveBinding(col_ref.Binding(), op);
		if (!resolved || (resolved->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
		                  resolved->Cast<BoundColumnRefExpression>().Binding() == col_ref.Binding())) {
			return false;
		}
		return ExpressionCopiesBinding(op, *resolved, source, depth + 1);
	}
	return false;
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
