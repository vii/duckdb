//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/logical_column_flow.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/enums/logical_operator_type.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/planner/column_binding.hpp"

namespace duckdb {

class LogicalOperator;
class Expression;
class ClientContext;

//! A binding plus the stable metadata needed when set-operation copies have
//! replaced its original table index.
class LogicalColumnFlowBinding {
public:
	LogicalColumnFlowBinding(ColumnBinding binding, string name, LogicalType type)
	    : binding(binding), name(std::move(name)), type(std::move(type)) {
	}

	const ColumnBinding &Binding() const {
		return binding;
	}
	const string &Name() const {
		return name;
	}
	const LogicalType &Type() const {
		return type;
	}
	bool Matches(const ColumnBinding &other) const {
		return binding == other;
	}
	void FillMissingName(string candidate) {
		if (name.empty() && !candidate.empty()) {
			name = std::move(candidate);
		}
	}
	void MergeNameFrom(const LogicalColumnFlowBinding &other) {
		FillMissingName(other.name);
	}

private:
	ColumnBinding binding;
	string name;
	LogicalType type;
};

//! Conservative behavioral queries about how columns flow through a logical
//! plan. Every query fails closed for operators that have not been explicitly
//! classified by the internal column-flow policy.
class LogicalColumnFlow {
public:
	using BindingMap = unordered_map<TableIndex, unordered_map<ProjectionIndex, ColumnBinding>>;

	static bool OperatorHasOutputType(LogicalOperator &op, LogicalTypeId type_id);
	static bool OperatorOutputsChildBindings(LogicalOperator &op, idx_t child_idx);
	static bool OperatorCanPropagateHiddenBinding(LogicalOperator &op, idx_t child_idx);
	static bool OperatorIsHiddenBindingBarrier(LogicalOperator &op, idx_t child_idx);

	//! Determines whether the path carrying `binding` can duplicate rows. A
	//! false return from TryCanFanOutBinding means the binding was not found;
	//! this is distinct from proving that the path is row preserving.
	static bool TryCanFanOutBinding(LogicalOperator &op, const ColumnBinding &binding, bool &can_fan_out);
	static bool CanFanOutBinding(LogicalOperator &op, const ColumnBinding &binding);

	static bool OperatorIsSetOperation(LogicalOperatorType type);
	static bool ContainsSetOperation(LogicalOperator &op);
	static bool OperatorIsCorrelated(LogicalOperatorType type);
	static bool ContainsCorrelatedOperator(LogicalOperator &op);

	//! Try to prove that no two output rows have equal values for every binding,
	//! with NULLs treated as equal. GROUP BY requires this key semantics. False
	//! means unproven.
	static bool CanProveStrictKey(ClientContext &context, LogicalOperator &op, const vector<ColumnBinding> &bindings);
	//! Try to prove the weaker key used by ordinary equality joins, where NULL
	//! never matches NULL. False means unproven.
	static bool CanProveEqualityKey(ClientContext &context, LogicalOperator &op, const vector<ColumnBinding> &bindings);
	//! Try to prove that each row from `child_idx` can occur at most once in a
	//! join's output. False means unproven, including non-join operators and
	//! children whose bindings are not emitted by the join.
	static bool CanProveJoinDoesNotFanOutChild(ClientContext &context, LogicalOperator &op, idx_t child_idx);

	//! Inspect and remap bound expressions after a rewrite changes the visible
	//! binding space.
	static bool ExpressionIsColumnRefTo(const Expression &expr, const ColumnBinding &binding);
	static void CollectExpressionBindings(const Expression &expr, vector<ColumnBinding> &result);
	static void CollectExpressionBindingInfos(const Expression &expr, vector<LogicalColumnFlowBinding> &result);
	static void AppendUniqueBindings(vector<ColumnBinding> &target, const vector<ColumnBinding> &source);
	static const LogicalColumnFlowBinding *FindBindingInfo(const vector<LogicalColumnFlowBinding> &infos,
	                                                       const ColumnBinding &binding);
	static void RemapExpressionBindings(Expression &expr, const BindingMap &binding_map);
	static unique_ptr<Expression> CopyWithRemappedBindings(const Expression &expr, const BindingMap &binding_map);
	static ColumnBinding RemapBinding(const ColumnBinding &binding, const BindingMap &binding_map);
	static void RemapCollectedBindings(vector<ColumnBinding> &bindings, const BindingMap &binding_map);
	static void RemapOperatorExpressionsAbove(LogicalOperator &op, LogicalOperator &stop,
	                                          const BindingMap &binding_map);
	static bool GetOutputBindingType(LogicalOperator &op, const ColumnBinding &binding, LogicalType &type);

	//! Resolve a binding to the expression that defines it, or follow direct-copy
	//! projections to its stable definition boundary.
	static unique_ptr<Expression> ResolveBinding(ColumnBinding binding, LogicalOperator &op);
	static void ResolveExpressionBindings(unique_ptr<Expression> &expr, LogicalOperator &op);
	static bool TraceBindingLineage(LogicalOperator &op, const ColumnBinding &binding, ColumnBinding &source);
	static bool ExpressionCopiesBinding(LogicalOperator &op, const Expression &expr, const ColumnBinding &source,
	                                    idx_t depth = 0);

	//! Plan and then expose a hidden binding. Recoverable failure never mutates
	//! the input plan; all required path and projection-map checks happen first.
	static bool FindVisibleBindingForSource(LogicalOperator &op, const ColumnBinding &source, ColumnBinding &visible);
	static bool FindHiddenBindingBarrier(LogicalOperator &op, const ColumnBinding &source, string &barrier);
	static bool MakeBindingVisible(unique_ptr<LogicalOperator> &op, const ColumnBinding &source,
	                               ColumnBinding &visible);
	//! Expose a binding set as one transaction. A recoverable failure rolls back
	//! every projection-map, projection-expression, and scan-column append.
	//! The visible result preserves source order, including duplicates.
	static bool MakeBindingsVisible(unique_ptr<LogicalOperator> &op, const vector<ColumnBinding> &sources,
	                                vector<ColumnBinding> &visible);

	static string HiddenBindingBarrierHint();
	static string FormatHiddenBindingBarrierError(const string &hidden_binding, const string &barrier);
	static string FormatHiddenBindingExposeError(const string &hidden_bindings, LogicalOperatorType type,
	                                             const string &action);
	static string FormatHiddenBindingPropagationError(const string &hidden_bindings, LogicalOperatorType type,
	                                                  const string &action);
};

} // namespace duckdb
