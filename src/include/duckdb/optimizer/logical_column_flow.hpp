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
#include "duckdb/planner/column_binding.hpp"

namespace duckdb {

class LogicalOperator;

//! Conservative behavioral queries about how columns flow through a logical
//! plan. Every query fails closed for operators that have not been explicitly
//! classified by the internal column-flow policy.
class LogicalColumnFlow {
public:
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

	static string HiddenBindingBarrierHint();
	static string FormatHiddenBindingBarrierError(const string &hidden_binding, const string &barrier);
	static string FormatHiddenBindingExposeError(const string &hidden_bindings, LogicalOperatorType type,
	                                             const string &action);
	static string FormatHiddenBindingPropagationError(const string &hidden_bindings, LogicalOperatorType type,
	                                                  const string &action);
};

} // namespace duckdb
