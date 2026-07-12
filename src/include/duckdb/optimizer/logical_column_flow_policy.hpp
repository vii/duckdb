//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/logical_column_flow_policy.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/enums/logical_operator_type.hpp"

namespace duckdb {

enum class ColumnFlowChildBindingFlow : uint8_t { NONE, FIRST_CHILD, ALL_CHILDREN, PROJECTED_JOIN };
enum class ColumnFlowFanoutPolicy : uint8_t {
	NONE,
	PASSTHROUGH_FIRST_CHILD,
	JOIN,
	POSITIONAL_JOIN,
	ALWAYS,
	SET_OPERATION,
	CONSERVATIVE
};

class ColumnFlowOperatorPolicy {
public:
	ColumnFlowOperatorPolicy() = default;
	ColumnFlowOperatorPolicy(ColumnFlowChildBindingFlow child_binding_flow,
	                         bool hidden_binding_safe = false,
	                         ColumnFlowFanoutPolicy fanout = ColumnFlowFanoutPolicy::CONSERVATIVE)
	    : child_binding_flow(child_binding_flow), fanout(fanout), hidden_binding_safe(hidden_binding_safe) {
	}

	ColumnFlowChildBindingFlow ChildBindingFlow() const {
		return child_binding_flow;
	}

	ColumnFlowFanoutPolicy Fanout() const {
		return fanout;
	}

	bool HiddenBindingSafe() const {
		return hidden_binding_safe;
	}

private:
	ColumnFlowChildBindingFlow child_binding_flow = ColumnFlowChildBindingFlow::NONE;
	ColumnFlowFanoutPolicy fanout = ColumnFlowFanoutPolicy::CONSERVATIVE;
	bool hidden_binding_safe = false;
};

ColumnFlowOperatorPolicy ColumnFlowGetOperatorPolicy(LogicalOperatorType type);
bool ColumnFlowJoinCanFanOutChild(LogicalOperatorType op_type, JoinType join_type, idx_t child_idx);
bool ColumnFlowOperatorIsSetOperation(LogicalOperatorType type);
bool ColumnFlowOperatorIsCorrelated(LogicalOperatorType type);

} // namespace duckdb
