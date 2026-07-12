//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/logical_column_flow_policy.cpp
//
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/logical_column_flow_policy.hpp"

namespace duckdb {

namespace {

ColumnFlowOperatorPolicy ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow child_binding_flow,
                                                      bool hidden_binding_safe = false,
                                                      ColumnFlowFanoutPolicy fanout =
                                                          ColumnFlowFanoutPolicy::CONSERVATIVE) {
	return ColumnFlowOperatorPolicy(child_binding_flow, hidden_binding_safe, fanout);
}

} // namespace

ColumnFlowOperatorPolicy ColumnFlowGetOperatorPolicy(LogicalOperatorType type) {
	// Fail closed: new logical operators must be classified here before measures
	// or hidden optimizer columns are allowed to flow through them.
	switch (type) {
	case LogicalOperatorType::LOGICAL_PROJECTION:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::NONE, true,
		                                    ColumnFlowFanoutPolicy::PASSTHROUGH_FIRST_CHILD);
	case LogicalOperatorType::LOGICAL_FILTER:
	case LogicalOperatorType::LOGICAL_WINDOW:
	case LogicalOperatorType::LOGICAL_LIMIT:
	case LogicalOperatorType::LOGICAL_ORDER_BY:
	case LogicalOperatorType::LOGICAL_TOP_N:
	case LogicalOperatorType::LOGICAL_SAMPLE:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::FIRST_CHILD, true,
		                                    ColumnFlowFanoutPolicy::PASSTHROUGH_FIRST_CHILD);
	case LogicalOperatorType::LOGICAL_UNNEST:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::FIRST_CHILD, true,
		                                    ColumnFlowFanoutPolicy::ALWAYS);
	case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::NONE, false,
		                                    ColumnFlowFanoutPolicy::PASSTHROUGH_FIRST_CHILD);
	case LogicalOperatorType::LOGICAL_GET:
	case LogicalOperatorType::LOGICAL_CHUNK_GET:
	case LogicalOperatorType::LOGICAL_EXPRESSION_GET:
	case LogicalOperatorType::LOGICAL_DUMMY_SCAN:
	case LogicalOperatorType::LOGICAL_EMPTY_RESULT:
	case LogicalOperatorType::LOGICAL_CTE_REF:
	case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::NONE, false, ColumnFlowFanoutPolicy::NONE);
	case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::NONE, false, ColumnFlowFanoutPolicy::ALWAYS);
	case LogicalOperatorType::LOGICAL_JOIN:
	case LogicalOperatorType::LOGICAL_DELIM_JOIN:
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
	case LogicalOperatorType::LOGICAL_ANY_JOIN:
	case LogicalOperatorType::LOGICAL_ASOF_JOIN:
	case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::PROJECTED_JOIN, true,
		                                    ColumnFlowFanoutPolicy::JOIN);
	case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::ALL_CHILDREN, true,
		                                    ColumnFlowFanoutPolicy::ALWAYS);
	case LogicalOperatorType::LOGICAL_POSITIONAL_JOIN:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::ALL_CHILDREN, true,
		                                    ColumnFlowFanoutPolicy::POSITIONAL_JOIN);
	case LogicalOperatorType::LOGICAL_UNION:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::NONE, true,
		                                    ColumnFlowFanoutPolicy::SET_OPERATION);
	case LogicalOperatorType::LOGICAL_DISTINCT:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::FIRST_CHILD, false,
		                                    ColumnFlowFanoutPolicy::PASSTHROUGH_FIRST_CHILD);
	case LogicalOperatorType::LOGICAL_EXCEPT:
	case LogicalOperatorType::LOGICAL_INTERSECT:
		return ColumnFlowMakeOperatorPolicy(ColumnFlowChildBindingFlow::NONE, false,
		                                    ColumnFlowFanoutPolicy::SET_OPERATION);
	case LogicalOperatorType::LOGICAL_INVALID:
	case LogicalOperatorType::LOGICAL_COPY_TO_FILE:
	case LogicalOperatorType::LOGICAL_PIVOT:
	case LogicalOperatorType::LOGICAL_COPY_DATABASE:
	case LogicalOperatorType::LOGICAL_DELIM_GET:
	case LogicalOperatorType::LOGICAL_INSERT:
	case LogicalOperatorType::LOGICAL_DELETE:
	case LogicalOperatorType::LOGICAL_UPDATE:
	case LogicalOperatorType::LOGICAL_MERGE_INTO:
	case LogicalOperatorType::LOGICAL_ALTER:
	case LogicalOperatorType::LOGICAL_CREATE_TABLE:
	case LogicalOperatorType::LOGICAL_CREATE_INDEX:
	case LogicalOperatorType::LOGICAL_CREATE_SEQUENCE:
	case LogicalOperatorType::LOGICAL_CREATE_VIEW:
	case LogicalOperatorType::LOGICAL_CREATE_SCHEMA:
	case LogicalOperatorType::LOGICAL_CREATE_MACRO:
	case LogicalOperatorType::LOGICAL_DROP:
	case LogicalOperatorType::LOGICAL_PRAGMA:
	case LogicalOperatorType::LOGICAL_TRANSACTION:
	case LogicalOperatorType::LOGICAL_CREATE_TYPE:
	case LogicalOperatorType::LOGICAL_ATTACH:
	case LogicalOperatorType::LOGICAL_DETACH:
	case LogicalOperatorType::LOGICAL_EXPLAIN:
	case LogicalOperatorType::LOGICAL_PREPARE:
	case LogicalOperatorType::LOGICAL_EXECUTE:
	case LogicalOperatorType::LOGICAL_EXPORT:
	case LogicalOperatorType::LOGICAL_VACUUM:
	case LogicalOperatorType::LOGICAL_SET:
	case LogicalOperatorType::LOGICAL_LOAD:
	case LogicalOperatorType::LOGICAL_RESET:
	case LogicalOperatorType::LOGICAL_UPDATE_EXTENSIONS:
	case LogicalOperatorType::LOGICAL_CREATE_SECRET:
	case LogicalOperatorType::LOGICAL_TRIGGER:
	case LogicalOperatorType::LOGICAL_CREATE_TRIGGER:
	case LogicalOperatorType::LOGICAL_CONNECT:
	case LogicalOperatorType::LOGICAL_DISCONNECT:
	case LogicalOperatorType::LOGICAL_EXTENSION_OPERATOR:
		return ColumnFlowOperatorPolicy();
	}
	return ColumnFlowOperatorPolicy();
}

bool ColumnFlowJoinCanFanOutChild(LogicalOperatorType op_type, JoinType join_type, idx_t child_idx) {
	if (op_type == LogicalOperatorType::LOGICAL_ASOF_JOIN) {
		return child_idx != 0;
	}
	if (child_idx == 0) {
		return join_type != JoinType::SEMI && join_type != JoinType::ANTI && join_type != JoinType::MARK &&
		       join_type != JoinType::SINGLE;
	}
	if (child_idx == 1) {
		return join_type != JoinType::RIGHT_SEMI && join_type != JoinType::RIGHT_ANTI;
	}
	return true;
}

bool ColumnFlowOperatorIsSetOperation(LogicalOperatorType type) {
	switch (type) {
	case LogicalOperatorType::LOGICAL_UNION:
	case LogicalOperatorType::LOGICAL_EXCEPT:
	case LogicalOperatorType::LOGICAL_INTERSECT:
		return true;
	default:
		return false;
	}
}

bool ColumnFlowOperatorIsCorrelated(LogicalOperatorType type) {
	switch (type) {
	case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
	case LogicalOperatorType::LOGICAL_DELIM_JOIN:
	case LogicalOperatorType::LOGICAL_DELIM_GET:
		return true;
	default:
		return false;
	}
}

} // namespace duckdb
