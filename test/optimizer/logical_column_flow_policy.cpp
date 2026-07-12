#include "catch.hpp"

#include "duckdb/optimizer/logical_column_flow_policy.hpp"

namespace duckdb {

TEST_CASE("Logical column flow policy is explicit and fail closed", "[optimizer][column_flow]") {
	auto projection = ColumnFlowGetOperatorPolicy(LogicalOperatorType::LOGICAL_PROJECTION);
	REQUIRE(projection.ChildBindingFlow() == ColumnFlowChildBindingFlow::NONE);
	REQUIRE(projection.HiddenBindingSafe());
	REQUIRE(projection.Fanout() == ColumnFlowFanoutPolicy::PASSTHROUGH_FIRST_CHILD);

	auto filter = ColumnFlowGetOperatorPolicy(LogicalOperatorType::LOGICAL_FILTER);
	REQUIRE(filter.ChildBindingFlow() == ColumnFlowChildBindingFlow::FIRST_CHILD);
	REQUIRE(filter.HiddenBindingSafe());

	auto unnest = ColumnFlowGetOperatorPolicy(LogicalOperatorType::LOGICAL_UNNEST);
	REQUIRE(unnest.Fanout() == ColumnFlowFanoutPolicy::ALWAYS);

	auto union_policy = ColumnFlowGetOperatorPolicy(LogicalOperatorType::LOGICAL_UNION);
	REQUIRE(union_policy.Fanout() == ColumnFlowFanoutPolicy::SET_OPERATION);

	// Unknown extension operators inherit no capability accidentally.
	auto extension = ColumnFlowGetOperatorPolicy(LogicalOperatorType::LOGICAL_EXTENSION_OPERATOR);
	REQUIRE(extension.ChildBindingFlow() == ColumnFlowChildBindingFlow::NONE);
	REQUIRE(!extension.HiddenBindingSafe());
	REQUIRE(extension.Fanout() == ColumnFlowFanoutPolicy::CONSERVATIVE);

	// Values introduced by an extension or newer DuckDB version also fail closed.
	auto unknown = ColumnFlowGetOperatorPolicy(static_cast<LogicalOperatorType>(255));
	REQUIRE(unknown.ChildBindingFlow() == ColumnFlowChildBindingFlow::NONE);
	REQUIRE(!unknown.HiddenBindingSafe());
	REQUIRE(unknown.Fanout() == ColumnFlowFanoutPolicy::CONSERVATIVE);
}

TEST_CASE("Logical column flow policy models join-side multiplicity", "[optimizer][column_flow]") {
	REQUIRE(!ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::SEMI, 0));
	REQUIRE(ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::SEMI, 1));
	REQUIRE(!ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::ANTI, 0));
	REQUIRE(!ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::MARK, 0));
	REQUIRE(!ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::RIGHT_SEMI, 1));
	REQUIRE(ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::RIGHT_SEMI, 0));
	REQUIRE(!ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::RIGHT_ANTI, 1));
	REQUIRE(!ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::SINGLE, 0));
	REQUIRE(ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::INNER, 0));
	REQUIRE(ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::INNER, 1));

	// ASOF consumes at most one right row per left row.
	REQUIRE(!ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_ASOF_JOIN, JoinType::LEFT, 0));
	REQUIRE(ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_ASOF_JOIN, JoinType::LEFT, 1));
	REQUIRE(ColumnFlowJoinCanFanOutChild(LogicalOperatorType::LOGICAL_COMPARISON_JOIN, JoinType::INNER, 2));

	REQUIRE(ColumnFlowOperatorIsSetOperation(LogicalOperatorType::LOGICAL_UNION));
	REQUIRE(!ColumnFlowOperatorIsSetOperation(LogicalOperatorType::LOGICAL_FILTER));
	REQUIRE(ColumnFlowOperatorIsCorrelated(LogicalOperatorType::LOGICAL_DEPENDENT_JOIN));
	REQUIRE(!ColumnFlowOperatorIsCorrelated(LogicalOperatorType::LOGICAL_COMPARISON_JOIN));
}

} // namespace duckdb
