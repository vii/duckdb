#include "catch.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"

namespace duckdb {

namespace {

unique_ptr<LogicalOperator> MakeColumnSource(TableIndex output_index, int32_t value) {
	vector<unique_ptr<Expression>> expressions;
	expressions.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(value)));
	auto projection = make_uniq<LogicalProjection>(output_index, std::move(expressions));
	projection->children.push_back(make_uniq<LogicalDummyScan>(TableIndex(output_index.index + 1000)));
	return std::move(projection);
}

ColumnBinding SourceBinding(TableIndex table_index) {
	return ColumnBinding(table_index, ProjectionIndex(0));
}

} // namespace

TEST_CASE("Logical column flow exposes child bindings conservatively", "[optimizer][column_flow]") {
	auto source_index = TableIndex(10);
	auto filter = make_uniq<LogicalFilter>();
	filter->children.push_back(MakeColumnSource(source_index, 42));

	REQUIRE(LogicalColumnFlow::OperatorOutputsChildBindings(*filter, 0));
	REQUIRE(!LogicalColumnFlow::OperatorOutputsChildBindings(*filter, 1));
	REQUIRE(LogicalColumnFlow::OperatorCanPropagateHiddenBinding(*filter, 0));
	REQUIRE(!LogicalColumnFlow::OperatorIsHiddenBindingBarrier(*filter, 0));

	auto distinct = make_uniq<LogicalDistinct>(DistinctType::DISTINCT);
	distinct->children.push_back(std::move(filter));
	REQUIRE(LogicalColumnFlow::OperatorOutputsChildBindings(*distinct, 0));
	REQUIRE(!LogicalColumnFlow::OperatorCanPropagateHiddenBinding(*distinct, 0));
	REQUIRE(LogicalColumnFlow::OperatorIsHiddenBindingBarrier(*distinct, 0));
	REQUIRE(StringUtil::Contains(LogicalColumnFlow::HiddenBindingBarrierHint(), "hidden optimizer columns"));
}

TEST_CASE("Logical column flow follows projected bindings across fanout", "[optimizer][column_flow]") {
	auto left_index = TableIndex(20);
	auto right_index = TableIndex(21);
	auto left_binding = SourceBinding(left_index);
	auto cross = LogicalCrossProduct::Create(MakeColumnSource(left_index, 1), MakeColumnSource(right_index, 2));
	REQUIRE(LogicalColumnFlow::CanFanOutBinding(*cross, left_binding));

	auto output_index = TableIndex(22);
	vector<unique_ptr<Expression>> expressions;
	expressions.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, left_binding));
	auto projection = make_uniq<LogicalProjection>(output_index, std::move(expressions));
	projection->children.push_back(std::move(cross));
	REQUIRE(LogicalColumnFlow::CanFanOutBinding(*projection, SourceBinding(output_index)));

	bool can_fan_out = false;
	REQUIRE(!LogicalColumnFlow::TryCanFanOutBinding(*projection, SourceBinding(TableIndex(99)), can_fan_out));
}

TEST_CASE("Logical column flow models asymmetric join fanout", "[optimizer][column_flow]") {
	auto left_index = TableIndex(30);
	auto right_index = TableIndex(31);
	auto join = make_uniq<LogicalComparisonJoin>(JoinType::SEMI);
	join->children.push_back(MakeColumnSource(left_index, 1));
	join->children.push_back(MakeColumnSource(right_index, 2));

	REQUIRE(!LogicalColumnFlow::CanFanOutBinding(*join, SourceBinding(left_index)));
	REQUIRE(LogicalColumnFlow::CanFanOutBinding(*join, SourceBinding(right_index)));
	REQUIRE(LogicalColumnFlow::OperatorOutputsChildBindings(*join, 0));
	REQUIRE(!LogicalColumnFlow::OperatorOutputsChildBindings(*join, 1));
}

TEST_CASE("Logical column flow classifies set and correlated subtrees", "[optimizer][column_flow]") {
	vector<unique_ptr<LogicalOperator>> children;
	children.push_back(MakeColumnSource(TableIndex(40), 1));
	children.push_back(MakeColumnSource(TableIndex(41), 2));
	LogicalSetOperation union_all(TableIndex(42), 1, std::move(children), LogicalOperatorType::LOGICAL_UNION, true);

	REQUIRE(LogicalColumnFlow::ContainsSetOperation(union_all));
	REQUIRE(!LogicalColumnFlow::ContainsCorrelatedOperator(union_all));
	REQUIRE(!LogicalColumnFlow::OperatorIsHiddenBindingBarrier(union_all, 0));

	vector<unique_ptr<LogicalOperator>> distinct_children;
	distinct_children.push_back(MakeColumnSource(TableIndex(43), 1));
	distinct_children.push_back(MakeColumnSource(TableIndex(44), 2));
	LogicalSetOperation union_distinct(TableIndex(45), 1, std::move(distinct_children),
	                                   LogicalOperatorType::LOGICAL_UNION, false);
	REQUIRE(LogicalColumnFlow::OperatorIsHiddenBindingBarrier(union_distinct, 0));
	REQUIRE(LogicalColumnFlow::OperatorIsCorrelated(LogicalOperatorType::LOGICAL_DEPENDENT_JOIN));
}

} // namespace duckdb
