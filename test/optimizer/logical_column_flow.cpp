#include "catch.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_dependent_join.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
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

unique_ptr<LogicalOperator> MakeTwoColumnSource(TableIndex output_index) {
	vector<unique_ptr<Expression>> expressions;
	expressions.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
	expressions.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(2)));
	auto projection = make_uniq<LogicalProjection>(output_index, std::move(expressions));
	projection->children.push_back(make_uniq<LogicalDummyScan>(TableIndex(output_index.index + 1000)));
	return std::move(projection);
}

unique_ptr<LogicalOperator> MakeThreeColumnSource(TableIndex output_index) {
	vector<unique_ptr<Expression>> expressions;
	expressions.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(1)));
	expressions.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(2)));
	expressions.push_back(make_uniq<BoundConstantExpression>(Value("three")));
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

	auto dependent = make_uniq<LogicalDependentJoin>(JoinType::INNER);
	dependent->children.push_back(MakeColumnSource(TableIndex(46), 1));
	dependent->children.push_back(MakeColumnSource(TableIndex(47), 2));
	auto correlated_wrapper = make_uniq<LogicalFilter>();
	correlated_wrapper->children.push_back(std::move(dependent));
	REQUIRE(LogicalColumnFlow::ContainsCorrelatedOperator(*correlated_wrapper));

	vector<unique_ptr<LogicalOperator>> distinct_children;
	distinct_children.push_back(MakeColumnSource(TableIndex(43), 1));
	distinct_children.push_back(MakeColumnSource(TableIndex(44), 2));
	LogicalSetOperation union_distinct(TableIndex(45), 1, std::move(distinct_children),
	                                   LogicalOperatorType::LOGICAL_UNION, false);
	REQUIRE(LogicalColumnFlow::OperatorIsHiddenBindingBarrier(union_distinct, 0));
}

TEST_CASE("Logical column flow traces copies to their definition boundary", "[optimizer][column_flow]") {
	auto source_index = TableIndex(50);
	auto first_index = TableIndex(51);
	auto second_index = TableIndex(52);

	vector<unique_ptr<Expression>> first_expressions;
	first_expressions.push_back(
	    make_uniq<BoundColumnRefExpression>("first_copy", LogicalType::INTEGER, SourceBinding(source_index)));
	auto first = make_uniq<LogicalProjection>(first_index, std::move(first_expressions));
	first->children.push_back(MakeColumnSource(source_index, 42));

	vector<unique_ptr<Expression>> second_expressions;
	second_expressions.push_back(
	    make_uniq<BoundColumnRefExpression>("second_copy", LogicalType::INTEGER, SourceBinding(first_index)));
	auto second = make_uniq<LogicalProjection>(second_index, std::move(second_expressions));
	second->children.push_back(std::move(first));

	ColumnBinding source;
	REQUIRE(LogicalColumnFlow::TraceBindingLineage(*second, SourceBinding(second_index), source));
	REQUIRE(source == SourceBinding(source_index));

	vector<unique_ptr<Expression>> definition_expressions;
	definition_expressions.push_back(make_uniq<BoundConstantExpression>(Value::INTEGER(7)));
	auto definition = make_uniq<LogicalProjection>(TableIndex(53), std::move(definition_expressions));
	definition->children.push_back(std::move(second));
	REQUIRE(LogicalColumnFlow::TraceBindingLineage(*definition, SourceBinding(TableIndex(53)), source));
	REQUIRE(source == SourceBinding(TableIndex(53)));

	vector<unique_ptr<Expression>> malformed_expressions;
	malformed_expressions.push_back(
	    make_uniq<BoundColumnRefExpression>("dangling", LogicalType::INTEGER, SourceBinding(source_index)));
	LogicalProjection malformed(TableIndex(54), std::move(malformed_expressions));
	REQUIRE(!LogicalColumnFlow::TraceBindingLineage(malformed, SourceBinding(TableIndex(54)), source));
}

TEST_CASE("Logical column flow collects and remaps expression bindings", "[optimizer][column_flow]") {
	auto source = SourceBinding(TableIndex(60));
	auto replacement = ColumnBinding(TableIndex(61), ProjectionIndex(3));
	auto expression = make_uniq<BoundColumnRefExpression>("revenue", LogicalType::BIGINT, source);

	vector<ColumnBinding> bindings;
	LogicalColumnFlow::CollectExpressionBindings(*expression, bindings);
	LogicalColumnFlow::CollectExpressionBindings(*expression, bindings);
	REQUIRE(bindings == vector<ColumnBinding> {source});

	vector<LogicalColumnFlowBinding> infos;
	LogicalColumnFlow::CollectExpressionBindingInfos(*expression, infos);
	REQUIRE(infos.size() == 1);
	REQUIRE(infos[0].Binding() == source);
	REQUIRE(infos[0].Name() == "revenue");
	REQUIRE(infos[0].Type() == LogicalType::BIGINT);

	LogicalColumnFlow::BindingMap remap;
	remap[source.table_index][source.column_index] = replacement;
	auto copy = LogicalColumnFlow::CopyWithRemappedBindings(*expression, remap);
	REQUIRE(LogicalColumnFlow::ExpressionIsColumnRefTo(*expression, source));
	REQUIRE(LogicalColumnFlow::ExpressionIsColumnRefTo(*copy, replacement));

	bindings.push_back(replacement);
	LogicalColumnFlow::RemapCollectedBindings(bindings, remap);
	REQUIRE(bindings == vector<ColumnBinding> {replacement});
	REQUIRE(LogicalColumnFlow::RemapBinding(SourceBinding(TableIndex(99)), remap) == SourceBinding(TableIndex(99)));
}

TEST_CASE("Logical column flow resolves output types and definitions", "[optimizer][column_flow]") {
	auto source_index = TableIndex(70);
	auto source = MakeColumnSource(source_index, 42);
	LogicalType output_type;
	REQUIRE(LogicalColumnFlow::GetOutputBindingType(*source, SourceBinding(source_index), output_type));
	REQUIRE(output_type == LogicalType::INTEGER);
	REQUIRE(!LogicalColumnFlow::GetOutputBindingType(*source, ColumnBinding(source_index, ProjectionIndex(1)),
	                                                 output_type));

	auto resolved = LogicalColumnFlow::ResolveBinding(SourceBinding(source_index), *source);
	REQUIRE(resolved);
	REQUIRE(resolved->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT);
}

TEST_CASE("Logical column flow exposes hidden projection-map columns", "[optimizer][column_flow]") {
	auto source_index = TableIndex(80);
	auto filter = make_uniq<LogicalFilter>();
	filter->projection_map.push_back(ProjectionIndex(0));
	filter->children.push_back(MakeTwoColumnSource(source_index));
	unique_ptr<LogicalOperator> root = std::move(filter);

	auto hidden = ColumnBinding(source_index, ProjectionIndex(1));
	ColumnBinding visible;
	REQUIRE(!LogicalColumnFlow::FindVisibleBindingForSource(*root, hidden, visible));
	REQUIRE(LogicalColumnFlow::MakeBindingVisible(root, hidden, visible));
	REQUIRE(visible == hidden);
	REQUIRE(root->Cast<LogicalFilter>().projection_map ==
	        vector<ProjectionIndex> {ProjectionIndex(0), ProjectionIndex(1)});
	REQUIRE(LogicalColumnFlow::FindVisibleBindingForSource(*root, hidden, visible));
}

TEST_CASE("Hidden binding visibility rejects an unsafe path without mutation", "[optimizer][column_flow]") {
	auto source_index = TableIndex(90);
	auto filter = make_uniq<LogicalFilter>();
	filter->projection_map.push_back(ProjectionIndex(0));
	filter->children.push_back(MakeTwoColumnSource(source_index));
	auto *filter_ptr = filter.get();
	auto distinct = make_uniq<LogicalDistinct>(DistinctType::DISTINCT);
	distinct->children.push_back(std::move(filter));
	unique_ptr<LogicalOperator> root = std::move(distinct);

	ColumnBinding visible;
	REQUIRE(!LogicalColumnFlow::MakeBindingVisible(root, ColumnBinding(source_index, ProjectionIndex(1)), visible));
	REQUIRE(!visible.table_index.IsValid());
	REQUIRE(root->type == LogicalOperatorType::LOGICAL_DISTINCT);
	REQUIRE(filter_ptr->projection_map == vector<ProjectionIndex> {ProjectionIndex(0)});
}

TEST_CASE("Hidden binding sets are exposed in source order", "[optimizer][column_flow]") {
	auto source_index = TableIndex(100);
	auto filter = make_uniq<LogicalFilter>();
	filter->projection_map.push_back(ProjectionIndex(0));
	filter->children.push_back(MakeThreeColumnSource(source_index));
	unique_ptr<LogicalOperator> root = std::move(filter);

	vector<ColumnBinding> visible;
	REQUIRE(LogicalColumnFlow::MakeBindingsVisible(root,
	                                               {ColumnBinding(source_index, ProjectionIndex(2)),
	                                                ColumnBinding(source_index, ProjectionIndex(1)),
	                                                ColumnBinding(source_index, ProjectionIndex(2))},
	                                               visible));
	REQUIRE(visible == vector<ColumnBinding> {ColumnBinding(source_index, ProjectionIndex(2)),
	                                          ColumnBinding(source_index, ProjectionIndex(1)),
	                                          ColumnBinding(source_index, ProjectionIndex(2))});
	REQUIRE(root->Cast<LogicalFilter>().projection_map ==
	        vector<ProjectionIndex> {ProjectionIndex(0), ProjectionIndex(2), ProjectionIndex(1)});

	vector<ColumnBinding> aliased {ColumnBinding(source_index, ProjectionIndex(1))};
	REQUIRE(LogicalColumnFlow::MakeBindingsVisible(root, aliased, aliased));
	REQUIRE(aliased == vector<ColumnBinding> {ColumnBinding(source_index, ProjectionIndex(1))});
}

TEST_CASE("Hidden binding set failure rolls back earlier exposure", "[optimizer][column_flow]") {
	auto left_index = TableIndex(120);
	auto left_filter = make_uniq<LogicalFilter>();
	left_filter->projection_map.push_back(ProjectionIndex(0));
	left_filter->children.push_back(MakeTwoColumnSource(left_index));
	auto left_filter_ptr = left_filter.get();
	vector<unique_ptr<Expression>> left_expressions;
	left_expressions.push_back(
	    make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(left_index, ProjectionIndex(0))));
	auto left_projection = make_uniq<LogicalProjection>(TableIndex(122), std::move(left_expressions));
	left_projection->children.push_back(std::move(left_filter));
	auto left_projection_ptr = left_projection.get();

	auto right_index = TableIndex(121);
	auto right_filter = make_uniq<LogicalFilter>();
	right_filter->projection_map.push_back(ProjectionIndex(0));
	right_filter->children.push_back(MakeTwoColumnSource(right_index));
	auto right_filter_ptr = right_filter.get();
	auto right_distinct = make_uniq<LogicalDistinct>(DistinctType::DISTINCT);
	right_distinct->children.push_back(std::move(right_filter));

	unique_ptr<LogicalOperator> root =
	    LogicalCrossProduct::Create(std::move(left_projection), std::move(right_distinct));
	vector<ColumnBinding> visible;
	REQUIRE(!LogicalColumnFlow::MakeBindingsVisible(
	    root, {ColumnBinding(left_index, ProjectionIndex(1)), ColumnBinding(right_index, ProjectionIndex(1))},
	    visible));
	REQUIRE(visible.empty());
	REQUIRE(left_filter_ptr->projection_map == vector<ProjectionIndex> {ProjectionIndex(0)});
	REQUIRE(left_projection_ptr->expressions.size() == 1);
	REQUIRE(right_filter_ptr->projection_map == vector<ProjectionIndex> {ProjectionIndex(0)});
}

TEST_CASE("Hidden binding set failure rolls back scan columns", "[optimizer][column_flow]") {
	auto get_index = TableIndex(125);
	TableFunction function(Identifier("visibility_batch_get"), {}, nullptr);
	virtual_column_map_t virtual_columns;
	auto get = make_uniq<LogicalGet>(
	    get_index, std::move(function), nullptr, vector<LogicalType> {LogicalType::INTEGER, LogicalType::BIGINT},
	    vector<Identifier> {Identifier("first"), Identifier("second")}, std::move(virtual_columns));
	get->AddColumnId(0);
	get->projection_ids.push_back(ProjectionIndex(0));
	auto get_ptr = get.get();

	auto blocked_index = TableIndex(126);
	auto blocked_filter = make_uniq<LogicalFilter>();
	blocked_filter->projection_map.push_back(ProjectionIndex(0));
	blocked_filter->children.push_back(MakeTwoColumnSource(blocked_index));
	auto blocked_distinct = make_uniq<LogicalDistinct>(DistinctType::DISTINCT);
	blocked_distinct->children.push_back(std::move(blocked_filter));

	unique_ptr<LogicalOperator> root = LogicalCrossProduct::Create(std::move(get), std::move(blocked_distinct));
	vector<ColumnBinding> visible;
	REQUIRE(!LogicalColumnFlow::MakeBindingsVisible(
	    root, {ColumnBinding(get_index, ProjectionIndex(1)), ColumnBinding(blocked_index, ProjectionIndex(1))},
	    visible));
	REQUIRE(visible.empty());
	REQUIRE(get_ptr->GetColumnIds().size() == 1);
	REQUIRE(get_ptr->projection_ids == vector<ProjectionIndex> {ProjectionIndex(0)});
}

TEST_CASE("Hidden binding set failure restores an empty scan", "[optimizer][column_flow]") {
	auto get_index = TableIndex(127);
	TableFunction function(Identifier("empty_visibility_batch_get"), {}, nullptr);
	virtual_column_map_t virtual_columns;
	auto get = make_uniq<LogicalGet>(
	    get_index, std::move(function), nullptr, vector<LogicalType> {LogicalType::INTEGER, LogicalType::BIGINT},
	    vector<Identifier> {Identifier("first"), Identifier("second")}, std::move(virtual_columns));
	auto get_ptr = get.get();

	auto blocked_index = TableIndex(128);
	auto blocked_filter = make_uniq<LogicalFilter>();
	blocked_filter->projection_map.push_back(ProjectionIndex(0));
	blocked_filter->children.push_back(MakeTwoColumnSource(blocked_index));
	auto blocked_distinct = make_uniq<LogicalDistinct>(DistinctType::DISTINCT);
	blocked_distinct->children.push_back(std::move(blocked_filter));

	unique_ptr<LogicalOperator> root = LogicalCrossProduct::Create(std::move(get), std::move(blocked_distinct));
	vector<ColumnBinding> visible;
	REQUIRE(!LogicalColumnFlow::MakeBindingsVisible(
	    root, {ColumnBinding(get_index, ProjectionIndex(1)), ColumnBinding(blocked_index, ProjectionIndex(1))},
	    visible));
	REQUIRE(visible.empty());
	REQUIRE(get_ptr->GetColumnIds().empty());
	REQUIRE(get_ptr->types.empty());
}

TEST_CASE("Hidden binding batch allocates distinct projection outputs", "[optimizer][column_flow]") {
	auto source_index = TableIndex(130);
	auto projection_index = TableIndex(131);
	vector<unique_ptr<Expression>> expressions;
	expressions.push_back(
	    make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER, ColumnBinding(source_index, ProjectionIndex(0))));
	auto projection = make_uniq<LogicalProjection>(projection_index, std::move(expressions));
	projection->children.push_back(MakeThreeColumnSource(source_index));
	unique_ptr<LogicalOperator> root = std::move(projection);

	vector<ColumnBinding> visible;
	REQUIRE(LogicalColumnFlow::MakeBindingsVisible(
	    root, {ColumnBinding(source_index, ProjectionIndex(1)), ColumnBinding(source_index, ProjectionIndex(2))},
	    visible));
	REQUIRE(visible == vector<ColumnBinding> {ColumnBinding(projection_index, ProjectionIndex(1)),
	                                          ColumnBinding(projection_index, ProjectionIndex(2))});
	REQUIRE(root->Cast<LogicalProjection>().expressions.size() == 3);
	REQUIRE(root->types == vector<LogicalType> {LogicalType::INTEGER, LogicalType::BIGINT, LogicalType::VARCHAR});
}

TEST_CASE("Hidden binding barriers are reported before exposure", "[optimizer][column_flow]") {
	auto source_index = TableIndex(110);
	auto distinct = make_uniq<LogicalDistinct>(DistinctType::DISTINCT);
	distinct->children.push_back(MakeColumnSource(source_index, 1));
	string barrier;
	REQUIRE(LogicalColumnFlow::FindHiddenBindingBarrier(*distinct, SourceBinding(source_index), barrier));
	REQUIRE(barrier == LogicalOperatorToString(LogicalOperatorType::LOGICAL_DISTINCT));
}

} // namespace duckdb
