#include "catch.hpp"

#include "duckdb.hpp"
#include "duckdb/common/extra_type_info.hpp"
#include "duckdb/function/aggregate/measure_functions.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_measure_context_shift_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"

namespace duckdb {

namespace {

BoundAggregateExpression *FindMeasureAggregateCall(LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		for (auto &expression : op.Cast<LogicalAggregate>().expressions) {
			if (expression->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
				continue;
			}
			auto &aggregate = expression->Cast<BoundAggregateExpression>();
			if (MeasureAggFun::IsFunction(aggregate.Function())) {
				return &aggregate;
			}
		}
	}
	for (auto &child : op.children) {
		auto result = FindMeasureAggregateCall(*child);
		if (result) {
			return result;
		}
	}
	return nullptr;
}

} // namespace

TEST_CASE("Measure invocation context remains in the expression tree", "[optimizer][measure]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE measure_sales(yr INTEGER, revenue INTEGER)"));

	Parser parser;
	parser.ParseQuery(R"(
		SELECT yr,
		       measure_agg(total AT (SET yr = yr - 1)) FILTER (WHERE yr > 2020)
		FROM (SELECT yr, MEASURE total:sum(revenue) FROM measure_sales)
		GROUP BY yr
	)");
	REQUIRE(parser.statements.size() == 1);

	con.context->transaction.BeginTransaction();
	auto binder = Binder::CreateBinder(*con.context);
	auto bound = binder->Bind(*parser.statements[0]);
	auto plan = std::move(bound.plan);
	REQUIRE(plan);
	auto call = FindMeasureAggregateCall(*plan);
	REQUIRE(call);
	REQUIRE(!call->BindInfo());
	REQUIRE(call->GetFilter());
	REQUIRE(call->GetChildren().size() == 1);
	REQUIRE(call->GetReturnType() == LogicalType::HUGEINT);

	auto &shift = call->GetChildren()[0]->Cast<BoundMeasureContextShiftExpression>();
	REQUIRE(shift.Child().GetReturnType().id() == LogicalTypeId::MEASURE_TYPE);
	REQUIRE(MeasureTypeInfo::MeasureOutputType(shift.Child().GetReturnType()) == LogicalType::HUGEINT);
	REQUIRE(shift.Modifiers().size() == 1);
	REQUIRE(shift.Modifiers()[0].kind == MeasureContextModifierKind::SET);
	REQUIRE(shift.Modifiers()[0].dimension);
	REQUIRE(shift.Modifiers()[0].value);

	auto copy = call->Copy();
	auto &copied_call = copy->Cast<BoundAggregateExpression>();
	REQUIRE(!copied_call.BindInfo());
	REQUIRE(copied_call.GetChildren().size() == 1);
	REQUIRE(copied_call.GetChildren()[0]->GetExpressionClass() == ExpressionClass::BOUND_MEASURE_CONTEXT_SHIFT);

	auto plan_copy = plan->Copy(*con.context);
	auto copied_plan_call = FindMeasureAggregateCall(*plan_copy);
	REQUIRE(copied_plan_call);
	REQUIRE(!copied_plan_call->BindInfo());
	REQUIRE(copied_plan_call->GetFilter());
	REQUIRE(copied_plan_call->GetChildren().size() == 1);
	REQUIRE(copied_plan_call->GetChildren()[0]->GetExpressionClass() == ExpressionClass::BOUND_MEASURE_CONTEXT_SHIFT);
	con.context->transaction.Commit();
}

TEST_CASE("Only measure invocations consume nominal measure values", "[optimizer][measure]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto ordinary = con.Query(R"(
		SELECT sum(total)
		FROM (SELECT i, MEASURE total:sum(i) FROM range(3) t(i))
	)");
	REQUIRE(ordinary->HasError());
	REQUIRE(StringUtil::Contains(ordinary->GetError(), "MEASURE"));

	auto generic = con.Query(R"(
		SELECT first(total)
		FROM (SELECT i, MEASURE total:sum(i) FROM range(3) t(i))
	)");
	REQUIRE(generic->HasError());
	REQUIRE(StringUtil::Contains(generic->GetError(), "MEASURE columns cannot be aggregated"));

	auto windowed = con.Query(R"(
		SELECT measure_agg(total) OVER ()
		FROM (SELECT i, MEASURE total:sum(i) FROM range(3) t(i))
	)");
	REQUIRE(windowed->HasError());
	REQUIRE(StringUtil::Contains(windowed->GetError(), "MEASURE_AGG cannot be used as a window function"));

	auto distinct = con.Query(R"(
		SELECT measure_agg(DISTINCT total)
		FROM (SELECT i, MEASURE total:sum(i) FROM range(3) t(i))
	)");
	REQUIRE(distinct->HasError());
	REQUIRE(StringUtil::Contains(distinct->GetError(), "MEASURE_AGG does not support DISTINCT"));

	auto ordered = con.Query(R"(
		SELECT measure_agg(total ORDER BY i)
		FROM (SELECT i, MEASURE total:sum(i) FROM range(3) t(i))
		GROUP BY i
	)");
	REQUIRE(ordered->HasError());
	REQUIRE(StringUtil::Contains(ordered->GetError(), "MEASURE_AGG does not support aggregate ORDER BY"));

	auto exported = con.Query(R"(
		SELECT measure_agg(total) EXPORT_STATE
		FROM (SELECT i, MEASURE total:sum(i) FROM range(3) t(i))
	)");
	REQUIRE(exported->HasError());
	REQUIRE(StringUtil::Contains(exported->GetError(), "MEASURE_AGG does not support EXPORT_STATE"));

	auto unlowered = con.Query(R"(
		SELECT measure_agg(total)
		FROM (SELECT i, MEASURE total:sum(i) FROM range(3) t(i))
	)");
	REQUIRE(unlowered->HasError());
	REQUIRE(StringUtil::Contains(unlowered->GetError(), "does not declare a complete row identity"));
	REQUIRE(!StringUtil::Contains(unlowered->GetError(), "INTERNAL"));
}

} // namespace duckdb
