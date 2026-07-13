#include "catch.hpp"
#include "test_helpers.hpp"

#include "duckdb.hpp"
#include "duckdb/optimizer/measure_aggregate_call.hpp"
#include "duckdb/optimizer/measure_aggregate_lowering.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/planner.hpp"

namespace duckdb {

namespace {

unique_ptr<LogicalOperator> PlanMeasureLoweringQuery(Connection &con, const string &sql) {
	Parser parser;
	parser.ParseQuery(sql);
	REQUIRE(parser.statements.size() == 1);
	Planner planner(*con.context);
	planner.CreatePlan(std::move(parser.statements[0]));
	return std::move(planner.plan);
}

LogicalProjection *FindCanonicalMeasureOutput(LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_PROJECTION && op.children.size() == 1 &&
	    op.children[0]->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
	    op.children[0]->children.size() == 1 &&
	    op.children[0]->children[0]->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		return &op.Cast<LogicalProjection>();
	}
	for (auto &child : op.children) {
		auto result = FindCanonicalMeasureOutput(*child);
		if (result) {
			return result;
		}
	}
	return nullptr;
}

bool ContainsPlannerOnlyMeasure(LogicalOperator &op) {
	op.ResolveOperatorTypes();
	for (auto &type : op.types) {
		if (type.id() == LogicalTypeId::MEASURE_TYPE) {
			return true;
		}
	}
	bool found = false;
	LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expression) {
		if ((*expression)->GetReturnType().id() == LogicalTypeId::MEASURE_TYPE) {
			found = true;
		}
		if ((*expression)->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE &&
		    MeasureAggregateCall::TryGet(**expression)) {
			found = true;
		}
	});
	for (auto &child : op.children) {
		if (ContainsPlannerOnlyMeasure(*child)) {
			found = true;
		}
	}
	return found;
}

idx_t CountOperators(LogicalOperator &op, LogicalOperatorType type) {
	idx_t result = op.type == type ? 1 : 0;
	for (auto &child : op.children) {
		result += CountOperators(*child, type);
	}
	return result;
}

string PrepareMeasureLoweringParquet(Connection &con) {
	auto path = TestCreatePath("measure_aggregate_lowering.parquet");
	TestDeleteFile(path);
	REQUIRE_NO_FAIL(con.Query("COPY (SELECT 2023 + (i % 2)::INTEGER AS yr, (i + 1)::INTEGER AS revenue "
	                          "FROM range(4) t(i)) TO '" +
	                          path + "' (FORMAT PARQUET)"));
	return path;
}

string PrepareMeasureExecutionParquet(Connection &con) {
	auto path = TestCreatePath("measure_aggregate_execution.parquet");
	TestDeleteFile(path);
	REQUIRE_NO_FAIL(con.Query("COPY (SELECT * FROM (VALUES (2023, 10), (2023, 10), (2024, 5), (NULL, 7)) "
	                          "facts(yr, revenue)) TO '" +
	                          path + "' (FORMAT PARQUET)"));
	return path;
}

} // namespace

TEST_CASE("Canonical measure lowering emits one composite-grain D/A pair", "[optimizer][measure][lowering]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareMeasureLoweringParquet(con);

	con.context->transaction.BeginTransaction();
	auto plan = PlanMeasureLoweringQuery(con, "SELECT yr, measure_agg(total), "
	                                          "       measure_agg(total) FILTER (WHERE keep), "
	                                          "       measure_agg(scaled) "
	                                          "FROM (SELECT yr, MEASURE total:sum(revenue), "
	                                          "             MEASURE scaled:sum(revenue) * 2 "
	                                          "      FROM read_parquet('" +
	                                              path +
	                                              "')) s "
	                                              "CROSS JOIN (VALUES (true), (true)) d(keep) "
	                                              "GROUP BY yr");
	Planner::VerifyPlan(*con.context, plan);
	REQUIRE(!ContainsPlannerOnlyMeasure(*plan));

	auto output = FindCanonicalMeasureOutput(*plan);
	REQUIRE(output);
	REQUIRE(output->expressions.size() == 4);
	auto &final = output->children[0]->Cast<LogicalAggregate>();
	REQUIRE(final.groups.size() == 1);
	REQUIRE(final.expressions.size() == 3);
	REQUIRE(final.children.size() == 1);
	auto &dedup = final.children[0]->Cast<LogicalAggregate>();
	REQUIRE(dedup.groups.size() == 4);
	REQUIRE(dedup.expressions.size() == 3);
	REQUIRE(dedup.expressions[0]->Cast<BoundAggregateExpression>().Function().GetName() == "first");
	REQUIRE(dedup.expressions[0]->Cast<BoundAggregateExpression>().GetFilter());
	REQUIRE(dedup.expressions[1]->Cast<BoundAggregateExpression>().Function().GetName() == "bool_or");
	REQUIRE(dedup.expressions[2]->Cast<BoundAggregateExpression>().Function().GetName() == "bool_or");
	for (auto &expression : final.expressions) {
		auto &aggregate = expression->Cast<BoundAggregateExpression>();
		REQUIRE(aggregate.Function().GetName() == "sum");
		REQUIRE(aggregate.GetFilter());
	}
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

TEST_CASE("Canonical measure lowering accepts common floating reducers", "[optimizer][measure][lowering]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareMeasureLoweringParquet(con);

	con.context->transaction.BeginTransaction();
	auto plan = PlanMeasureLoweringQuery(con, "SELECT measure_agg(double_sum), measure_agg(mean_revenue), "
	                                          "       measure_agg(stable_sum) "
	                                          "FROM (SELECT MEASURE double_sum:sum(revenue::DOUBLE), "
	                                          "             MEASURE mean_revenue:avg(revenue), "
	                                          "             MEASURE stable_sum:fsum(revenue::DOUBLE) "
	                                          "      FROM read_parquet('" +
	                                              path + "')) s");
	Planner::VerifyPlan(*con.context, plan);
	REQUIRE(!ContainsPlannerOnlyMeasure(*plan));
	auto output = FindCanonicalMeasureOutput(*plan);
	REQUIRE(output);
	REQUIRE(output->expressions.size() == 3);
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

TEST_CASE("Canonical context lowering shares D for current and prior revenue", "[optimizer][measure][lowering]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareMeasureExecutionParquet(con);

	con.context->transaction.BeginTransaction();
	auto query = "SELECT yr, measure_agg(total) AS revenue, "
	             "       measure_agg(total AT (SET yr = yr - 1)) AS prior_revenue, "
	             "       measure_agg(scaled AT (SET yr = yr - 1)) AS prior_scaled "
	             "FROM (SELECT yr, MEASURE total:sum(revenue), MEASURE scaled:sum(revenue) * 2 "
	             "      FROM read_parquet('" +
	             path + "')) s GROUP BY yr ORDER BY yr NULLS LAST";
	auto plan = PlanMeasureLoweringQuery(con, query);
	Planner::VerifyPlan(*con.context, plan);
	REQUIRE(!ContainsPlannerOnlyMeasure(*plan));
	REQUIRE(CountOperators(*plan, LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) == 1);
	REQUIRE(CountOperators(*plan, LogicalOperatorType::LOGICAL_CTE_REF) == 2);
	con.context->transaction.Commit();

	auto CheckResult = [&]() {
		auto result = con.Query(query);
		REQUIRE_NO_FAIL(*result);
		REQUIRE(CHECK_COLUMN(result, 0, {2023, 2024, Value()}));
		REQUIRE(CHECK_COLUMN(result, 1, {20, 5, 7}));
		REQUIRE(CHECK_COLUMN(result, 2, {Value(), 20, Value()}));
		REQUIRE(CHECK_COLUMN(result, 3, {Value(), 40, Value()}));
	};
	CheckResult();
	REQUIRE_NO_FAIL(con.Query("PRAGMA disable_optimizer"));
	CheckResult();
	TestDeleteFile(path);
}

TEST_CASE("Canonical SET lowering rejects a narrowed producer context", "[optimizer][measure][lowering]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareMeasureExecutionParquet(con);

	con.context->transaction.BeginTransaction();
	REQUIRE_THROWS_WITH(PlanMeasureLoweringQuery(con, "SELECT yr, measure_agg(total), "
	                                                  "       measure_agg(total AT (SET yr = yr - 1)) "
	                                                  "FROM (SELECT yr, MEASURE total:sum(revenue) "
	                                                  "      FROM read_parquet('" +
	                                                      path + "')) s WHERE yr = 2024 GROUP BY yr"),
	                    Catch::Matchers::Contains("cannot widen a producer context narrowed by FILTER"));
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

TEST_CASE("Mandatory measure lowering removes fanout with the optimizer disabled", "[optimizer][measure][lowering]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareMeasureExecutionParquet(con);
	auto query = "SELECT g.yr, measure_agg(s.total) AS total, "
	             "       measure_agg(s.total) FILTER (WHERE b.keep) AS eligible, "
	             "       measure_agg(s.scaled) AS scaled "
	             "FROM (VALUES (2023), (2024), (2025)) g(yr) "
	             "LEFT JOIN (SELECT yr, MEASURE total:sum(revenue), "
	             "                  MEASURE scaled:sum(revenue) * 2 "
	             "           FROM read_parquet('" +
	             path +
	             "')) s ON g.yr = s.yr "
	             "LEFT JOIN (VALUES (2023, true), (2023, false), (2023, true), "
	             "                  (2024, false), (2024, false), (2025, true)) b(yr, keep) "
	             "       ON g.yr = b.yr "
	             "GROUP BY g.yr ORDER BY g.yr";
	auto CheckResult = [&]() {
		auto result = con.Query(query);
		REQUIRE_NO_FAIL(*result);
		REQUIRE(CHECK_COLUMN(result, 0, {2023, 2024, 2025}));
		REQUIRE(CHECK_COLUMN(result, 1, {20, 5, Value()}));
		REQUIRE(CHECK_COLUMN(result, 2, {20, Value(), Value()}));
		REQUIRE(CHECK_COLUMN(result, 3, {40, 10, Value()}));
	};
	CheckResult();
	REQUIRE_NO_FAIL(con.Query("PRAGMA disable_optimizer"));
	CheckResult();
	TestDeleteFile(path);
}

} // namespace duckdb
