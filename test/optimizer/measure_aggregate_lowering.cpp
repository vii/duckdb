#include "catch.hpp"
#include "test_helpers.hpp"

#include "duckdb.hpp"
#include "duckdb/optimizer/measure_aggregate_call.hpp"
#include "duckdb/optimizer/measure_aggregate_lowering.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/planner.hpp"

namespace duckdb {

namespace {

unique_ptr<LogicalOperator> PlanMeasureLoweringQuery(Connection &con, const string &sql, shared_ptr<Binder> &binder) {
	Parser parser;
	parser.ParseQuery(sql);
	REQUIRE(parser.statements.size() == 1);
	Planner planner(*con.context);
	planner.CreatePlan(std::move(parser.statements[0]));
	binder = planner.binder;
	return std::move(planner.plan);
}

LogicalAggregate *FindMeasureAggregateBeforeLowering(LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		auto &aggregate = op.Cast<LogicalAggregate>();
		for (auto &expression : aggregate.expressions) {
			if (MeasureAggregateCall::TryGet(*expression)) {
				return &aggregate;
			}
		}
	}
	for (auto &child : op.children) {
		auto result = FindMeasureAggregateBeforeLowering(*child);
		if (result) {
			return result;
		}
	}
	return nullptr;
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

string PrepareMeasureLoweringParquet(Connection &con) {
	auto path = TestCreatePath("measure_aggregate_lowering.parquet");
	TestDeleteFile(path);
	REQUIRE_NO_FAIL(con.Query("COPY (SELECT 2023 + (i % 2)::INTEGER AS yr, (i + 1)::INTEGER AS revenue "
	                          "FROM range(4) t(i)) TO '" +
	                          path + "' (FORMAT PARQUET)"));
	return path;
}

} // namespace

TEST_CASE("Canonical measure lowering emits one composite-grain D/A pair", "[optimizer][measure][lowering]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareMeasureLoweringParquet(con);

	con.context->transaction.BeginTransaction();
	shared_ptr<Binder> binder;
	auto plan = PlanMeasureLoweringQuery(con,
	                                     "SELECT yr, measure_agg(total), "
	                                     "       measure_agg(total) FILTER (WHERE keep), "
	                                     "       measure_agg(scaled) "
	                                     "FROM (SELECT yr, MEASURE total:sum(revenue), "
	                                     "             MEASURE scaled:sum(revenue) * 2 "
	                                     "      FROM read_parquet('" +
	                                         path +
	                                         "')) s "
	                                         "CROSS JOIN (VALUES (true), (true)) d(keep) "
	                                         "GROUP BY yr",
	                                     binder);
	auto original = FindMeasureAggregateBeforeLowering(*plan);
	REQUIRE(original);

	MeasureAggregateLowering::Rewrite(*con.context, *binder, plan);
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
	shared_ptr<Binder> binder;
	auto plan = PlanMeasureLoweringQuery(con,
	                                     "SELECT measure_agg(double_sum), measure_agg(mean_revenue), "
	                                     "       measure_agg(stable_sum) "
	                                     "FROM (SELECT MEASURE double_sum:sum(revenue::DOUBLE), "
	                                     "             MEASURE mean_revenue:avg(revenue), "
	                                     "             MEASURE stable_sum:fsum(revenue::DOUBLE) "
	                                     "      FROM read_parquet('" +
	                                         path + "')) s",
	                                     binder);
	MeasureAggregateLowering::Rewrite(*con.context, *binder, plan);
	Planner::VerifyPlan(*con.context, plan);
	REQUIRE(!ContainsPlannerOnlyMeasure(*plan));
	auto output = FindCanonicalMeasureOutput(*plan);
	REQUIRE(output);
	REQUIRE(output->expressions.size() == 3);
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

TEST_CASE("Canonical D/A lowering fails before commit for shifted contexts", "[optimizer][measure][lowering]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareMeasureLoweringParquet(con);

	con.context->transaction.BeginTransaction();
	shared_ptr<Binder> binder;
	auto plan = PlanMeasureLoweringQuery(con,
	                                     "SELECT yr, measure_agg(total AT (SET yr = yr - 1)) "
	                                     "FROM (SELECT yr, MEASURE total:sum(revenue) "
	                                     "      FROM read_parquet('" +
	                                         path + "')) s GROUP BY yr",
	                                     binder);
	REQUIRE_THROWS_WITH(MeasureAggregateLowering::Rewrite(*con.context, *binder, plan),
	                    Catch::Matchers::Contains("context modifiers require context-membership lowering"));
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

} // namespace duckdb
