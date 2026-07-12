#include "catch.hpp"

#include "duckdb.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/planner.hpp"

namespace duckdb {

namespace {

unique_ptr<LogicalOperator> PlanKeyQuery(Connection &con, const string &sql) {
	Parser parser;
	parser.ParseQuery(sql);
	REQUIRE(parser.statements.size() == 1);
	Planner planner(*con.context);
	planner.CreatePlan(std::move(parser.statements[0]));
	return std::move(planner.plan);
}

bool CanProvePlannedKey(Connection &con, const string &sql, const vector<idx_t> &output_indexes,
	                    bool equality_key = false) {
	auto plan = PlanKeyQuery(con, sql);
	auto outputs = plan->GetColumnBindings();
	vector<ColumnBinding> bindings;
	for (auto output_index : output_indexes) {
		REQUIRE(output_index < outputs.size());
		bindings.push_back(outputs[output_index]);
	}
	if (equality_key) {
		return LogicalColumnFlow::CanProveEqualityKey(*plan, bindings);
	}
	return LogicalColumnFlow::CanProveStrictKey(*plan, bindings);
}

LogicalOperator *FindKeyOperator(LogicalOperator &op, LogicalOperatorType type) {
	if (op.type == type) {
		return &op;
	}
	for (auto &child : op.children) {
		auto result = FindKeyOperator(*child, type);
		if (result) {
			return result;
		}
	}
	return nullptr;
}

} // namespace

TEST_CASE("Logical key proofs distinguish SQL NULL semantics", "[optimizer][column_flow][keys]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE key_source(
			pk INTEGER PRIMARY KEY,
			nullable_unique INTEGER UNIQUE,
			strict_unique INTEGER NOT NULL UNIQUE,
			payload INTEGER,
			a INTEGER NOT NULL,
			b INTEGER,
			UNIQUE(a, b)
		)
	)"));
	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE generated_key_trap(
			a INTEGER,
			generated INTEGER GENERATED ALWAYS AS (a + 1),
			ordinary INTEGER,
			actual_key INTEGER NOT NULL UNIQUE
		)
	)"));

	con.context->transaction.BeginTransaction();
	REQUIRE(CanProvePlannedKey(con, "SELECT pk FROM key_source", {0}));
	REQUIRE(!CanProvePlannedKey(con, "SELECT nullable_unique FROM key_source", {0}));
	REQUIRE(CanProvePlannedKey(con, "SELECT nullable_unique FROM key_source", {0}, true));
	REQUIRE(CanProvePlannedKey(con, "SELECT strict_unique FROM key_source", {0}));
	REQUIRE(!CanProvePlannedKey(con, "SELECT payload FROM key_source", {0}));
	REQUIRE(!CanProvePlannedKey(con, "SELECT a, b FROM key_source", {0}));
	REQUIRE(!CanProvePlannedKey(con, "SELECT a, b FROM key_source", {0, 1}));
	REQUIRE(CanProvePlannedKey(con, "SELECT a, b FROM key_source", {0, 1}, true));
	REQUIRE(!CanProvePlannedKey(con, "SELECT ordinary FROM generated_key_trap", {0}));
	REQUIRE(CanProvePlannedKey(con, "SELECT actual_key FROM generated_key_trap", {0}));
	con.context->transaction.Commit();
}

TEST_CASE("Logical key proofs preserve copied key subsets", "[optimizer][column_flow][keys]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE projection_source(id INTEGER PRIMARY KEY, value INTEGER)"));

	con.context->transaction.BeginTransaction();
	REQUIRE(CanProvePlannedKey(con, "SELECT id AS copied FROM projection_source", {0}));
	REQUIRE(CanProvePlannedKey(con, "SELECT copied FROM (SELECT id AS copied FROM projection_source)", {0}));
	REQUIRE(!CanProvePlannedKey(con, "SELECT id + 1 AS derived FROM projection_source", {0}));
	REQUIRE(CanProvePlannedKey(con, "SELECT id, id + 1 AS derived FROM projection_source", {0, 1}));
	con.context->transaction.Commit();
}

TEST_CASE("Logical aggregate groups form a strict key", "[optimizer][column_flow][keys]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE aggregate_source(a INTEGER, b INTEGER, value INTEGER)"));

	con.context->transaction.BeginTransaction();
	auto grouped = "SELECT a, b, sum(value) FROM aggregate_source GROUP BY a, b";
	REQUIRE(CanProvePlannedKey(con, grouped, {0, 1}));
	REQUIRE(CanProvePlannedKey(con, grouped, {0, 1, 2}));
	REQUIRE(!CanProvePlannedKey(con, grouped, {0}));
	REQUIRE(!CanProvePlannedKey(con, grouped, {0, 2}));
	REQUIRE(!CanProvePlannedKey(con,
	                           "SELECT a, b, count(*) FROM aggregate_source "
	                           "GROUP BY GROUPING SETS ((a, b), (a))",
	                           {0, 1}));
	con.context->transaction.Commit();
}

TEST_CASE("Logical key proofs account for join fanout and NULL extension", "[optimizer][column_flow][keys]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE join_left(id INTEGER PRIMARY KEY, value INTEGER)"));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE join_nullable_unique(id INTEGER UNIQUE, value INTEGER)"));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE join_strict_unique(id INTEGER NOT NULL UNIQUE, value INTEGER)"));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE join_many(id INTEGER, value INTEGER)"));

	con.context->transaction.BeginTransaction();
	REQUIRE(CanProvePlannedKey(
	    con, "SELECT l.id FROM join_left l JOIN join_nullable_unique r ON l.id = r.id", {0}));
	REQUIRE(!CanProvePlannedKey(con, "SELECT l.id FROM join_left l JOIN join_many r ON l.id = r.id", {0}));
	REQUIRE(CanProvePlannedKey(con,
	                          "SELECT l.id, r.value FROM join_left l JOIN join_nullable_unique r ON l.id = r.id",
	                          {0, 1}));
	REQUIRE(CanProvePlannedKey(
	    con, "SELECT l.id FROM join_left l LEFT JOIN join_strict_unique r ON l.id = r.id", {0}));
	REQUIRE(!CanProvePlannedKey(
	    con, "SELECT r.id FROM join_left l LEFT JOIN join_strict_unique r ON l.id = r.id", {0}));
	REQUIRE(CanProvePlannedKey(
	    con, "SELECT r.id FROM join_left l LEFT JOIN join_strict_unique r ON l.id = r.id", {0}, true));
	REQUIRE(!CanProvePlannedKey(
	    con, "SELECT l.id FROM join_left l RIGHT JOIN join_strict_unique r ON l.id = r.id", {0}));
	REQUIRE(CanProvePlannedKey(
	    con, "SELECT l.id FROM join_left l RIGHT JOIN join_strict_unique r ON l.id = r.id", {0}, true));
	REQUIRE(!CanProvePlannedKey(
	    con, "SELECT l.id FROM join_left l FULL JOIN join_strict_unique r ON l.id = r.id", {0}));
	REQUIRE(!CanProvePlannedKey(
	    con, "SELECT r.id FROM join_left l FULL JOIN join_strict_unique r ON l.id = r.id", {0}));
	REQUIRE(!CanProvePlannedKey(
	    con, "SELECT l.id FROM join_left l JOIN join_strict_unique r ON l.id + 1 = r.id", {0}));

	auto semi = PlanKeyQuery(con, "SELECT l.id FROM join_left l SEMI JOIN join_strict_unique r ON l.id = r.id");
	auto join = FindKeyOperator(*semi, LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
	REQUIRE(join);
	REQUIRE(join->children.size() == 2);
	auto hidden_rhs = join->children[1]->GetColumnBindings()[0];
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*join, {hidden_rhs}));

	auto projected =
	    PlanKeyQuery(con, "SELECT l.id, l.value FROM join_left l JOIN join_strict_unique r ON l.id = r.id");
	auto projected_join = FindKeyOperator(*projected, LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
	REQUIRE(projected_join);
	auto &comparison = projected_join->Cast<LogicalComparisonJoin>();
	auto hidden_lhs = comparison.children[0]->GetColumnBindings()[0];
	comparison.left_projection_map = {ProjectionIndex(1)};
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(comparison, {hidden_lhs}));

	comparison.left_projection_map.clear();
	comparison.join_type = JoinType::SINGLE;
	auto single_rhs = comparison.children[1]->GetColumnBindings()[0];
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(comparison, {single_rhs}));
	REQUIRE(LogicalColumnFlow::CanProveEqualityKey(comparison, {single_rhs}));
	comparison.join_type = JoinType::INVALID;
	REQUIRE(!LogicalColumnFlow::CanProveEqualityKey(comparison, {hidden_lhs}));
	con.context->transaction.Commit();
}

} // namespace duckdb
