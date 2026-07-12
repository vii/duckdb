#include "catch.hpp"

#include "duckdb.hpp"
#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/planner.hpp"

namespace duckdb {

namespace {

vector<column_t> CompositeKeyIdentityColumns(ClientContext &, optional_ptr<FunctionData>) {
	return {MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX, MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER};
}

unique_ptr<LogicalGet> MakeDeclaredKeyGet(TableIndex table_index) {
	TableFunction function(Identifier("declared_key_test"), {}, nullptr);
	function.get_row_id_columns = CompositeKeyIdentityColumns;
	virtual_column_map_t virtual_columns;
	virtual_columns.emplace(MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX,
	                        TableColumn(Identifier("file_index"), LogicalType::UBIGINT));
	virtual_columns.emplace(MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER,
	                        TableColumn(Identifier("file_row_number"), LogicalType::BIGINT));
	auto get =
	    make_uniq<LogicalGet>(table_index, std::move(function), nullptr, vector<LogicalType> {LogicalType::INTEGER},
	                          vector<Identifier> {Identifier("payload")}, std::move(virtual_columns));
	get->AddColumnId(MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX);
	get->AddColumnId(MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER);
	get->AddColumnId(0);
	get->ResolveOperatorTypes();
	return get;
}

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
		return LogicalColumnFlow::CanProveEqualityKey(*con.context, *plan, bindings);
	}
	return LogicalColumnFlow::CanProveStrictKey(*con.context, *plan, bindings);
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

LogicalOperator &FindPlannedComparisonJoin(unique_ptr<LogicalOperator> &plan) {
	auto join = FindKeyOperator(*plan, LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
	REQUIRE(join);
	REQUIRE(join->children.size() == 2);
	return *join;
}

} // namespace

TEST_CASE("Declared composite scan identities are strict logical keys", "[optimizer][column_flow][keys]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto get = MakeDeclaredKeyGet(TableIndex(200));
	auto first = ColumnBinding(TableIndex(200), ProjectionIndex(0));
	auto second = ColumnBinding(TableIndex(200), ProjectionIndex(1));
	auto payload = ColumnBinding(TableIndex(200), ProjectionIndex(2));

	REQUIRE(LogicalColumnFlow::CanProveStrictKey(*con.context, *get, {first, second}));
	REQUIRE(LogicalColumnFlow::CanProveEqualityKey(*con.context, *get, {second, first}));
	REQUIRE(LogicalColumnFlow::CanProveStrictKey(*con.context, *get, {payload, second, first}));
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*con.context, *get, {first}));
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*con.context, *get, {second}));
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*con.context, *get, {first, first}));
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*con.context, *get, {payload}));

	get->projection_ids = {ProjectionIndex(0), ProjectionIndex(2)};
	get->ResolveOperatorTypes();
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*con.context, *get, {first, second}));

	auto other = MakeDeclaredKeyGet(TableIndex(201));
	auto other_second = ColumnBinding(TableIndex(201), ProjectionIndex(1));
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*con.context, *get, {first, other_second}));
}

TEST_CASE("Only declared scan identities participate in scan key proofs", "[optimizer][column_flow][keys]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE declared_key_source(i INTEGER)"));

	con.context->transaction.BeginTransaction();
	REQUIRE(CanProvePlannedKey(con, "SELECT rowid FROM declared_key_source", {0}));
	REQUIRE(!CanProvePlannedKey(con, "SELECT range FROM range(10)", {0}));
	con.context->transaction.Commit();
}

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
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE join_composite_source(a INTEGER, b INTEGER, value INTEGER)"));
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE join_composite_unique(a INTEGER, b INTEGER, UNIQUE(a, b))"));

	con.context->transaction.BeginTransaction();
	REQUIRE(CanProvePlannedKey(con, "SELECT l.id FROM join_left l JOIN join_nullable_unique r ON l.id = r.id", {0}));
	REQUIRE(!CanProvePlannedKey(con, "SELECT l.id FROM join_left l JOIN join_many r ON l.id = r.id", {0}));
	REQUIRE(CanProvePlannedKey(con, "SELECT l.id, r.value FROM join_left l JOIN join_nullable_unique r ON l.id = r.id",
	                           {0, 1}));
	REQUIRE(CanProvePlannedKey(con, "SELECT l.id FROM join_left l LEFT JOIN join_strict_unique r ON l.id = r.id", {0}));
	REQUIRE(
	    !CanProvePlannedKey(con, "SELECT r.id FROM join_left l LEFT JOIN join_strict_unique r ON l.id = r.id", {0}));
	REQUIRE(CanProvePlannedKey(con, "SELECT r.id FROM join_left l LEFT JOIN join_strict_unique r ON l.id = r.id", {0},
	                           true));
	REQUIRE(
	    !CanProvePlannedKey(con, "SELECT l.id FROM join_left l RIGHT JOIN join_strict_unique r ON l.id = r.id", {0}));
	REQUIRE(CanProvePlannedKey(con, "SELECT l.id FROM join_left l RIGHT JOIN join_strict_unique r ON l.id = r.id", {0},
	                           true));
	REQUIRE(
	    !CanProvePlannedKey(con, "SELECT l.id FROM join_left l FULL JOIN join_strict_unique r ON l.id = r.id", {0}));
	REQUIRE(
	    !CanProvePlannedKey(con, "SELECT r.id FROM join_left l FULL JOIN join_strict_unique r ON l.id = r.id", {0}));
	REQUIRE(!CanProvePlannedKey(con, "SELECT l.id FROM join_left l JOIN join_strict_unique r ON l.id + 1 = r.id", {0}));

	auto unique_inner = PlanKeyQuery(con, "SELECT l.value FROM join_left l JOIN join_nullable_unique r ON l.id = r.id");
	auto &unique_inner_join = FindPlannedComparisonJoin(unique_inner);
	REQUIRE(LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(*con.context, unique_inner_join, 0));
	REQUIRE(LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(*con.context, unique_inner_join, 1));

	auto many_inner = PlanKeyQuery(con, "SELECT l.value FROM join_left l JOIN join_many r ON l.id = r.id");
	auto &many_inner_join = FindPlannedComparisonJoin(many_inner);
	REQUIRE(!LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(*con.context, many_inner_join, 0));
	REQUIRE(LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(*con.context, many_inner_join, 1));

	auto composite_inner = PlanKeyQuery(con, R"(
		SELECT l.value
		FROM join_composite_source l JOIN join_composite_unique r
		  ON r.b = l.b AND r.a = l.a
	)");
	auto &composite_inner_join = FindPlannedComparisonJoin(composite_inner);
	REQUIRE(LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(*con.context, composite_inner_join, 0));
	REQUIRE(!LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(*con.context, composite_inner_join, 1));

	auto partial_composite_inner =
	    PlanKeyQuery(con, "SELECT l.value FROM join_composite_source l JOIN join_composite_unique r ON l.a = r.a");
	auto &partial_composite_join = FindPlannedComparisonJoin(partial_composite_inner);
	REQUIRE(!LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(*con.context, partial_composite_join, 0));

	auto semi = PlanKeyQuery(con, "SELECT l.id FROM join_left l SEMI JOIN join_strict_unique r ON l.id = r.id");
	auto &semi_join = FindPlannedComparisonJoin(semi);
	REQUIRE(LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(*con.context, semi_join, 0));
	REQUIRE(!LogicalColumnFlow::CanProveJoinDoesNotFanOutChild(*con.context, semi_join, 1));
	auto join = &semi_join;
	auto hidden_rhs = join->children[1]->GetColumnBindings()[0];
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*con.context, *join, {hidden_rhs}));

	auto projected =
	    PlanKeyQuery(con, "SELECT l.id, l.value FROM join_left l JOIN join_strict_unique r ON l.id = r.id");
	auto projected_join = FindKeyOperator(*projected, LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
	REQUIRE(projected_join);
	auto &comparison = projected_join->Cast<LogicalComparisonJoin>();
	auto hidden_lhs = comparison.children[0]->GetColumnBindings()[0];
	comparison.left_projection_map = {ProjectionIndex(1)};
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*con.context, comparison, {hidden_lhs}));

	comparison.left_projection_map.clear();
	comparison.join_type = JoinType::SINGLE;
	auto single_rhs = comparison.children[1]->GetColumnBindings()[0];
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*con.context, comparison, {single_rhs}));
	REQUIRE(LogicalColumnFlow::CanProveEqualityKey(*con.context, comparison, {single_rhs}));
	comparison.join_type = JoinType::INVALID;
	REQUIRE(!LogicalColumnFlow::CanProveEqualityKey(*con.context, comparison, {hidden_lhs}));
	con.context->transaction.Commit();
}

} // namespace duckdb
