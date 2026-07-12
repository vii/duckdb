#include "catch.hpp"

#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/optimizer/declared_scan_identity.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/planner.hpp"

namespace duckdb {

namespace {

vector<column_t> CompositeIdentityColumns(ClientContext &, optional_ptr<FunctionData>) {
	return {MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX, MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER};
}

vector<column_t> ReversedCompositeIdentityColumns(ClientContext &, optional_ptr<FunctionData>) {
	return {MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER, MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX};
}

vector<column_t> EmptyIdentityColumns(ClientContext &, optional_ptr<FunctionData>) {
	return {};
}

vector<column_t> DuplicateIdentityColumns(ClientContext &, optional_ptr<FunctionData>) {
	return {MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX, MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX};
}

vector<column_t> MissingIdentityColumns(ClientContext &, optional_ptr<FunctionData>) {
	return {MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX};
}

vector<column_t> PhysicalIdentityColumns(ClientContext &, optional_ptr<FunctionData>) {
	return {0};
}

vector<column_t> EmptySentinelIdentityColumns(ClientContext &, optional_ptr<FunctionData>) {
	return {COLUMN_IDENTIFIER_EMPTY};
}

unique_ptr<LogicalGet> MakeIdentityGet(table_function_get_row_id_columns callback,
                                       bool include_virtual_columns = true) {
	TableFunction function(Identifier("declared_identity_test"), {}, nullptr);
	function.get_row_id_columns = callback;
	virtual_column_map_t virtual_columns;
	if (include_virtual_columns) {
		virtual_columns.emplace(MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX,
		                        TableColumn(Identifier("file_index"), LogicalType::UBIGINT));
		virtual_columns.emplace(MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER,
		                        TableColumn(Identifier("file_row_number"), LogicalType::BIGINT));
	}
	return make_uniq<LogicalGet>(TableIndex(30), std::move(function), nullptr,
	                             vector<LogicalType> {LogicalType::INTEGER}, vector<Identifier> {Identifier("payload")},
	                             std::move(virtual_columns));
}

unique_ptr<LogicalOperator> PlanIdentityQuery(Connection &con, const string &sql) {
	Parser parser;
	parser.ParseQuery(sql);
	REQUIRE(parser.statements.size() == 1);
	Planner planner(*con.context);
	planner.CreatePlan(std::move(parser.statements[0]));
	return std::move(planner.plan);
}

LogicalGet *FindGet(LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_GET) {
		return &op.Cast<LogicalGet>();
	}
	for (auto &child : op.children) {
		auto result = FindGet(*child);
		if (result) {
			return result;
		}
	}
	return nullptr;
}

} // namespace

TEST_CASE("Declared scan identities fail closed on malformed capabilities", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);

	auto missing_callback = MakeIdentityGet(nullptr);
	REQUIRE(!DeclaredScanIdentity::TryGet(*con.context, *missing_callback));
	auto empty = MakeIdentityGet(EmptyIdentityColumns);
	REQUIRE(!DeclaredScanIdentity::TryGet(*con.context, *empty));
	auto duplicate = MakeIdentityGet(DuplicateIdentityColumns);
	REQUIRE(!DeclaredScanIdentity::TryGet(*con.context, *duplicate));
	auto missing_column = MakeIdentityGet(MissingIdentityColumns, false);
	REQUIRE(!DeclaredScanIdentity::TryGet(*con.context, *missing_column));
	auto invalid_metadata = MakeIdentityGet(CompositeIdentityColumns);
	invalid_metadata->virtual_columns.find(MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER)->second.type =
	    LogicalType();
	REQUIRE(!DeclaredScanIdentity::TryGet(*con.context, *invalid_metadata));
	auto physical = MakeIdentityGet(PhysicalIdentityColumns);
	physical->virtual_columns.emplace(0, TableColumn(Identifier("illegal_physical"), LogicalType::BIGINT));
	REQUIRE(!DeclaredScanIdentity::TryGet(*con.context, *physical));
	auto empty_sentinel = MakeIdentityGet(EmptySentinelIdentityColumns);
	empty_sentinel->virtual_columns.emplace(COLUMN_IDENTIFIER_EMPTY,
	                                        TableColumn(Identifier("empty"), LogicalType::BIGINT));
	REQUIRE(!DeclaredScanIdentity::TryGet(*con.context, *empty_sentinel));
	auto table_in_out = MakeIdentityGet(CompositeIdentityColumns);
	table_in_out->children.push_back(make_uniq<LogicalDummyScan>(TableIndex(31)));
	table_in_out->projected_input.push_back(0);
	REQUIRE(!DeclaredScanIdentity::TryGet(*con.context, *table_in_out));
}

TEST_CASE("Declared composite scan identities are inserted and covered completely", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto get = MakeIdentityGet(CompositeIdentityColumns);
	get->AddColumnId(0);
	get->projection_ids.push_back(ProjectionIndex(0));
	get->ResolveOperatorTypes();

	auto identity = DeclaredScanIdentity::TryGet(*con.context, *get);
	REQUIRE(identity);
	REQUIRE(identity->ColumnIds() == vector<column_t> {MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX,
	                                                   MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER});
	auto bindings = DeclaredScanIdentityProjector::EnsureProjectedBindings(*get, *identity);
	REQUIRE(bindings == vector<ColumnBinding> {ColumnBinding(TableIndex(30), ProjectionIndex(1)),
	                                           ColumnBinding(TableIndex(30), ProjectionIndex(2))});
	REQUIRE(get->projection_ids ==
	        vector<ProjectionIndex> {ProjectionIndex(0), ProjectionIndex(1), ProjectionIndex(2)});
	REQUIRE(get->types == vector<LogicalType> {LogicalType::INTEGER, LogicalType::UBIGINT, LogicalType::BIGINT});

	auto payload = ColumnBinding(TableIndex(30), ProjectionIndex(0));
	REQUIRE(identity->CoversBindings(*get, bindings));
	REQUIRE(identity->CoversBindings(*get, {bindings[1], payload, bindings[0]}));
	REQUIRE(!identity->CoversBindings(*get, {bindings[0]}));
	REQUIRE(!identity->CoversBindings(*get, {bindings[1]}));
	REQUIRE(!identity->CoversBindings(*get, {bindings[0], bindings[0]}));
	REQUIRE(!identity->CoversBindings(*get, {ColumnBinding(TableIndex(99), bindings[0].column_index), bindings[1]}));
}

TEST_CASE("Declared identity projection exposes hidden and appends absent components", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto get = MakeIdentityGet(CompositeIdentityColumns);
	get->AddColumnId(MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX);
	get->AddColumnId(0);
	get->projection_ids.push_back(ProjectionIndex(1));
	get->ResolveOperatorTypes();
	get->types[0] = LogicalType::VARCHAR;

	auto identity = DeclaredScanIdentity::TryGet(*con.context, *get);
	REQUIRE(identity);
	REQUIRE(!identity->CoversBindings(
	    *get, {ColumnBinding(TableIndex(30), ProjectionIndex(0)), ColumnBinding(TableIndex(30), ProjectionIndex(2))}));
	auto indexes = DeclaredScanIdentityProjector::EnsureProjected(*get, *identity);
	REQUIRE(indexes == vector<ProjectionIndex> {ProjectionIndex(0), ProjectionIndex(2)});
	REQUIRE(get->projection_ids ==
	        vector<ProjectionIndex> {ProjectionIndex(1), ProjectionIndex(0), ProjectionIndex(2)});
	REQUIRE(get->types == vector<LogicalType> {LogicalType::INTEGER, LogicalType::UBIGINT, LogicalType::BIGINT});

	auto column_ids = get->GetColumnIds();
	auto projection_ids = get->projection_ids;
	auto types = get->types;
	REQUIRE(DeclaredScanIdentityProjector::EnsureProjected(*get, *identity) == indexes);
	REQUIRE(get->GetColumnIds() == column_ids);
	REQUIRE(get->projection_ids == projection_ids);
	REQUIRE(get->types == types);
}

TEST_CASE("Declared identity projection prefers an already visible duplicate", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto get = MakeIdentityGet(CompositeIdentityColumns);
	get->AddColumnId(MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX);
	get->AddColumnId(0);
	get->AddColumnId(MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX);
	get->projection_ids.push_back(ProjectionIndex(1));
	get->projection_ids.push_back(ProjectionIndex(2));
	get->ResolveOperatorTypes();

	auto identity = DeclaredScanIdentity::TryGet(*con.context, *get);
	REQUIRE(identity);
	auto indexes = DeclaredScanIdentityProjector::EnsureProjected(*get, *identity);
	REQUIRE(indexes == vector<ProjectionIndex> {ProjectionIndex(2), ProjectionIndex(3)});
	REQUIRE(get->projection_ids ==
	        vector<ProjectionIndex> {ProjectionIndex(1), ProjectionIndex(2), ProjectionIndex(3)});
}

TEST_CASE("Declared identity certificates cannot be reused across scans", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto source = MakeIdentityGet(CompositeIdentityColumns);
	auto target = MakeIdentityGet(CompositeIdentityColumns);
	auto identity = DeclaredScanIdentity::TryGet(*con.context, *source);
	auto target_identity = DeclaredScanIdentity::TryGet(*con.context, *target);
	REQUIRE(identity);
	REQUIRE(target_identity);
	REQUIRE(identity->HasSameDeclaration(*target_identity));
	REQUIRE(!identity->CoversBindings(*target, {ColumnBinding(TableIndex(30), ProjectionIndex(0)),
	                                            ColumnBinding(TableIndex(30), ProjectionIndex(1))}));
	REQUIRE_THROWS_AS(DeclaredScanIdentityProjector::EnsureProjected(*target, *identity), InternalException);
	REQUIRE(target->GetColumnIds().empty());
	REQUIRE(target->projection_ids.empty());
	REQUIRE(target->types.empty());

	auto reversed = MakeIdentityGet(ReversedCompositeIdentityColumns);
	auto reversed_identity = DeclaredScanIdentity::TryGet(*con.context, *reversed);
	REQUIRE(reversed_identity);
	REQUIRE(!identity->HasSameDeclaration(*reversed_identity));
}

TEST_CASE("Moved declared identity certificates lose authority at the source", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto get = MakeIdentityGet(CompositeIdentityColumns);
	auto identity = DeclaredScanIdentity::TryGet(*con.context, *get);
	REQUIRE(identity);
	DeclaredScanIdentity moved_identity(std::move(*identity));
	REQUIRE_THROWS_AS(DeclaredScanIdentityProjector::EnsureProjected(*get, *identity), InternalException);
	auto bindings = DeclaredScanIdentityProjector::EnsureProjectedBindings(*get, moved_identity);
	REQUIRE(moved_identity.CoversBindings(*get, bindings));
	REQUIRE(!identity->CoversBindings(*get, bindings));
}

TEST_CASE("Declared identity projection validates before mutation", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto get = MakeIdentityGet(CompositeIdentityColumns);
	auto identity = DeclaredScanIdentity::TryGet(*con.context, *get);
	REQUIRE(identity);
	get->AddColumnId(0);
	get->projection_ids.push_back(ProjectionIndex(0));
	get->ResolveOperatorTypes();
	get->virtual_columns.find(MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER)->second.type = LogicalType::VARCHAR;
	auto original_column_ids = get->GetColumnIds();
	auto original_projection_ids = get->projection_ids;
	auto original_types = get->types;

	REQUIRE_THROWS_AS(DeclaredScanIdentityProjector::EnsureProjected(*get, *identity), InternalException);
	REQUIRE(get->GetColumnIds() == original_column_ids);
	REQUIRE(get->projection_ids == original_projection_ids);
	REQUIRE(get->types == original_types);
}

TEST_CASE("Declared identity projection rejects malformed scan maps transactionally", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto get = MakeIdentityGet(CompositeIdentityColumns);
	auto identity = DeclaredScanIdentity::TryGet(*con.context, *get);
	REQUIRE(identity);
	get->AddColumnId(0);
	get->projection_ids.push_back(ProjectionIndex(99));
	auto original_column_ids = get->GetColumnIds();
	auto original_projection_ids = get->projection_ids;
	auto original_types = get->types;

	REQUIRE_THROWS_AS(DeclaredScanIdentityProjector::EnsureProjected(*get, *identity), InternalException);
	REQUIRE(get->GetColumnIds() == original_column_ids);
	REQUIRE(get->projection_ids == original_projection_ids);
	REQUIRE(get->types == original_types);
}

TEST_CASE("Declared identity projection does not reuse a child extraction", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto get = MakeIdentityGet(CompositeIdentityColumns);
	vector<ColumnIndex> child_path;
	child_path.emplace_back(0);
	get->GetMutableColumnIds().emplace_back(MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX, std::move(child_path));
	get->AddColumnId(0);

	auto identity = DeclaredScanIdentity::TryGet(*con.context, *get);
	REQUIRE(identity);
	auto indexes = DeclaredScanIdentityProjector::EnsureProjected(*get, *identity);
	REQUIRE(indexes == vector<ProjectionIndex> {ProjectionIndex(2), ProjectionIndex(3)});
	REQUIRE(get->GetColumnIds()[0].HasChildren());
	REQUIRE(!get->GetColumnIds()[2].HasChildren());
	REQUIRE(!identity->CoversBindings(
	    *get, {ColumnBinding(TableIndex(30), ProjectionIndex(0)), ColumnBinding(TableIndex(30), ProjectionIndex(3))}));
}

TEST_CASE("Declared composite identities propagate as one visible binding set", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto get = MakeIdentityGet(CompositeIdentityColumns);
	get->AddColumnId(0);
	get->projection_ids.push_back(ProjectionIndex(0));
	get->ResolveOperatorTypes();
	auto get_ptr = get.get();
	auto filter = make_uniq<LogicalFilter>();
	filter->projection_map.push_back(ProjectionIndex(0));
	filter->children.push_back(std::move(get));
	unique_ptr<LogicalOperator> root = std::move(filter);

	auto identity = DeclaredScanIdentity::TryGet(*con.context, *get_ptr);
	REQUIRE(identity);
	vector<ColumnBinding> visible;
	REQUIRE(DeclaredScanIdentityProjector::EnsureVisible(root, *get_ptr, *identity, visible));
	REQUIRE(visible == vector<ColumnBinding> {ColumnBinding(TableIndex(30), ProjectionIndex(1)),
	                                          ColumnBinding(TableIndex(30), ProjectionIndex(2))});
	REQUIRE(root->Cast<LogicalFilter>().projection_map ==
	        vector<ProjectionIndex> {ProjectionIndex(0), ProjectionIndex(1), ProjectionIndex(2)});
}

TEST_CASE("Declared identity visibility rolls back before semantic barriers", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto get = MakeIdentityGet(CompositeIdentityColumns);
	get->AddColumnId(0);
	get->projection_ids.push_back(ProjectionIndex(0));
	get->ResolveOperatorTypes();
	auto get_ptr = get.get();
	auto identity = DeclaredScanIdentity::TryGet(*con.context, *get_ptr);
	REQUIRE(identity);
	auto column_ids = get_ptr->GetColumnIds();
	auto projection_ids = get_ptr->projection_ids;
	auto types = get_ptr->types;
	auto distinct = make_uniq<LogicalDistinct>(DistinctType::DISTINCT);
	distinct->children.push_back(std::move(get));
	unique_ptr<LogicalOperator> root = std::move(distinct);

	vector<ColumnBinding> visible {ColumnBinding(TableIndex(99), ProjectionIndex(99))};
	REQUIRE(!DeclaredScanIdentityProjector::EnsureVisible(root, *get_ptr, *identity, visible));
	REQUIRE(visible.empty());
	REQUIRE(get_ptr->GetColumnIds() == column_ids);
	REQUIRE(get_ptr->projection_ids == projection_ids);
	REQUIRE(get_ptr->types == types);
}

TEST_CASE("DuckDB table scans declare their real row identity", "[optimizer][scan_identity]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("CREATE TABLE identity_source(i INTEGER)"));

	con.context->transaction.BeginTransaction();
	auto plan = PlanIdentityQuery(con, "SELECT i FROM identity_source");
	auto get = FindGet(*plan);
	REQUIRE(get);
	auto identity = DeclaredScanIdentity::TryGet(*con.context, *get);
	REQUIRE(identity);
	REQUIRE(identity->ColumnIds() == vector<column_t> {COLUMN_IDENTIFIER_ROW_ID});
	REQUIRE(identity->Columns().size() == 1);
	REQUIRE(identity->Columns()[0].type == LogicalType::ROW_TYPE);
	con.context->transaction.Commit();
}

} // namespace duckdb
