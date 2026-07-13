#include "catch.hpp"
#include "test_helpers.hpp"

#include "duckdb.hpp"
#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/optimizer/measure_aggregate_call.hpp"
#include "duckdb/optimizer/measure_invocation_preparer.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_join.hpp"

#include <type_traits>

namespace duckdb {

namespace {

struct MeasureNonSerializableBindData : public TableFunctionData {
	unique_ptr<FunctionData> Copy() const override {
		throw InternalException("MeasureNonSerializableBindData cannot be copied");
	}

	bool Equals(const FunctionData &) const override {
		return false;
	}

	bool SupportStatementCache() const override {
		return false;
	}
};

idx_t measure_nonserial_bind_count = 0;

unique_ptr<FunctionData> BindMeasureNonSerializable(ClientContext &, TableFunctionBindInput &,
                                                    vector<LogicalType> &return_types, vector<string> &names) {
	measure_nonserial_bind_count++;
	if (measure_nonserial_bind_count > 1) {
		throw NotImplementedException("measure_nonserial_tf cannot recreate its live bind state");
	}
	return_types = {LogicalType::INTEGER, LogicalType::INTEGER};
	names = {"yr", "revenue"};
	return make_uniq<MeasureNonSerializableBindData>();
}

void ExecuteMeasureNonSerializable(ClientContext &, TableFunctionInput &, DataChunk &output) {
	output.SetChildCardinality(0);
}

virtual_column_map_t MeasureNonSerializableVirtualColumns(ClientContext &, optional_ptr<FunctionData>) {
	virtual_column_map_t result;
	result.emplace(MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX,
	               TableColumn(Identifier("producer_partition"), LogicalType::UBIGINT));
	result.emplace(MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER,
	               TableColumn(Identifier("producer_row"), LogicalType::BIGINT));
	return result;
}

vector<column_t> MeasureNonSerializableIdentity(ClientContext &, optional_ptr<FunctionData>) {
	return {MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX, MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER};
}

void RegisterMeasureNonSerializableTableFunction(DuckDB &db) {
	measure_nonserial_bind_count = 0;
	TableFunction function("measure_nonserial_tf", {}, ExecuteMeasureNonSerializable, BindMeasureNonSerializable);
	function.get_virtual_columns = MeasureNonSerializableVirtualColumns;
	function.get_row_id_columns = MeasureNonSerializableIdentity;

	ExtensionInfo extension_info {};
	ExtensionActiveLoad load_info {*db.instance, extension_info, "measure_test_extension", ""};
	ExtensionLoader loader {load_info};
	loader.RegisterFunction(function);
}

static_assert(!std::is_default_constructible<MeasureProducerIdentity>::value,
              "producer identities require preparation proof");
static_assert(!std::is_constructible<MeasureProducerIdentity, TableIndex, TableIndex, vector<column_t>,
                                     vector<LogicalType>>::value,
              "arbitrary binding tuples cannot become producer identities");

unique_ptr<LogicalOperator> PlanMeasurePreparationQuery(Connection &con, const string &sql) {
	Parser parser;
	parser.ParseQuery(sql);
	REQUIRE(parser.statements.size() == 1);
	auto binder = Binder::CreateBinder(*con.context);
	auto bound = binder->Bind(*parser.statements[0]);
	return std::move(bound.plan);
}

unique_ptr<LogicalOperator> *FindMeasurePreparationAggregateOwner(unique_ptr<LogicalOperator> &op) {
	if (op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		auto &aggregate = op->Cast<LogicalAggregate>();
		for (auto &expression : aggregate.expressions) {
			if (MeasureAggregateCall::TryGet(*expression)) {
				return &op;
			}
		}
	}
	for (auto &child : op->children) {
		auto result = FindMeasurePreparationAggregateOwner(child);
		if (result) {
			return result;
		}
	}
	return nullptr;
}

LogicalJoin *FindMeasurePreparationJoin(LogicalOperator &op) {
	switch (op.type) {
	case LogicalOperatorType::LOGICAL_JOIN:
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
	case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		return &op.Cast<LogicalJoin>();
	default:
		break;
	}
	for (auto &child : op.children) {
		auto result = FindMeasurePreparationJoin(*child);
		if (result) {
			return result;
		}
	}
	return nullptr;
}

LogicalGet *FindMeasurePreparationGet(LogicalOperator &op) {
	if (op.type == LogicalOperatorType::LOGICAL_GET) {
		return &op.Cast<LogicalGet>();
	}
	for (auto &child : op.children) {
		auto result = FindMeasurePreparationGet(*child);
		if (result) {
			return result;
		}
	}
	return nullptr;
}

bool OutputsBinding(LogicalOperator &op, const ColumnBinding &binding) {
	for (auto &output : op.GetColumnBindings()) {
		if (output == binding) {
			return true;
		}
	}
	return false;
}

string PrepareParquetFile(Connection &con) {
	auto path = TestCreatePath("measure_invocation_preparer.parquet");
	TestDeleteFile(path);
	REQUIRE_NO_FAIL(con.Query("COPY (SELECT 2023 + (i % 2)::INTEGER AS yr, i::INTEGER AS revenue "
	                          "FROM range(4) t(i)) TO '" +
	                          path + "' (FORMAT PARQUET)"));
	return path;
}

void RequireTruePresence(LogicalOperator &input, const ColumnBinding &presence) {
	auto resolved = LogicalColumnFlow::ResolveBinding(presence, input);
	REQUIRE(resolved);
	REQUIRE(resolved->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT);
	REQUIRE(resolved->Cast<BoundConstantExpression>().GetValue() == Value::BOOLEAN(true));
}

} // namespace

TEST_CASE("Measure invocation preparation exposes one composite producer grain", "[optimizer][measure][prepare]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareParquetFile(con);

	con.context->transaction.BeginTransaction();
	auto plan = PlanMeasurePreparationQuery(con, "SELECT yr, "
	                                             "measure_agg(total) FILTER (WHERE yr > 2020), "
	                                             "measure_agg(total AT (SET yr = yr - 1)) "
	                                             "FILTER (WHERE yr > 2020) "
	                                             "FROM (SELECT yr, MEASURE total:sum(revenue) "
	                                             "      FROM read_parquet('" +
	                                                 path + "')) s GROUP BY yr");
	auto aggregate_owner = FindMeasurePreparationAggregateOwner(plan);
	REQUIRE(aggregate_owner);
	auto aggregate = &(*aggregate_owner)->Cast<LogicalAggregate>();
	auto original_input = aggregate->children[0].get();

	string error;
	unique_ptr<LogicalOperator> unprepared;
	auto prepared = PreparedMeasureAggregate::TryTake(*con.context, std::move(*aggregate_owner), unprepared, error);
	REQUIRE(prepared);
	REQUIRE(!unprepared);
	REQUIRE(error.empty());
	REQUIRE(!*aggregate_owner);
	REQUIRE(&prepared->Input() == original_input);
	REQUIRE(prepared->Banks().size() == 1);
	REQUIRE(prepared->Calls().size() == 2);
	REQUIRE(prepared->Groups().size() == 1);

	auto &bank = prepared->Banks()[0];
	REQUIRE(bank.Producer().Components() == vector<column_t> {MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX,
	                                                          MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER});
	REQUIRE(bank.Producer().Types() == vector<LogicalType> {LogicalType::UBIGINT, LogicalType::BIGINT});
	REQUIRE(bank.Identity().size() == 2);
	REQUIRE(bank.Presence().table_index.IsValid());

	auto &current = prepared->Calls()[0];
	auto &prior = prepared->Calls()[1];
	REQUIRE(current.OutputSlot() == 0);
	REQUIRE(prior.OutputSlot() == 1);
	REQUIRE(current.BankIndex() == 0);
	REQUIRE(prior.BankIndex() == 0);
	REQUIRE(current.OutputType() == LogicalType::HUGEINT);
	REQUIRE(prior.OutputType() == LogicalType::HUGEINT);
	REQUIRE(current.Filter());
	REQUIRE(prior.Filter());
	REQUIRE(current.ContextModifiers().empty());
	REQUIRE(prior.ContextModifiers().size() == 1);
	REQUIRE(prior.ContextModifiers()[0].kind == MeasureContextModifierKind::SET);

	auto &input = *original_input;
	for (auto &binding : bank.Identity()) {
		REQUIRE(OutputsBinding(input, binding));
	}
	REQUIRE(OutputsBinding(input, bank.Presence()));
	RequireTruePresence(input, bank.Presence());
	vector<ColumnBinding> definition_bindings;
	LogicalColumnFlow::CollectExpressionBindings(current.Definition(), definition_bindings);
	REQUIRE(!definition_bindings.empty());
	for (auto &binding : definition_bindings) {
		REQUIRE(OutputsBinding(input, binding));
	}
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

TEST_CASE("Measure preparation does not require serializable scan bind data", "[optimizer][measure][prepare]") {
	DuckDB db(nullptr);
	Connection con(db);
	RegisterMeasureNonSerializableTableFunction(db);

	con.context->transaction.BeginTransaction();
	auto plan = PlanMeasurePreparationQuery(con, "SELECT yr, measure_agg(total) "
	                                             "FROM (SELECT yr, MEASURE total:sum(revenue) "
	                                             "      FROM measure_nonserial_tf()) s GROUP BY yr");
	auto aggregate_owner = FindMeasurePreparationAggregateOwner(plan);
	REQUIRE(aggregate_owner);
	auto aggregate = &(*aggregate_owner)->Cast<LogicalAggregate>();
	auto input = aggregate->children[0].get();
	auto get = FindMeasurePreparationGet(*input);
	REQUIRE(get);
	auto bind_data = get->bind_data.get();
	REQUIRE_THROWS(input->Copy(*con.context));

	{
		string error;
		unique_ptr<LogicalOperator> unprepared;
		auto prepared = PreparedMeasureAggregate::TryTake(*con.context, std::move(*aggregate_owner), unprepared, error);
		REQUIRE(prepared);
		REQUIRE(!unprepared);
		REQUIRE(error.empty());
		REQUIRE(&prepared->Input() == input);
		REQUIRE(!*aggregate_owner);
		REQUIRE(FindMeasurePreparationGet(*input) == get);
		REQUIRE(get->bind_data.get() == bind_data);
		REQUIRE(prepared->Banks().size() == 1);
		REQUIRE(prepared->Banks()[0].Identity().size() == 2);
	}

	con.context->transaction.Commit();
}

TEST_CASE("Prepared producer identity may repeat after the definition boundary", "[optimizer][measure][prepare]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareParquetFile(con);

	con.context->transaction.BeginTransaction();
	auto plan = PlanMeasurePreparationQuery(con, "SELECT yr, measure_agg(total) "
	                                             "FROM (SELECT yr, MEASURE total:sum(revenue) "
	                                             "      FROM read_parquet('" +
	                                                 path + "')) s CROSS JOIN range(2) d(i) GROUP BY yr");
	auto aggregate_owner = FindMeasurePreparationAggregateOwner(plan);
	REQUIRE(aggregate_owner);
	auto input = (*aggregate_owner)->Cast<LogicalAggregate>().children[0].get();
	string error;
	unique_ptr<LogicalOperator> unprepared;
	auto prepared = PreparedMeasureAggregate::TryTake(*con.context, std::move(*aggregate_owner), unprepared, error);
	REQUIRE(prepared);
	REQUIRE(!unprepared);
	REQUIRE(error.empty());
	REQUIRE(!*aggregate_owner);
	REQUIRE(prepared->Banks().size() == 1);
	auto &bank = prepared->Banks()[0];
	REQUIRE(!LogicalColumnFlow::CanProveStrictKey(*con.context, *input, bank.Identity()));
	RequireTruePresence(*input, bank.Presence());
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

TEST_CASE("Different aggregate definitions at one producer boundary share its bank", "[optimizer][measure][prepare]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareParquetFile(con);

	con.context->transaction.BeginTransaction();
	auto plan = PlanMeasurePreparationQuery(con, "SELECT measure_agg(total), measure_agg(mean_revenue), "
	                                             "       measure_agg(first_revenue) "
	                                             "FROM (SELECT MEASURE total:sum(revenue::DOUBLE), "
	                                             "             MEASURE mean_revenue:avg(revenue), "
	                                             "             MEASURE first_revenue:first(revenue) "
	                                             "      FROM read_parquet('" +
	                                                 path + "')) s");
	auto aggregate_owner = FindMeasurePreparationAggregateOwner(plan);
	REQUIRE(aggregate_owner);
	string error;
	unique_ptr<LogicalOperator> unprepared;
	auto prepared = PreparedMeasureAggregate::TryTake(*con.context, std::move(*aggregate_owner), unprepared, error);
	REQUIRE(prepared);
	REQUIRE(!unprepared);
	REQUIRE(error.empty());
	REQUIRE(prepared->Banks().size() == 1);
	REQUIRE(prepared->Calls().size() == 3);
	for (auto &call : prepared->Calls()) {
		REQUIRE(call.BankIndex() == 0);
	}
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

TEST_CASE("Separate producer scans retain separate measure banks", "[optimizer][measure][prepare]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareParquetFile(con);

	con.context->transaction.BeginTransaction();
	auto plan = PlanMeasurePreparationQuery(con, "SELECT measure_agg(a.total), measure_agg(b.total) "
	                                             "FROM (SELECT MEASURE total:sum(revenue) "
	                                             "      FROM read_parquet('" +
	                                                 path +
	                                                 "')) a "
	                                                 "CROSS JOIN (SELECT MEASURE total:sum(revenue) "
	                                                 "            FROM read_parquet('" +
	                                                 path + "')) b");
	auto aggregate_owner = FindMeasurePreparationAggregateOwner(plan);
	REQUIRE(aggregate_owner);
	string error;
	unique_ptr<LogicalOperator> unprepared;
	auto prepared = PreparedMeasureAggregate::TryTake(*con.context, std::move(*aggregate_owner), unprepared, error);
	REQUIRE(prepared);
	REQUIRE(!unprepared);
	REQUIRE(error.empty());
	REQUIRE(prepared->Banks().size() == 2);
	REQUIRE(prepared->Calls().size() == 2);
	REQUIRE(prepared->Calls()[0].BankIndex() != prepared->Calls()[1].BankIndex());
	REQUIRE(prepared->Banks()[0].Producer().SourceScan() != prepared->Banks()[1].Producer().SourceScan());
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

TEST_CASE("Producer presence is projected below outer-join null extension", "[optimizer][measure][prepare]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareParquetFile(con);

	con.context->transaction.BeginTransaction();
	auto plan = PlanMeasurePreparationQuery(con, "SELECT d.yr, measure_agg(s.total) "
	                                             "FROM (VALUES (2023), (2024)) d(yr) "
	                                             "LEFT JOIN (SELECT yr, MEASURE total:sum(revenue) "
	                                             "           FROM read_parquet('" +
	                                                 path + "')) s ON d.yr = s.yr GROUP BY d.yr");
	auto aggregate_owner = FindMeasurePreparationAggregateOwner(plan);
	REQUIRE(aggregate_owner);
	auto input = (*aggregate_owner)->Cast<LogicalAggregate>().children[0].get();
	string error;
	unique_ptr<LogicalOperator> unprepared;
	auto prepared = PreparedMeasureAggregate::TryTake(*con.context, std::move(*aggregate_owner), unprepared, error);
	REQUIRE(prepared);
	REQUIRE(!unprepared);
	REQUIRE(error.empty());
	auto join = FindMeasurePreparationJoin(*input);
	REQUIRE(join);
	REQUIRE(join->join_type == JoinType::LEFT);
	auto presence = prepared->Banks()[0].Presence();
	REQUIRE(OutputsBinding(*join->children[1], presence));
	REQUIRE(OutputsBinding(*join, presence));
	RequireTruePresence(*input, presence);
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

TEST_CASE("Failed measure preparation leaves its source plan untouched", "[optimizer][measure][prepare]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto path = PrepareParquetFile(con);

	con.context->transaction.BeginTransaction();
	auto plan = PlanMeasurePreparationQuery(con, "SELECT measure_agg(total) FROM ("
	                                             "SELECT MEASURE total:sum(revenue) "
	                                             "FROM read_parquet('" +
	                                                 path + "') p CROSS JOIN range(2) d(i)) s");
	auto aggregate_owner = FindMeasurePreparationAggregateOwner(plan);
	REQUIRE(aggregate_owner);
	auto aggregate = &(*aggregate_owner)->Cast<LogicalAggregate>();
	auto original_input = aggregate->children[0]->ToString();
	auto original_bindings = aggregate->children[0]->GetColumnBindings();
	string error;
	unique_ptr<LogicalOperator> unprepared;
	auto prepared = PreparedMeasureAggregate::TryTake(*con.context, std::move(*aggregate_owner), unprepared, error);
	REQUIRE(!prepared);
	REQUIRE(unprepared);
	REQUIRE(StringUtil::Contains(error, "can duplicate its source before the definition boundary"));
	*aggregate_owner = std::move(unprepared);
	aggregate = &(*aggregate_owner)->Cast<LogicalAggregate>();
	REQUIRE(aggregate->children[0]->ToString() == original_input);
	REQUIRE(aggregate->children[0]->GetColumnBindings() == original_bindings);

	auto order_dependent_plan = PlanMeasurePreparationQuery(con, "SELECT measure_agg(total) FROM ("
	                                                             "SELECT MEASURE total:first(revenue) "
	                                                             "FROM read_parquet('" +
	                                                                 path + "')) s");
	auto order_dependent_owner = FindMeasurePreparationAggregateOwner(order_dependent_plan);
	REQUIRE(order_dependent_owner);
	error.clear();
	unprepared.reset();
	REQUIRE(PreparedMeasureAggregate::TryTake(*con.context, std::move(*order_dependent_owner), unprepared, error));
	REQUIRE(!unprepared);
	REQUIRE(error.empty());

	auto volatile_plan = PlanMeasurePreparationQuery(con, "SELECT measure_agg(total), measure_agg(total) "
	                                                      "FILTER (WHERE random() > 0.5) FROM ("
	                                                      "SELECT MEASURE total:sum(revenue) "
	                                                      "FROM read_parquet('" +
	                                                          path + "')) s");
	auto volatile_owner = FindMeasurePreparationAggregateOwner(volatile_plan);
	REQUIRE(volatile_owner);
	auto volatile_aggregate = &(*volatile_owner)->Cast<LogicalAggregate>();
	auto volatile_input = volatile_aggregate->children[0].get();
	auto volatile_input_plan = volatile_input->ToString();
	auto volatile_input_bindings = volatile_input->GetColumnBindings();
	error.clear();
	unprepared.reset();
	REQUIRE(!PreparedMeasureAggregate::TryTake(*con.context, std::move(*volatile_owner), unprepared, error));
	REQUIRE(unprepared);
	REQUIRE(StringUtil::Contains(error, "invocation filter must be stable"));
	*volatile_owner = std::move(unprepared);
	volatile_aggregate = &(*volatile_owner)->Cast<LogicalAggregate>();
	REQUIRE(volatile_aggregate->children[0].get() == volatile_input);
	REQUIRE(volatile_input->ToString() == volatile_input_plan);
	REQUIRE(volatile_input->GetColumnBindings() == volatile_input_bindings);
	con.context->transaction.Commit();
	TestDeleteFile(path);
}

} // namespace duckdb
