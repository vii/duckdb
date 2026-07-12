#include "catch.hpp"

#include "duckdb/parser/expression/measure_context_shift_expression.hpp"
#include "duckdb/parser/expression/measure_definition_expression.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/statement/select_statement.hpp"

namespace duckdb {

namespace {

unique_ptr<SelectStatement> ParseMeasureSelect(const string &sql) {
	Parser parser;
	parser.ParseQuery(sql);
	REQUIRE(parser.statements.size() == 1);
	REQUIRE(parser.statements[0]->type == StatementType::SELECT_STATEMENT);
	return unique_ptr_cast<SQLStatement, SelectStatement>(std::move(parser.statements[0]));
}

} // namespace

TEST_CASE("Parse measure declarations without reserving MEASURE", "[parser][measure]") {
	auto statement = ParseMeasureSelect("SELECT MEASURE revenue: sum(amount), measure FROM sales");
	auto &select = statement->node->Cast<SelectNode>();
	REQUIRE(select.select_list.size() == 2);

	auto &definition = select.select_list[0]->Cast<MeasureDefinitionExpression>();
	REQUIRE(definition.GetAlias() == "revenue");
	REQUIRE(definition.measure_expression);
	REQUIRE(definition.DefinitionKey().HasLineage());
	REQUIRE(!definition.DefinitionKey().HasInstance());
	REQUIRE(definition.ToString() == "MEASURE revenue: sum(amount)");

	REQUIRE(select.select_list[1]->GetExpressionClass() == ExpressionClass::COLUMN_REF);
}

TEST_CASE("Parse ordered measure context modifiers", "[parser][measure]") {
	auto statement =
	    ParseMeasureSelect("SELECT revenue AT (SET yr = yr - 1, ALL region, WHERE active) AT (ALL) FROM sales");
	auto &select = statement->node->Cast<SelectNode>();
	REQUIRE(select.select_list.size() == 1);

	auto &outer = select.select_list[0]->Cast<MeasureContextShiftExpression>();
	REQUIRE(outer.modifiers.size() == 1);
	REQUIRE(outer.modifiers[0].kind == MeasureContextModifierKind::ALL);
	REQUIRE(!outer.modifiers[0].value);

	auto &inner = outer.child->Cast<MeasureContextShiftExpression>();
	REQUIRE(inner.modifiers.size() == 3);
	REQUIRE(inner.modifiers[0].kind == MeasureContextModifierKind::SET);
	REQUIRE(inner.modifiers[0].dimension == "yr");
	REQUIRE(inner.modifiers[0].value);
	REQUIRE(inner.modifiers[1].kind == MeasureContextModifierKind::ALL_DIMENSION);
	REQUIRE(inner.modifiers[1].dimension == "region");
	REQUIRE(!inner.modifiers[1].value);
	REQUIRE(inner.modifiers[2].kind == MeasureContextModifierKind::WHERE);
	REQUIRE(inner.modifiers[2].dimension.empty());
	REQUIRE(inner.modifiers[2].value);

	auto copy = outer.Copy();
	REQUIRE(outer.Equals(*copy));
}

TEST_CASE("Measure context syntax does not capture AT TIME ZONE", "[parser][measure]") {
	auto statement = ParseMeasureSelect("SELECT ts AT TIME ZONE 'UTC' FROM events");
	auto &select = statement->node->Cast<SelectNode>();
	REQUIRE(select.select_list.size() == 1);
	REQUIRE(select.select_list[0]->GetExpressionClass() != ExpressionClass::MEASURE_CONTEXT_SHIFT);
}

} // namespace duckdb
