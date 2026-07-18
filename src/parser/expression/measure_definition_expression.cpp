//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/parser/expression/measure_definition_expression.cpp
//
//===----------------------------------------------------------------------===//

#include "duckdb/parser/expression/measure_definition_expression.hpp"

#include "duckdb/parser/parsed_expression_iterator.hpp"

namespace duckdb {

void MeasureDefinitionExpression::ForkDefinitionLineage() {
	definition_key = definition_key.ForkDefinition();
}

void MeasureDefinitionExpression::ForkLineagesInExpression(ParsedExpression &expression) {
	if (expression.GetExpressionClass() == ExpressionClass::MEASURE_DEFINITION) {
		expression.Cast<MeasureDefinitionExpression>().ForkDefinitionLineage();
	}
	ParsedExpressionIterator::EnumerateChildren(expression,
	                                            [&](ParsedExpression &child) { ForkLineagesInExpression(child); });
}

} // namespace duckdb
