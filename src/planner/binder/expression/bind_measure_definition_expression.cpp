#include "duckdb/parser/expression/measure_definition_expression.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression_binder.hpp"

namespace duckdb {

BindResult ExpressionBinder::BindExpression(MeasureDefinitionExpression &expr, idx_t depth) {
	if (!expr.measure_expression) {
		return BindResult(
		    BinderException::Unsupported(expr, "MEASURE_DEFINITION expression must have a measure expression"));
	}

	// SELECT-list measures are handled by BaseSelectBinder::BindMeasureDefinition so
	// they can expand sibling measure aliases and report both the original and expanded
	// definition. This generic fallback has no SELECT alias context; callers that need
	// alias expansion must route through the SELECT binder.
	auto original_measure_expression = expr.measure_expression->ToString();
	auto &measure_name = expr.GetAlias().GetIdentifierName();
	BindResult result = BindExpression(expr.measure_expression, depth, false);
	if (result.HasError()) {
		return BindResult(StringUtil::Format("Failed to bind measure \"%s\".\nDefinition: MEASURE %s:%s\n"
		                                     "Original error: %s",
		                                     measure_name, measure_name, original_measure_expression,
		                                     result.error.RawMessage()));
	}
	if (result.expression->HasSubquery()) {
		return BindResult(BinderException::Unsupported(expr, "subqueries are not supported in MEASURE definitions"));
	}
	auto definition_key = expr.DefinitionKey().BindNewInstance();
	auto measure_type = LogicalType::MEASURE_TYPE(result.expression->GetReturnType(), measure_name,
	                                              result.expression->Copy(), definition_key);
	return BindResult(make_uniq<BoundConstantExpression>(Value(measure_type)));
}

} // namespace duckdb
