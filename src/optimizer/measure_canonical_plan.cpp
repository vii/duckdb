#include "measure_canonical_plan.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/aggregate_function_catalog_entry.hpp"
#include "duckdb/function/aggregate/distributive_function_utils.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"

namespace duckdb {

namespace {

bool CanonicalIsDirectRef(const Expression &expression, ColumnBinding &binding) {
	if (expression.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
		return false;
	}
	binding = expression.Cast<BoundColumnRefExpression>().Binding();
	return true;
}

bool CanonicalIsRefTo(const Expression &expression, const ColumnBinding &binding) {
	ColumnBinding candidate;
	return CanonicalIsDirectRef(expression, candidate) && candidate == binding;
}

} // namespace

unique_ptr<BoundAggregateExpression> CanonicalMeasurePlan::BindCarrier(ClientContext &context, const LogicalType &type,
                                                                       const ColumnBinding &source,
                                                                       const ColumnBinding &presence) {
	FunctionBinder binder(context);
	vector<unique_ptr<Expression>> children;
	children.push_back(make_uniq<BoundColumnRefExpression>(type, source));
	auto filter = make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, presence);
	return binder.BindAggregateFunction(FirstFunctionGetter::GetFunction(type), std::move(children), std::move(filter),
	                                    AggregateType::NON_DISTINCT);
}

unique_ptr<BoundAggregateExpression> CanonicalMeasurePlan::BindPresence(ClientContext &context,
                                                                        const ColumnBinding &presence) {
	auto &entry = Catalog::GetEntry<AggregateFunctionCatalogEntry>(
	    context, QualifiedName(Identifier(SYSTEM_CATALOG), Identifier(DEFAULT_SCHEMA), "bool_or"));
	FunctionBinder binder(context);
	vector<unique_ptr<Expression>> children;
	children.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, presence));
	ErrorData error;
	auto best_function = binder.BindFunction(entry.name, entry.functions, children, {}, error);
	if (!best_function.IsValid()) {
		error.Throw();
	}
	auto function = entry.functions.GetFunctionByOffset(best_function.GetIndex());
	return binder.BindAggregateFunction(function, std::move(children), nullptr, AggregateType::NON_DISTINCT);
}

bool CanonicalMeasurePlan::IsCarrier(const BoundAggregateExpression &aggregate, const ColumnBinding &presence,
                                     ColumnBinding &source) {
	if (aggregate.Function().GetName() != "first" || aggregate.IsDistinct() || aggregate.GetOrderBys() ||
	    aggregate.StateExportMode() != AggregateStateExportMode::NONE || aggregate.GetChildren().size() != 1 ||
	    !aggregate.GetFilter() || !CanonicalIsRefTo(*aggregate.GetFilter(), presence) ||
	    !CanonicalIsDirectRef(*aggregate.GetChildren()[0], source)) {
		return false;
	}
	return aggregate.GetChildren()[0]->GetReturnType() == aggregate.GetReturnType();
}

bool CanonicalMeasurePlan::IsPresence(const BoundAggregateExpression &aggregate, const ColumnBinding &presence) {
	return aggregate.Function().GetName() == "bool_or" && !aggregate.IsDistinct() && !aggregate.GetFilter() &&
	       !aggregate.GetOrderBys() && aggregate.StateExportMode() == AggregateStateExportMode::NONE &&
	       aggregate.GetChildren().size() == 1 && CanonicalIsRefTo(*aggregate.GetChildren()[0], presence) &&
	       aggregate.GetReturnType() == LogicalType::BOOLEAN;
}

} // namespace duckdb
