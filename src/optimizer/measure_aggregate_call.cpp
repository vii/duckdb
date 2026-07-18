//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/measure_aggregate_call.cpp
//
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/measure_aggregate_call.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/extra_type_info.hpp"
#include "duckdb/function/aggregate/measure_functions.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_measure_context_shift_expression.hpp"

namespace duckdb {

MeasureAggregateCall::MeasureAggregateCall(const BoundAggregateExpression &aggregate_p,
                                           const Expression &measure_argument_p, const LogicalType &measure_type_p,
                                           optional_ptr<const vector<BoundMeasureContextModifier>> context_modifiers_p)
    : aggregate(aggregate_p), measure_argument(measure_argument_p), measure_type(measure_type_p),
      context_modifiers(context_modifiers_p) {
}

optional<MeasureAggregateCall> MeasureAggregateCall::TryGet(const Expression &expression) {
	if (expression.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
		return nullopt;
	}
	auto &aggregate = expression.Cast<BoundAggregateExpression>();
	if (!MeasureAggFun::IsFunction(aggregate.Function())) {
		return nullopt;
	}
	if (aggregate.GetChildren().size() != 1 || aggregate.BindInfo() || aggregate.IsDistinct() ||
	    (aggregate.GetOrderBys() && !aggregate.GetOrderBys()->orders.empty()) ||
	    aggregate.StateExportMode() != AggregateStateExportMode::NONE) {
		throw InternalException("Malformed planner-only MEASURE_AGG invocation");
	}

	reference<const Expression> argument(*aggregate.GetChildren()[0]);
	optional_ptr<const vector<BoundMeasureContextModifier>> modifiers;
	if (argument.get().GetExpressionClass() == ExpressionClass::BOUND_MEASURE_CONTEXT_SHIFT) {
		auto &shift = argument.get().Cast<BoundMeasureContextShiftExpression>();
		argument = shift.Child();
		modifiers = &shift.Modifiers();
	}
	if (argument.get().GetReturnType().id() != LogicalTypeId::MEASURE_TYPE) {
		throw InternalException("Planner-only MEASURE_AGG lost its nominal measure argument");
	}
	return MeasureAggregateCall(aggregate, argument.get(), argument.get().GetReturnType(), modifiers);
}

const BoundAggregateExpression &MeasureAggregateCall::Aggregate() const {
	return aggregate.get();
}

const LogicalType &MeasureAggregateCall::MeasureType() const {
	return measure_type.get();
}

const Expression &MeasureAggregateCall::Definition() const {
	return *MeasureTypeInfo::BoundMeasureExpression(measure_type.get());
}

const vector<BoundMeasureContextModifier> &MeasureAggregateCall::ContextModifiers() const {
	static const vector<BoundMeasureContextModifier> empty;
	return context_modifiers ? *context_modifiers : empty;
}

optional_ptr<const Expression> MeasureAggregateCall::Filter() const {
	return aggregate.get().GetFilter().get();
}

bool MeasureAggregateCall::GetInputBinding(ColumnBinding &binding) const {
	if (measure_argument.get().GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
		return false;
	}
	binding = measure_argument.get().Cast<BoundColumnRefExpression>().Binding();
	return true;
}

} // namespace duckdb
