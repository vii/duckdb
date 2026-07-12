#include "duckdb/optimizer/aggregate_state_pipeline.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/function/aggregate/distributive_functions.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/function/scalar/generic_common.hpp"
#include "duckdb/function/scalar/system_functions.hpp"

namespace duckdb {

namespace {

void RequireAggregateState(const Expression &state, const char *operation) {
	if (!state.GetReturnType().IsAggregateState()) {
		throw InternalException("Aggregate state pipeline cannot %s non-state type %s", operation,
		                        state.GetReturnType().ToString());
	}
}

} // namespace

AggregateStatePipeline AggregateStatePipeline::Build(const BoundAggregateExpression &aggregate) {
	AggregateStatePipeline result;
	result.result_type = aggregate.GetReturnType();
	auto aggregate_copy = unique_ptr_cast<Expression, BoundAggregateExpression>(aggregate.Copy());
	if (aggregate_copy->Function().HasGetStateTypeCallback()) {
		result.state_size = aggregate_copy->Function().GetStateType(aggregate_copy->BindInfo().get()).total_state_size;
	}
	result.producer = ExportAggregateFunction::Bind(std::move(aggregate_copy));
	result.state_type = result.producer->GetReturnType();
	return result;
}

bool AggregateStatePipeline::HasAggregateState() const {
	return state_type.IsAggregateState();
}

const LogicalType &AggregateStatePipeline::StateType() const {
	return state_type;
}

const LogicalType &AggregateStatePipeline::ResultType() const {
	return result_type;
}

idx_t AggregateStatePipeline::StateSize() const {
	return state_size;
}

unique_ptr<BoundAggregateExpression> AggregateStatePipeline::TakeProducer() {
	if (!producer) {
		throw InternalException("Aggregate state pipeline producer was already taken");
	}
	return std::move(producer);
}

unique_ptr<BoundAggregateExpression> AggregateStatePipeline::BindCombine(ClientContext &context,
                                                                         unique_ptr<Expression> state) {
	RequireAggregateState(*state, "combine");
	vector<unique_ptr<Expression>> children;
	children.push_back(std::move(state));
	FunctionBinder function_binder(context);
	return function_binder.BindAggregateFunction(CombineAggrFun::GetFunction(), std::move(children));
}

unique_ptr<BoundAggregateExpression>
AggregateStatePipeline::TryBindRepeatedCombine(ClientContext &context, unique_ptr<Expression> state,
                                               unique_ptr<Expression> repeat_count) {
	RequireAggregateState(*state, "combine repeatedly");
	vector<unique_ptr<Expression>> children;
	children.push_back(std::move(state));
	children.push_back(std::move(repeat_count));

	auto functions = CombineAggrFun::GetFunctions();
	vector<LogicalType> types;
	for (auto &child : children) {
		types.push_back(child->GetReturnType());
	}
	ErrorData error;
	FunctionBinder function_binder(context);
	auto best_function = function_binder.BindFunction(functions.name, functions, types, error);
	if (!best_function.IsValid()) {
		return nullptr;
	}
	auto &function = functions.GetFunctionByOffset(best_function.GetIndex());
	return function_binder.BindAggregateFunction(function, std::move(children));
}

unique_ptr<Expression> AggregateStatePipeline::BindFinalize(ClientContext &context, unique_ptr<Expression> state) {
	RequireAggregateState(*state, "finalize");
	vector<unique_ptr<Expression>> children;
	children.push_back(std::move(state));
	FunctionBinder function_binder(context);
	return function_binder.BindScalarFunction(FinalizeFun::GetFunction(), std::move(children));
}

} // namespace duckdb
