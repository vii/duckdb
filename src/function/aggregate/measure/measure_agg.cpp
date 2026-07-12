#include "duckdb/function/aggregate/measure_functions.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/extra_type_info.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/planner/expression/bound_measure_context_shift_expression.hpp"

namespace duckdb {

namespace {

struct MeasureAggState {};

struct MeasureAggOperation {
	template <class STATE>
	static void Initialize(STATE &state) {
	}

	template <class INPUT_TYPE, class STATE, class OP>
	static void ConstantOperation(STATE &state, const INPUT_TYPE &input, AggregateUnaryInput &unary_input,
	                              idx_t count) {
		throw InternalException("MEASURE_AGG must be lowered before execution");
	}

	template <class INPUT_TYPE, class STATE, class OP>
	static void Operation(STATE &state, const INPUT_TYPE &input, AggregateUnaryInput &unary_input) {
		throw InternalException("MEASURE_AGG must be lowered before execution");
	}

	template <class STATE, class OP>
	static void Combine(const STATE &source, STATE &target, AggregateInputData &input) {
		throw InternalException("MEASURE_AGG must be lowered before execution");
	}

	template <class TARGET_TYPE, class STATE>
	static void Finalize(STATE &state, TARGET_TYPE &target, AggregateFinalizeData &finalize_data) {
		throw InternalException("MEASURE_AGG must be lowered before execution");
	}

	static bool IgnoreNull() {
		throw InternalException("MEASURE_AGG must be lowered before execution");
	}
};

const LogicalType &MeasureArgumentType(const Expression &argument) {
	if (argument.GetExpressionClass() != ExpressionClass::BOUND_MEASURE_CONTEXT_SHIFT) {
		return argument.GetReturnType();
	}
	auto &shift = argument.Cast<BoundMeasureContextShiftExpression>();
	return shift.Child().GetReturnType();
}

unique_ptr<FunctionData> BindMeasureAgg(BindAggregateFunctionInput &input) {
	auto &function = input.GetBoundFunction();
	auto &arguments = input.GetArguments();
	if (arguments.size() != 1 || MeasureArgumentType(*arguments[0]).id() != LogicalTypeId::MEASURE_TYPE) {
		throw BinderException("MEASURE_AGG expects one MEASURE argument");
	}

	// Keep AT (...) in the aggregate's expression tree. Generic visitors copy,
	// serialize and remap that node and every modifier expression.
	auto input_type = arguments[0]->GetReturnType();
	auto output_type = MeasureTypeInfo::MeasureOutputType(MeasureArgumentType(*arguments[0]));
	auto name = function.GetName();
	auto implementation = AggregateFunction::UnaryAggregate<MeasureAggState, int32_t, int32_t, MeasureAggOperation>(
	    input_type, output_type, FunctionNullHandling::DEFAULT_NULL_HANDLING);
	implementation.SetName(std::move(name));
	implementation.SetBindCallback(BindMeasureAgg);
	implementation.SetDistinctDependent(AggregateDistinctDependent::NOT_DISTINCT_DEPENDENT);
	function.ReplaceImplementation(implementation);
	function.GetArguments()[0] = input_type;
	function.SetReturnType(output_type);
	return nullptr;
}

} // namespace

AggregateFunctionSet MeasureAggFun::GetFunctions() {
	AggregateFunctionSet result(Name);
	result.AddFunction(AggregateFunction({LogicalType::ANY}, LogicalType::ANY, nullptr, nullptr, nullptr, nullptr,
	                                     nullptr, FunctionNullHandling::DEFAULT_NULL_HANDLING,
	                                     AggregateFunction::NoClusterUpdate(), BindMeasureAgg));
	return result;
}

bool MeasureAggFun::IsFunction(const BoundAggregateFunction &function) {
	return function.GetBindCallback() == BindMeasureAgg;
}

} // namespace duckdb
