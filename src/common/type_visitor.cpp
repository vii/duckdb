#include "duckdb/common/type_visitor.hpp"

#include "duckdb/planner/expression.hpp"

namespace duckdb {

LogicalType TypeVisitor::ReconstructMeasureType(const LogicalType &type, LogicalType measure_output_type) {
	const auto &bound_measure_expression = MeasureTypeInfo::BoundMeasureExpression(type);
	return LogicalType::MEASURE_TYPE(measure_output_type, MeasureTypeInfo::MeasureAlias(type),
	                                 bound_measure_expression ? bound_measure_expression->Copy() : nullptr,
	                                 MeasureTypeInfo::DefinitionKey(type));
}

} // namespace duckdb
