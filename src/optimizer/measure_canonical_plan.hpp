//===----------------------------------------------------------------------===//
//                         DuckDB
//
// src/optimizer/measure_canonical_plan.hpp
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

namespace duckdb {

class ClientContext;

//! Private construction and recognition contract for the correctness-critical
//! aggregate nodes in canonical measure plans.
class CanonicalMeasurePlan {
public:
	static unique_ptr<BoundAggregateExpression> BindCarrier(ClientContext &context, const LogicalType &type,
	                                                        const ColumnBinding &source, const ColumnBinding &presence);
	static unique_ptr<BoundAggregateExpression> BindPresence(ClientContext &context, const ColumnBinding &presence);

	static bool IsCarrier(const BoundAggregateExpression &aggregate, const ColumnBinding &presence,
	                      ColumnBinding &source);
	static bool IsPresence(const BoundAggregateExpression &aggregate, const ColumnBinding &presence);
};

} // namespace duckdb
