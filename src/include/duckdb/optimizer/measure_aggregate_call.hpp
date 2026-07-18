//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/measure_aggregate_call.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/optional.hpp"
#include "duckdb/common/optional_ptr.hpp"
#include "duckdb/planner/column_binding.hpp"

namespace duckdb {

class BoundAggregateExpression;
class Expression;
class LogicalType;
struct BoundMeasureContextModifier;

//! A non-owning view of one bound MEASURE_AGG invocation. AT (...) remains in
//! the ordinary expression tree; this view never moves it into function data.
class MeasureAggregateCall {
public:
	static optional<MeasureAggregateCall> TryGet(const Expression &expression);

	const BoundAggregateExpression &Aggregate() const;
	const LogicalType &MeasureType() const;
	const Expression &Definition() const;
	const vector<BoundMeasureContextModifier> &ContextModifiers() const;
	optional_ptr<const Expression> Filter() const;
	bool GetInputBinding(ColumnBinding &binding) const;

private:
	MeasureAggregateCall(const BoundAggregateExpression &aggregate, const Expression &measure_argument,
	                     const LogicalType &measure_type,
	                     optional_ptr<const vector<BoundMeasureContextModifier>> context_modifiers);

	reference<const BoundAggregateExpression> aggregate;
	reference<const Expression> measure_argument;
	reference<const LogicalType> measure_type;
	optional_ptr<const vector<BoundMeasureContextModifier>> context_modifiers;
};

} // namespace duckdb
