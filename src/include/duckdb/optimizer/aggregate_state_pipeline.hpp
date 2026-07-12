//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/aggregate_state_pipeline.hpp
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

namespace duckdb {

class ClientContext;

//! Canonical binding helpers for an aggregate-state pipeline.
//! Callers prove legality and choose operator placement before using this class.
//! Build copies the approved aggregate and binds its state producer; the combine
//! and finalize helpers only bind expressions and apply no rewrite policy.
class AggregateStatePipeline {
public:
	static AggregateStatePipeline Build(const BoundAggregateExpression &aggregate);

	bool HasAggregateState() const;
	const LogicalType &StateType() const;
	const LogicalType &ResultType() const;
	//! Packed inline bytes per aggregate state. Variable-size allocations, when
	//! present, are not included.
	idx_t StateSize() const;

	//! Take the state producer exactly once.
	unique_ptr<BoundAggregateExpression> TakeProducer();

	static unique_ptr<BoundAggregateExpression> BindCombine(ClientContext &context, unique_ptr<Expression> state);
	static unique_ptr<BoundAggregateExpression>
	TryBindRepeatedCombine(ClientContext &context, unique_ptr<Expression> state, unique_ptr<Expression> repeat_count);
	static unique_ptr<Expression> BindFinalize(ClientContext &context, unique_ptr<Expression> state);

private:
	AggregateStatePipeline() = default;

	LogicalType state_type;
	LogicalType result_type;
	idx_t state_size = 0;
	unique_ptr<BoundAggregateExpression> producer;
};

} // namespace duckdb
