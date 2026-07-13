//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/measure_state_pushdown.hpp
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/planner/logical_operator.hpp"

namespace duckdb {

class LogicalOperator;
class Optimizer;

//! Whole-plan facade for the optional producer-side native aggregate-state
//! alternative. Proof, costing, construction, traversal and binding repair are
//! private; unsupported or uneconomic subtrees retain the canonical D/A plan.
class MeasureStatePushdown {
public:
	static void Optimize(Optimizer &optimizer, unique_ptr<LogicalOperator> &plan);
};

} // namespace duckdb
