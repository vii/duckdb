//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/measure_aggregate_lowering.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"

namespace duckdb {

class Binder;
class ClientContext;
class LogicalOperator;

//! Mandatory semantic lowering for planner-only measure aggregates. The
//! lowering emits only ordinary logical operators and does not depend on the
//! optional optimizer pipeline being enabled.
class MeasureAggregateLowering {
public:
	static void Rewrite(ClientContext &context, Binder &binder, unique_ptr<LogicalOperator> &plan);
};

} // namespace duckdb
