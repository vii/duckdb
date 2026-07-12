//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/late_materialization.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/constants.hpp"
#include "duckdb/optimizer/remove_unused_columns.hpp"

namespace duckdb {
class LogicalOperator;
class LogicalLimit;
class Optimizer;
class DeclaredScanIdentity;

//! Transform
class LateMaterialization : public BaseColumnPruner {
public:
	explicit LateMaterialization(Optimizer &optimizer);

	unique_ptr<LogicalOperator> Optimize(unique_ptr<LogicalOperator> op);

private:
	bool TryLateMaterialization(unique_ptr<LogicalOperator> &op);

	vector<ColumnBinding> ConstructRHS(unique_ptr<LogicalOperator> &op, const DeclaredScanIdentity &identity);

	void ReplaceTopLevelTableIndex(LogicalOperator &op, TableIndex new_index);
	void ReplaceTableReferences(unique_ptr<Expression> &expr, TableIndex new_table_index);
	unique_ptr<Expression> GetExpression(LogicalOperator &op, ProjectionIndex column_index);
	void ReplaceExpressionReferences(LogicalOperator &next_op, unique_ptr<Expression> &expr);
	bool OptimizeLargeLimit(LogicalLimit &limit, idx_t limit_val, bool has_offset);

private:
	Optimizer &optimizer;
	//! The max row count for which we will consider late materialization
	idx_t max_row_count;
};

} // namespace duckdb
