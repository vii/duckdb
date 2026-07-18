//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/measure_state_pushdown.cpp
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/measure_state_pushdown.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "measure_state_pushdown_internal.hpp"

namespace duckdb {

namespace {

//! Pre-order traversal preserves the exact canonical A/D boundary. Binding
//! replacements stay inside the pass and are published only to ancestors.
class MeasureStatePushdownTraversal : public LogicalOperatorVisitor {
public:
	explicit MeasureStatePushdownTraversal(Optimizer &optimizer_p) : optimizer(optimizer_p) {
	}

	void VisitOperator(unique_ptr<LogicalOperator> &op) override {
		auto result = measure_state::TryOptimizeCandidate(optimizer, std::move(op));
		op = std::move(result.plan);
		if (result.rewritten) {
			MergeReplacements(result.binding_remap);
			rewrite_count++;
			return;
		}
		auto before = rewrite_count;
		LogicalOperatorVisitor::VisitOperator(op);
		if (before != rewrite_count) {
			op->types.clear();
			op->has_estimated_cardinality = false;
		}
	}

private:
	void MergeReplacements(const LogicalColumnFlow::BindingMap &source) {
		for (auto &table : source) {
			for (auto &column : table.second) {
				auto &target = replacements[table.first][column.first];
				if (target.table_index.IsValid() && target != column.second) {
					throw InternalException("Measure state pushdown produced conflicting binding replacements");
				}
				target = column.second;
			}
		}
	}

	unique_ptr<Expression> VisitReplace(BoundColumnRefExpression &expression,
	                                    unique_ptr<Expression> *expression_ptr) override {
		expression.BindingMutable() = LogicalColumnFlow::RemapBinding(expression.Binding(), replacements);
		return nullptr;
	}

private:
	Optimizer &optimizer;
	LogicalColumnFlow::BindingMap replacements;
	idx_t rewrite_count = 0;
};

} // namespace

void MeasureStatePushdown::Optimize(Optimizer &optimizer, unique_ptr<LogicalOperator> &plan) {
	MeasureStatePushdownTraversal traversal(optimizer);
	traversal.VisitOperator(plan);
}

} // namespace duckdb
