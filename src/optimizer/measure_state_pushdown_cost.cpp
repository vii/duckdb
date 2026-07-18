//===----------------------------------------------------------------------===//
//                         DuckDB
//
// src/optimizer/measure_state_pushdown_cost.cpp
//
//===----------------------------------------------------------------------===//

#include "measure_state_pushdown_internal.hpp"

#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"

namespace duckdb {
namespace measure_state {

CertifiedStateAtom::CertifiedStateAtom(idx_t output_slot_p, AggregateStatePipeline pipeline_p)
    : output_slot(output_slot_p), pipeline(std::move(pipeline_p)) {
}

namespace {

optional_ptr<LogicalGet> FindGet(LogicalOperator &op, TableIndex table_index) {
	optional_ptr<LogicalGet> result;
	if (op.type == LogicalOperatorType::LOGICAL_GET && op.Cast<LogicalGet>().table_index == table_index) {
		result = &op.Cast<LogicalGet>();
	}
	for (auto &child : op.children) {
		auto candidate = FindGet(*child, table_index);
		if (!candidate) {
			continue;
		}
		if (result && result != candidate) {
			return nullptr;
		}
		result = candidate;
	}
	return result;
}

bool TryCardinality(ClientContext &context, LogicalOperator &op, idx_t &cardinality) {
	if (op.has_estimated_cardinality) {
		cardinality = op.estimated_cardinality;
		return true;
	}
	if (op.type == LogicalOperatorType::LOGICAL_GET) {
		auto &get = op.Cast<LogicalGet>();
		if (!get.function.cardinality) {
			return false;
		}
		auto estimate = get.function.cardinality(context, get.bind_data.get());
		if (!estimate || !estimate->has_estimated_cardinality) {
			return false;
		}
		cardinality = estimate->estimated_cardinality;
		return true;
	}
	if ((op.type == LogicalOperatorType::LOGICAL_PROJECTION || op.type == LogicalOperatorType::LOGICAL_WINDOW ||
	     op.type == LogicalOperatorType::LOGICAL_ORDER_BY) &&
	    op.children.size() == 1) {
		return TryCardinality(context, *op.children[0], cardinality);
	}
	return false;
}

bool TryDistinctCount(ClientContext &context, LogicalOperator &input, const ColumnBinding &binding,
                      idx_t &distinct_count) {
	ColumnBinding source;
	if (!LogicalColumnFlow::TraceBindingLineage(input, binding, source)) {
		return false;
	}
	auto get = FindGet(input, source.table_index);
	if (!get || source.column_index >= get->GetColumnIds().size()) {
		return false;
	}
	auto &column_id = get->GetColumnIds()[source.column_index];
	if (column_id.IsVirtualColumn() || column_id.HasChildren() || !get->bind_data) {
		return false;
	}
	unique_ptr<BaseStatistics> statistics;
	if (get->function.statistics_extended) {
		TableFunctionGetStatisticsInput statistics_input(get->bind_data.get(), column_id);
		statistics = get->function.statistics_extended(context, statistics_input);
	} else if (get->function.statistics) {
		statistics = get->function.statistics(context, get->bind_data.get(), column_id.GetPrimaryIndex());
	}
	if (!statistics || statistics->GetDistinctCount() == 0) {
		return false;
	}
	distinct_count = statistics->GetDistinctCount();
	return true;
}

class MeasureStateCostModel {
public:
	static MeasureStateDecision Evaluate(Optimizer &optimizer, const CanonicalDedupProof &proof) {
		MeasureStateEstimate estimate;
		auto &producer = *proof.join.get().children[proof.producer_child];
		if (!TryCardinality(optimizer.context, producer, estimate.producer_rows) ||
		    !proof.join.get().has_estimated_cardinality) {
			return {MeasureStateDecisionReason::UNKNOWN_CARDINALITY, estimate};
		}
		estimate.join_rows = proof.join.get().estimated_cardinality;
		if (estimate.producer_rows < MINIMUM_PRODUCER_ROWS) {
			return {MeasureStateDecisionReason::SMALL_PRODUCER, estimate};
		}
		if (static_cast<double>(estimate.join_rows) <
		    static_cast<double>(estimate.producer_rows) * MINIMUM_JOIN_RETENTION) {
			return {MeasureStateDecisionReason::LOW_JOIN_RETENTION, estimate};
		}

		vector<ColumnBinding> keys;
		for (auto &key : proof.producer_grain) {
			keys.push_back(key.Binding());
		}
		if (LogicalColumnFlow::CanProveStrictKey(optimizer.context, producer, keys)) {
			return {MeasureStateDecisionReason::PRODUCER_GRAIN_IS_KEY, estimate};
		}

		estimate.producer_groups = 1;
		for (auto &key : proof.producer_grain) {
			idx_t distinct_count;
			if (!TryDistinctCount(optimizer.context, producer, key.Binding(), distinct_count)) {
				return {MeasureStateDecisionReason::UNKNOWN_DISTINCT_COUNT, estimate};
			}
			distinct_count = MinValue(distinct_count, estimate.producer_rows);
			auto remaining = estimate.producer_rows / estimate.producer_groups;
			remaining += estimate.producer_rows % estimate.producer_groups != 0;
			if (estimate.producer_groups >= estimate.producer_rows || distinct_count >= remaining) {
				estimate.producer_groups = estimate.producer_rows;
				break;
			}
			estimate.producer_groups *= distinct_count;
		}
		estimate.producer_groups = MinValue(estimate.producer_groups, estimate.producer_rows);
		if (estimate.producer_groups == 0 ||
		    estimate.producer_rows / estimate.producer_groups < MINIMUM_COLLAPSE_RATIO) {
			return {MeasureStateDecisionReason::LOW_COLLAPSE, estimate};
		}

		auto scaled_join_rows =
		    static_cast<long double>(estimate.join_rows) * estimate.producer_groups / estimate.producer_rows;
		if (scaled_join_rows >= static_cast<long double>(NumericLimits<idx_t>::Maximum())) {
			return {MeasureStateDecisionReason::UNKNOWN_CARDINALITY, estimate};
		}
		estimate.pushed_join_rows = static_cast<idx_t>(scaled_join_rows);
		if (static_cast<long double>(estimate.pushed_join_rows) < scaled_join_rows) {
			estimate.pushed_join_rows++;
		}
		estimate.pushed_join_rows = MaxValue<idx_t>(1, estimate.pushed_join_rows);
		bool has_sibling_group = false;
		for (auto &group : proof.report_groups) {
			auto &ref = group->Cast<BoundColumnRefExpression>();
			auto side = GetBindingSide(proof.join.get(), ref.Binding());
			idx_t distinct_count;
			if ((side != BindingSide::LEFT && side != BindingSide::RIGHT) ||
			    !TryDistinctCount(optimizer.context, *proof.join.get().children[SideIndex(side)], ref.Binding(),
			                      distinct_count)) {
				estimate.report_groups = estimate.pushed_join_rows;
				break;
			}
			has_sibling_group = has_sibling_group || SideIndex(side) != proof.producer_child;
			distinct_count = MinValue(distinct_count, estimate.pushed_join_rows);
			auto remaining = estimate.pushed_join_rows / estimate.report_groups;
			remaining += estimate.pushed_join_rows % estimate.report_groups != 0;
			if (estimate.report_groups >= estimate.pushed_join_rows || distinct_count >= remaining) {
				estimate.report_groups = estimate.pushed_join_rows;
				break;
			}
			estimate.report_groups *= distinct_count;
		}
		if (has_sibling_group && estimate.report_groups < estimate.pushed_join_rows) {
			estimate.report_groups++;
		}
		return {MeasureStateDecisionReason::REWRITE, estimate};
	}

private:
	static constexpr idx_t MINIMUM_PRODUCER_ROWS = 8192;
	static constexpr idx_t MINIMUM_COLLAPSE_RATIO = 8;
	static constexpr double MINIMUM_JOIN_RETENTION = 0.7;
};

bool HasStatePipelineCapability(const BoundAggregateExpression &aggregate) {
	auto &function = aggregate.Function();
	return function.HasStateCombineCallback() && !function.HasStateDestructorCallback() &&
	       function.HasStateSizeCallback() && function.HasStateFinalizeCallback() &&
	       function.HasGetStateTypeCallback() &&
	       function.HasExportAggregateStateCallback() == function.HasImportAggregateStateCallback();
}

bool PrepareStateAtoms(const vector<MeasureStateAtomCandidate> &atoms, vector<CertifiedStateAtom> &result) {
	result.reserve(atoms.size());
	for (auto &atom : atoms) {
		if (!HasStatePipelineCapability(*atom.aggregate)) {
			return false;
		}
		auto pipeline = AggregateStatePipeline::Build(*atom.aggregate);
		if (!pipeline.HasAggregateState()) {
			return false;
		}
		result.emplace_back(atom.output_slot, std::move(pipeline));
	}
	return true;
}

bool FitsMemoryBudget(Optimizer &optimizer, const MeasureStateEstimate &estimate,
                      const vector<CertifiedStateAtom> &atoms, idx_t retained_state_rows) {
	idx_t state_bytes = 0;
	for (auto &atom : atoms) {
		if (atom.pipeline.StateSize() == 0 ||
		    state_bytes > NumericLimits<idx_t>::Maximum() - atom.pipeline.StateSize()) {
			return false;
		}
		state_bytes += atom.pipeline.StateSize();
	}
	static constexpr idx_t ESTIMATED_GROUP_OVERHEAD = 64;
	if (state_bytes > NumericLimits<idx_t>::Maximum() - ESTIMATED_GROUP_OVERHEAD) {
		return false;
	}
	auto bytes_per_group = state_bytes + ESTIMATED_GROUP_OVERHEAD;
	auto configured_budget = BufferManager::GetBufferManager(optimizer.context).GetOperatorMemoryLimit();
	auto memory_budget = MinValue<idx_t>(256ULL * 1024ULL * 1024ULL, configured_budget / 4);
	if (bytes_per_group > memory_budget) {
		return false;
	}
	auto group_budget = memory_budget / bytes_per_group;
	if (estimate.producer_groups > group_budget) {
		return false;
	}
	group_budget -= estimate.producer_groups;
	if (estimate.pushed_join_rows > group_budget) {
		return false;
	}
	group_budget -= estimate.pushed_join_rows;
	return retained_state_rows <= group_budget;
}

} // namespace

bool MeasureStateDecision::ShouldRewrite() const {
	return reason == MeasureStateDecisionReason::REWRITE;
}

unique_ptr<CertifiedMeasureState> TryCertify(Optimizer &optimizer, const CanonicalDedupProof &proof,
                                             const vector<MeasureStateAtomCandidate> &atoms,
                                             bool retained_context_states) {
	auto decision = MeasureStateCostModel::Evaluate(optimizer, proof);
	if (!decision.ShouldRewrite()) {
		return nullptr;
	}
	vector<CertifiedStateAtom> certified_atoms;
	if (!PrepareStateAtoms(atoms, certified_atoms)) {
		return nullptr;
	}
	auto retained_rows = retained_context_states ? decision.estimate.pushed_join_rows : 0;
	if (!FitsMemoryBudget(optimizer, decision.estimate, certified_atoms, retained_rows)) {
		return nullptr;
	}
	auto result = make_uniq<CertifiedMeasureState>();
	result->estimate = decision.estimate;
	result->atoms = std::move(certified_atoms);
	return result;
}

} // namespace measure_state
} // namespace duckdb
