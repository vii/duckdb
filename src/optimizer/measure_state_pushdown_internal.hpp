//===----------------------------------------------------------------------===//
//                         DuckDB
//
// src/optimizer/measure_state_pushdown_internal.hpp
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/optimizer/aggregate_state_pipeline.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"

namespace duckdb {

class Optimizer;

namespace measure_state {

enum class BindingSide : uint8_t { NONE, LEFT, RIGHT, BOTH };

struct MeasureStateAtomCandidate {
	MeasureStateAtomCandidate(idx_t output_slot, unique_ptr<BoundAggregateExpression> aggregate);

	idx_t output_slot;
	unique_ptr<BoundAggregateExpression> aggregate;
};

struct CertifiedStateAtom {
	CertifiedStateAtom(idx_t output_slot, AggregateStatePipeline pipeline);

	idx_t output_slot;
	AggregateStatePipeline pipeline;
};

struct MeasureStatePushdownResult {
	unique_ptr<LogicalOperator> plan;
	LogicalColumnFlow::BindingMap binding_remap;
	bool rewritten = false;
};

class CanonicalDedupProof {
public:
	CanonicalDedupProof(LogicalAggregate &dedup, LogicalOperator &fanout_boundary, LogicalComparisonJoin &join,
	                    idx_t producer_child, vector<ColumnBinding> identity,
	                    vector<unique_ptr<Expression>> report_groups, vector<LogicalColumnFlowBinding> producer_grain,
	                    idx_t presence_output, LogicalColumnFlow::BindingMap carrier_remap,
	                    unique_ptr<Expression> raw_presence);
	CanonicalDedupProof(CanonicalDedupProof &&) noexcept = default;
	CanonicalDedupProof &operator=(CanonicalDedupProof &&) = delete;
	CanonicalDedupProof(const CanonicalDedupProof &) = delete;
	CanonicalDedupProof &operator=(const CanonicalDedupProof &) = delete;

	bool Matches(const LogicalAggregate &candidate) const;

	reference<LogicalAggregate> dedup;
	reference<LogicalOperator> fanout_boundary;
	reference<LogicalComparisonJoin> join;
	idx_t producer_child;
	vector<ColumnBinding> identity;
	vector<unique_ptr<Expression>> report_groups;
	vector<LogicalColumnFlowBinding> producer_grain;
	idx_t presence_output;
	LogicalColumnFlow::BindingMap carrier_remap;
	unique_ptr<Expression> raw_presence;
};

class MeasureStateProof : public CanonicalDedupProof {
public:
	MeasureStateProof(LogicalAggregate &reporting, CanonicalDedupProof dedup, vector<MeasureStateAtomCandidate> atoms);
	MeasureStateProof(MeasureStateProof &&) noexcept = default;
	MeasureStateProof &operator=(MeasureStateProof &&) = delete;
	MeasureStateProof(const MeasureStateProof &) = delete;
	MeasureStateProof &operator=(const MeasureStateProof &) = delete;

	bool Matches(const LogicalOperator &candidate) const;

	reference<LogicalAggregate> reporting;
	vector<MeasureStateAtomCandidate> atoms;
};

enum class MeasureStateDecisionReason : uint8_t {
	REWRITE,
	UNKNOWN_CARDINALITY,
	SMALL_PRODUCER,
	LOW_JOIN_RETENTION,
	PRODUCER_GRAIN_IS_KEY,
	UNKNOWN_DISTINCT_COUNT,
	LOW_COLLAPSE,
	UNBOUNDED_STATE,
	MEMORY_BUDGET
};

struct MeasureStateEstimate {
	idx_t producer_rows = 0;
	idx_t join_rows = 0;
	idx_t producer_groups = 0;
	idx_t pushed_join_rows = 0;
	idx_t report_groups = 1;
};

struct MeasureStateDecision {
	MeasureStateDecisionReason reason;
	MeasureStateEstimate estimate;

	bool ShouldRewrite() const;
};

struct CertifiedMeasureState {
	MeasureStateEstimate estimate;
	vector<CertifiedStateAtom> atoms;
};

BindingSide GetBindingSide(LogicalComparisonJoin &join, const ColumnBinding &binding);
idx_t SideIndex(BindingSide side);

unique_ptr<MeasureStateProof> TryProve(Optimizer &optimizer, LogicalOperator &candidate);

unique_ptr<CertifiedMeasureState> TryCertify(Optimizer &optimizer, const CanonicalDedupProof &proof,
                                             const vector<MeasureStateAtomCandidate> &atoms);

MeasureStatePushdownResult BuildDirect(Optimizer &optimizer, unique_ptr<LogicalOperator> candidate,
                                       unique_ptr<MeasureStateProof> proof, CertifiedMeasureState certified);
MeasureStatePushdownResult TryOptimizeCandidate(Optimizer &optimizer, unique_ptr<LogicalOperator> candidate);

} // namespace measure_state
} // namespace duckdb
