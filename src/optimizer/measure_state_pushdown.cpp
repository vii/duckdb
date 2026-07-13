//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/measure_state_pushdown.cpp
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/measure_state_pushdown.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/extension_type_info.hpp"
#include "duckdb/function/aggregate/distributive_function_utils.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/optimizer/aggregate_state_pipeline.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "measure_canonical_plan.hpp"

namespace duckdb {

namespace {

enum class BindingSide : uint8_t { NONE, LEFT, RIGHT, BOTH };

struct MeasureStateAtomCandidate {
	MeasureStateAtomCandidate(idx_t output_slot_p, unique_ptr<BoundAggregateExpression> aggregate_p)
	    : output_slot(output_slot_p), aggregate(std::move(aggregate_p)) {
	}

	idx_t output_slot;
	unique_ptr<BoundAggregateExpression> aggregate;
};

struct CertifiedStateAtom {
	CertifiedStateAtom(idx_t output_slot_p, AggregateStatePipeline pipeline_p)
	    : output_slot(output_slot_p), pipeline(std::move(pipeline_p)) {
	}

	idx_t output_slot;
	AggregateStatePipeline pipeline;
};

struct MeasureStatePushdownResult {
	unique_ptr<LogicalOperator> plan;
	LogicalColumnFlow::BindingMap binding_remap;
	bool rewritten = false;
};

BindingSide GetBindingSide(LogicalComparisonJoin &join, const ColumnBinding &binding);

//! Move-only, immediate-consumption proof for one exact live A(D(B(join)))
//! tree, where B is an optional certified projection boundary.
class MeasureStateProof {
public:
	MeasureStateProof(LogicalAggregate &reporting_p, LogicalAggregate &dedup_p, LogicalOperator &fanout_boundary_p,
	                  LogicalComparisonJoin &join_p, idx_t producer_child_p, vector<ColumnBinding> identity_p,
	                  vector<unique_ptr<Expression>> report_groups_p, vector<LogicalColumnFlowBinding> producer_grain_p,
	                  vector<MeasureStateAtomCandidate> atoms_p)
	    : reporting(reporting_p), dedup(dedup_p), fanout_boundary(fanout_boundary_p), join(join_p),
	      producer_child(producer_child_p), identity(std::move(identity_p)), report_groups(std::move(report_groups_p)),
	      producer_grain(std::move(producer_grain_p)), atoms(std::move(atoms_p)) {
	}

	MeasureStateProof(MeasureStateProof &&) noexcept = default;
	MeasureStateProof &operator=(MeasureStateProof &&) = delete;
	MeasureStateProof(const MeasureStateProof &) = delete;
	MeasureStateProof &operator=(const MeasureStateProof &) = delete;

	bool Matches(const LogicalOperator &candidate) const {
		if (&candidate != &reporting.get() || candidate.type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
		    candidate.children.size() != 1 || candidate.children[0].get() != &dedup.get() ||
		    candidate.children[0]->children.size() != 1 ||
		    candidate.children[0]->children[0].get() != &fanout_boundary.get()) {
			return false;
		}
		if (&fanout_boundary.get() != &join.get() &&
		    (fanout_boundary.get().type != LogicalOperatorType::LOGICAL_PROJECTION ||
		     fanout_boundary.get().children.size() != 1 || fanout_boundary.get().children[0].get() != &join.get())) {
			return false;
		}
		return producer_child < join.get().children.size() && join.get().children[producer_child];
	}

	reference<LogicalAggregate> reporting;
	reference<LogicalAggregate> dedup;
	reference<LogicalOperator> fanout_boundary;
	reference<LogicalComparisonJoin> join;
	idx_t producer_child;
	vector<ColumnBinding> identity;
	vector<unique_ptr<Expression>> report_groups;
	vector<LogicalColumnFlowBinding> producer_grain;
	vector<MeasureStateAtomCandidate> atoms;
};

//! A cardinality-preserving adapter introduced by measure binding and projection
//! pull-up. Resolution deliberately stops at the join output: resolving through
//! the whole subtree would lose the child binding needed for side certification.
class CanonicalFanoutBoundary {
public:
	static unique_ptr<CanonicalFanoutBoundary> TryMatch(LogicalOperator &root) {
		if (root.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
			return make_uniq<CanonicalFanoutBoundary>(root, root.Cast<LogicalComparisonJoin>());
		}
		if (root.type != LogicalOperatorType::LOGICAL_PROJECTION || root.children.size() != 1 ||
		    root.children[0]->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
			return nullptr;
		}
		return make_uniq<CanonicalFanoutBoundary>(root, root.children[0]->Cast<LogicalComparisonJoin>());
	}

	CanonicalFanoutBoundary(LogicalOperator &root_p, LogicalComparisonJoin &join_p) : root(root_p), join(join_p) {
	}

	unique_ptr<Expression> Resolve(const ColumnBinding &binding) const {
		if (&root.get() == &join.get()) {
			if (GetBindingSide(join.get(), binding) == BindingSide::NONE) {
				return nullptr;
			}
			LogicalType type;
			if (!LogicalColumnFlow::GetOutputBindingType(join.get(), binding, type)) {
				return nullptr;
			}
			return make_uniq<BoundColumnRefExpression>(type, binding);
		}
		auto &projection = root.get().Cast<LogicalProjection>();
		if (binding.table_index != projection.table_index || binding.column_index >= projection.expressions.size()) {
			return nullptr;
		}
		return projection.expressions[binding.column_index]->Copy();
	}

	reference<LogicalOperator> root;
	reference<LogicalComparisonJoin> join;
};

BindingSide GetBindingSide(LogicalComparisonJoin &join, const ColumnBinding &binding) {
	auto Contains = [&](idx_t child) {
		for (auto &candidate : join.children[child]->GetColumnBindings()) {
			if (candidate == binding) {
				return true;
			}
		}
		return false;
	};
	auto left = Contains(0);
	auto right = Contains(1);
	if (left && right) {
		return BindingSide::BOTH;
	}
	if (left) {
		return BindingSide::LEFT;
	}
	if (right) {
		return BindingSide::RIGHT;
	}
	return BindingSide::NONE;
}

idx_t SideIndex(BindingSide side) {
	D_ASSERT(side == BindingSide::LEFT || side == BindingSide::RIGHT);
	return side == BindingSide::LEFT ? 0 : 1;
}

bool IsDirectRef(const Expression &expression, ColumnBinding &binding) {
	if (expression.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
		return false;
	}
	binding = expression.Cast<BoundColumnRefExpression>().Binding();
	return true;
}

bool IsRefTo(const Expression &expression, const ColumnBinding &binding) {
	ColumnBinding candidate;
	return IsDirectRef(expression, candidate) && candidate == binding;
}

//! P changes the grouping and hence the association order. Exact aggregates
//! whose state can overflow must prove that no subset can overflow when the
//! complete canonical group would not. Integer SUM/AVG states use HUGEINT and
//! are wide enough for every possible number of <= BIGINT inputs; DECIMAL
//! inputs wider than 18 digits, HUGEINT, UBIGINT and INTERVAL are not.
bool HasReassociationSafeState(const BoundAggregateExpression &aggregate) {
	auto &name = aggregate.Function().GetName();
	if (name != "sum" && name != "sum_no_overflow" && name != "avg") {
		return true;
	}
	if (aggregate.GetChildren().empty()) {
		return false;
	}
	auto &type = aggregate.GetChildren()[0]->GetReturnType();
	switch (type.id()) {
	case LogicalTypeId::TINYINT:
	case LogicalTypeId::SMALLINT:
	case LogicalTypeId::INTEGER:
	case LogicalTypeId::BIGINT:
	case LogicalTypeId::UTINYINT:
	case LogicalTypeId::USMALLINT:
	case LogicalTypeId::UINTEGER:
	case LogicalTypeId::FLOAT:
	case LogicalTypeId::DOUBLE:
		return true;
	case LogicalTypeId::DECIMAL:
		return DecimalType::GetWidth(type) <= 18;
	default:
		return false;
	}
}

bool IsKnownStateReducer(const BoundAggregateExpression &aggregate) {
	auto &function = aggregate.Function();
	if (!function.HasStateCombineCallback() || function.HasStateDestructorCallback() ||
	    !function.HasStateSizeCallback() || !function.HasStateFinalizeCallback() ||
	    !function.HasGetStateTypeCallback() ||
	    function.HasExportAggregateStateCallback() != function.HasImportAggregateStateCallback()) {
		return false;
	}
	if (!HasReassociationSafeState(aggregate)) {
		return false;
	}
	if (function.GetOrderDependent() == AggregateOrderDependent::NOT_ORDER_DEPENDENT) {
		return true;
	}
	auto &name = function.GetName();
	return name == "sum" || name == "sum_no_overflow" || name == "avg" || name == "favg" || name == "fsum" ||
	       name == "kahan_sum";
}

bool AddProducerKey(vector<LogicalColumnFlowBinding> &keys, const BoundColumnRefExpression &ref) {
	for (auto &key : keys) {
		if (key.Binding() == ref.Binding()) {
			return key.Type() == ref.GetReturnType();
		}
	}
	keys.emplace_back(ref.Binding(), ref.GetName().GetIdentifierName(), ref.GetReturnType());
	return true;
}

bool IsTruePresence(LogicalOperator &producer, const ColumnBinding &presence) {
	auto resolved = LogicalColumnFlow::ResolveBinding(presence, producer);
	return resolved && resolved->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
	       resolved->Cast<BoundConstantExpression>().GetValue() == Value::BOOLEAN(true);
}

bool HasUnsupportedJoinMetadata(LogicalComparisonJoin &join) {
	return join.children.size() != 2 || join.conditions.empty() || join.HasProjectionMap() ||
	       !join.mark_types.empty() || !join.duplicate_eliminated_columns.empty() || join.delim_flipped ||
	       join.filter_pushdown;
}

bool JoinRetainsEveryProducerRow(const LogicalComparisonJoin &join, idx_t producer_child) {
	return (join.join_type == JoinType::LEFT && producer_child == 0) ||
	       (join.join_type == JoinType::RIGHT && producer_child == 1);
}

unique_ptr<MeasureStateProof> TryProve(Optimizer &optimizer, LogicalOperator &candidate) {
	if (candidate.type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY || candidate.children.size() != 1) {
		return nullptr;
	}
	auto &reporting = candidate.Cast<LogicalAggregate>();
	if (!reporting.grouping_sets.empty() || !reporting.grouping_functions.empty() || reporting.expressions.empty() ||
	    candidate.children[0]->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
	    candidate.children[0]->children.size() != 1) {
		return nullptr;
	}
	auto &dedup = candidate.children[0]->Cast<LogicalAggregate>();
	if (!dedup.grouping_sets.empty() || !dedup.grouping_functions.empty()) {
		return nullptr;
	}
	auto boundary = CanonicalFanoutBoundary::TryMatch(*dedup.children[0]);
	if (!boundary) {
		return nullptr;
	}
	auto &join = boundary->join.get();
	if (HasUnsupportedJoinMetadata(join)) {
		return nullptr;
	}

	const auto report_group_count = reporting.groups.size();
	if (dedup.groups.size() < report_group_count + 2 || dedup.expressions.empty()) {
		return nullptr;
	}
	vector<unique_ptr<Expression>> report_groups;
	for (idx_t i = 0; i < report_group_count; i++) {
		if (!IsRefTo(*reporting.groups[i], ColumnBinding(dedup.group_index, ProjectionIndex(i))) ||
		    reporting.groups[i]->GetReturnType() != dedup.groups[i]->GetReturnType()) {
			return nullptr;
		}
		ColumnBinding group_binding;
		if (!IsDirectRef(*dedup.groups[i], group_binding)) {
			return nullptr;
		}
		auto resolved = boundary->Resolve(group_binding);
		if (!resolved || resolved->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
		    resolved->GetReturnType() != dedup.groups[i]->GetReturnType() ||
		    GetBindingSide(join, resolved->Cast<BoundColumnRefExpression>().Binding()) == BindingSide::NONE) {
			return nullptr;
		}
		report_groups.push_back(std::move(resolved));
	}

	ColumnBinding presence;
	if (dedup.groups.back()->GetReturnType() != LogicalType::BOOLEAN || !IsDirectRef(*dedup.groups.back(), presence)) {
		return nullptr;
	}
	auto raw_presence = boundary->Resolve(presence);
	if (!raw_presence || raw_presence->GetReturnType() != LogicalType::BOOLEAN) {
		return nullptr;
	}
	vector<ColumnBinding> identity;
	BindingSide producer_side = BindingSide::NONE;
	for (idx_t i = report_group_count; i + 1 < dedup.groups.size(); i++) {
		ColumnBinding boundary_component;
		if (!IsDirectRef(*dedup.groups[i], boundary_component)) {
			return nullptr;
		}
		auto resolved = boundary->Resolve(boundary_component);
		ColumnBinding component;
		if (!resolved || !IsDirectRef(*resolved, component) ||
		    resolved->GetReturnType() != dedup.groups[i]->GetReturnType()) {
			return nullptr;
		}
		auto side = GetBindingSide(join, component);
		if (side != BindingSide::LEFT && side != BindingSide::RIGHT) {
			return nullptr;
		}
		if (producer_side == BindingSide::NONE) {
			producer_side = side;
		} else if (producer_side != side) {
			return nullptr;
		}
		identity.push_back(component);
	}
	if (identity.empty() || (producer_side != BindingSide::LEFT && producer_side != BindingSide::RIGHT)) {
		return nullptr;
	}
	auto producer_child = SideIndex(producer_side);
	// P evaluates aggregate inputs before the join. This is equivalent only when
	// the original join retains every producer row; an INNER join would require
	// a separate total-match or semijoin certificate.
	if (!JoinRetainsEveryProducerRow(join, producer_child)) {
		return nullptr;
	}
	if (!LogicalColumnFlow::CanProveStrictKey(optimizer.context, *join.children[producer_child], identity)) {
		return nullptr;
	}
	bool true_presence = raw_presence->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
	                     raw_presence->Cast<BoundConstantExpression>().GetValue() == Value::BOOLEAN(true);
	if (!true_presence && raw_presence->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		auto &presence_ref = raw_presence->Cast<BoundColumnRefExpression>();
		true_presence = GetBindingSide(join, presence_ref.Binding()) == producer_side &&
		                IsTruePresence(*join.children[producer_child], presence_ref.Binding());
	}
	if (!true_presence) {
		return nullptr;
	}

	const auto presence_output = dedup.expressions.size() - 1;
	if (dedup.expressions[presence_output]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE ||
	    !CanonicalMeasurePlan::IsPresence(dedup.expressions[presence_output]->Cast<BoundAggregateExpression>(),
	                                      presence)) {
		return nullptr;
	}
	LogicalColumnFlow::BindingMap carrier_remap;
	vector<bool> used_carriers(presence_output, false);
	for (idx_t i = 0; i < presence_output; i++) {
		if (dedup.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
			return nullptr;
		}
		ColumnBinding boundary_source;
		if (!CanonicalMeasurePlan::IsCarrier(dedup.expressions[i]->Cast<BoundAggregateExpression>(), presence,
		                                     boundary_source)) {
			return nullptr;
		}
		auto resolved = boundary->Resolve(boundary_source);
		ColumnBinding source;
		if (!resolved || !IsDirectRef(*resolved, source) || GetBindingSide(join, source) != producer_side) {
			return nullptr;
		}
		carrier_remap[dedup.aggregate_index][ProjectionIndex(i)] = source;
	}

	vector<MeasureStateAtomCandidate> atoms;
	atoms.reserve(reporting.expressions.size());
	auto dedup_presence = ColumnBinding(dedup.aggregate_index, ProjectionIndex(presence_output));
	for (idx_t i = 0; i < reporting.expressions.size(); i++) {
		if (reporting.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
			return nullptr;
		}
		auto &atom = reporting.expressions[i]->Cast<BoundAggregateExpression>();
		if (!atom.GetFilter() || !IsRefTo(*atom.GetFilter(), dedup_presence) || atom.IsDistinct() ||
		    atom.GetOrderBys() || atom.StateExportMode() != AggregateStateExportMode::NONE ||
		    !IsKnownStateReducer(atom)) {
			return nullptr;
		}
		auto copy = unique_ptr_cast<Expression, BoundAggregateExpression>(atom.Copy());
		copy->GetFilterMutable().reset();
		vector<ColumnBinding> old_bindings;
		LogicalColumnFlow::CollectExpressionBindings(*copy, old_bindings);
		for (auto &binding : old_bindings) {
			if (binding.table_index != dedup.aggregate_index || binding.column_index >= presence_output) {
				return nullptr;
			}
			used_carriers[binding.column_index.GetIndex()] = true;
		}
		LogicalColumnFlow::RemapExpressionBindings(*copy, carrier_remap);
		vector<ColumnBinding> sources;
		LogicalColumnFlow::CollectExpressionBindings(*copy, sources);
		for (auto &source : sources) {
			if (GetBindingSide(join, source) != producer_side) {
				return nullptr;
			}
		}
		copy->GetFilterMutable() = raw_presence->Copy();
		atoms.emplace_back(i, std::move(copy));
	}
	for (auto used : used_carriers) {
		if (!used) {
			return nullptr;
		}
	}

	vector<LogicalColumnFlowBinding> producer_grain;
	for (auto &condition : join.conditions) {
		if (!condition.IsComparison() || condition.GetComparisonType() != ExpressionType::COMPARE_EQUAL ||
		    condition.GetLHS().GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
		    condition.GetRHS().GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
			return nullptr;
		}
		auto &left = condition.GetLHS().Cast<BoundColumnRefExpression>();
		auto &right = condition.GetRHS().Cast<BoundColumnRefExpression>();
		auto left_side = GetBindingSide(join, left.Binding());
		auto right_side = GetBindingSide(join, right.Binding());
		if ((left_side != BindingSide::LEFT && left_side != BindingSide::RIGHT) ||
		    (right_side != BindingSide::LEFT && right_side != BindingSide::RIGHT) || left_side == right_side ||
		    left.GetReturnType() != right.GetReturnType()) {
			return nullptr;
		}
		auto &producer_key = left_side == producer_side ? left : right;
		if (!AddProducerKey(producer_grain, producer_key)) {
			return nullptr;
		}
	}
	for (idx_t i = 0; i < report_group_count; i++) {
		auto &group = report_groups[i]->Cast<BoundColumnRefExpression>();
		if (GetBindingSide(join, group.Binding()) == producer_side && !AddProducerKey(producer_grain, group)) {
			return nullptr;
		}
	}
	if (producer_grain.empty()) {
		return nullptr;
	}
	return make_uniq<MeasureStateProof>(reporting, dedup, boundary->root.get(), join, producer_child,
	                                    std::move(identity), std::move(report_groups), std::move(producer_grain),
	                                    std::move(atoms));
}

LogicalGet *FindGet(LogicalOperator &op, TableIndex table_index) {
	LogicalGet *result = nullptr;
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

	bool ShouldRewrite() const {
		return reason == MeasureStateDecisionReason::REWRITE;
	}
};

class MeasureStateCostModel {
public:
	static MeasureStateDecision Evaluate(Optimizer &optimizer, const MeasureStateProof &proof) {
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

bool PrepareStateAtoms(const MeasureStateProof &proof, vector<CertifiedStateAtom> &result) {
	result.reserve(proof.atoms.size());
	for (auto &atom : proof.atoms) {
		auto pipeline = AggregateStatePipeline::Build(*atom.aggregate);
		if (!pipeline.HasAggregateState()) {
			return false;
		}
		result.emplace_back(atom.output_slot, std::move(pipeline));
	}
	return true;
}

bool FitsMemoryBudget(Optimizer &optimizer, const MeasureStateEstimate &estimate,
                      const vector<CertifiedStateAtom> &atoms) {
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
	return estimate.pushed_join_rows <= group_budget - estimate.producer_groups;
}

unique_ptr<BoundAggregateExpression> BindFirst(ClientContext &context, const LogicalType &type,
                                               unique_ptr<Expression> child) {
	FunctionBinder binder(context);
	vector<unique_ptr<Expression>> children;
	children.push_back(std::move(child));
	return binder.BindAggregateFunction(FirstFunctionGetter::GetFunction(type), std::move(children), nullptr,
	                                    AggregateType::NON_DISTINCT);
}

bool ContainsBinding(const vector<ColumnBinding> &bindings, const ColumnBinding &binding) {
	for (auto &candidate : bindings) {
		if (candidate == binding) {
			return true;
		}
	}
	return false;
}

MeasureStatePushdownResult Build(Optimizer &optimizer, unique_ptr<LogicalOperator> candidate,
                                 unique_ptr<MeasureStateProof> proof, vector<CertifiedStateAtom> atoms,
                                 const MeasureStateEstimate &estimate) {
	if (!proof || !proof->Matches(*candidate)) {
		throw InternalException("Measure state proof does not match its owned canonical plan");
	}
	auto &reporting = proof->reporting.get();
	auto &join = proof->join.get();
	const auto group_count = reporting.groups.size();
	const auto atom_count = reporting.expressions.size();
	// P groups the producer by the join/report grain K and exports states.
	// M removes join fanout by (G,K), U combines by report grain G, and F
	// finalizes states while restoring the reporting aggregate's bindings.

	auto producer_group_index = optimizer.binder.GenerateTableIndex();
	auto producer_aggregate_index = optimizer.binder.GenerateTableIndex();
	auto merge_group_index = optimizer.binder.GenerateTableIndex();
	auto merge_aggregate_index = optimizer.binder.GenerateTableIndex();
	auto upper_group_index = optimizer.binder.GenerateTableIndex();
	auto upper_aggregate_index = optimizer.binder.GenerateTableIndex();
	auto final_index = optimizer.binder.GenerateTableIndex();

	LogicalColumnFlow::BindingMap producer_remap;
	vector<unique_ptr<Expression>> producer_groups;
	for (idx_t i = 0; i < proof->producer_grain.size(); i++) {
		auto &key = proof->producer_grain[i];
		producer_groups.push_back(make_uniq<BoundColumnRefExpression>(key.Type(), key.Binding()));
		producer_remap[key.Binding().table_index][key.Binding().column_index] =
		    ColumnBinding(producer_group_index, ProjectionIndex(i));
	}

	vector<CertifiedStateAtom *> atoms_by_slot(atom_count, nullptr);
	for (auto &atom : atoms) {
		if (atom.output_slot >= atom_count || atoms_by_slot[atom.output_slot]) {
			throw InternalException("Measure state proof has duplicate atom output slots");
		}
		atoms_by_slot[atom.output_slot] = &atom;
	}
	vector<unique_ptr<Expression>> producer_states;
	vector<unique_ptr<Expression>> merge_states;
	vector<unique_ptr<Expression>> upper_states;
	vector<unique_ptr<Expression>> final_values;
	for (idx_t i = 0; i < atom_count; i++) {
		auto atom = atoms_by_slot[i];
		if (!atom) {
			throw InternalException("Measure state proof is missing an atom output slot");
		}
		auto state_type = atom->pipeline.StateType();
		producer_states.push_back(atom->pipeline.TakeProducer());
		merge_states.push_back(BindFirst(optimizer.context, state_type,
		                                 make_uniq<BoundColumnRefExpression>(
		                                     state_type, ColumnBinding(producer_aggregate_index, ProjectionIndex(i)))));
		auto combined = AggregateStatePipeline::BindCombine(
		    optimizer.context,
		    make_uniq<BoundColumnRefExpression>(state_type, ColumnBinding(merge_aggregate_index, ProjectionIndex(i))));
		if (combined->GetReturnType() != state_type) {
			throw InternalException("Measure state combine changed its certified state type");
		}
		upper_states.push_back(std::move(combined));
		auto finalized = AggregateStatePipeline::BindFinalize(
		    optimizer.context,
		    make_uniq<BoundColumnRefExpression>(state_type, ColumnBinding(upper_aggregate_index, ProjectionIndex(i))));
		if (finalized->GetReturnType() != reporting.expressions[i]->GetReturnType()) {
			throw InternalException("Measure state finalize changed its certified result type");
		}
		final_values.push_back(std::move(finalized));
	}

	vector<JoinCondition> remapped_conditions;
	for (auto &condition : join.conditions) {
		auto copy = condition.Copy();
		LogicalColumnFlow::RemapExpressionBindings(copy.GetLHS(), producer_remap);
		LogicalColumnFlow::RemapExpressionBindings(copy.GetRHS(), producer_remap);
		remapped_conditions.push_back(std::move(copy));
	}

	vector<unique_ptr<Expression>> merge_groups;
	vector<ColumnBinding> merge_inputs;
	for (idx_t i = 0; i < group_count; i++) {
		auto group = LogicalColumnFlow::CopyWithRemappedBindings(*proof->report_groups[i], producer_remap);
		merge_inputs.push_back(group->Cast<BoundColumnRefExpression>().Binding());
		merge_groups.push_back(std::move(group));
	}
	for (idx_t i = 0; i < proof->producer_grain.size(); i++) {
		auto binding = ColumnBinding(producer_group_index, ProjectionIndex(i));
		if (ContainsBinding(merge_inputs, binding)) {
			continue;
		}
		merge_inputs.push_back(binding);
		merge_groups.push_back(make_uniq<BoundColumnRefExpression>(proof->producer_grain[i].Type(), binding));
	}

	vector<unique_ptr<Expression>> upper_groups;
	vector<unique_ptr<Expression>> final_expressions;
	for (idx_t i = 0; i < group_count; i++) {
		auto type = merge_groups[i]->GetReturnType();
		upper_groups.push_back(
		    make_uniq<BoundColumnRefExpression>(type, ColumnBinding(merge_group_index, ProjectionIndex(i))));
		final_expressions.push_back(
		    make_uniq<BoundColumnRefExpression>(type, ColumnBinding(upper_group_index, ProjectionIndex(i))));
	}
	for (auto &value : final_values) {
		final_expressions.push_back(std::move(value));
	}

	MeasureStatePushdownResult result;
	for (idx_t i = 0; i < group_count; i++) {
		result.binding_remap[reporting.group_index][ProjectionIndex(i)] =
		    ColumnBinding(final_index, ProjectionIndex(i));
	}
	for (idx_t i = 0; i < atom_count; i++) {
		result.binding_remap[reporting.aggregate_index][ProjectionIndex(i)] =
		    ColumnBinding(final_index, ProjectionIndex(group_count + i));
	}

	auto producer =
	    make_uniq<LogicalAggregate>(producer_group_index, producer_aggregate_index, std::move(producer_states));
	producer->groups = std::move(producer_groups);
	producer->SetEstimatedCardinality(estimate.producer_groups);
	auto merge = make_uniq<LogicalAggregate>(merge_group_index, merge_aggregate_index, std::move(merge_states));
	merge->groups = std::move(merge_groups);
	merge->SetEstimatedCardinality(estimate.pushed_join_rows);
	auto upper = make_uniq<LogicalAggregate>(upper_group_index, upper_aggregate_index, std::move(upper_states));
	upper->groups = std::move(upper_groups);
	upper->SetEstimatedCardinality(estimate.report_groups);
	auto final = make_uniq<LogicalProjection>(final_index, std::move(final_expressions));
	final->SetEstimatedCardinality(upper->estimated_cardinality);

	// Commit only after every replacement expression has been bound and checked.
	auto dedup_owner = std::move(candidate->children[0]);
	auto boundary_owner = std::move(dedup_owner->children[0]);
	unique_ptr<LogicalOperator> fanout;
	if (boundary_owner.get() == &proof->join.get()) {
		fanout = std::move(boundary_owner);
	} else {
		D_ASSERT(boundary_owner.get() == &proof->fanout_boundary.get());
		D_ASSERT(boundary_owner->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		         boundary_owner->children.size() == 1 && boundary_owner->children[0].get() == &proof->join.get());
		fanout = std::move(boundary_owner->children[0]);
	}
	auto &committed_join = fanout->Cast<LogicalComparisonJoin>();
	committed_join.conditions = std::move(remapped_conditions);
	committed_join.SetEstimatedCardinality(estimate.pushed_join_rows);
	auto producer_input = std::move(committed_join.children[proof->producer_child]);
	producer->children.push_back(std::move(producer_input));
	committed_join.children[proof->producer_child] = std::move(producer);
	merge->children.push_back(std::move(fanout));
	upper->children.push_back(std::move(merge));
	final->children.push_back(std::move(upper));
	final->ResolveOperatorTypes();
	result.plan = std::move(final);
	result.rewritten = true;
	return result;
}

MeasureStatePushdownResult TryOptimizeCandidate(Optimizer &optimizer, unique_ptr<LogicalOperator> candidate) {
	MeasureStatePushdownResult result;
	result.plan = std::move(candidate);
	if (!result.plan) {
		return result;
	}
	auto proof = TryProve(optimizer, *result.plan);
	if (!proof) {
		return result;
	}
	auto decision = MeasureStateCostModel::Evaluate(optimizer, *proof);
	if (!decision.ShouldRewrite()) {
		return result;
	}
	vector<CertifiedStateAtom> atoms;
	if (!PrepareStateAtoms(*proof, atoms) || !FitsMemoryBudget(optimizer, decision.estimate, atoms)) {
		return result;
	}
	return Build(optimizer, std::move(result.plan), std::move(proof), std::move(atoms), decision.estimate);
}

//! Pre-order traversal preserves the exact canonical A/D boundary. Binding
//! replacements stay inside the pass and are published only to ancestors.
class MeasureStatePushdownTraversal : public LogicalOperatorVisitor {
public:
	explicit MeasureStatePushdownTraversal(Optimizer &optimizer_p) : optimizer(optimizer_p) {
	}

	void VisitOperator(unique_ptr<LogicalOperator> &op) override {
		auto result = TryOptimizeCandidate(optimizer, std::move(op));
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
