//===----------------------------------------------------------------------===//
//                         DuckDB
//
// src/optimizer/measure_state_pushdown_proof.cpp
//
//===----------------------------------------------------------------------===//

#include "measure_state_pushdown_internal.hpp"

#include "duckdb/common/extension_type_info.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "measure_canonical_plan.hpp"

namespace duckdb {
namespace measure_state {

MeasureStateAtomCandidate::MeasureStateAtomCandidate(idx_t output_slot_p,
                                                     unique_ptr<BoundAggregateExpression> aggregate_p)
    : output_slot(output_slot_p), aggregate(std::move(aggregate_p)) {
}

CanonicalDedupProof::CanonicalDedupProof(LogicalAggregate &dedup_p, LogicalOperator &fanout_boundary_p,
                                         LogicalComparisonJoin &join_p, idx_t producer_child_p,
                                         vector<ColumnBinding> identity_p,
                                         vector<unique_ptr<Expression>> report_groups_p,
                                         vector<LogicalColumnFlowBinding> producer_grain_p, idx_t presence_output_p,
                                         LogicalColumnFlow::BindingMap carrier_remap_p,
                                         unique_ptr<Expression> raw_presence_p)
    : dedup(dedup_p), fanout_boundary(fanout_boundary_p), join(join_p), producer_child(producer_child_p),
      identity(std::move(identity_p)), report_groups(std::move(report_groups_p)),
      producer_grain(std::move(producer_grain_p)), presence_output(presence_output_p),
      carrier_remap(std::move(carrier_remap_p)), raw_presence(std::move(raw_presence_p)) {
}

bool CanonicalDedupProof::Matches(const LogicalAggregate &candidate) const {
	if (&candidate != &dedup.get() || candidate.children.size() != 1 ||
	    candidate.children[0].get() != &fanout_boundary.get()) {
		return false;
	}
	if (&fanout_boundary.get() != &join.get() &&
	    (fanout_boundary.get().type != LogicalOperatorType::LOGICAL_PROJECTION ||
	     fanout_boundary.get().children.size() != 1 || fanout_boundary.get().children[0].get() != &join.get())) {
		return false;
	}
	return producer_child < join.get().children.size() && join.get().children[producer_child];
}

MeasureStateProof::MeasureStateProof(LogicalAggregate &reporting_p, CanonicalDedupProof dedup_p,
                                     vector<MeasureStateAtomCandidate> atoms_p)
    : CanonicalDedupProof(std::move(dedup_p)), reporting(reporting_p), atoms(std::move(atoms_p)) {
}

bool MeasureStateProof::Matches(const LogicalOperator &candidate) const {
	return &candidate == &reporting.get() && candidate.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
	       candidate.children.size() == 1 && candidate.children[0].get() == &dedup.get() &&
	       CanonicalDedupProof::Matches(dedup.get());
}

ContextBranchProof::ContextBranchProof(LogicalAggregate &aggregate_p, LogicalCTERef &reference_p,
                                       vector<idx_t> state_slots_p)
    : aggregate(aggregate_p), cte_ref(reference_p), state_slots(std::move(state_slots_p)) {
}

ContextMeasureStateProof::ContextMeasureStateProof(LogicalMaterializedCTE &cte_p, LogicalOperator &definition_root_p,
                                                   LogicalOperator &consumer_root_p, CanonicalDedupProof dedup_p,
                                                   vector<ContextBranchProof> branches_p,
                                                   vector<MeasureStateAtomCandidate> atoms_p)
    : CanonicalDedupProof(std::move(dedup_p)), cte(cte_p), definition_root(definition_root_p),
      consumer_root(consumer_root_p), branches(std::move(branches_p)), atoms(std::move(atoms_p)) {
}

bool ContextMeasureStateProof::Matches(const LogicalOperator &candidate) const {
	if (&candidate != &cte.get() || candidate.type != LogicalOperatorType::LOGICAL_MATERIALIZED_CTE ||
	    candidate.children.size() != 2 || candidate.children[0].get() != &definition_root.get() ||
	    candidate.children[1].get() != &consumer_root.get() || !CanonicalDedupProof::Matches(dedup.get())) {
		return false;
	}
	for (auto &branch : branches) {
		if (branch.aggregate.get().children.size() != 1 ||
		    branch.aggregate.get().children[0].get() != &branch.cte_ref.get()) {
			return false;
		}
	}
	return true;
}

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

bool IsSemanticallyDecomposableReducer(const BoundAggregateExpression &aggregate) {
	auto &function = aggregate.Function();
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

unique_ptr<CanonicalDedupProof> TryProveDedup(Optimizer &optimizer, LogicalAggregate &dedup, idx_t report_group_count) {
	if (!dedup.grouping_sets.empty() || !dedup.grouping_functions.empty() || dedup.children.size() != 1) {
		return nullptr;
	}
	auto boundary = CanonicalFanoutBoundary::TryMatch(*dedup.children[0]);
	if (!boundary) {
		return nullptr;
	}
	auto &join = boundary->join.get();
	if (HasUnsupportedJoinMetadata(join) || dedup.groups.size() < report_group_count + 2 || dedup.expressions.empty()) {
		return nullptr;
	}

	vector<unique_ptr<Expression>> report_groups;
	for (idx_t i = 0; i < report_group_count; i++) {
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
	if (!JoinRetainsEveryProducerRow(join, producer_child) ||
	    !LogicalColumnFlow::CanProveStrictKey(optimizer.context, *join.children[producer_child], identity)) {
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
	for (auto &group_expression : report_groups) {
		auto &group = group_expression->Cast<BoundColumnRefExpression>();
		if (GetBindingSide(join, group.Binding()) == producer_side && !AddProducerKey(producer_grain, group)) {
			return nullptr;
		}
	}
	if (producer_grain.empty()) {
		return nullptr;
	}
	return make_uniq<CanonicalDedupProof>(dedup, boundary->root.get(), join, producer_child, std::move(identity),
	                                      std::move(report_groups), std::move(producer_grain), presence_output,
	                                      std::move(carrier_remap), std::move(raw_presence));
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
	const auto report_group_count = reporting.groups.size();
	auto bank = TryProveDedup(optimizer, dedup, report_group_count);
	if (!bank) {
		return nullptr;
	}
	for (idx_t i = 0; i < report_group_count; i++) {
		if (!IsRefTo(*reporting.groups[i], ColumnBinding(dedup.group_index, ProjectionIndex(i))) ||
		    reporting.groups[i]->GetReturnType() != dedup.groups[i]->GetReturnType()) {
			return nullptr;
		}
	}

	vector<bool> used_carriers(bank->presence_output, false);
	vector<MeasureStateAtomCandidate> atoms;
	atoms.reserve(reporting.expressions.size());
	auto dedup_presence = ColumnBinding(dedup.aggregate_index, ProjectionIndex(bank->presence_output));
	for (idx_t i = 0; i < reporting.expressions.size(); i++) {
		if (reporting.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
			return nullptr;
		}
		auto &atom = reporting.expressions[i]->Cast<BoundAggregateExpression>();
		if (!atom.GetFilter() || !IsRefTo(*atom.GetFilter(), dedup_presence) || atom.IsDistinct() ||
		    atom.GetOrderBys() || atom.StateExportMode() != AggregateStateExportMode::NONE ||
		    !IsSemanticallyDecomposableReducer(atom)) {
			return nullptr;
		}
		auto copy = unique_ptr_cast<Expression, BoundAggregateExpression>(atom.Copy());
		copy->GetFilterMutable().reset();
		vector<ColumnBinding> old_bindings;
		LogicalColumnFlow::CollectExpressionBindings(*copy, old_bindings);
		for (auto &binding : old_bindings) {
			if (binding.table_index != dedup.aggregate_index || binding.column_index >= bank->presence_output) {
				return nullptr;
			}
			used_carriers[binding.column_index.GetIndex()] = true;
		}
		LogicalColumnFlow::RemapExpressionBindings(*copy, bank->carrier_remap);
		vector<ColumnBinding> sources;
		LogicalColumnFlow::CollectExpressionBindings(*copy, sources);
		for (auto &source : sources) {
			if (GetBindingSide(bank->join.get(), source) !=
			    (bank->producer_child == 0 ? BindingSide::LEFT : BindingSide::RIGHT)) {
				return nullptr;
			}
		}
		copy->GetFilterMutable() = bank->raw_presence->Copy();
		atoms.emplace_back(i, std::move(copy));
	}
	for (auto used : used_carriers) {
		if (!used) {
			return nullptr;
		}
	}
	return make_uniq<MeasureStateProof>(reporting, std::move(*bank), std::move(atoms));
}

bool CollectContextBranches(LogicalOperator &op, TableIndex cte_index,
                            vector<pair<reference<LogicalAggregate>, reference<LogicalCTERef>>> &branches) {
	if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY && op.children.size() == 1 &&
	    op.children[0]->type == LogicalOperatorType::LOGICAL_CTE_REF) {
		auto &reference = op.children[0]->Cast<LogicalCTERef>();
		if (reference.cte_index != cte_index) {
			return false;
		}
		branches.emplace_back(op.Cast<LogicalAggregate>(), reference);
		return true;
	}
	if (op.type == LogicalOperatorType::LOGICAL_CTE_REF && op.Cast<LogicalCTERef>().cte_index == cte_index) {
		return false;
	}
	// This is the exact grammar emitted by canonical SET lowering. Keeping it
	// narrow makes copying and repairing every branch a certified operation.
	switch (op.type) {
	case LogicalOperatorType::LOGICAL_PROJECTION:
	case LogicalOperatorType::LOGICAL_FILTER:
	case LogicalOperatorType::LOGICAL_ORDER_BY:
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		break;
	default:
		return false;
	}
	for (auto &child : op.children) {
		if (!CollectContextBranches(*child, cte_index, branches)) {
			return false;
		}
	}
	return true;
}

idx_t FindOrAddStateAtom(vector<MeasureStateAtomCandidate> &atoms, unique_ptr<BoundAggregateExpression> aggregate) {
	for (idx_t i = 0; i < atoms.size(); i++) {
		if (Expression::Equals(*atoms[i].aggregate, *aggregate)) {
			return i;
		}
	}
	auto result = atoms.size();
	atoms.emplace_back(result, std::move(aggregate));
	return result;
}

bool TraceContextDefinitionBinding(LogicalOperator &root, LogicalAggregate &dedup, ColumnBinding binding,
                                   ColumnBinding &result) {
	reference<LogicalOperator> current(root);
	while (&current.get() != &dedup) {
		auto &op = current.get();
		if (op.type != LogicalOperatorType::LOGICAL_PROJECTION || op.children.size() != 1) {
			return false;
		}
		auto &projection = op.Cast<LogicalProjection>();
		if (binding.table_index != projection.table_index || binding.column_index >= projection.expressions.size() ||
		    !IsDirectRef(*projection.expressions[binding.column_index], binding)) {
			return false;
		}
		current = *op.children[0];
	}
	if ((binding.table_index != dedup.group_index || binding.column_index >= dedup.groups.size()) &&
	    (binding.table_index != dedup.aggregate_index || binding.column_index >= dedup.expressions.size())) {
		return false;
	}
	result = binding;
	return true;
}

bool TraceContextDefinition(LogicalOperator &root, optional_ptr<LogicalAggregate> &dedup,
                            vector<ColumnBinding> &bindings) {
	optional_ptr<LogicalOperator> current(root);
	while (current->type == LogicalOperatorType::LOGICAL_PROJECTION && current->children.size() == 1) {
		current = *current->children[0];
	}
	if (current->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		return false;
	}
	dedup = current->Cast<LogicalAggregate>();
	for (auto &binding : root.GetColumnBindings()) {
		ColumnBinding source;
		if (!TraceContextDefinitionBinding(root, *dedup, binding, source)) {
			return false;
		}
		bindings.push_back(source);
	}
	return true;
}

unique_ptr<ContextMeasureStateProof> TryProveContext(Optimizer &optimizer, LogicalOperator &candidate) {
	if (candidate.type != LogicalOperatorType::LOGICAL_MATERIALIZED_CTE || candidate.children.size() != 2) {
		return nullptr;
	}
	auto &cte = candidate.Cast<LogicalMaterializedCTE>();
	if (cte.materialize != CTEMaterialize::CTE_MATERIALIZE_ALWAYS || !cte.correlated_columns.empty()) {
		return nullptr;
	}
	vector<pair<reference<LogicalAggregate>, reference<LogicalCTERef>>> raw_branches;
	if (!CollectContextBranches(*candidate.children[1], cte.table_index, raw_branches) || raw_branches.size() < 2) {
		return nullptr;
	}
	const auto report_group_count = raw_branches[0].first.get().groups.size();
	optional_ptr<LogicalAggregate> dedup_ptr;
	vector<ColumnBinding> definition_bindings;
	if (!TraceContextDefinition(*candidate.children[0], dedup_ptr, definition_bindings)) {
		return nullptr;
	}
	auto &dedup = *dedup_ptr;
	auto bank = TryProveDedup(optimizer, dedup, report_group_count);
	if (!bank || cte.column_count != definition_bindings.size()) {
		return nullptr;
	}

	vector<ContextBranchProof> branches;
	vector<MeasureStateAtomCandidate> atoms;
	vector<bool> used_carriers(bank->presence_output, false);
	for (auto &raw_branch : raw_branches) {
		auto &aggregate = raw_branch.first.get();
		auto &reference = raw_branch.second.get();
		if (!aggregate.grouping_sets.empty() || !aggregate.grouping_functions.empty() ||
		    aggregate.expressions.empty() || aggregate.groups.size() != report_group_count ||
		    reference.correlated_columns != 0 || reference.is_recurring ||
		    reference.chunk_types.size() != cte.column_count) {
			return nullptr;
		}
		for (idx_t i = 0; i < report_group_count; i++) {
			ColumnBinding group;
			if (!IsDirectRef(*aggregate.groups[i], group) || group.table_index != reference.table_index ||
			    group.column_index >= definition_bindings.size() ||
			    definition_bindings[group.column_index.GetIndex()] !=
			        ColumnBinding(dedup.group_index, ProjectionIndex(i)) ||
			    aggregate.groups[i]->GetReturnType() != dedup.groups[i]->GetReturnType()) {
				return nullptr;
			}
		}

		LogicalColumnFlow::BindingMap source_remap;
		idx_t presence_column = DConstants::INVALID_INDEX;
		for (idx_t i = 0; i < definition_bindings.size(); i++) {
			auto &binding = definition_bindings[i];
			if (binding == ColumnBinding(dedup.aggregate_index, ProjectionIndex(bank->presence_output))) {
				presence_column = i;
				continue;
			}
			if (binding.table_index != dedup.aggregate_index || binding.column_index >= bank->presence_output) {
				continue;
			}
			auto source = LogicalColumnFlow::RemapBinding(binding, bank->carrier_remap);
			if (!source.table_index.IsValid()) {
				return nullptr;
			}
			source_remap[reference.table_index][ProjectionIndex(i)] = source;
		}
		if (presence_column == DConstants::INVALID_INDEX) {
			return nullptr;
		}
		auto presence = ColumnBinding(reference.table_index, ProjectionIndex(presence_column));
		vector<idx_t> state_slots;
		for (auto &expression : aggregate.expressions) {
			if (expression->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
				return nullptr;
			}
			auto &atom = expression->Cast<BoundAggregateExpression>();
			if (!atom.GetFilter() || !IsRefTo(*atom.GetFilter(), presence) || atom.IsDistinct() || atom.GetOrderBys() ||
			    atom.StateExportMode() != AggregateStateExportMode::NONE || !IsSemanticallyDecomposableReducer(atom)) {
				return nullptr;
			}
			auto copy = unique_ptr_cast<Expression, BoundAggregateExpression>(atom.Copy());
			copy->GetFilterMutable().reset();
			vector<ColumnBinding> old_bindings;
			LogicalColumnFlow::CollectExpressionBindings(*copy, old_bindings);
			for (auto &binding : old_bindings) {
				if (binding.table_index != reference.table_index ||
				    binding.column_index >= definition_bindings.size()) {
					return nullptr;
				}
				auto &source = definition_bindings[binding.column_index.GetIndex()];
				if (source.table_index != dedup.aggregate_index || source.column_index >= bank->presence_output) {
					return nullptr;
				}
				used_carriers[source.column_index.GetIndex()] = true;
			}
			LogicalColumnFlow::RemapExpressionBindings(*copy, source_remap);
			vector<ColumnBinding> sources;
			LogicalColumnFlow::CollectExpressionBindings(*copy, sources);
			for (auto &source : sources) {
				auto side = GetBindingSide(bank->join.get(), source);
				if ((side != BindingSide::LEFT && side != BindingSide::RIGHT) ||
				    SideIndex(side) != bank->producer_child) {
					return nullptr;
				}
			}
			copy->GetFilterMutable() = bank->raw_presence->Copy();
			state_slots.push_back(FindOrAddStateAtom(atoms, std::move(copy)));
		}
		branches.emplace_back(aggregate, reference, std::move(state_slots));
	}
	for (auto used : used_carriers) {
		if (!used) {
			return nullptr;
		}
	}
	return make_uniq<ContextMeasureStateProof>(cte, *candidate.children[0], *candidate.children[1], std::move(*bank),
	                                           std::move(branches), std::move(atoms));
}

} // namespace measure_state
} // namespace duckdb
