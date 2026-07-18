//===----------------------------------------------------------------------===//
//                         DuckDB
//
// src/optimizer/measure_state_pushdown_plan.cpp
//
//===----------------------------------------------------------------------===//

#include "measure_state_pushdown_internal.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/aggregate/distributive_function_utils.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

namespace duckdb {
namespace measure_state {

namespace {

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

//! Detached P/M state bank shared by direct and materialized-context plans.
//! Finish consumes canonical D only after all state, condition and schema
//! expressions have been bound.
class StagedMeasureStateBank {
public:
	static unique_ptr<StagedMeasureStateBank> Build(Optimizer &optimizer, CanonicalDedupProof &proof,
	                                                vector<CertifiedStateAtom> &atoms,
	                                                const MeasureStateEstimate &estimate) {
		auto producer_group_index = optimizer.binder.GenerateTableIndex();
		auto producer_aggregate_index = optimizer.binder.GenerateTableIndex();
		auto merge_group_index = optimizer.binder.GenerateTableIndex();
		auto merge_aggregate_index = optimizer.binder.GenerateTableIndex();

		LogicalColumnFlow::BindingMap producer_remap;
		vector<unique_ptr<Expression>> producer_groups;
		for (idx_t i = 0; i < proof.producer_grain.size(); i++) {
			auto &key = proof.producer_grain[i];
			producer_groups.push_back(make_uniq<BoundColumnRefExpression>(key.Type(), key.Binding()));
			producer_remap[key.Binding().table_index][key.Binding().column_index] =
			    ColumnBinding(producer_group_index, ProjectionIndex(i));
		}

		vector<optional_ptr<CertifiedStateAtom>> atoms_by_slot(atoms.size());
		for (auto &atom : atoms) {
			if (atom.output_slot >= atoms.size() || atoms_by_slot[atom.output_slot]) {
				throw InternalException("Measure state bank has duplicate atom output slots");
			}
			atoms_by_slot[atom.output_slot] = &atom;
		}
		vector<LogicalType> state_types;
		vector<unique_ptr<Expression>> producer_states;
		vector<unique_ptr<Expression>> merge_states;
		for (idx_t i = 0; i < atoms_by_slot.size(); i++) {
			auto atom = atoms_by_slot[i];
			if (!atom) {
				throw InternalException("Measure state bank is missing an atom output slot");
			}
			state_types.push_back(atom->pipeline.StateType());
			producer_states.push_back(atom->pipeline.TakeProducer());
			merge_states.push_back(
			    BindFirst(optimizer.context, state_types.back(),
			              make_uniq<BoundColumnRefExpression>(
			                  state_types.back(), ColumnBinding(producer_aggregate_index, ProjectionIndex(i)))));
		}

		vector<JoinCondition> remapped_conditions;
		for (auto &condition : proof.join.get().conditions) {
			auto copy = condition.Copy();
			LogicalColumnFlow::RemapExpressionBindings(copy.GetLHS(), producer_remap);
			LogicalColumnFlow::RemapExpressionBindings(copy.GetRHS(), producer_remap);
			remapped_conditions.push_back(std::move(copy));
		}

		vector<unique_ptr<Expression>> merge_groups;
		vector<ColumnBinding> merge_inputs;
		for (auto &report_group : proof.report_groups) {
			auto group = LogicalColumnFlow::CopyWithRemappedBindings(*report_group, producer_remap);
			merge_inputs.push_back(group->Cast<BoundColumnRefExpression>().Binding());
			merge_groups.push_back(std::move(group));
		}
		for (idx_t i = 0; i < proof.producer_grain.size(); i++) {
			auto binding = ColumnBinding(producer_group_index, ProjectionIndex(i));
			if (ContainsBinding(merge_inputs, binding)) {
				continue;
			}
			merge_inputs.push_back(binding);
			merge_groups.push_back(make_uniq<BoundColumnRefExpression>(proof.producer_grain[i].Type(), binding));
		}

		auto producer =
		    make_uniq<LogicalAggregate>(producer_group_index, producer_aggregate_index, std::move(producer_states));
		producer->groups = std::move(producer_groups);
		producer->SetEstimatedCardinality(estimate.producer_groups);
		auto merge = make_uniq<LogicalAggregate>(merge_group_index, merge_aggregate_index, std::move(merge_states));
		merge->groups = std::move(merge_groups);
		merge->SetEstimatedCardinality(estimate.pushed_join_rows);
		return make_uniq<StagedMeasureStateBank>(proof, std::move(producer), std::move(merge),
		                                         std::move(remapped_conditions), std::move(state_types),
		                                         merge_group_index, merge_aggregate_index, estimate);
	}

	StagedMeasureStateBank(StagedMeasureStateBank &&) noexcept = default;
	StagedMeasureStateBank &operator=(StagedMeasureStateBank &&) = delete;
	StagedMeasureStateBank(const StagedMeasureStateBank &) = delete;
	StagedMeasureStateBank &operator=(const StagedMeasureStateBank &) = delete;

	TableIndex MergeGroupIndex() const {
		return merge_group_index;
	}
	TableIndex MergeAggregateIndex() const {
		return merge_aggregate_index;
	}
	idx_t MergeGroupCount() const {
		return merge->groups.size();
	}
	const vector<unique_ptr<Expression>> &MergeGroups() const {
		return merge->groups;
	}
	const vector<LogicalType> &StateTypes() const {
		return state_types;
	}

	unique_ptr<LogicalOperator> Finish(unique_ptr<LogicalOperator> dedup_owner) && {
		D_ASSERT(dedup_owner.get() == &proof.get().dedup.get() && dedup_owner->children.size() == 1);
		auto boundary_owner = std::move(dedup_owner->children[0]);
		unique_ptr<LogicalOperator> fanout;
		if (boundary_owner.get() == &proof.get().join.get()) {
			fanout = std::move(boundary_owner);
		} else {
			D_ASSERT(boundary_owner.get() == &proof.get().fanout_boundary.get());
			D_ASSERT(boundary_owner->type == LogicalOperatorType::LOGICAL_PROJECTION &&
			         boundary_owner->children.size() == 1 &&
			         boundary_owner->children[0].get() == &proof.get().join.get());
			fanout = std::move(boundary_owner->children[0]);
		}
		auto &committed_join = fanout->Cast<LogicalComparisonJoin>();
		committed_join.conditions = std::move(remapped_conditions);
		committed_join.SetEstimatedCardinality(estimate.pushed_join_rows);
		auto producer_input = std::move(committed_join.children[proof.get().producer_child]);
		producer->children.push_back(std::move(producer_input));
		committed_join.children[proof.get().producer_child] = std::move(producer);
		merge->children.push_back(std::move(fanout));
		return std::move(merge);
	}

	StagedMeasureStateBank(CanonicalDedupProof &proof_p, unique_ptr<LogicalAggregate> producer_p,
	                       unique_ptr<LogicalAggregate> merge_p, vector<JoinCondition> remapped_conditions_p,
	                       vector<LogicalType> state_types_p, TableIndex merge_group_index_p,
	                       TableIndex merge_aggregate_index_p, const MeasureStateEstimate &estimate_p)
	    : proof(proof_p), producer(std::move(producer_p)), merge(std::move(merge_p)),
	      remapped_conditions(std::move(remapped_conditions_p)), state_types(std::move(state_types_p)),
	      merge_group_index(merge_group_index_p), merge_aggregate_index(merge_aggregate_index_p), estimate(estimate_p) {
	}

private:
	reference<CanonicalDedupProof> proof;
	unique_ptr<LogicalAggregate> producer;
	unique_ptr<LogicalAggregate> merge;
	vector<JoinCondition> remapped_conditions;
	vector<LogicalType> state_types;
	TableIndex merge_group_index;
	TableIndex merge_aggregate_index;
	MeasureStateEstimate estimate;
};

struct BuiltContextBranch {
	BuiltContextBranch(TableIndex original_group_index_p, TableIndex original_aggregate_index_p,
	                   TableIndex original_reference_index_p, unique_ptr<LogicalOperator> plan_p,
	                   LogicalColumnFlow::BindingMap replacements_p)
	    : original_group_index(original_group_index_p), original_aggregate_index(original_aggregate_index_p),
	      original_reference_index(original_reference_index_p), plan(std::move(plan_p)),
	      replacements(std::move(replacements_p)) {
	}

	bool Matches(const LogicalOperator &op) const {
		if (op.type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY || op.children.size() != 1 ||
		    op.children[0]->type != LogicalOperatorType::LOGICAL_CTE_REF) {
			return false;
		}
		auto &aggregate = op.Cast<LogicalAggregate>();
		auto &reference = op.children[0]->Cast<LogicalCTERef>();
		return aggregate.group_index == original_group_index && aggregate.aggregate_index == original_aggregate_index &&
		       reference.table_index == original_reference_index;
	}

	TableIndex original_group_index;
	TableIndex original_aggregate_index;
	TableIndex original_reference_index;
	unique_ptr<LogicalOperator> plan;
	LogicalColumnFlow::BindingMap replacements;
};

} // namespace

MeasureStatePushdownResult BuildDirect(Optimizer &optimizer, unique_ptr<LogicalOperator> candidate,
                                       unique_ptr<MeasureStateProof> proof, CertifiedMeasureState certified) {
	if (!proof || !proof->Matches(*candidate)) {
		throw InternalException("Measure state proof does not match its owned canonical plan");
	}
	auto &reporting = proof->reporting.get();
	const auto group_count = reporting.groups.size();
	const auto atom_count = reporting.expressions.size();
	auto upper_group_index = optimizer.binder.GenerateTableIndex();
	auto upper_aggregate_index = optimizer.binder.GenerateTableIndex();
	auto final_index = optimizer.binder.GenerateTableIndex();
	auto state_bank = StagedMeasureStateBank::Build(optimizer, *proof, certified.atoms, certified.estimate);
	vector<unique_ptr<Expression>> upper_states;
	vector<unique_ptr<Expression>> final_values;
	for (idx_t i = 0; i < atom_count; i++) {
		auto &state_type = state_bank->StateTypes()[i];
		auto combined = AggregateStatePipeline::BindCombine(
		    optimizer.context, make_uniq<BoundColumnRefExpression>(
		                           state_type, ColumnBinding(state_bank->MergeAggregateIndex(), ProjectionIndex(i))));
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

	vector<unique_ptr<Expression>> upper_groups;
	vector<unique_ptr<Expression>> final_expressions;
	for (idx_t i = 0; i < group_count; i++) {
		auto type = state_bank->MergeGroups()[i]->GetReturnType();
		upper_groups.push_back(make_uniq<BoundColumnRefExpression>(
		    type, ColumnBinding(state_bank->MergeGroupIndex(), ProjectionIndex(i))));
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

	auto upper = make_uniq<LogicalAggregate>(upper_group_index, upper_aggregate_index, std::move(upper_states));
	upper->groups = std::move(upper_groups);
	upper->SetEstimatedCardinality(certified.estimate.report_groups);
	auto final = make_uniq<LogicalProjection>(final_index, std::move(final_expressions));
	final->SetEstimatedCardinality(upper->estimated_cardinality);

	auto dedup_owner = std::move(candidate->children[0]);
	upper->children.push_back(std::move(*state_bank).Finish(std::move(dedup_owner)));
	final->children.push_back(std::move(upper));
	final->ResolveOperatorTypes();
	result.plan = std::move(final);
	result.rewritten = true;
	return result;
}

namespace {

BuiltContextBranch BuildContextBranch(Optimizer &optimizer, const ContextMeasureStateProof &proof,
                                      const ContextBranchProof &branch, const StagedMeasureStateBank &state_bank,
                                      const vector<LogicalType> &cte_types, const vector<Identifier> &cte_names,
                                      const MeasureStateEstimate &estimate) {
	auto &original = branch.aggregate.get();
	auto reference =
	    make_uniq<LogicalCTERef>(branch.cte_ref.get().table_index, proof.cte.get().table_index, cte_types, cte_names);
	reference->SetEstimatedCardinality(estimate.pushed_join_rows);
	auto upper_group_index = optimizer.binder.GenerateTableIndex();
	auto upper_aggregate_index = optimizer.binder.GenerateTableIndex();
	auto final_index = optimizer.binder.GenerateTableIndex();

	vector<unique_ptr<Expression>> upper_groups;
	vector<unique_ptr<Expression>> final_expressions;
	for (idx_t i = 0; i < original.groups.size(); i++) {
		auto &type = cte_types[i];
		upper_groups.push_back(
		    make_uniq<BoundColumnRefExpression>(type, ColumnBinding(reference->table_index, ProjectionIndex(i))));
		final_expressions.push_back(
		    make_uniq<BoundColumnRefExpression>(type, ColumnBinding(upper_group_index, ProjectionIndex(i))));
	}
	vector<unique_ptr<Expression>> upper_states;
	vector<unique_ptr<Expression>> final_values;
	for (idx_t i = 0; i < original.expressions.size(); i++) {
		auto state_slot = branch.state_slots[i];
		auto &state_type = state_bank.StateTypes()[state_slot];
		auto state_column = state_bank.MergeGroupCount() + state_slot;
		auto combined = AggregateStatePipeline::BindCombine(
		    optimizer.context, make_uniq<BoundColumnRefExpression>(
		                           state_type, ColumnBinding(reference->table_index, ProjectionIndex(state_column))));
		if (combined->GetReturnType() != state_type) {
			throw InternalException("Context measure combine changed its certified state type");
		}
		upper_states.push_back(std::move(combined));
		auto finalized = AggregateStatePipeline::BindFinalize(
		    optimizer.context,
		    make_uniq<BoundColumnRefExpression>(state_type, ColumnBinding(upper_aggregate_index, ProjectionIndex(i))));
		if (finalized->GetReturnType() != original.expressions[i]->GetReturnType()) {
			throw InternalException("Context measure finalize changed its certified result type");
		}
		final_values.push_back(std::move(finalized));
	}
	for (auto &value : final_values) {
		final_expressions.push_back(std::move(value));
	}

	LogicalColumnFlow::BindingMap replacements;
	for (idx_t i = 0; i < original.groups.size(); i++) {
		replacements[original.group_index][ProjectionIndex(i)] = ColumnBinding(final_index, ProjectionIndex(i));
	}
	for (idx_t i = 0; i < original.expressions.size(); i++) {
		replacements[original.aggregate_index][ProjectionIndex(i)] =
		    ColumnBinding(final_index, ProjectionIndex(original.groups.size() + i));
	}

	auto upper = make_uniq<LogicalAggregate>(upper_group_index, upper_aggregate_index, std::move(upper_states));
	upper->groups = std::move(upper_groups);
	upper->children.push_back(std::move(reference));
	upper->SetEstimatedCardinality(estimate.report_groups);
	auto final = make_uniq<LogicalProjection>(final_index, std::move(final_expressions));
	final->children.push_back(std::move(upper));
	final->SetEstimatedCardinality(estimate.report_groups);
	return BuiltContextBranch(original.group_index, original.aggregate_index, branch.cte_ref.get().table_index,
	                          std::move(final), std::move(replacements));
}

bool MergeContextReplacements(const vector<BuiltContextBranch> &branches, LogicalColumnFlow::BindingMap &result) {
	for (auto &branch : branches) {
		for (auto &table : branch.replacements) {
			for (auto &column : table.second) {
				auto &target = result[table.first][column.first];
				if (target.table_index.IsValid() && target != column.second) {
					return false;
				}
				target = column.second;
			}
		}
	}
	return true;
}

//! Rewrites a detached copy of the canonical context consumer. Projection maps
//! are repaired against the complete, pre-certified binding replacement map;
//! any unsupported shape abandons the detached copy without touching the plan.
class ContextConsumerRewriter : public LogicalOperatorVisitor {
public:
	ContextConsumerRewriter(vector<BuiltContextBranch> &branches_p, const LogicalColumnFlow::BindingMap &replacements_p)
	    : branches(branches_p), replacements(replacements_p) {
	}

	void VisitOperator(unique_ptr<LogicalOperator> &op) override {
		for (auto &branch : branches) {
			if (!branch.Matches(*op)) {
				continue;
			}
			op = std::move(branch.plan);
			rewrite_count++;
			return;
		}
		auto before = rewrite_count;
		if (!op->HasProjectionMap()) {
			LogicalOperatorVisitor::VisitOperator(op);
		} else {
			switch (op->type) {
			case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
				auto &join = op->Cast<LogicalComparisonJoin>();
				VisitProjectionMappedChild(op->children[0], join.left_projection_map);
				VisitProjectionMappedChild(op->children[1], join.right_projection_map);
				break;
			}
			case LogicalOperatorType::LOGICAL_FILTER: {
				auto &filter = op->Cast<LogicalFilter>();
				VisitProjectionMappedChild(op->children[0], filter.projection_map);
				break;
			}
			case LogicalOperatorType::LOGICAL_ORDER_BY: {
				auto &order = op->Cast<LogicalOrder>();
				VisitProjectionMappedChild(op->children[0], order.projection_map);
				break;
			}
			default:
				valid = false;
				return;
			}
			VisitOperatorExpressions(*op);
		}
		if (before != rewrite_count) {
			op->types.clear();
			op->has_estimated_cardinality = false;
		}
	}

	idx_t RewriteCount() const {
		return rewrite_count;
	}

	bool IsValid() const {
		return valid;
	}

	void VisitProjectionMappedChild(unique_ptr<LogicalOperator> &child, vector<ProjectionIndex> &projection_map) {
		auto bindings_before = child->GetColumnBindings();
		for (auto index : projection_map) {
			if (index >= bindings_before.size()) {
				valid = false;
				return;
			}
		}
		VisitOperator(child);
		if (!valid) {
			return;
		}
		auto bindings_after = child->GetColumnBindings();
		vector<ProjectionIndex> repaired;
		repaired.reserve(projection_map.size());
		for (auto index : projection_map) {
			auto desired = LogicalColumnFlow::RemapBinding(bindings_before[index.GetIndex()], replacements);
			idx_t replacement_index;
			for (replacement_index = 0; replacement_index < bindings_after.size(); replacement_index++) {
				if (bindings_after[replacement_index] == desired) {
					break;
				}
			}
			if (replacement_index == bindings_after.size()) {
				valid = false;
				return;
			}
			repaired.emplace_back(replacement_index);
		}
		projection_map = std::move(repaired);
	}

private:
	unique_ptr<Expression> VisitReplace(BoundColumnRefExpression &expression,
	                                    unique_ptr<Expression> *expression_ptr) override {
		expression.BindingMutable() = LogicalColumnFlow::RemapBinding(expression.Binding(), replacements);
		return nullptr;
	}

private:
	vector<BuiltContextBranch> &branches;
	const LogicalColumnFlow::BindingMap &replacements;
	idx_t rewrite_count = 0;
	bool valid = true;
};

} // namespace

MeasureStatePushdownResult BuildContext(Optimizer &optimizer, unique_ptr<LogicalOperator> candidate,
                                        unique_ptr<ContextMeasureStateProof> proof, CertifiedMeasureState certified) {
	MeasureStatePushdownResult fallback;
	fallback.plan = std::move(candidate);
	if (!proof || !proof->Matches(*fallback.plan)) {
		throw InternalException("Context measure state proof does not match its owned canonical CTE");
	}
	auto state_bank = StagedMeasureStateBank::Build(optimizer, *proof, certified.atoms, certified.estimate);
	vector<LogicalType> cte_types;
	vector<Identifier> cte_names;
	for (idx_t i = 0; i < state_bank->MergeGroups().size(); i++) {
		cte_types.push_back(state_bank->MergeGroups()[i]->GetReturnType());
		cte_names.emplace_back(StringUtil::Format("measure_state_g_%llu", i));
	}
	for (idx_t i = 0; i < state_bank->StateTypes().size(); i++) {
		cte_types.push_back(state_bank->StateTypes()[i]);
		cte_names.emplace_back(StringUtil::Format("measure_state_s_%llu", i));
	}

	vector<BuiltContextBranch> built_branches;
	built_branches.reserve(proof->branches.size());
	for (auto &branch : proof->branches) {
		built_branches.push_back(
		    BuildContextBranch(optimizer, *proof, branch, *state_bank, cte_types, cte_names, certified.estimate));
	}
	LogicalColumnFlow::BindingMap replacements;
	if (!MergeContextReplacements(built_branches, replacements)) {
		return fallback;
	}

	// Copy and fully validate the consumer before ownership of D or either CTE
	// child changes. The copied operators deliberately retain their bindings so
	// the certified branch signatures and replacement map remain exact.
	auto consumer = fallback.plan->children[1]->Copy(optimizer.context);
	ContextConsumerRewriter rewriter(built_branches, replacements);
	rewriter.VisitOperator(consumer);
	if (!rewriter.IsValid() || rewriter.RewriteCount() != built_branches.size()) {
		return fallback;
	}
	consumer->ResolveOperatorTypes();

	// After commit starts, ownership moves forward without a recoverable
	// fallback. Expressions, projection maps, output types and branch
	// replacements were checked on detached nodes first.
	auto &cte = proof->cte.get();
	auto candidate_plan = std::move(fallback.plan);
	auto definition_owner = std::move(candidate_plan->children[0]);
	while (definition_owner.get() != &proof->dedup.get()) {
		D_ASSERT(definition_owner->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		         definition_owner->children.size() == 1);
		definition_owner = std::move(definition_owner->children[0]);
	}
	auto state_definition = std::move(*state_bank).Finish(std::move(definition_owner));
	state_definition->ResolveOperatorTypes();
	D_ASSERT(rewriter.RewriteCount() == built_branches.size());
	cte.column_count = cte_types.size();
	cte.children[0] = std::move(state_definition);
	cte.children[1] = std::move(consumer);
	cte.types = cte.children[1]->types;
	cte.SetEstimatedCardinality(certified.estimate.report_groups);
	D_ASSERT(cte.types.size() == cte.GetColumnBindings().size());

	MeasureStatePushdownResult result;
	result.plan = std::move(candidate_plan);
	result.rewritten = true;
	return result;
}

MeasureStatePushdownResult TryOptimizeCandidate(Optimizer &optimizer, unique_ptr<LogicalOperator> candidate) {
	MeasureStatePushdownResult result;
	result.plan = std::move(candidate);
	if (!result.plan) {
		return result;
	}
	auto context_proof = TryProveContext(optimizer, *result.plan);
	if (context_proof) {
		auto certified = TryCertify(optimizer, *context_proof, context_proof->atoms, true);
		if (certified) {
			return BuildContext(optimizer, std::move(result.plan), std::move(context_proof), std::move(*certified));
		}
	}
	auto proof = TryProve(optimizer, *result.plan);
	if (!proof) {
		return result;
	}
	auto certified = TryCertify(optimizer, *proof, proof->atoms, false);
	if (!certified) {
		return result;
	}
	return BuildDirect(optimizer, std::move(result.plan), std::move(proof), std::move(*certified));
}

} // namespace measure_state
} // namespace duckdb
