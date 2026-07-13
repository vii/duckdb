//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/measure_aggregate_lowering.cpp
//
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/measure_aggregate_lowering.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/aggregate_function_catalog_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/aggregate/distributive_function_utils.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/optimizer/measure_aggregate_call.hpp"
#include "duckdb/optimizer/measure_invocation_preparer.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

namespace duckdb {

class MeasureAggregateLoweringState {
public:
	static LogicalAggregate &OwnedAggregate(PreparedMeasureAggregate &prepared) {
		return prepared.OwnedAggregate();
	}

	static LogicalOperator &MutableInput(PreparedMeasureAggregate &prepared) {
		return prepared.MutableInput();
	}

	static unique_ptr<LogicalOperator> CommitAndTakeAggregate(PreparedMeasureAggregate &prepared) {
		return prepared.CommitAndTakeAggregate();
	}
};

namespace {

unique_ptr<Expression> Conjoin(unique_ptr<Expression> left, unique_ptr<Expression> right) {
	if (!left) {
		return right;
	}
	if (!right) {
		return left;
	}
	return make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND, std::move(left), std::move(right));
}

LogicalType RequireBindingType(LogicalOperator &input, const ColumnBinding &binding) {
	LogicalType result;
	if (!LogicalColumnFlow::GetOutputBindingType(input, binding, result)) {
		throw InternalException("Prepared measure input lost required binding %s", binding.ToString());
	}
	return result;
}

unique_ptr<Expression> BindFirst(ClientContext &context, const LogicalType &type, const ColumnBinding &binding,
                                 unique_ptr<Expression> filter) {
	FunctionBinder binder(context);
	vector<unique_ptr<Expression>> children;
	children.push_back(make_uniq<BoundColumnRefExpression>(type, binding));
	return binder.BindAggregateFunction(FirstFunctionGetter::GetFunction(type), std::move(children), std::move(filter),
	                                    AggregateType::NON_DISTINCT);
}

unique_ptr<Expression> BindBoolOr(ClientContext &context, unique_ptr<Expression> child) {
	auto &entry = Catalog::GetEntry<AggregateFunctionCatalogEntry>(
	    context, QualifiedName(Identifier(SYSTEM_CATALOG), Identifier(DEFAULT_SCHEMA), "bool_or"));
	FunctionBinder binder(context);
	vector<unique_ptr<Expression>> children;
	children.push_back(std::move(child));
	ErrorData error;
	auto best_function = binder.BindFunction(entry.name, entry.functions, children, {}, error);
	if (!best_function.IsValid()) {
		error.Throw();
	}
	auto function = entry.functions.GetFunctionByOffset(best_function.GetIndex());
	return binder.BindAggregateFunction(function, std::move(children), nullptr, AggregateType::NON_DISTINCT);
}

bool IsKnownReorderTolerantReducer(const BoundAggregateExpression &aggregate) {
	if (aggregate.Function().GetOrderDependent() == AggregateOrderDependent::NOT_ORDER_DEPENDENT) {
		return true;
	}
	// DuckDB deliberately defaults this property to ORDER_DEPENDENT. Common
	// floating reducers keep that conservative default because accumulation
	// order can change their last bits, but they do not expose a row sequence as
	// their SQL result. Keep this exception narrow and fail closed for unknown
	// functions and sequence-producing built-ins.
	auto &name = aggregate.Function().GetName();
	return name == "sum" || name == "sum_no_overflow" || name == "avg" || name == "favg" || name == "fsum" ||
	       name == "kahan_sum";
}

bool ContainsUnsupportedImplicitOrder(const Expression &expression) {
	if (expression.GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
		auto &aggregate = expression.Cast<BoundAggregateExpression>();
		if ((!aggregate.GetOrderBys() || aggregate.GetOrderBys()->orders.empty()) &&
		    !IsKnownReorderTolerantReducer(aggregate)) {
			return true;
		}
	}
	bool result = false;
	ExpressionIterator::EnumerateChildren(expression, [&](const Expression &child) {
		if (ContainsUnsupportedImplicitOrder(child)) {
			result = true;
		}
	});
	return result;
}

struct NominalMeasureStripPlan {
	vector<unique_ptr<Expression> *> slots;
	vector<unique_ptr<Expression>> replacements;
	vector<LogicalOperator *> operators;

	void Collect(LogicalOperator &op) {
		operators.push_back(&op);
		if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
			auto &projection = op.Cast<LogicalProjection>();
			for (auto &expression : projection.expressions) {
				if (expression->GetReturnType().id() != LogicalTypeId::MEASURE_TYPE) {
					continue;
				}
				slots.push_back(&expression);
				replacements.push_back(make_uniq<BoundConstantExpression>(Value::BOOLEAN(false)));
			}
		}
		for (auto &child : op.children) {
			Collect(*child);
		}
	}

	void Apply() {
		D_ASSERT(slots.size() == replacements.size());
		for (idx_t i = 0; i < slots.size(); i++) {
			*slots[i] = std::move(replacements[i]);
		}
		for (auto op : operators) {
			op->types.clear();
		}
	}
};

unique_ptr<Expression> ExtractAggregateAtoms(unique_ptr<Expression> expression, const Expression &membership,
                                             TableIndex aggregate_index, vector<unique_ptr<Expression>> &aggregates) {
	if (expression->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
		auto &aggregate = expression->Cast<BoundAggregateExpression>();
		aggregate.GetFilterMutable() = Conjoin(std::move(aggregate.GetFilterMutable()), membership.Copy());
		auto output_slot = aggregates.size();
		auto name = expression->GetName();
		auto type = expression->GetReturnType();
		aggregates.push_back(std::move(expression));
		return make_uniq<BoundColumnRefExpression>(name, type,
		                                           ColumnBinding(aggregate_index, ProjectionIndex(output_slot)));
	}
	ExpressionIterator::EnumerateChildren(*expression, [&](unique_ptr<Expression> &child) {
		child = ExtractAggregateAtoms(std::move(child), membership, aggregate_index, aggregates);
	});
	return expression;
}

bool ContainsAggregateAtom(const Expression &expression) {
	if (expression.GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
		return true;
	}
	bool result = false;
	ExpressionIterator::EnumerateChildren(expression, [&](const Expression &child) {
		if (ContainsAggregateAtom(child)) {
			result = true;
		}
	});
	return result;
}

class DeduplicationReference {
public:
	DeduplicationReference(unique_ptr<LogicalCTERef> op_p, vector<ColumnBinding> groups_p,
	                       LogicalColumnFlow::BindingMap source_remap_p, ColumnBinding presence_p,
	                       vector<ColumnBinding> memberships_p)
	    : op(std::move(op_p)), groups(std::move(groups_p)), source_remap(std::move(source_remap_p)),
	      presence(presence_p), memberships(std::move(memberships_p)) {
	}

	const ColumnBinding &Group(idx_t index) const {
		D_ASSERT(index < groups.size());
		return groups[index];
	}

	const LogicalColumnFlow::BindingMap &SourceRemap() const {
		return source_remap;
	}

	const ColumnBinding &Presence() const {
		return presence;
	}

	const ColumnBinding &Membership(idx_t call) const {
		D_ASSERT(call < memberships.size());
		return memberships[call];
	}

	unique_ptr<LogicalOperator> TakeOperator() {
		D_ASSERT(op);
		return std::move(op);
	}

private:
	unique_ptr<LogicalCTERef> op;
	vector<ColumnBinding> groups;
	LogicalColumnFlow::BindingMap source_remap;
	ColumnBinding presence;
	vector<ColumnBinding> memberships;
};

class DeduplicationLayout {
public:
	DeduplicationLayout(idx_t invocation_group_count_p, idx_t dedup_group_count_p, vector<ColumnBinding> sources_p,
	                    idx_t presence_aggregate_p, vector<idx_t> membership_aggregates_p, vector<LogicalType> types_p,
	                    vector<Identifier> names_p)
	    : invocation_group_count(invocation_group_count_p), dedup_group_count(dedup_group_count_p),
	      sources(std::move(sources_p)), presence_aggregate(presence_aggregate_p),
	      membership_aggregates(std::move(membership_aggregates_p)), types(std::move(types_p)),
	      names(std::move(names_p)) {
	}

	ColumnBinding DirectGroup(TableIndex group_index, idx_t group) const {
		D_ASSERT(group < invocation_group_count);
		return ColumnBinding(group_index, ProjectionIndex(group));
	}

	LogicalColumnFlow::BindingMap DirectSourceRemap(TableIndex aggregate_index) const {
		LogicalColumnFlow::BindingMap result;
		for (idx_t i = 0; i < sources.size(); i++) {
			result[sources[i].table_index][sources[i].column_index] =
			    ColumnBinding(aggregate_index, ProjectionIndex(i));
		}
		return result;
	}

	ColumnBinding DirectPresence(TableIndex aggregate_index) const {
		return ColumnBinding(aggregate_index, ProjectionIndex(presence_aggregate));
	}

	ColumnBinding DirectMembership(TableIndex aggregate_index, idx_t call) const {
		D_ASSERT(call < membership_aggregates.size());
		return ColumnBinding(aggregate_index, ProjectionIndex(membership_aggregates[call]));
	}

	idx_t InvocationGroupCount() const {
		return invocation_group_count;
	}

	idx_t DedupGroupCount() const {
		return dedup_group_count;
	}

	const vector<LogicalType> &Types() const {
		return types;
	}

	const vector<Identifier> &Names() const {
		return names;
	}

	DeduplicationReference MakeReference(Binder &binder, TableIndex cte_index) const {
		auto table_index = binder.GenerateTableIndex();
		auto op = make_uniq<LogicalCTERef>(table_index, cte_index, types, names);
		vector<ColumnBinding> groups;
		groups.reserve(invocation_group_count);
		for (idx_t i = 0; i < invocation_group_count; i++) {
			groups.emplace_back(table_index, ProjectionIndex(i));
		}
		LogicalColumnFlow::BindingMap source_remap;
		for (idx_t i = 0; i < sources.size(); i++) {
			source_remap[sources[i].table_index][sources[i].column_index] =
			    ColumnBinding(table_index, ProjectionIndex(dedup_group_count + i));
		}
		auto presence = ColumnBinding(table_index, ProjectionIndex(dedup_group_count + presence_aggregate));
		vector<ColumnBinding> memberships;
		memberships.reserve(membership_aggregates.size());
		for (auto aggregate : membership_aggregates) {
			memberships.emplace_back(table_index, ProjectionIndex(dedup_group_count + aggregate));
		}
		return DeduplicationReference(std::move(op), std::move(groups), std::move(source_remap), presence,
		                              std::move(memberships));
	}

private:
	//! Number of user-visible reporting groups G at the front of D.
	idx_t invocation_group_count;
	//! Number of all D grouping columns: G, the full producer identity Q, and technical P.
	idx_t dedup_group_count;
	//! Original definition inputs, in the same order as D's FIRST aggregates.
	vector<ColumnBinding> sources;
	//! Aggregate-local offsets. CTE readers must add DedupGroupCount().
	idx_t presence_aggregate;
	vector<idx_t> membership_aggregates;
	vector<LogicalType> types;
	vector<Identifier> names;
};

class DeduplicationPlan {
public:
	DeduplicationPlan(unique_ptr<LogicalAggregate> op_p, TableIndex group_index_p, TableIndex aggregate_index_p,
	                  DeduplicationLayout layout_p)
	    : op(std::move(op_p)), group_index(group_index_p), aggregate_index(aggregate_index_p),
	      layout(std::move(layout_p)) {
	}

	DeduplicationPlan(DeduplicationPlan &&) noexcept = default;
	DeduplicationPlan &operator=(DeduplicationPlan &&) = delete;

	const DeduplicationLayout &Layout() const {
		return layout;
	}

	TableIndex GroupIndex() const {
		return group_index;
	}

	TableIndex AggregateIndex() const {
		return aggregate_index;
	}

	unique_ptr<LogicalAggregate> TakeOperator() {
		D_ASSERT(op);
		return std::move(op);
	}

private:
	unique_ptr<LogicalAggregate> op;
	TableIndex group_index;
	TableIndex aggregate_index;
	DeduplicationLayout layout;
};

class StagedMeasureAggregate {
public:
	static StagedMeasureAggregate Direct(DeduplicationPlan dedup, unique_ptr<LogicalAggregate> aggregate,
	                                     unique_ptr<LogicalProjection> output,
	                                     LogicalColumnFlow::BindingMap replacements) {
		return StagedMeasureAggregate(std::move(dedup), std::move(aggregate), std::move(output), nullptr, TableIndex(),
		                              std::move(replacements));
	}

	static StagedMeasureAggregate Shared(DeduplicationPlan dedup, unique_ptr<LogicalOperator> consumer,
	                                     TableIndex cte_index, LogicalColumnFlow::BindingMap replacements) {
		return StagedMeasureAggregate(std::move(dedup), nullptr, nullptr, std::move(consumer), cte_index,
		                              std::move(replacements));
	}

	StagedMeasureAggregate(StagedMeasureAggregate &&) noexcept = default;
	StagedMeasureAggregate &operator=(StagedMeasureAggregate &&) = delete;

	LogicalColumnFlow::BindingMap TakeReplacements() {
		return std::move(replacements);
	}

	unique_ptr<LogicalOperator> Finish(unique_ptr<LogicalOperator> input) && {
		D_ASSERT(input);
		auto dedup_op = dedup.TakeOperator();
		dedup_op->children.push_back(std::move(input));
		if (consumer) {
			D_ASSERT(cte_index.IsValid() && !aggregate && !output);
			return make_uniq<LogicalMaterializedCTE>(Identifier("__measure_d"), cte_index,
			                                         dedup.Layout().Types().size(), std::move(dedup_op),
			                                         std::move(consumer), CTEMaterialize::CTE_MATERIALIZE_ALWAYS);
		}
		D_ASSERT(!cte_index.IsValid() && aggregate && output);
		aggregate->children.push_back(std::move(dedup_op));
		output->children.push_back(std::move(aggregate));
		return std::move(output);
	}

private:
	StagedMeasureAggregate(DeduplicationPlan dedup_p, unique_ptr<LogicalAggregate> aggregate_p,
	                       unique_ptr<LogicalProjection> output_p, unique_ptr<LogicalOperator> consumer_p,
	                       TableIndex cte_index_p, LogicalColumnFlow::BindingMap replacements_p)
	    : dedup(std::move(dedup_p)), aggregate(std::move(aggregate_p)), output(std::move(output_p)),
	      consumer(std::move(consumer_p)), cte_index(cte_index_p), replacements(std::move(replacements_p)) {
	}

	//! These nodes remain separately owned until preparation commits. Finish is
	//! deliberately a no-fail sequence of moves and child attachment.
	DeduplicationPlan dedup;
	unique_ptr<LogicalAggregate> aggregate;
	unique_ptr<LogicalProjection> output;
	unique_ptr<LogicalOperator> consumer;
	TableIndex cte_index;
	LogicalColumnFlow::BindingMap replacements;
};

DeduplicationPlan BuildDeduplicationPlan(ClientContext &context, Binder &binder, PreparedMeasureAggregate &prepared) {
	auto &input = MeasureAggregateLoweringState::MutableInput(prepared);
	auto &bank = prepared.Banks()[0];
	vector<ColumnBinding> sources;
	for (auto &call : prepared.Calls()) {
		vector<ColumnBinding> call_sources;
		LogicalColumnFlow::CollectExpressionBindings(call.Definition(), call_sources);
		LogicalColumnFlow::AppendUniqueBindings(sources, call_sources);
	}

	auto group_index = binder.GenerateTableIndex();
	auto aggregate_index = binder.GenerateTableIndex();
	vector<unique_ptr<Expression>> dedup_aggregates;
	for (idx_t i = 0; i < sources.size(); i++) {
		auto type = RequireBindingType(input, sources[i]);
		dedup_aggregates.push_back(BindFirst(
		    context, type, sources[i], make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, bank.Presence())));
	}

	auto presence_aggregate = dedup_aggregates.size();
	dedup_aggregates.push_back(
	    BindBoolOr(context, make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, bank.Presence())));
	vector<idx_t> membership_aggregates;
	membership_aggregates.reserve(prepared.Calls().size());
	for (auto &call : prepared.Calls()) {
		if (!call.Filter()) {
			membership_aggregates.push_back(presence_aggregate);
			continue;
		}
		auto membership = make_uniq<BoundConjunctionExpression>(
		    ExpressionType::CONJUNCTION_AND, make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, bank.Presence()),
		    call.Filter()->Copy());
		membership_aggregates.push_back(dedup_aggregates.size());
		dedup_aggregates.push_back(BindBoolOr(context, std::move(membership)));
	}

	auto op = make_uniq<LogicalAggregate>(group_index, aggregate_index, std::move(dedup_aggregates));
	for (auto &group : prepared.Groups()) {
		op->groups.push_back(group->Copy());
	}
	for (idx_t i = 0; i < bank.Identity().size(); i++) {
		op->groups.push_back(make_uniq<BoundColumnRefExpression>(bank.Producer().Types()[i], bank.Identity()[i]));
	}
	// Keep null-extended misses separate from a legitimate nullable all-NULL
	// identity tuple. Presence remains an independent witness and is never
	// inferred from an identity component.
	op->groups.push_back(make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, bank.Presence()));
	auto dedup_group_count = op->groups.size();
	vector<LogicalType> output_types;
	for (auto &group : op->groups) {
		output_types.push_back(group->GetReturnType());
	}
	for (auto &aggregate : op->expressions) {
		output_types.push_back(aggregate->GetReturnType());
	}
	vector<Identifier> output_names;
	for (idx_t i = 0; i < output_types.size(); i++) {
		output_names.emplace_back(StringUtil::Format("measure_d_%llu", i));
	}
	DeduplicationLayout layout(prepared.Groups().size(), dedup_group_count, std::move(sources), presence_aggregate,
	                           std::move(membership_aggregates), std::move(output_types), std::move(output_names));
	return DeduplicationPlan(std::move(op), group_index, aggregate_index, std::move(layout));
}

void ValidateCanonicalShape(PreparedMeasureAggregate &prepared) {
	auto &original = MeasureAggregateLoweringState::OwnedAggregate(prepared);
	if (!original.grouping_sets.empty()) {
		auto &grouping_set = original.grouping_sets[0];
		if (grouping_set.size() != original.groups.size()) {
			throw NotImplementedException("Canonical measure lowering requires one complete grouping set");
		}
		for (idx_t i = 0; i < original.groups.size(); i++) {
			if (grouping_set.find(ProjectionIndex(i)) == grouping_set.end()) {
				throw NotImplementedException("Canonical measure lowering requires one complete grouping set");
			}
		}
	}
	if (prepared.Banks().size() != 1) {
		throw NotImplementedException("Canonical measure lowering currently supports one producer bank per aggregate");
	}
	if (prepared.Calls().size() != original.expressions.size()) {
		throw NotImplementedException(
		    "Canonical measure lowering does not yet mix measure and ordinary aggregate outputs");
	}
	for (auto &call : prepared.Calls()) {
		if (call.BankIndex() != 0) {
			throw InternalException("Single-bank measure lowering found a call assigned to another bank");
		}
		if (!ContainsAggregateAtom(call.Definition())) {
			throw NotImplementedException("Canonical measure lowering requires aggregate definition atoms");
		}
		if (ContainsUnsupportedImplicitOrder(call.Definition())) {
			throw NotImplementedException(
			    "Implicitly order-dependent measure definitions require an order-preserving lowering");
		}
	}
}

StagedMeasureAggregate BuildSingleBank(ClientContext &context, Binder &binder, PreparedMeasureAggregate &prepared) {
	// Canonical correctness kernel for one producer bank:
	//
	//   D = GROUP BY (G, Q, P)
	//       FIRST(X) FILTER (P), BOOL_OR(P), BOOL_OR(P AND invocation_filter)
	//   A = GROUP BY G
	//       original aggregate atoms over D.X FILTER (presence AND membership)
	//
	// The output projection reconstructs scalar definitions and the original
	// aggregate-slot order. Later physical fusion must be equivalent to this
	// ordinary-operator plan.
	ValidateCanonicalShape(prepared);
	auto &original = MeasureAggregateLoweringState::OwnedAggregate(prepared);
	for (auto &call : prepared.Calls()) {
		if (!call.ContextModifiers().empty()) {
			throw NotImplementedException("Measure context modifiers require context-membership lowering");
		}
	}

	auto dedup = BuildDeduplicationPlan(context, binder, prepared);
	auto source_remap = dedup.Layout().DirectSourceRemap(dedup.AggregateIndex());

	auto final_group_index = binder.GenerateTableIndex();
	auto final_aggregate_index = binder.GenerateTableIndex();
	vector<unique_ptr<Expression>> final_aggregates;
	vector<unique_ptr<Expression>> measure_outputs(original.expressions.size());
	for (idx_t call_idx = 0; call_idx < prepared.Calls().size(); call_idx++) {
		auto &call = prepared.Calls()[call_idx];
		if (call.OutputSlot() >= measure_outputs.size() || measure_outputs[call.OutputSlot()]) {
			throw InternalException("Prepared measure calls do not map one-to-one to aggregate output slots");
		}
		auto definition = LogicalColumnFlow::CopyWithRemappedBindings(call.Definition(), source_remap);
		unique_ptr<Expression> membership = make_uniq<BoundColumnRefExpression>(
		    LogicalType::BOOLEAN, dedup.Layout().DirectPresence(dedup.AggregateIndex()));
		if (dedup.Layout().DirectMembership(dedup.AggregateIndex(), call_idx) !=
		    dedup.Layout().DirectPresence(dedup.AggregateIndex())) {
			membership =
			    Conjoin(std::move(membership),
			            make_uniq<BoundColumnRefExpression>(
			                LogicalType::BOOLEAN, dedup.Layout().DirectMembership(dedup.AggregateIndex(), call_idx)));
		}
		auto output =
		    ExtractAggregateAtoms(std::move(definition), *membership, final_aggregate_index, final_aggregates);
		if (output->GetReturnType() != call.OutputType()) {
			throw InternalException("Prepared measure output type changed during canonical lowering");
		}
		vector<ColumnBinding> output_bindings;
		LogicalColumnFlow::CollectExpressionBindings(*output, output_bindings);
		for (auto &binding : output_bindings) {
			if (binding.table_index != final_aggregate_index) {
				throw NotImplementedException(
				    "Measure definitions cannot expose producer columns outside aggregate atoms");
			}
		}
		measure_outputs[call.OutputSlot()] = std::move(output);
	}
	for (auto &output : measure_outputs) {
		if (!output) {
			throw InternalException("Canonical measure lowering left an aggregate output slot empty");
		}
	}

	auto final = make_uniq<LogicalAggregate>(final_group_index, final_aggregate_index, std::move(final_aggregates));
	for (idx_t i = 0; i < prepared.Groups().size(); i++) {
		final->groups.push_back(make_uniq<BoundColumnRefExpression>(prepared.Groups()[i]->GetReturnType(),
		                                                            dedup.Layout().DirectGroup(dedup.GroupIndex(), i)));
	}

	auto output_index = binder.GenerateTableIndex();
	vector<unique_ptr<Expression>> output_expressions;
	output_expressions.reserve(prepared.Groups().size() + measure_outputs.size());
	LogicalColumnFlow::BindingMap replacements;
	for (idx_t i = 0; i < prepared.Groups().size(); i++) {
		output_expressions.push_back(make_uniq<BoundColumnRefExpression>(
		    prepared.Groups()[i]->GetReturnType(), ColumnBinding(final_group_index, ProjectionIndex(i))));
		replacements[original.group_index][ProjectionIndex(i)] =
		    ColumnBinding(output_index, ProjectionIndex(output_expressions.size() - 1));
	}
	for (idx_t i = 0; i < measure_outputs.size(); i++) {
		output_expressions.push_back(std::move(measure_outputs[i]));
		replacements[original.aggregate_index][ProjectionIndex(i)] =
		    ColumnBinding(output_index, ProjectionIndex(output_expressions.size() - 1));
	}
	auto output = make_uniq<LogicalProjection>(output_index, std::move(output_expressions));
	return StagedMeasureAggregate::Direct(std::move(dedup), std::move(final), std::move(output),
	                                      std::move(replacements));
}

struct ShiftedContextTerm {
	idx_t group;
	unique_ptr<Expression> value;
};

struct NormalizedMeasureContext {
	vector<idx_t> calls;
	vector<ShiftedContextTerm> shifted_terms;

	bool IsCurrent() const {
		return shifted_terms.empty();
	}
};

enum class BoundaryPathState : uint8_t { NOT_FOUND, PRESERVED, NARROWED };

bool IsDefinitionBoundary(const LogicalOperator &op, TableIndex boundary) {
	return op.type == LogicalOperatorType::LOGICAL_PROJECTION && op.Cast<LogicalProjection>().table_index == boundary;
}

bool PreservesContextAboveChild(const LogicalOperator &op, idx_t child_index) {
	switch (op.type) {
	case LogicalOperatorType::LOGICAL_PROJECTION:
	case LogicalOperatorType::LOGICAL_WINDOW:
	case LogicalOperatorType::LOGICAL_ORDER_BY:
		return true;
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
		auto join_type = op.Cast<LogicalComparisonJoin>().join_type;
		if (child_index == 0) {
			return join_type == JoinType::LEFT || join_type == JoinType::OUTER;
		}
		return join_type == JoinType::RIGHT || join_type == JoinType::OUTER;
	}
	default:
		return false;
	}
}

BoundaryPathState ValidateBoundaryPath(const LogicalOperator &op, TableIndex boundary, string &narrowing_operator) {
	if (IsDefinitionBoundary(op, boundary)) {
		return BoundaryPathState::PRESERVED;
	}
	BoundaryPathState result = BoundaryPathState::NOT_FOUND;
	for (idx_t child_index = 0; child_index < op.children.size(); child_index++) {
		auto child_result = ValidateBoundaryPath(*op.children[child_index], boundary, narrowing_operator);
		if (child_result == BoundaryPathState::NOT_FOUND) {
			continue;
		}
		if (result != BoundaryPathState::NOT_FOUND) {
			throw InternalException("A prepared measure definition boundary occurs on multiple input paths");
		}
		if (child_result == BoundaryPathState::NARROWED || !PreservesContextAboveChild(op, child_index)) {
			if (narrowing_operator.empty()) {
				narrowing_operator = LogicalOperatorToString(op.type);
			}
			result = BoundaryPathState::NARROWED;
		} else {
			result = BoundaryPathState::PRESERVED;
		}
	}
	return result;
}

vector<idx_t> FindGroupIndexes(const PreparedMeasureAggregate &prepared, const Expression &dimension) {
	vector<idx_t> result;
	for (idx_t i = 0; i < prepared.Groups().size(); i++) {
		if (prepared.Groups()[i]->Equals(dimension)) {
			result.push_back(i);
		}
	}
	if (result.empty()) {
		throw BinderException("AT (SET %s = ...): the dimension is not a grouping column of this aggregation",
		                      dimension.GetName());
	}
	return result;
}

void ValidateCallSiteValue(const PreparedMeasureAggregate &prepared, const Expression &expression) {
	for (auto &group : prepared.Groups()) {
		if (group->Equals(expression)) {
			return;
		}
	}
	if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		throw BinderException("AT (SET ...) values may only reference grouping columns, but %s does not match one",
		                      expression.GetName());
	}
	ExpressionIterator::EnumerateChildren(expression,
	                                      [&](const Expression &child) { ValidateCallSiteValue(prepared, child); });
}

void RebindCallSiteValue(const PreparedMeasureAggregate &prepared, unique_ptr<Expression> &expression,
                         const vector<ColumnBinding> &group_bindings) {
	D_ASSERT(prepared.Groups().size() == group_bindings.size());
	for (idx_t i = 0; i < prepared.Groups().size(); i++) {
		if (prepared.Groups()[i]->Equals(*expression)) {
			expression = make_uniq<BoundColumnRefExpression>(expression->GetName(), expression->GetReturnType(),
			                                                 group_bindings[i]);
			return;
		}
	}
	if (expression->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		throw InternalException("Validated SET call-site value retained an unmatched column reference");
	}
	ExpressionIterator::EnumerateChildren(
	    *expression, [&](unique_ptr<Expression> &child) { RebindCallSiteValue(prepared, child, group_bindings); });
}

bool SameShiftedTerms(const vector<ShiftedContextTerm> &left, const vector<ShiftedContextTerm> &right) {
	if (left.size() != right.size()) {
		return false;
	}
	for (idx_t i = 0; i < left.size(); i++) {
		if (left[i].group != right[i].group || !left[i].value->Equals(*right[i].value)) {
			return false;
		}
	}
	return true;
}

vector<NormalizedMeasureContext> NormalizeSetContexts(PreparedMeasureAggregate &prepared) {
	if (prepared.Groups().empty()) {
		throw NotImplementedException("SET measure contexts currently require at least one reporting group");
	}
	vector<NormalizedMeasureContext> result(1);
	for (idx_t call_index = 0; call_index < prepared.Calls().size(); call_index++) {
		auto &call = prepared.Calls()[call_index];
		if (call.ContextModifiers().empty()) {
			result[0].calls.push_back(call_index);
			continue;
		}
		if (call.ContextModifiers().size() != 1 || call.ContextModifiers()[0].kind != MeasureContextModifierKind::SET) {
			throw NotImplementedException("Canonical context lowering currently supports one SET modifier per call");
		}
		if (call.Filter()) {
			throw NotImplementedException(
			    "FILTER on a shifted measure requires an explicit call-site membership policy");
		}
		auto &modifier = call.ContextModifiers()[0];
		if (!modifier.dimension || !modifier.value) {
			throw InternalException("A bound SET context modifier requires both a dimension and value");
		}
		ValidateCallSiteValue(prepared, *modifier.value);
		auto group_indexes = FindGroupIndexes(prepared, *modifier.dimension);
		vector<ShiftedContextTerm> shifted_terms;
		shifted_terms.reserve(group_indexes.size());
		for (auto group_index : group_indexes) {
			shifted_terms.push_back({group_index, modifier.value->Copy()});
		}

		idx_t context_index = DConstants::INVALID_INDEX;
		for (idx_t i = 1; i < result.size(); i++) {
			if (SameShiftedTerms(result[i].shifted_terms, shifted_terms)) {
				context_index = i;
				break;
			}
		}
		if (context_index == DConstants::INVALID_INDEX) {
			context_index = result.size();
			NormalizedMeasureContext context;
			context.shifted_terms = std::move(shifted_terms);
			result.push_back(std::move(context));
		}
		result[context_index].calls.push_back(call_index);
	}
	if (result[0].calls.empty()) {
		throw NotImplementedException("SET measure lowering currently requires one unshifted measure as its anchor");
	}

	string narrowing_operator;
	auto boundary = prepared.Banks()[0].Producer().DefinitionBoundary();
	auto path_state = ValidateBoundaryPath(prepared.Input(), boundary, narrowing_operator);
	if (path_state == BoundaryPathState::NOT_FOUND) {
		throw InternalException("Prepared measure input lost its definition boundary");
	}
	if (path_state == BoundaryPathState::NARROWED) {
		throw NotImplementedException(
		    "SET measure context cannot widen a producer context narrowed by %s above its definition boundary",
		    narrowing_operator);
	}
	return result;
}

struct BuiltMeasureContext {
	unique_ptr<LogicalOperator> op;
	vector<ColumnBinding> groups;
	vector<pair<idx_t, unique_ptr<Expression>>> outputs;
};

BuiltMeasureContext BuildMeasureContext(Binder &binder, PreparedMeasureAggregate &prepared,
                                        const DeduplicationLayout &layout, TableIndex cte_index,
                                        const NormalizedMeasureContext &context) {
	auto reference = layout.MakeReference(binder, cte_index);
	auto aggregate_group_index = binder.GenerateTableIndex();
	auto aggregate_index = binder.GenerateTableIndex();
	vector<unique_ptr<Expression>> aggregates;
	vector<pair<idx_t, unique_ptr<Expression>>> outputs;
	outputs.reserve(context.calls.size());
	for (auto call_index : context.calls) {
		auto &call = prepared.Calls()[call_index];
		auto definition = LogicalColumnFlow::CopyWithRemappedBindings(call.Definition(), reference.SourceRemap());
		unique_ptr<Expression> membership =
		    make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, reference.Presence());
		if (reference.Membership(call_index) != reference.Presence()) {
			membership =
			    Conjoin(std::move(membership),
			            make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, reference.Membership(call_index)));
		}
		auto output = ExtractAggregateAtoms(std::move(definition), *membership, aggregate_index, aggregates);
		if (output->GetReturnType() != call.OutputType()) {
			throw InternalException("Prepared measure output type changed during context lowering");
		}
		vector<ColumnBinding> output_bindings;
		LogicalColumnFlow::CollectExpressionBindings(*output, output_bindings);
		for (auto &binding : output_bindings) {
			if (binding.table_index != aggregate_index) {
				throw NotImplementedException(
				    "Measure definitions cannot expose producer columns outside aggregate atoms");
			}
		}
		outputs.emplace_back(call.OutputSlot(), std::move(output));
	}

	auto aggregate = make_uniq<LogicalAggregate>(aggregate_group_index, aggregate_index, std::move(aggregates));
	vector<ColumnBinding> groups;
	groups.reserve(prepared.Groups().size());
	for (idx_t i = 0; i < prepared.Groups().size(); i++) {
		aggregate->groups.push_back(
		    make_uniq<BoundColumnRefExpression>(prepared.Groups()[i]->GetReturnType(), reference.Group(i)));
		groups.emplace_back(aggregate_group_index, ProjectionIndex(i));
	}
	aggregate->children.push_back(reference.TakeOperator());
	return {std::move(aggregate), std::move(groups), std::move(outputs)};
}

StagedMeasureAggregate BuildSharedSetBank(ClientContext &context, Binder &binder, PreparedMeasureAggregate &prepared) {
	ValidateCanonicalShape(prepared);
	auto contexts = NormalizeSetContexts(prepared);
	D_ASSERT(!contexts.empty() && contexts[0].IsCurrent());
	auto &original = MeasureAggregateLoweringState::OwnedAggregate(prepared);
	auto dedup = BuildDeduplicationPlan(context, binder, prepared);
	auto cte_index = binder.GenerateTableIndex();
	vector<BuiltMeasureContext> built_contexts;
	built_contexts.reserve(contexts.size());
	for (auto &normalized_context : contexts) {
		built_contexts.push_back(BuildMeasureContext(binder, prepared, dedup.Layout(), cte_index, normalized_context));
	}

	auto joined = std::move(built_contexts[0].op);
	auto joined_groups = built_contexts[0].groups;
	vector<unique_ptr<Expression>> measure_outputs(original.expressions.size());
	for (auto &entry : built_contexts[0].outputs) {
		if (entry.first >= measure_outputs.size() || measure_outputs[entry.first]) {
			throw InternalException("Current context produced a duplicate measure output slot");
		}
		measure_outputs[entry.first] = std::move(entry.second);
	}
	for (idx_t context_index = 1; context_index < built_contexts.size(); context_index++) {
		auto &built_context = built_contexts[context_index];
		auto join = make_uniq<LogicalComparisonJoin>(JoinType::LEFT);
		for (idx_t group_index = 0; group_index < prepared.Groups().size(); group_index++) {
			unique_ptr<Expression> left = make_uniq<BoundColumnRefExpression>(
			    prepared.Groups()[group_index]->GetReturnType(), joined_groups[group_index]);
			unique_ptr<Expression> right = make_uniq<BoundColumnRefExpression>(
			    prepared.Groups()[group_index]->GetReturnType(), built_context.groups[group_index]);
			auto comparison = ExpressionType::COMPARE_NOT_DISTINCT_FROM;
			for (auto &shifted_term : contexts[context_index].shifted_terms) {
				if (shifted_term.group != group_index) {
					continue;
				}
				left = shifted_term.value->Copy();
				RebindCallSiteValue(prepared, left, joined_groups);
				if (left->GetReturnType() != right->GetReturnType()) {
					auto common_type =
					    LogicalType::MaxLogicalType(context, left->GetReturnType(), right->GetReturnType());
					left = BoundCastExpression::AddDefaultCastToType(std::move(left), common_type);
					right = BoundCastExpression::AddDefaultCastToType(std::move(right), common_type);
				}
				comparison = ExpressionType::COMPARE_EQUAL;
				break;
			}
			join->conditions.emplace_back(std::move(left), std::move(right), comparison);
		}
		join->children.push_back(std::move(joined));
		join->children.push_back(std::move(built_context.op));
		joined = std::move(join);
		for (auto &entry : built_context.outputs) {
			if (entry.first >= measure_outputs.size() || measure_outputs[entry.first]) {
				throw InternalException("Context branches produced a duplicate measure output slot");
			}
			measure_outputs[entry.first] = std::move(entry.second);
		}
	}
	for (auto &output : measure_outputs) {
		if (!output) {
			throw InternalException("Context lowering left a measure output slot empty");
		}
	}

	auto output_index = binder.GenerateTableIndex();
	vector<unique_ptr<Expression>> output_expressions;
	output_expressions.reserve(prepared.Groups().size() + measure_outputs.size());
	LogicalColumnFlow::BindingMap replacements;
	for (idx_t i = 0; i < prepared.Groups().size(); i++) {
		output_expressions.push_back(
		    make_uniq<BoundColumnRefExpression>(prepared.Groups()[i]->GetReturnType(), joined_groups[i]));
		replacements[original.group_index][ProjectionIndex(i)] =
		    ColumnBinding(output_index, ProjectionIndex(output_expressions.size() - 1));
	}
	for (idx_t i = 0; i < measure_outputs.size(); i++) {
		output_expressions.push_back(std::move(measure_outputs[i]));
		replacements[original.aggregate_index][ProjectionIndex(i)] =
		    ColumnBinding(output_index, ProjectionIndex(output_expressions.size() - 1));
	}
	auto output = make_uniq<LogicalProjection>(output_index, std::move(output_expressions));
	output->children.push_back(std::move(joined));
	return StagedMeasureAggregate::Shared(std::move(dedup), std::move(output), cte_index, std::move(replacements));
}

bool HasContextModifiers(const PreparedMeasureAggregate &prepared) {
	for (auto &call : prepared.Calls()) {
		if (!call.ContextModifiers().empty()) {
			return true;
		}
	}
	return false;
}

bool ContainsMeasureCall(LogicalAggregate &aggregate) {
	for (auto &expression : aggregate.expressions) {
		if (MeasureAggregateCall::TryGet(*expression)) {
			return true;
		}
	}
	return false;
}

void MergeBindingMaps(LogicalColumnFlow::BindingMap &target, const LogicalColumnFlow::BindingMap &source) {
	for (auto &table : source) {
		for (auto &column : table.second) {
			auto &slot = target[table.first][column.first];
			if (slot.table_index.IsValid() && slot != column.second) {
				throw InternalException("Measure lowering produced conflicting binding replacements");
			}
			slot = column.second;
		}
	}
}

LogicalColumnFlow::BindingMap RewriteMeasureAggregates(ClientContext &context, Binder &binder,
                                                       unique_ptr<LogicalOperator> &plan) {
	LogicalColumnFlow::BindingMap child_replacements;
	for (auto &child : plan->children) {
		MergeBindingMaps(child_replacements, RewriteMeasureAggregates(context, binder, child));
	}
	if (!child_replacements.empty()) {
		LogicalOperatorVisitor::EnumerateExpressions(*plan, [&](unique_ptr<Expression> *expression) {
			LogicalColumnFlow::RemapExpressionBindings(**expression, child_replacements);
		});
		plan->types.clear();
	}
	if (plan->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
	    !ContainsMeasureCall(plan->Cast<LogicalAggregate>())) {
		return child_replacements;
	}

	unique_ptr<LogicalOperator> unprepared;
	string error;
	auto prepared = PreparedMeasureAggregate::TryTake(context, std::move(plan), unprepared, error);
	if (!prepared) {
		plan = std::move(unprepared);
		throw NotImplementedException("Could not prepare measure aggregate: %s", error);
	}
	auto built = HasContextModifiers(*prepared) ? BuildSharedSetBank(context, binder, *prepared)
	                                            : BuildSingleBank(context, binder, *prepared);
	NominalMeasureStripPlan strip_plan;
	strip_plan.Collect(MeasureAggregateLoweringState::MutableInput(*prepared));

	auto replacements = built.TakeReplacements();
	auto original = MeasureAggregateLoweringState::CommitAndTakeAggregate(*prepared);
	auto input = std::move(original->Cast<LogicalAggregate>().children[0]);
	strip_plan.Apply();
	plan = std::move(built).Finish(std::move(input));
	MergeBindingMaps(child_replacements, replacements);
	return child_replacements;
}

} // namespace

void MeasureAggregateLowering::Rewrite(ClientContext &context, Binder &binder, unique_ptr<LogicalOperator> &plan) {
	if (plan) {
		RewriteMeasureAggregates(context, binder, plan);
	}
}

} // namespace duckdb
