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
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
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

class DeduplicationLayout {
public:
	DeduplicationLayout(idx_t invocation_group_count_p, idx_t dedup_group_count_p,
	                    vector<ColumnBinding> sources_p, idx_t presence_aggregate_p,
	                    vector<idx_t> membership_aggregates_p, vector<LogicalType> types_p,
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
	StagedMeasureAggregate(DeduplicationPlan dedup_p, unique_ptr<LogicalAggregate> aggregate_p,
	                       unique_ptr<LogicalProjection> output_p, LogicalColumnFlow::BindingMap replacements_p)
	    : dedup(std::move(dedup_p)), aggregate(std::move(aggregate_p)), output(std::move(output_p)),
	      replacements(std::move(replacements_p)) {
	}

	StagedMeasureAggregate(StagedMeasureAggregate &&) noexcept = default;
	StagedMeasureAggregate &operator=(StagedMeasureAggregate &&) = delete;

	const LogicalColumnFlow::BindingMap &Replacements() const {
		return replacements;
	}

	unique_ptr<LogicalOperator> Finish(unique_ptr<LogicalOperator> input) {
		D_ASSERT(input && aggregate && output);
		auto dedup_op = dedup.TakeOperator();
		dedup_op->children.push_back(std::move(input));
		aggregate->children.push_back(std::move(dedup_op));
		output->children.push_back(std::move(aggregate));
		return std::move(output);
	}

private:
	//! These nodes remain separately owned until preparation commits. Finish is
	//! deliberately a no-fail sequence of moves and child attachment.
	DeduplicationPlan dedup;
	unique_ptr<LogicalAggregate> aggregate;
	unique_ptr<LogicalProjection> output;
	LogicalColumnFlow::BindingMap replacements;
};

DeduplicationPlan BuildDeduplicationPlan(ClientContext &context, Binder &binder,
	                                     PreparedMeasureAggregate &prepared) {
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
		    ExpressionType::CONJUNCTION_AND,
		    make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, bank.Presence()), call.Filter()->Copy());
		membership_aggregates.push_back(dedup_aggregates.size());
		dedup_aggregates.push_back(BindBoolOr(context, std::move(membership)));
	}

	auto op = make_uniq<LogicalAggregate>(group_index, aggregate_index, std::move(dedup_aggregates));
	for (auto &group : prepared.Groups()) {
		op->groups.push_back(group->Copy());
	}
	for (idx_t i = 0; i < bank.Identity().size(); i++) {
		op->groups.push_back(
		    make_uniq<BoundColumnRefExpression>(bank.Producer().Types()[i], bank.Identity()[i]));
	}
	// Keep null-extended misses separate from a legitimate nullable all-NULL
	// identity tuple. Presence remains an independent witness and is never
	// inferred from an identity component.
	op->groups.push_back(
	    make_uniq<BoundColumnRefExpression>(LogicalType::BOOLEAN, bank.Presence()));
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
		if (!call.ContextModifiers().empty()) {
			throw NotImplementedException("Measure context modifiers require context-membership lowering");
		}
		if (!ContainsAggregateAtom(call.Definition())) {
			throw NotImplementedException("Canonical measure lowering requires aggregate definition atoms");
		}
		if (ContainsUnsupportedImplicitOrder(call.Definition())) {
			throw NotImplementedException(
			    "Implicitly order-dependent measure definitions require an order-preserving lowering");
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
			                LogicalType::BOOLEAN,
			                dedup.Layout().DirectMembership(dedup.AggregateIndex(), call_idx)));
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
		final->groups.push_back(make_uniq<BoundColumnRefExpression>(
		    prepared.Groups()[i]->GetReturnType(), dedup.Layout().DirectGroup(dedup.GroupIndex(), i)));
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
	return StagedMeasureAggregate(std::move(dedup), std::move(final), std::move(output), std::move(replacements));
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
	auto built = BuildSingleBank(context, binder, *prepared);
	NominalMeasureStripPlan strip_plan;
	strip_plan.Collect(MeasureAggregateLoweringState::MutableInput(*prepared));

	auto original = MeasureAggregateLoweringState::CommitAndTakeAggregate(*prepared);
	auto input = std::move(original->Cast<LogicalAggregate>().children[0]);
	strip_plan.Apply();
	plan = built.Finish(std::move(input));
	MergeBindingMaps(child_replacements, built.Replacements());
	return child_replacements;
}

} // namespace

void MeasureAggregateLowering::Rewrite(ClientContext &context, Binder &binder, unique_ptr<LogicalOperator> &plan) {
	if (plan) {
		RewriteMeasureAggregates(context, binder, plan);
	}
}

} // namespace duckdb
