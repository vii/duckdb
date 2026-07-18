//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/measure_invocation_preparer.cpp
//
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/measure_invocation_preparer.hpp"

#include "duckdb/common/extra_type_info.hpp"
#include "duckdb/optimizer/declared_scan_identity.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/optimizer/measure_aggregate_call.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_join.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

namespace duckdb {

class MeasureInvocationPreparationState {
public:
	static unique_ptr<PreparedMeasureAggregate> TryTake(ClientContext &context, unique_ptr<LogicalOperator> candidate,
	                                                    unique_ptr<LogicalOperator> &unprepared, string &error);

private:
	static bool PrepareBank(ClientContext &context, unique_ptr<LogicalOperator> &input,
	                        LogicalProjection &definition_projection, LogicalGet &source_scan,
	                        DeclaredScanIdentity &declared_identity, vector<PreparedMeasureBank> &banks,
	                        idx_t &bank_index, string &error);
};

//! Coordinates the several individually-transactional visibility operations
//! used by preparation. Every supported mutation is append-only or replaces a
//! scan projection vector, so exact sizes/vectors are sufficient to restore
//! the owned subtree if any later call fails.
class MeasurePreparationMutationGuard {
public:
	explicit MeasurePreparationMutationGuard(LogicalOperator &root) {
		Capture(root);
	}

	~MeasurePreparationMutationGuard() {
		if (!committed) {
			Rollback();
		}
	}

	void Commit() {
		committed = true;
	}

private:
	struct OperatorSnapshot {
		reference<LogicalOperator> op;
		vector<LogicalType> types;
	};
	struct GetSnapshot {
		reference<LogicalGet> get;
		vector<ColumnIndex> column_ids;
		vector<ProjectionIndex> projection_ids;
	};
	struct ProjectionSnapshot {
		reference<LogicalProjection> projection;
		idx_t expression_count;
	};
	struct FilterSnapshot {
		reference<LogicalFilter> filter;
		vector<ProjectionIndex> projection_map;
	};
	struct OrderSnapshot {
		reference<LogicalOrder> order;
		vector<ProjectionIndex> projection_map;
	};
	struct JoinSnapshot {
		reference<LogicalJoin> join;
		vector<ProjectionIndex> left_projection_map;
		vector<ProjectionIndex> right_projection_map;
	};

	void Capture(LogicalOperator &op) {
		operators.push_back({op, op.types});
		switch (op.type) {
		case LogicalOperatorType::LOGICAL_GET: {
			auto &get = op.Cast<LogicalGet>();
			gets.push_back({get, get.GetColumnIds(), get.projection_ids});
			break;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			auto &projection = op.Cast<LogicalProjection>();
			projections.push_back({projection, projection.expressions.size()});
			break;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			auto &filter = op.Cast<LogicalFilter>();
			filters.push_back({filter, filter.projection_map});
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER_BY: {
			auto &order = op.Cast<LogicalOrder>();
			orders.push_back({order, order.projection_map});
			break;
		}
		case LogicalOperatorType::LOGICAL_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_ASOF_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_ANY_JOIN: {
			auto &join = op.Cast<LogicalJoin>();
			joins.push_back({join, join.left_projection_map, join.right_projection_map});
			break;
		}
		default:
			break;
		}
		for (auto &child : op.children) {
			Capture(*child);
		}
	}

	void Rollback() {
		for (auto &snapshot : projections) {
			snapshot.projection.get().expressions.resize(snapshot.expression_count);
		}
		for (auto &snapshot : gets) {
			snapshot.get.get().GetMutableColumnIds() = std::move(snapshot.column_ids);
			snapshot.get.get().projection_ids = std::move(snapshot.projection_ids);
		}
		for (auto &snapshot : filters) {
			snapshot.filter.get().projection_map = std::move(snapshot.projection_map);
		}
		for (auto &snapshot : orders) {
			snapshot.order.get().projection_map = std::move(snapshot.projection_map);
		}
		for (auto &snapshot : joins) {
			snapshot.join.get().left_projection_map = std::move(snapshot.left_projection_map);
			snapshot.join.get().right_projection_map = std::move(snapshot.right_projection_map);
		}
		for (auto &snapshot : operators) {
			snapshot.op.get().types = std::move(snapshot.types);
		}
	}

	bool committed = false;
	vector<OperatorSnapshot> operators;
	vector<GetSnapshot> gets;
	vector<ProjectionSnapshot> projections;
	vector<FilterSnapshot> filters;
	vector<OrderSnapshot> orders;
	vector<JoinSnapshot> joins;
};

//! Restores an exclusively-owned candidate to the caller after every
//! recoverable return. It is declared before the mutation guard so rollback
//! happens before ownership is returned.
class MeasureUnpreparedCandidateGuard {
public:
	MeasureUnpreparedCandidateGuard(unique_ptr<LogicalOperator> &candidate_p, unique_ptr<LogicalOperator> &unprepared_p)
	    : candidate(candidate_p), unprepared(unprepared_p) {
	}

	~MeasureUnpreparedCandidateGuard() {
		if (candidate) {
			unprepared = std::move(candidate);
		}
	}

private:
	unique_ptr<LogicalOperator> &candidate;
	unique_ptr<LogicalOperator> &unprepared;
};

namespace {

optional_ptr<LogicalProjection> FindDefinitionProjection(LogicalOperator &op, const ColumnBinding &binding,
                                                         idx_t &matches) {
	optional_ptr<LogicalProjection> result;
	if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
		auto &projection = op.Cast<LogicalProjection>();
		if (projection.table_index == binding.table_index && binding.column_index < projection.expressions.size()) {
			matches++;
			result = &projection;
		}
	}
	for (auto &child : op.children) {
		auto candidate = FindDefinitionProjection(*child, binding, matches);
		if (candidate) {
			result = candidate;
		}
	}
	return result;
}

optional_ptr<LogicalGet> FindSourceScan(LogicalOperator &op, TableIndex table_index, idx_t &matches) {
	optional_ptr<LogicalGet> result;
	if (op.type == LogicalOperatorType::LOGICAL_GET) {
		auto &get = op.Cast<LogicalGet>();
		if (get.table_index == table_index) {
			matches++;
			result = &get;
		}
	}
	for (auto &child : op.children) {
		auto candidate = FindSourceScan(*child, table_index, matches);
		if (candidate) {
			result = candidate;
		}
	}
	return result;
}

bool SameComponents(const MeasureProducerIdentity &producer, const DeclaredScanIdentity &identity) {
	if (producer.Components() != identity.ColumnIds() || producer.Types().size() != identity.Columns().size()) {
		return false;
	}
	for (idx_t i = 0; i < producer.Types().size(); i++) {
		if (producer.Types()[i] != identity.Columns()[i].type) {
			return false;
		}
	}
	return true;
}

bool ValidateStableExpression(const Expression &expression, const string &description, string &error) {
	if (expression.IsVolatile() || !expression.IsConsistent()) {
		error = description + " must be stable during measure lowering";
		return false;
	}
	return true;
}

bool ValidateBindingsVisible(const Expression &expression, LogicalOperator &input, const string &description,
                             string &error) {
	vector<ColumnBinding> bindings;
	LogicalColumnFlow::CollectExpressionBindings(expression, bindings);
	auto outputs = input.GetColumnBindings();
	for (auto &binding : bindings) {
		bool found = false;
		for (auto &output : outputs) {
			if (output == binding) {
				found = true;
				break;
			}
		}
		if (!found) {
			error = description + " references a binding that is not visible at the prepared input";
			return false;
		}
	}
	return true;
}

idx_t FindPreparedBank(const vector<PreparedMeasureBank> &banks, const LogicalProjection &definition_projection,
                       const LogicalGet &source_scan, const DeclaredScanIdentity &identity) {
	for (idx_t i = 0; i < banks.size(); i++) {
		auto &producer = banks[i].Producer();
		if (producer.DefinitionBoundary() == definition_projection.table_index &&
		    producer.SourceScan() == source_scan.table_index && SameComponents(producer, identity)) {
			return i;
		}
	}
	return DConstants::INVALID_INDEX;
}

bool FindProducer(const MeasureAggregateCall &call, LogicalOperator &input,
                  optional_ptr<LogicalProjection> &definition_projection, optional_ptr<LogicalGet> &source_scan,
                  optional<DeclaredScanIdentity> &declared_identity, vector<ColumnBinding> &definition_sources,
                  string &error, ClientContext &context) {
	ColumnBinding input_binding;
	if (!call.GetInputBinding(input_binding)) {
		error = "MEASURE_AGG currently requires a direct measure-column argument";
		return false;
	}
	if (!ValidateStableExpression(call.Definition(), "The measure definition", error)) {
		return false;
	}
	ColumnBinding definition_binding;
	if (!LogicalColumnFlow::TraceBindingLineage(input, input_binding, definition_binding)) {
		error = "Could not trace the measure invocation to one definition boundary";
		return false;
	}
	idx_t projection_matches = 0;
	definition_projection = FindDefinitionProjection(input, definition_binding, projection_matches);
	if (!definition_projection || projection_matches != 1 || definition_projection->children.size() != 1) {
		error = "The measure definition does not have one unambiguous projection boundary";
		return false;
	}
	auto &definition_output = *definition_projection->expressions[definition_binding.column_index];
	if (definition_output.GetReturnType().id() != LogicalTypeId::MEASURE_TYPE ||
	    !MeasureTypeInfo::SameBoundDefinition(definition_output.GetReturnType(), call.MeasureType())) {
		error = "The invocation and producer projection refer to different bound measure definitions";
		return false;
	}

	LogicalColumnFlow::CollectExpressionBindings(call.Definition(), definition_sources);
	if (definition_sources.empty()) {
		error = "Constant and COUNT(*)-style measure definitions need an explicit producer-boundary identity policy";
		return false;
	}

	TableIndex source_table;
	for (auto &binding : definition_sources) {
		ColumnBinding source;
		if (!LogicalColumnFlow::TraceBindingLineage(*definition_projection->children[0], binding, source)) {
			error = "Could not trace every measure-definition input to its producer scan";
			return false;
		}
		if (!source_table.IsValid()) {
			source_table = source.table_index;
		} else if (source_table != source.table_index) {
			error = "Measure definitions spanning multiple producer scans need an explicit composite boundary policy";
			return false;
		}
		if (LogicalColumnFlow::CanFanOutBinding(*definition_projection->children[0], source)) {
			error = "The measure-definition path can duplicate its source before the definition boundary";
			return false;
		}
	}

	idx_t scan_matches = 0;
	source_scan = FindSourceScan(*definition_projection->children[0], source_table, scan_matches);
	if (!source_scan || scan_matches != 1) {
		error = "The measure definition does not resolve to one producer scan";
		return false;
	}
	declared_identity = DeclaredScanIdentity::TryGet(context, *source_scan);
	if (!declared_identity) {
		error = "The measure producer scan does not declare a complete row identity";
		return false;
	}
	return true;
}

} // namespace

bool MeasureInvocationPreparationState::PrepareBank(ClientContext &context, unique_ptr<LogicalOperator> &input,
                                                    LogicalProjection &definition_projection, LogicalGet &source_scan,
                                                    DeclaredScanIdentity &declared_identity,
                                                    vector<PreparedMeasureBank> &banks, idx_t &bank_index,
                                                    string &error) {
	bank_index = FindPreparedBank(banks, definition_projection, source_scan, declared_identity);
	if (bank_index != DConstants::INVALID_INDEX) {
		return true;
	}

	vector<ColumnBinding> identity_at_boundary_input;
	if (!DeclaredScanIdentityProjector::EnsureVisible(definition_projection.children[0], source_scan, declared_identity,
	                                                  identity_at_boundary_input)) {
		error = "The complete producer identity cannot cross the measure-definition input path";
		return false;
	}
	if (identity_at_boundary_input.size() != declared_identity.ColumnIds().size()) {
		throw InternalException("Declared producer identity exposure changed tuple arity");
	}

	vector<ColumnBinding> definition_outputs;
	definition_outputs.reserve(identity_at_boundary_input.size() + 1);
	for (idx_t i = 0; i < identity_at_boundary_input.size(); i++) {
		auto output_index = ProjectionIndex(definition_projection.expressions.size());
		definition_projection.expressions.push_back(
		    make_uniq<BoundColumnRefExpression>(declared_identity.Columns()[i].type, identity_at_boundary_input[i]));
		definition_outputs.emplace_back(definition_projection.table_index, output_index);
	}
	auto presence_index = ProjectionIndex(definition_projection.expressions.size());
	definition_projection.expressions.push_back(make_uniq<BoundConstantExpression>(Value::BOOLEAN(true)));
	definition_outputs.emplace_back(definition_projection.table_index, presence_index);
	definition_projection.types.clear();
	input->ResolveOperatorTypes();

	vector<ColumnBinding> visible;
	if (!LogicalColumnFlow::MakeBindingsVisible(input, definition_outputs, visible)) {
		error = "The producer identity and presence witness cannot reach the measure invocation together";
		return false;
	}
	if (visible.size() != definition_outputs.size()) {
		throw InternalException("Prepared producer grain exposure changed tuple arity");
	}

	vector<LogicalType> identity_types;
	identity_types.reserve(declared_identity.Columns().size());
	for (auto &column : declared_identity.Columns()) {
		identity_types.push_back(column.type);
	}
	MeasureProducerIdentity producer(definition_projection.table_index, source_scan.table_index,
	                                 vector<column_t>(declared_identity.ColumnIds()), std::move(identity_types));
	vector<ColumnBinding> identity_bindings(visible.begin(), visible.end() - 1);
	banks.push_back(PreparedMeasureBank(std::move(producer), std::move(identity_bindings), visible.back()));
	bank_index = banks.size() - 1;
	return true;
}

namespace {

vector<BoundMeasureContextModifier> CopyContextModifiers(const MeasureAggregateCall &call) {
	vector<BoundMeasureContextModifier> result;
	result.reserve(call.ContextModifiers().size());
	for (auto &modifier : call.ContextModifiers()) {
		result.push_back(modifier.Copy());
	}
	return result;
}

} // namespace

MeasureProducerIdentity::MeasureProducerIdentity(TableIndex definition_boundary_p, TableIndex source_scan_p,
                                                 vector<column_t> components_p, vector<LogicalType> types_p)
    : definition_boundary(definition_boundary_p), source_scan(source_scan_p), components(std::move(components_p)),
      types(std::move(types_p)) {
}

TableIndex MeasureProducerIdentity::DefinitionBoundary() const {
	return definition_boundary;
}

TableIndex MeasureProducerIdentity::SourceScan() const {
	return source_scan;
}

const vector<column_t> &MeasureProducerIdentity::Components() const {
	return components;
}

const vector<LogicalType> &MeasureProducerIdentity::Types() const {
	return types;
}

PreparedMeasureBank::PreparedMeasureBank(MeasureProducerIdentity producer_p, vector<ColumnBinding> identity_p,
                                         ColumnBinding presence_p)
    : producer(std::move(producer_p)), identity(std::move(identity_p)), presence(presence_p) {
}

const MeasureProducerIdentity &PreparedMeasureBank::Producer() const {
	return producer;
}

const vector<ColumnBinding> &PreparedMeasureBank::Identity() const {
	return identity;
}

const ColumnBinding &PreparedMeasureBank::Presence() const {
	return presence;
}

PreparedMeasureCall::PreparedMeasureCall(idx_t output_slot_p, idx_t bank_index_p, MeasureDefinitionKey definition_key_p,
                                         LogicalType output_type_p, unique_ptr<Expression> definition_p,
                                         unique_ptr<Expression> filter_p,
                                         vector<BoundMeasureContextModifier> context_modifiers_p)
    : output_slot(output_slot_p), bank_index(bank_index_p), definition_key(std::move(definition_key_p)),
      output_type(std::move(output_type_p)), definition(std::move(definition_p)), filter(std::move(filter_p)),
      context_modifiers(std::move(context_modifiers_p)) {
}

idx_t PreparedMeasureCall::OutputSlot() const {
	return output_slot;
}

idx_t PreparedMeasureCall::BankIndex() const {
	return bank_index;
}

const MeasureDefinitionKey &PreparedMeasureCall::DefinitionKey() const {
	return definition_key;
}

const LogicalType &PreparedMeasureCall::OutputType() const {
	return output_type;
}

const Expression &PreparedMeasureCall::Definition() const {
	return *definition;
}

optional_ptr<const Expression> PreparedMeasureCall::Filter() const {
	return filter.get();
}

const vector<BoundMeasureContextModifier> &PreparedMeasureCall::ContextModifiers() const {
	return context_modifiers;
}

PreparedMeasureAggregate::PreparedMeasureAggregate(unique_ptr<LogicalOperator> aggregate_p,
                                                   unique_ptr<MeasurePreparationMutationGuard> mutation_guard_p,
                                                   vector<unique_ptr<Expression>> groups_p,
                                                   vector<PreparedMeasureBank> banks_p,
                                                   vector<PreparedMeasureCall> calls_p)
    : aggregate(std::move(aggregate_p)), mutation_guard(std::move(mutation_guard_p)), groups(std::move(groups_p)),
      banks(std::move(banks_p)), calls(std::move(calls_p)) {
}

PreparedMeasureAggregate::PreparedMeasureAggregate(PreparedMeasureAggregate &&) noexcept = default;

PreparedMeasureAggregate::~PreparedMeasureAggregate() = default;

LogicalAggregate &PreparedMeasureAggregate::OwnedAggregate() {
	return aggregate->Cast<LogicalAggregate>();
}

LogicalOperator &PreparedMeasureAggregate::MutableInput() {
	return *aggregate->Cast<LogicalAggregate>().children[0];
}

unique_ptr<LogicalOperator> PreparedMeasureAggregate::CommitAndTakeAggregate() {
	mutation_guard->Commit();
	mutation_guard.reset();
	return std::move(aggregate);
}

unique_ptr<PreparedMeasureAggregate> MeasureInvocationPreparationState::TryTake(ClientContext &context,
                                                                                unique_ptr<LogicalOperator> candidate,
                                                                                unique_ptr<LogicalOperator> &unprepared,
                                                                                string &error) {
	error.clear();
	unprepared.reset();
	MeasureUnpreparedCandidateGuard candidate_guard(candidate, unprepared);
	if (!candidate || candidate->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		error = "Measure invocation preparation requires one logical aggregate candidate";
		return nullptr;
	}
	auto &aggregate = candidate->Cast<LogicalAggregate>();
	vector<pair<idx_t, MeasureAggregateCall>> measure_calls;
	for (idx_t i = 0; i < aggregate.expressions.size(); i++) {
		auto call = MeasureAggregateCall::TryGet(*aggregate.expressions[i]);
		if (call) {
			measure_calls.emplace_back(i, *call);
		}
	}
	if (measure_calls.empty()) {
		return nullptr;
	}
	if (aggregate.children.size() != 1) {
		error = "A measure aggregate must have exactly one input";
		return nullptr;
	}
	if (aggregate.grouping_sets.size() > 1 || !aggregate.grouping_functions.empty()) {
		error = "Measure invocation preparation does not yet support grouping sets";
		return nullptr;
	}

	auto &input = aggregate.children[0];
	auto mutation_guard = make_uniq<MeasurePreparationMutationGuard>(*input);
	input->ResolveOperatorTypes();
	vector<PreparedMeasureBank> banks;
	vector<PreparedMeasureCall> calls;
	for (auto &entry : measure_calls) {
		auto &call = entry.second;
		if (call.Filter() && !ValidateStableExpression(*call.Filter(), "The measure invocation filter", error)) {
			return nullptr;
		}
		for (auto &modifier : call.ContextModifiers()) {
			if ((modifier.dimension &&
			     !ValidateStableExpression(*modifier.dimension, "A measure context dimension", error)) ||
			    (modifier.value && !ValidateStableExpression(*modifier.value, "A measure context value", error))) {
				return nullptr;
			}
		}
		optional_ptr<LogicalProjection> definition_projection;
		optional_ptr<LogicalGet> source_scan;
		optional<DeclaredScanIdentity> declared_identity;
		vector<ColumnBinding> definition_sources;
		if (!FindProducer(call, *input, definition_projection, source_scan, declared_identity, definition_sources,
		                  error, context)) {
			return nullptr;
		}
		idx_t bank_index;
		if (!PrepareBank(context, input, *definition_projection, *source_scan, *declared_identity, banks, bank_index,
		                 error)) {
			return nullptr;
		}

		vector<ColumnBinding> visible_sources;
		if (!LogicalColumnFlow::MakeBindingsVisible(input, definition_sources, visible_sources)) {
			error = "The measure-definition inputs cannot reach the prepared aggregate input";
			return nullptr;
		}
		if (visible_sources.size() != definition_sources.size()) {
			throw InternalException("Prepared definition input exposure changed binding arity");
		}
		LogicalColumnFlow::BindingMap definition_remap;
		for (idx_t i = 0; i < definition_sources.size(); i++) {
			definition_remap[definition_sources[i].table_index][definition_sources[i].column_index] =
			    visible_sources[i];
		}
		auto definition = LogicalColumnFlow::CopyWithRemappedBindings(call.Definition(), definition_remap);
		auto filter = call.Filter() ? call.Filter()->Copy() : nullptr;
		calls.push_back(PreparedMeasureCall(entry.first, bank_index, MeasureTypeInfo::DefinitionKey(call.MeasureType()),
		                                    call.Aggregate().GetReturnType(), std::move(definition), std::move(filter),
		                                    CopyContextModifiers(call)));
	}

	vector<unique_ptr<Expression>> groups;
	groups.reserve(aggregate.groups.size());
	for (auto &group : aggregate.groups) {
		groups.push_back(group->Copy());
	}

	input->ResolveOperatorTypes();
	for (auto &group : groups) {
		if (!ValidateBindingsVisible(*group, *input, "A measure grouping expression", error)) {
			return nullptr;
		}
	}
	for (auto &call : calls) {
		if (!ValidateBindingsVisible(call.Definition(), *input, "A prepared measure definition", error) ||
		    (call.Filter() && !ValidateBindingsVisible(*call.Filter(), *input, "A measure invocation filter", error))) {
			return nullptr;
		}
		for (auto &modifier : call.ContextModifiers()) {
			if ((modifier.dimension &&
			     !ValidateBindingsVisible(*modifier.dimension, *input, "A measure context dimension", error)) ||
			    (modifier.value &&
			     !ValidateBindingsVisible(*modifier.value, *input, "A measure context value", error))) {
				return nullptr;
			}
		}
	}
	return unique_ptr<PreparedMeasureAggregate>(new PreparedMeasureAggregate(
	    std::move(candidate), std::move(mutation_guard), std::move(groups), std::move(banks), std::move(calls)));
}

unique_ptr<PreparedMeasureAggregate> PreparedMeasureAggregate::TryTake(ClientContext &context,
                                                                       unique_ptr<LogicalOperator> candidate,
                                                                       unique_ptr<LogicalOperator> &unprepared,
                                                                       string &error) {
	return MeasureInvocationPreparationState::TryTake(context, std::move(candidate), unprepared, error);
}

const LogicalOperator &PreparedMeasureAggregate::Input() const {
	return *aggregate->Cast<LogicalAggregate>().children[0];
}

const vector<unique_ptr<Expression>> &PreparedMeasureAggregate::Groups() const {
	return groups;
}

const vector<PreparedMeasureBank> &PreparedMeasureAggregate::Banks() const {
	return banks;
}

const vector<PreparedMeasureCall> &PreparedMeasureAggregate::Calls() const {
	return calls;
}

} // namespace duckdb
