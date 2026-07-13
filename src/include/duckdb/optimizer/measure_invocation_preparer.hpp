//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/measure_invocation_preparer.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/measure_definition_key.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression/bound_measure_context_shift_expression.hpp"

namespace duckdb {

class ClientContext;
class Expression;
class LogicalAggregate;
class LogicalOperator;
class MeasureAggregateLowering;
class MeasureAggregateLoweringState;
class MeasureInvocationPreparationState;
class MeasurePreparationMutationGuard;

//! Immutable proof of the exact producer boundary and its complete ordered
//! scan-declared identity tuple. Presence is deliberately not stored here: it
//! is a path-relative witness in PreparedMeasureBank.
class MeasureProducerIdentity {
public:
	MeasureProducerIdentity(MeasureProducerIdentity &&) noexcept = default;
	MeasureProducerIdentity &operator=(MeasureProducerIdentity &&) noexcept = default;
	MeasureProducerIdentity(const MeasureProducerIdentity &) = delete;
	MeasureProducerIdentity &operator=(const MeasureProducerIdentity &) = delete;

	TableIndex DefinitionBoundary() const;
	TableIndex SourceScan() const;
	const vector<column_t> &Components() const;
	const vector<LogicalType> &Types() const;

private:
	friend class MeasureInvocationPreparationState;
	MeasureProducerIdentity(TableIndex definition_boundary, TableIndex source_scan, vector<column_t> components,
	                        vector<LogicalType> types);

	TableIndex definition_boundary;
	TableIndex source_scan;
	vector<column_t> components;
	vector<LogicalType> types;
};

//! One producer bank as visible at the prepared aggregate input. `Identity`
//! may repeat after joins. `Presence` is TRUE at the definition boundary and
//! becomes NULL only when a later outer join supplies no producer row.
class PreparedMeasureBank {
public:
	PreparedMeasureBank(PreparedMeasureBank &&) noexcept = default;
	PreparedMeasureBank &operator=(PreparedMeasureBank &&) noexcept = default;
	PreparedMeasureBank(const PreparedMeasureBank &) = delete;
	PreparedMeasureBank &operator=(const PreparedMeasureBank &) = delete;

	const MeasureProducerIdentity &Producer() const;
	const vector<ColumnBinding> &Identity() const;
	const ColumnBinding &Presence() const;

private:
	friend class MeasureInvocationPreparationState;
	PreparedMeasureBank(MeasureProducerIdentity producer, vector<ColumnBinding> identity, ColumnBinding presence);

	MeasureProducerIdentity producer;
	vector<ColumnBinding> identity;
	ColumnBinding presence;
};

//! Move-only input to the canonical D/A builder for one invocation.
class PreparedMeasureCall {
public:
	PreparedMeasureCall(PreparedMeasureCall &&) noexcept = default;
	PreparedMeasureCall &operator=(PreparedMeasureCall &&) noexcept = default;
	PreparedMeasureCall(const PreparedMeasureCall &) = delete;
	PreparedMeasureCall &operator=(const PreparedMeasureCall &) = delete;

	idx_t OutputSlot() const;
	idx_t BankIndex() const;
	const MeasureDefinitionKey &DefinitionKey() const;
	const LogicalType &OutputType() const;
	const Expression &Definition() const;
	optional_ptr<const Expression> Filter() const;
	const vector<BoundMeasureContextModifier> &ContextModifiers() const;

private:
	friend class MeasureInvocationPreparationState;
	PreparedMeasureCall(idx_t output_slot, idx_t bank_index, MeasureDefinitionKey definition_key,
	                    LogicalType output_type, unique_ptr<Expression> definition, unique_ptr<Expression> filter,
	                    vector<BoundMeasureContextModifier> context_modifiers);

	idx_t output_slot;
	idx_t bank_index;
	MeasureDefinitionKey definition_key;
	LogicalType output_type;
	unique_ptr<Expression> definition;
	unique_ptr<Expression> filter;
	vector<BoundMeasureContextModifier> context_modifiers;
};

//! Exclusive transactional ownership of one candidate LogicalAggregate and
//! its prepared measure invocations. Every proof is scoped to the exact owned
//! input subtree. This preparation is backend-neutral: the canonical builder
//! must still validate the aggregate capabilities of its chosen lowering.
class PreparedMeasureAggregate {
public:
	//! Takes exclusive ownership of `candidate`. On success, returns a prepared
	//! handle and leaves `unprepared` empty. The output slot is cleared first.
	//! Otherwise, returns nullptr and moves the exact rolled-back candidate into
	//! `unprepared`; an empty error means it contained no measure calls.
	static unique_ptr<PreparedMeasureAggregate> TryTake(ClientContext &context, unique_ptr<LogicalOperator> candidate,
	                                                    unique_ptr<LogicalOperator> &unprepared, string &error);

	PreparedMeasureAggregate(PreparedMeasureAggregate &&) noexcept;
	PreparedMeasureAggregate &operator=(PreparedMeasureAggregate &&) noexcept = delete;
	PreparedMeasureAggregate(const PreparedMeasureAggregate &) = delete;
	PreparedMeasureAggregate &operator=(const PreparedMeasureAggregate &) = delete;
	~PreparedMeasureAggregate();

	const LogicalOperator &Input() const;
	const vector<unique_ptr<Expression>> &Groups() const;
	const vector<PreparedMeasureBank> &Banks() const;
	const vector<PreparedMeasureCall> &Calls() const;

private:
	friend class MeasureAggregateLowering;
	friend class MeasureAggregateLoweringState;
	friend class MeasureInvocationPreparationState;
	PreparedMeasureAggregate(unique_ptr<LogicalOperator> aggregate,
	                         unique_ptr<MeasurePreparationMutationGuard> mutation_guard,
	                         vector<unique_ptr<Expression>> groups, vector<PreparedMeasureBank> banks,
	                         vector<PreparedMeasureCall> calls);
	LogicalAggregate &OwnedAggregate();
	LogicalOperator &MutableInput();
	unique_ptr<LogicalOperator> CommitAndTakeAggregate();

	unique_ptr<LogicalOperator> aggregate;
	unique_ptr<MeasurePreparationMutationGuard> mutation_guard;
	vector<unique_ptr<Expression>> groups;
	vector<PreparedMeasureBank> banks;
	vector<PreparedMeasureCall> calls;
};

} // namespace duckdb
