#include "duckdb/planner/logical_operator_deep_copy.hpp"

#include "duckdb/common/type_visitor.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_parameter_expression.hpp"
#include "duckdb/planner/expression/list.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/list.hpp"

namespace duckdb {

static void ReplaceTableBindings(LogicalType &type,
                                 const std::unordered_map<TableIndex, TableIndex> &table_idx_replacements,
                                 unordered_map<MeasureDefinitionKey, MeasureDefinitionKey> &definition_key_replacements,
                                 optional_ptr<bound_parameter_map_t> parameter_data);

static void ReplaceTableBindings(vector<LogicalType> &types,
                                 const std::unordered_map<TableIndex, TableIndex> &table_idx_replacements,
                                 unordered_map<MeasureDefinitionKey, MeasureDefinitionKey> &definition_key_replacements,
                                 optional_ptr<bound_parameter_map_t> parameter_data) {
	for (auto &type : types) {
		ReplaceTableBindings(type, table_idx_replacements, definition_key_replacements, parameter_data);
	}
}

static void ReplaceTableBindings(Expression &expr,
                                 const std::unordered_map<TableIndex, TableIndex> &table_idx_replacements,
                                 unordered_map<MeasureDefinitionKey, MeasureDefinitionKey> &definition_key_replacements,
                                 optional_ptr<bound_parameter_map_t> parameter_data) {
	auto return_type = expr.GetReturnType();
	ReplaceTableBindings(return_type, table_idx_replacements, definition_key_replacements, parameter_data);
	expr.SetReturnType(std::move(return_type));
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		auto &bound_column_ref = expr.Cast<BoundColumnRefExpression>();
		auto entry = table_idx_replacements.find(bound_column_ref.Binding().table_index);
		if (entry != table_idx_replacements.end()) {
			bound_column_ref.BindingMutable().table_index = entry->second;
		}
	} else if (expr.GetExpressionClass() == ExpressionClass::BOUND_PARAMETER) {
		auto &bound_parameter = expr.Cast<BoundParameterExpression>();
		if (parameter_data) {
			auto entry = parameter_data->find(bound_parameter.Identifier());
			if (entry != parameter_data->end()) {
				bound_parameter.ParameterDataMutable() = entry->second;
			}
		}
	} else if (expr.GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
		auto &bound_aggregate = expr.Cast<BoundAggregateExpression>();
		for (auto &argument : bound_aggregate.FunctionMutable().GetArguments()) {
			ReplaceTableBindings(argument, table_idx_replacements, definition_key_replacements, parameter_data);
		}
	} else if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
		auto &bound_function = expr.Cast<BoundFunctionExpression>();
		for (auto &argument : bound_function.FunctionMutable().GetArguments()) {
			ReplaceTableBindings(argument, table_idx_replacements, definition_key_replacements, parameter_data);
		}
	}

	ExpressionIterator::EnumerateChildren(expr, [&](Expression &child) {
		ReplaceTableBindings(child, table_idx_replacements, definition_key_replacements, parameter_data);
	});
}

static MeasureDefinitionKey ForkBoundDefinition(
    const MeasureDefinitionKey &definition_key,
    unordered_map<MeasureDefinitionKey, MeasureDefinitionKey> &definition_key_replacements) {
	auto entry = definition_key_replacements.find(definition_key);
	if (entry != definition_key_replacements.end()) {
		return entry->second;
	}
	auto forked_key = definition_key.ForkInstance();
	definition_key_replacements.emplace(definition_key, forked_key);
	return forked_key;
}

static void ReplaceTableBindings(LogicalType &type,
                                 const std::unordered_map<TableIndex, TableIndex> &table_idx_replacements,
                                 unordered_map<MeasureDefinitionKey, MeasureDefinitionKey> &definition_key_replacements,
                                 optional_ptr<bound_parameter_map_t> parameter_data) {
	type = TypeVisitor::VisitReplace(type, [&](const LogicalType &current_type) -> LogicalType {
		if (current_type.id() != LogicalTypeId::MEASURE_TYPE) {
			return current_type;
		}
		auto &bound_expression = MeasureTypeInfo::BoundMeasureExpression(current_type);
		auto bound_measure_expression = bound_expression ? bound_expression->Copy() : nullptr;
		if (bound_measure_expression) {
			ReplaceTableBindings(*bound_measure_expression, table_idx_replacements, definition_key_replacements,
			                     parameter_data);
		}
		auto definition_key =
		    ForkBoundDefinition(MeasureTypeInfo::DefinitionKey(current_type), definition_key_replacements);
		return LogicalType::MEASURE_TYPE(MeasureTypeInfo::MeasureOutputType(current_type),
		                                 MeasureTypeInfo::MeasureAlias(current_type), std::move(bound_measure_expression),
		                                 definition_key);
	});
}

LogicalOperatorDeepCopy::LogicalOperatorDeepCopy(Binder &binder, optional_ptr<bound_parameter_map_t> parameter_data)
    : binder(binder), parameter_data(parameter_data) {
}

unique_ptr<LogicalOperator> LogicalOperatorDeepCopy::DeepCopy(unique_ptr<duckdb::LogicalOperator> &op) {
	definition_key_replacements.clear();
	auto copy = op->Copy(binder.context);
	VisitOperator(*copy);
	TableBindingReplacer replacer(table_idx_replacements, definition_key_replacements, parameter_data);
	replacer.VisitOperator(*copy);
	return copy;
}

static void ReplaceOperatorTypes(
    LogicalOperator &op, const std::unordered_map<TableIndex, TableIndex> &table_idx_replacements,
    unordered_map<MeasureDefinitionKey, MeasureDefinitionKey> &definition_key_replacements,
    optional_ptr<bound_parameter_map_t> parameter_data) {
	ReplaceTableBindings(op.types, table_idx_replacements, definition_key_replacements, parameter_data);
	switch (op.type) {
	case LogicalOperatorType::LOGICAL_GET: {
		auto &get = op.Cast<LogicalGet>();
		ReplaceTableBindings(get.returned_types, table_idx_replacements, definition_key_replacements, parameter_data);
		ReplaceTableBindings(get.input_table_types, table_idx_replacements, definition_key_replacements, parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_CHUNK_GET: {
		auto &get = op.Cast<LogicalColumnDataGet>();
		ReplaceTableBindings(get.chunk_types, table_idx_replacements, definition_key_replacements, parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_DELIM_GET: {
		auto &get = op.Cast<LogicalDelimGet>();
		ReplaceTableBindings(get.chunk_types, table_idx_replacements, definition_key_replacements, parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_EXPRESSION_GET: {
		auto &get = op.Cast<LogicalExpressionGet>();
		ReplaceTableBindings(get.expr_types, table_idx_replacements, definition_key_replacements, parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_CTE_REF: {
		auto &cteref = op.Cast<LogicalCTERef>();
		ReplaceTableBindings(cteref.chunk_types, table_idx_replacements, definition_key_replacements, parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_EMPTY_RESULT: {
		auto &empty_result = op.Cast<LogicalEmptyResult>();
		ReplaceTableBindings(empty_result.return_types, table_idx_replacements, definition_key_replacements,
		                     parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_PIVOT: {
		auto &pivot = op.Cast<LogicalPivot>();
		ReplaceTableBindings(pivot.bound_pivot.types, table_idx_replacements, definition_key_replacements,
		                     parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
		auto &cte = op.Cast<LogicalRecursiveCTE>();
		ReplaceTableBindings(cte.internal_types, table_idx_replacements, definition_key_replacements, parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_INSERT: {
		auto &insert = op.Cast<LogicalInsert>();
		ReplaceTableBindings(insert.on_conflict_info.expected_set_types, table_idx_replacements,
		                     definition_key_replacements, parameter_data);
		ReplaceTableBindings(insert.on_conflict_info.set_types, table_idx_replacements, definition_key_replacements,
		                     parameter_data);
		ReplaceTableBindings(insert.expected_types, table_idx_replacements, definition_key_replacements, parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_COPY_TO_FILE: {
		auto &copy = op.Cast<LogicalCopyToFile>();
		ReplaceTableBindings(copy.expected_types, table_idx_replacements, definition_key_replacements, parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN: {
		auto &join = op.Cast<LogicalDependentJoin>();
		ReplaceTableBindings(join.child_types, table_idx_replacements, definition_key_replacements, parameter_data);
		ReplaceTableBindings(join.child_targets, table_idx_replacements, definition_key_replacements, parameter_data);
		break;
	}
	case LogicalOperatorType::LOGICAL_ASOF_JOIN:
	case LogicalOperatorType::LOGICAL_DELIM_JOIN:
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
		auto &join = op.Cast<LogicalComparisonJoin>();
		ReplaceTableBindings(join.mark_types, table_idx_replacements, definition_key_replacements, parameter_data);
		break;
	}
	default:
		break;
	}
}

// The following templates of TableIndexAccessor with ReplaceTableIndex and ReplaceTableIndexMulti
// reduces the amount of code significantly.
template <typename T>
struct TableIndexAccessor {
	static TableIndex &Get(T &plan) {
		return plan.table_index; // default
	}
};

template <>
struct TableIndexAccessor<LogicalAggregate> {
	static vector<reference<TableIndex>> Get(LogicalAggregate &plan) {
		return {std::ref(plan.group_index), std::ref(plan.aggregate_index), std::ref(plan.groupings_index)};
	}
};

template <>
struct TableIndexAccessor<LogicalWindow> {
	static TableIndex &Get(LogicalWindow &plan) {
		return plan.window_index;
	}
};

template <>
struct TableIndexAccessor<LogicalUnnest> {
	static TableIndex &Get(LogicalUnnest &plan) {
		return plan.unnest_index;
	}
};

template <>
struct TableIndexAccessor<LogicalPivot> {
	static TableIndex &Get(LogicalPivot &plan) {
		return plan.pivot_index;
	}
};

template <>
struct TableIndexAccessor<LogicalJoin> {
	static TableIndex &Get(LogicalJoin &plan) {
		return plan.mark_index;
	}
};

// Single-field version
template <typename T>
void LogicalOperatorDeepCopy::ReplaceTableIndex(LogicalOperator &op) {
	auto &plan = op.Cast<T>();
	auto &field = TableIndexAccessor<T>::Get(plan);
	auto new_idx = binder.GenerateTableIndex();
	table_idx_replacements[field] = new_idx;
	field = new_idx;
}

// Multi-field version
template <typename T>
void LogicalOperatorDeepCopy::ReplaceTableIndexMulti(LogicalOperator &op) {
	auto &plan = op.Cast<T>();
	for (auto &field_ref : TableIndexAccessor<T>::Get(plan)) {
		auto &field = field_ref.get();
		auto new_idx = binder.GenerateTableIndex();
		table_idx_replacements[field] = new_idx;
		field = new_idx;
	}
}

void LogicalOperatorDeepCopy::VisitOperator(LogicalOperator &op) {
	// Because we are changing table bindings, VisitOperatorChildren will clear projection maps
	// Therefore, the recursion is implemented here to avoid that
	for (auto &child : op.children) {
		VisitOperator(*child);
	}

	switch (op.type) {
	case LogicalOperatorType::LOGICAL_PROJECTION:
		ReplaceTableIndex<LogicalProjection>(op);
		break;

	case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		ReplaceTableIndexMulti<LogicalAggregate>(op);
		break;

	case LogicalOperatorType::LOGICAL_WINDOW:
		ReplaceTableIndex<LogicalWindow>(op);
		break;
	case LogicalOperatorType::LOGICAL_UNNEST: {
		ReplaceTableIndex<LogicalUnnest>(op);
		break;
	}
	case LogicalOperatorType::LOGICAL_PIVOT: {
		ReplaceTableIndex<LogicalPivot>(op);
		break;
	}

	// -----------------------------
	// Data sources
	// -----------------------------
	case LogicalOperatorType::LOGICAL_GET: {
		ReplaceTableIndex<LogicalGet>(op);
		break;
	}
	case LogicalOperatorType::LOGICAL_CHUNK_GET: {
		ReplaceTableIndex<LogicalColumnDataGet>(op);
		break;
	}
	case LogicalOperatorType::LOGICAL_DELIM_GET: {
		ReplaceTableIndex<LogicalDelimGet>(op);
		break;
	}
	case LogicalOperatorType::LOGICAL_EXPRESSION_GET: {
		ReplaceTableIndex<LogicalExpressionGet>(op);
		break;
	}
	case LogicalOperatorType::LOGICAL_DUMMY_SCAN: {
		ReplaceTableIndex<LogicalDummyScan>(op);
		break;
	}
	case LogicalOperatorType::LOGICAL_CTE_REF: {
		ReplaceTableIndex<LogicalCTERef>(op);
		break;
	}
	// -----------------------------
	// Joins
	// -----------------------------
	case LogicalOperatorType::LOGICAL_DELIM_JOIN:
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
	case LogicalOperatorType::LOGICAL_ANY_JOIN:
	case LogicalOperatorType::LOGICAL_ASOF_JOIN:
	case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
	case LogicalOperatorType::LOGICAL_JOIN: {
		auto &join = op.Cast<LogicalJoin>();
		// Only replace the mark index for JOINs that have a valid mark index in the first place
		if (join.join_type == JoinType::MARK) {
			ReplaceTableIndex<LogicalJoin>(op);
		}
		break;
	}
	// -----------------------------
	// SetOps
	// -----------------------------
	case LogicalOperatorType::LOGICAL_UNION:
	case LogicalOperatorType::LOGICAL_EXCEPT:
	case LogicalOperatorType::LOGICAL_INTERSECT: {
		ReplaceTableIndex<LogicalSetOperation>(op);
		break;
	}
	case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
	case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
		ReplaceTableIndex<LogicalCTE>(op);
		break;
	}

	case LogicalOperatorType::LOGICAL_INSERT: {
		ReplaceTableIndex<LogicalInsert>(op);
		break;
	}
	case LogicalOperatorType::LOGICAL_DELETE: {
		ReplaceTableIndex<LogicalDelete>(op);
		break;
	}
	case LogicalOperatorType::LOGICAL_UPDATE: {
		ReplaceTableIndex<LogicalUpdate>(op);
		break;
	}
	case LogicalOperatorType::LOGICAL_MERGE_INTO: {
		ReplaceTableIndex<LogicalMergeInto>(op);
		break;
	}

	default:
		break;
	}
}

TableBindingReplacer::TableBindingReplacer(unordered_map<TableIndex, TableIndex> &table_idx_replacements,
                                           unordered_map<MeasureDefinitionKey, MeasureDefinitionKey>
                                               &definition_key_replacements,
                                           optional_ptr<bound_parameter_map_t> parameter_data)
    : table_idx_replacements(table_idx_replacements), definition_key_replacements(definition_key_replacements),
      parameter_data(parameter_data) {
}

void TableBindingReplacer::VisitOperator(LogicalOperator &op) {
	ReplaceOperatorTypes(op, table_idx_replacements, definition_key_replacements, parameter_data);
	switch (op.type) {
	case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN: {
		// The visitor does not catch the correlated_column vector of DEPENDENT_JOINs,
		// therefore we need to special case it.
		auto &join = op.Cast<LogicalDependentJoin>();
		for (auto &col : join.correlated_columns) {
			auto entry = table_idx_replacements.find(col.binding.table_index);
			if (entry != table_idx_replacements.end()) {
				col.binding.table_index = entry->second;
			}
		}
		break;
	}
	case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
	case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
		// The visitor does not catch the correlated_column vector,
		// therefore we need to special case it.
		auto &cte = op.Cast<LogicalCTE>();
		for (auto &col : cte.correlated_columns) {
			auto entry = table_idx_replacements.find(col.binding.table_index);
			if (entry != table_idx_replacements.end()) {
				col.binding.table_index = entry->second;
			}
		}
		break;
	}
	case LogicalOperatorType::LOGICAL_CTE_REF: {
		// Similarly, the visitor is unable to replace the cte reference's cte_index,
		// which may have changed. We have to check that and adapt accordingly.
		auto &cteref = op.Cast<LogicalCTERef>();
		auto entry = table_idx_replacements.find(cteref.cte_index);
		if (entry != table_idx_replacements.end()) {
			cteref.cte_index = entry->second;
		}
		break;
	}
	default:
		break;
	}

	// Because we are changing table bindings, VisitOperatorChildren will clear projection maps
	// Therefore, the recursion is implemented here to avoid that
	for (auto &child : op.children) {
		VisitOperator(*child);
	}
	VisitOperatorExpressions(op);
}

void TableBindingReplacer::VisitExpression(unique_ptr<Expression> *expression) {
	ReplaceTableBindings(**expression, table_idx_replacements, definition_key_replacements, parameter_data);
}

} // namespace duckdb
