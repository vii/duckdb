#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/measure_context_shift_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_measure_context_shift_expression.hpp"
#include "duckdb/planner/expression_binder.hpp"

namespace duckdb {

BindResult ExpressionBinder::BindExpression(MeasureContextShiftExpression &expr, idx_t depth) {
	if (!expr.child) {
		return BindResult(BinderException::Unsupported(expr, "AT (...) must have a child expression"));
	}
	auto error = Bind(expr.child, depth);
	if (error.HasError()) {
		return BindResult(std::move(error));
	}
	auto &child = BoundExpression::GetExpression(*expr.child);
	if (child->GetReturnType().id() != LogicalTypeId::MEASURE_TYPE) {
		return BindResult(
		    BinderException::Unsupported(expr, "AT (SET ...) can only shift the evaluation context of a measure"));
	}

	vector<BoundMeasureContextModifier> bound_modifiers;
	bound_modifiers.reserve(expr.modifiers.size());
	for (auto &modifier : expr.modifiers) {
		BoundMeasureContextModifier bound_modifier;
		bound_modifier.kind = modifier.kind;
		if (modifier.kind == MeasureContextModifierKind::SET ||
		    modifier.kind == MeasureContextModifierKind::ALL_DIMENSION) {
			// The dimension binds as a column reference in the same scope as the
			// measure reference; the rewriter later requires it to match one of
			// the invocation aggregate's grouping expressions.
			unique_ptr<ParsedExpression> dimension_expr =
			    make_uniq<ColumnRefExpression>(Identifier(modifier.dimension));
			auto dimension_error = Bind(dimension_expr, depth);
			if (dimension_error.HasError()) {
				return BindResult(std::move(dimension_error));
			}
			bound_modifier.dimension = std::move(BoundExpression::GetExpression(*dimension_expr));
		}
		if (modifier.value) {
			auto value_error = Bind(modifier.value, depth);
			if (value_error.HasError()) {
				return BindResult(std::move(value_error));
			}
			bound_modifier.value = std::move(BoundExpression::GetExpression(*modifier.value));
		}
		if (modifier.kind == MeasureContextModifierKind::WHERE) {
			bound_modifier.value =
			    BoundCastExpression::AddDefaultCastToType(std::move(bound_modifier.value), LogicalType::BOOLEAN);
		}
		bound_modifiers.push_back(std::move(bound_modifier));
	}
	if (child->GetExpressionClass() == ExpressionClass::BOUND_MEASURE_CONTEXT_SHIFT) {
		// chained shifts compose: (m AT (a)) AT (b) applies a, then b
		auto &inner = child->Cast<BoundMeasureContextShiftExpression>();
		for (auto &bound_modifier : bound_modifiers) {
			inner.ModifiersMutable().push_back(std::move(bound_modifier));
		}
		return BindResult(std::move(child));
	}
	return BindResult(make_uniq<BoundMeasureContextShiftExpression>(std::move(child), std::move(bound_modifiers)));
}

} // namespace duckdb
