//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/planner/expression/bound_measure_context_shift_expression.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/parser/expression/measure_context_shift_expression.hpp"
#include "duckdb/planner/expression.hpp"

namespace duckdb {

//! One bound modifier of an AT (...) clause. The dimension is a column
//! reference in the aggregate-input scope that must resolve to a grouping
//! expression of the invocation aggregate; the value is evaluated at the call
//! site, where column references also refer to grouping dimensions.
struct BoundMeasureContextModifier {
	MeasureContextModifierKind kind = MeasureContextModifierKind::SET;
	unique_ptr<Expression> dimension;
	unique_ptr<Expression> value;

	BoundMeasureContextModifier Copy() const;
	bool Equals(const BoundMeasureContextModifier &other) const;
	string ToString() const;

	void Serialize(Serializer &serializer) const;
	static BoundMeasureContextModifier Deserialize(Deserializer &deserializer);
};

//! Bound form of cse AT (modifiers). This node only exists between binding the
//! AT expression and binding the enclosing MEASURE_AGG call, which absorbs the
//! modifiers into its bind data. The measure rewriter rejects any instance that
//! survives to the optimizer, so it never reaches execution.
class BoundMeasureContextShiftExpression : public Expression {
public:
	static constexpr const ExpressionClass TYPE = ExpressionClass::BOUND_MEASURE_CONTEXT_SHIFT;

public:
	BoundMeasureContextShiftExpression(unique_ptr<Expression> child,
	                                   vector<BoundMeasureContextModifier> modifiers);

	//! The measure-typed expression the shift applies to
	unique_ptr<Expression> child;
	//! Context modifiers, applied in sequence
	vector<BoundMeasureContextModifier> modifiers;

public:
	bool IsFoldable() const override;
	string ToString() const override;

	bool Equals(const BaseExpression &other) const override;

	unique_ptr<Expression> Copy() const override;

	void Serialize(Serializer &serializer) const override;
	static unique_ptr<Expression> Deserialize(Deserializer &deserializer);
};

} // namespace duckdb
