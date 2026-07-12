//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/parser/expression/measure_context_shift_expression.hpp
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/parser/parsed_expression.hpp"

namespace duckdb {

enum class MeasureContextModifierKind : uint8_t {
	//! SET dimension = value: replace the dimension's context term
	SET = 0,
	//! ALL: remove every context term (and any prior WHERE predicate)
	ALL = 1,
	//! ALL dimension: remove one dimension's context term
	ALL_DIMENSION = 2,
	//! WHERE predicate: replace the whole context with a source-row predicate
	WHERE = 3
};

//! One modifier inside an AT (...) clause, e.g. SET year = year - 1.
//! The value expression is evaluated at the invocation call site; column
//! references in it refer to the current values of grouping dimensions.
struct MeasureContextModifier {
	MeasureContextModifierKind kind = MeasureContextModifierKind::SET;
	//! Name of the dimension column whose context term is being replaced
	string dimension;
	//! Replacement value expression, evaluated in the call-site context
	unique_ptr<ParsedExpression> value;

	MeasureContextModifier Copy() const;
	bool Equals(const MeasureContextModifier &other) const;
	bool operator==(const MeasureContextModifier &other) const {
		return Equals(other);
	}
	bool operator!=(const MeasureContextModifier &other) const {
		return !Equals(other);
	}
	string ToString() const;

	void Serialize(Serializer &serializer) const;
	static MeasureContextModifier Deserialize(Deserializer &deserializer);
};

//! cse AT (modifiers): shifts the evaluation context of a context-sensitive
//! expression (a measure reference), as described in "Measures in SQL"
//! (arXiv:2406.00251). Only valid on measure-typed expressions.
class MeasureContextShiftExpression : public ParsedExpression {
public:
	static constexpr const ExpressionClass TYPE = ExpressionClass::MEASURE_CONTEXT_SHIFT;

public:
	DUCKDB_API MeasureContextShiftExpression(unique_ptr<ParsedExpression> child,
	                                         vector<MeasureContextModifier> modifiers);

	//! The context-sensitive expression the shift applies to
	unique_ptr<ParsedExpression> child;
	//! Context modifiers, applied in sequence
	vector<MeasureContextModifier> modifiers;

public:
	string ToString() const override;
	bool Equals(const ParsedExpression &other) const override;
	hash_t Hash() const override;
	unique_ptr<ParsedExpression> Copy() const override;

	void Serialize(Serializer &serializer) const override;
	static unique_ptr<ParsedExpression> Deserialize(Deserializer &deserializer);

private:
	MeasureContextShiftExpression();
};

} // namespace duckdb
