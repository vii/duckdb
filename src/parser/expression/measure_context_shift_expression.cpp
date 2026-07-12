//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/parser/expression/measure_context_shift_expression.cpp
//
//===----------------------------------------------------------------------===//

#include "duckdb/parser/expression/measure_context_shift_expression.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/parser/keyword_helper.hpp"

namespace duckdb {

MeasureContextModifier MeasureContextModifier::Copy() const {
	MeasureContextModifier result;
	result.kind = kind;
	result.dimension = dimension;
	result.value = value ? value->Copy() : nullptr;
	return result;
}

bool MeasureContextModifier::Equals(const MeasureContextModifier &other) const {
	return kind == other.kind && dimension == other.dimension && ParsedExpression::Equals(value, other.value);
}

string MeasureContextModifier::ToString() const {
	switch (kind) {
	case MeasureContextModifierKind::SET:
		return "SET " + SQLIdentifier(dimension) + " = " + value->ToString();
	case MeasureContextModifierKind::ALL:
		return "ALL";
	case MeasureContextModifierKind::ALL_DIMENSION:
		return "ALL " + SQLIdentifier(dimension);
	case MeasureContextModifierKind::WHERE:
		return "WHERE " + value->ToString();
	default:
		throw InternalException("Unknown measure context modifier kind");
	}
}

MeasureContextShiftExpression::MeasureContextShiftExpression()
    : ParsedExpression(ExpressionType::MEASURE_CONTEXT_SHIFT, TYPE) {
}

MeasureContextShiftExpression::MeasureContextShiftExpression(unique_ptr<ParsedExpression> child,
                                                             vector<MeasureContextModifier> modifiers)
    : ParsedExpression(ExpressionType::MEASURE_CONTEXT_SHIFT, TYPE), child(std::move(child)),
      modifiers(std::move(modifiers)) {
}

string MeasureContextShiftExpression::ToString() const {
	string result = "(" + child->ToString() + ") AT (";
	for (idx_t i = 0; i < modifiers.size(); i++) {
		if (i > 0) {
			result += ", ";
		}
		result += modifiers[i].ToString();
	}
	result += ")";
	return result;
}

} // namespace duckdb
