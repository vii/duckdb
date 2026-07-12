#include "duckdb/planner/expression/bound_measure_context_shift_expression.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/hash.hpp"
#include "duckdb/parser/keyword_helper.hpp"

namespace duckdb {

BoundMeasureContextModifier BoundMeasureContextModifier::Copy() const {
	BoundMeasureContextModifier result;
	result.kind = kind;
	result.dimension = dimension ? dimension->Copy() : nullptr;
	result.value = value ? value->Copy() : nullptr;
	return result;
}

bool BoundMeasureContextModifier::Equals(const BoundMeasureContextModifier &other) const {
	return kind == other.kind && Expression::Equals(dimension, other.dimension) &&
	       Expression::Equals(value, other.value);
}

string BoundMeasureContextModifier::ToString() const {
	switch (kind) {
	case MeasureContextModifierKind::SET:
		return "SET " + dimension->ToString() + " = " + value->ToString();
	case MeasureContextModifierKind::ALL:
		return "ALL";
	case MeasureContextModifierKind::ALL_DIMENSION:
		return "ALL " + dimension->ToString();
	case MeasureContextModifierKind::WHERE:
		return "WHERE " + value->ToString();
	default:
		throw InternalException("Unknown measure context modifier kind");
	}
}

BoundMeasureContextShiftExpression::BoundMeasureContextShiftExpression(unique_ptr<Expression> child_p,
                                                                       vector<BoundMeasureContextModifier> modifiers_p)
    : Expression(ExpressionType::MEASURE_CONTEXT_SHIFT, ExpressionClass::BOUND_MEASURE_CONTEXT_SHIFT,
                 child_p->GetReturnType()),
      child(std::move(child_p)), modifiers(std::move(modifiers_p)) {
}

bool BoundMeasureContextShiftExpression::IsFoldable() const {
	return false;
}

string BoundMeasureContextShiftExpression::ToString() const {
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

hash_t BoundMeasureContextShiftExpression::Hash() const {
	auto result = Expression::Hash();
	for (auto &modifier : modifiers) {
		result = CombineHash(result, duckdb::Hash(modifier.kind));
	}
	return result;
}

bool BoundMeasureContextShiftExpression::Equals(const BaseExpression &other_p) const {
	if (!Expression::Equals(other_p)) {
		return false;
	}
	auto &other = other_p.Cast<BoundMeasureContextShiftExpression>();
	if (!Expression::Equals(child, other.child)) {
		return false;
	}
	if (modifiers.size() != other.modifiers.size()) {
		return false;
	}
	for (idx_t i = 0; i < modifiers.size(); i++) {
		if (!modifiers[i].Equals(other.modifiers[i])) {
			return false;
		}
	}
	return true;
}

unique_ptr<Expression> BoundMeasureContextShiftExpression::Copy() const {
	vector<BoundMeasureContextModifier> modifier_copies;
	modifier_copies.reserve(modifiers.size());
	for (auto &modifier : modifiers) {
		modifier_copies.push_back(modifier.Copy());
	}
	auto copy = make_uniq<BoundMeasureContextShiftExpression>(child->Copy(), std::move(modifier_copies));
	copy->CopyProperties(*this);
	return std::move(copy);
}

} // namespace duckdb
