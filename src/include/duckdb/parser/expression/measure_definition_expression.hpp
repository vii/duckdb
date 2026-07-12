//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/parser/expression/measure_definition_expression.hpp
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/types/measure_definition_key.hpp"
#include "duckdb/parser/parsed_expression.hpp"

namespace duckdb {

class MeasureDefinitionExpression : public ParsedExpression {
public:
	static constexpr const ExpressionClass TYPE = ExpressionClass::MEASURE_DEFINITION;

public:
	DUCKDB_API MeasureDefinitionExpression(unique_ptr<ParsedExpression> measure_expression = nullptr)
	    : ParsedExpression(ExpressionType::VALUE_MEASURE_DEFINITION, TYPE),
	      measure_expression(std::move(measure_expression)), definition_key(MeasureDefinitionKey::CreateLineage()) {
	}

	//! The underlying expression defining the measure
	unique_ptr<ParsedExpression> measure_expression;

public:
	const MeasureDefinitionKey &DefinitionKey() const {
		return definition_key;
	}
	//! Give this parsed definition a fresh nominal identity.
	void ForkDefinitionLineage();
	//! Fork every parsed measure definition contained in an expression tree.
	static void ForkLineagesInExpression(ParsedExpression &expression);

	string ToString() const override {
		if (measure_expression) {
			auto measure_name = GetAlias().empty() ? measure_expression->GetAlias() : GetAlias();
			auto expression = measure_expression->Copy();
			expression->ClearAlias();
			return "MEASURE " + measure_name + ": " + expression->ToString();
		}
		return "MEASURE: UNKNOWN";
	}

	bool Equals(const ParsedExpression &other) const override;
	unique_ptr<ParsedExpression> Copy() const override;

	// Serialization
	void Serialize(Serializer &serializer) const override;
	static unique_ptr<ParsedExpression> Deserialize(Deserializer &deserializer);

private:
	MeasureDefinitionKey definition_key;
};

} // namespace duckdb
