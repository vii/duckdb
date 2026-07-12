#include "catch.hpp"

#include "duckdb/common/serializer/binary_deserializer.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/measure_definition_expression.hpp"

namespace duckdb {

TEST_CASE("Parsed measure definition copies preserve lineage without changing structural equality",
          "[serialization][measure]") {
	MeasureDefinitionExpression definition(make_uniq<ConstantExpression>(Value::INTEGER(42)));
	auto original_key = definition.DefinitionKey();
	REQUIRE(original_key.HasLineage());
	REQUIRE(!original_key.HasInstance());

	auto copied_expression = definition.Copy();
	auto &copied_definition = copied_expression->Cast<MeasureDefinitionExpression>();
	REQUIRE(copied_definition.DefinitionKey() == original_key);
	REQUIRE(copied_definition.Equals(definition));

	MeasureDefinitionExpression independent_definition(make_uniq<ConstantExpression>(Value::INTEGER(42)));
	REQUIRE(!independent_definition.DefinitionKey().SameLineage(original_key));
	REQUIRE(independent_definition.Equals(definition));
	REQUIRE(independent_definition.Hash() == definition.Hash());

	Allocator allocator;
	MemoryStream stream(allocator);
	BinarySerializer::Serialize(definition, stream);
	stream.Rewind();
	auto deserialized_expression = BinaryDeserializer::Deserialize<ParsedExpression>(stream);
	auto &deserialized_definition = deserialized_expression->Cast<MeasureDefinitionExpression>();
	REQUIRE(deserialized_definition.DefinitionKey() == original_key);
	REQUIRE(deserialized_definition.Equals(definition));
}

} // namespace duckdb
