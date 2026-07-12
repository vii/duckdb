#include "catch.hpp"

#include "duckdb/common/serializer/binary_deserializer.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/extra_type_info.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/type_visitor.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"

namespace duckdb {

TEST_CASE("Test measure type serialization", "[serialization]") {
	auto measure_type_in =
	    LogicalType::MEASURE_TYPE(LogicalType::INTEGER, "m", make_uniq<BoundConstantExpression>(Value::INTEGER(7)));
	auto different_measure_type =
	    LogicalType::MEASURE_TYPE(LogicalType::INTEGER, "m", make_uniq<BoundConstantExpression>(Value::INTEGER(8)));
	auto same_definition_fresh_key =
	    LogicalType::MEASURE_TYPE(LogicalType::INTEGER, "m", make_uniq<BoundConstantExpression>(Value::INTEGER(7)));
	auto definition_key = MeasureTypeInfo::DefinitionKey(measure_type_in);
	REQUIRE(definition_key.HasInstance());
	REQUIRE(!definition_key.SameLineage(MeasureTypeInfo::DefinitionKey(same_definition_fresh_key)));
	REQUIRE(measure_type_in != same_definition_fresh_key);
	REQUIRE(!MeasureTypeInfo::DefinitionsCompatible(measure_type_in, same_definition_fresh_key));

	auto sibling_key = definition_key.ForkInstance();
	auto sibling_binding = LogicalType::MEASURE_TYPE(
	    LogicalType::INTEGER, "diagnostic_alias", make_uniq<BoundConstantExpression>(Value::INTEGER(7)), sibling_key);
	REQUIRE(measure_type_in == sibling_binding);
	REQUIRE(MeasureTypeInfo::DefinitionsCompatible(measure_type_in, sibling_binding));
	REQUIRE(!MeasureTypeInfo::SameBoundDefinition(measure_type_in, sibling_binding));

	auto same_binding_new_alias = LogicalType::MEASURE_TYPE(
	    LogicalType::INTEGER, "another_alias", make_uniq<BoundConstantExpression>(Value::INTEGER(7)), definition_key);
	REQUIRE(measure_type_in == same_binding_new_alias);
	REQUIRE(MeasureTypeInfo::DefinitionsCompatible(measure_type_in, same_binding_new_alias));
	REQUIRE(MeasureTypeInfo::SameBoundDefinition(measure_type_in, same_binding_new_alias));

	auto same_key_different_output = LogicalType::MEASURE_TYPE(
	    LogicalType::BIGINT, "m", make_uniq<BoundConstantExpression>(Value::BIGINT(7)), definition_key);
	REQUIRE(measure_type_in != same_key_different_output);
	REQUIRE(!MeasureTypeInfo::DefinitionsCompatible(measure_type_in, same_key_different_output));
	REQUIRE(!MeasureTypeInfo::SameBoundDefinition(measure_type_in, same_key_different_output));

	Allocator allocator;
	MemoryStream stream(allocator);
	SerializationOptions options;
	options.serialize_default_values = false;

	// Serialize the measure type
	BinarySerializer::Serialize(measure_type_in, stream, options);
	stream.Rewind();

	// Deserialize the measure type
	BinaryDeserializer deserializer(stream);
	auto measure_type_out = LogicalType::Deserialize(deserializer);
	REQUIRE(measure_type_out == measure_type_in);
	REQUIRE(measure_type_in == measure_type_out);
	REQUIRE(measure_type_in != different_measure_type);
	REQUIRE(measure_type_out != different_measure_type);

	// Verify the deserialized type matches the original
	REQUIRE(measure_type_in.id() == measure_type_out.id());
	REQUIRE(MeasureTypeInfo::MeasureAlias(measure_type_in) == "m");
	REQUIRE(MeasureTypeInfo::MeasureAlias(measure_type_out) == "m");
	REQUIRE(MeasureTypeInfo::DefinitionKey(measure_type_out) == definition_key);

	// Verify the output type is preserved
	auto &measure_info_in = measure_type_in.GetAuxInfoShrPtr()->Cast<MeasureTypeInfo>();
	auto &measure_info_out = measure_type_out.GetAuxInfoShrPtr()->Cast<MeasureTypeInfo>();

	REQUIRE(measure_info_in.measure_output_type == LogicalType::INTEGER);
	REQUIRE(measure_info_out.measure_output_type == LogicalType::INTEGER);

	auto copied_type = measure_type_in.Copy();
	auto deep_copied_type = measure_type_in.DeepCopy();
	auto reconstructed_type =
	    TypeVisitor::VisitReplace(measure_type_in, [](const LogicalType &type) { return type; });
	REQUIRE(MeasureTypeInfo::DefinitionKey(copied_type) == definition_key);
	REQUIRE(MeasureTypeInfo::DefinitionKey(deep_copied_type) == definition_key);
	REQUIRE(MeasureTypeInfo::DefinitionKey(reconstructed_type) == definition_key);

	auto explicit_key = MeasureDefinitionKey::CreateLineage().BindNewInstance();
	auto explicit_type = LogicalType::MEASURE_TYPE(
	    LogicalType::INTEGER, "explicit", make_uniq<BoundConstantExpression>(Value::INTEGER(7)), explicit_key);
	REQUIRE(MeasureTypeInfo::DefinitionKey(explicit_type) == explicit_key);
}

TEST_CASE("Test measure type debug formatting", "[serialization]") {
	auto measure_type =
	    LogicalType::MEASURE_TYPE(LogicalType::INTEGER, "m", make_uniq<BoundConstantExpression>(Value::INTEGER(7)));
	BoundConstantExpression expanded_expression(Value::INTEGER(7));

	REQUIRE(MeasureTypeInfo::MeasureDefinitionDebugString(measure_type) ==
	        "measure \"m\" with bound definition: 7");
	REQUIRE(MeasureTypeInfo::MeasureExpansionDebugString(measure_type, expanded_expression) ==
	        "measure \"m\" with bound definition: 7; expanded expression: 7");
	REQUIRE(StringUtil::Contains(MeasureTypeInfo::MeasureDebugString(measure_type), "MEASURE m: 7 -> INTEGER"));
}

TEST_CASE("Test measure type value serialization", "[serialization]") {
	auto measure_type =
	    LogicalType::MEASURE_TYPE(LogicalType::INTEGER, "m", make_uniq<BoundConstantExpression>(Value::INTEGER(7)));

	Value measure_value(measure_type);
	REQUIRE(measure_value.IsNull());

	Allocator allocator;
	MemoryStream stream(allocator);
	SerializationOptions options;
	options.serialize_default_values = false;

	BinarySerializer::Serialize(measure_value, stream, options);

	stream.Rewind();

	BinaryDeserializer deserializer(stream);
	Value deserialized_value = Value::Deserialize(deserializer);

	REQUIRE(deserialized_value.IsNull());
	REQUIRE(deserialized_value.type() == measure_value.type());
	REQUIRE(MeasureTypeInfo::DefinitionKey(deserialized_value.type()) ==
	        MeasureTypeInfo::DefinitionKey(measure_value.type()));
}

TEST_CASE("Test non-null measure value serialization fails clearly", "[serialization]") {
	auto measure_type =
	    LogicalType::MEASURE_TYPE(LogicalType::INTEGER, "m", make_uniq<BoundConstantExpression>(Value::INTEGER(7)));
	Value measure_value = Value::INTEGER(7);
	measure_value.GetTypeMutable() = measure_type;
	REQUIRE(!measure_value.IsNull());

	Allocator allocator;
	MemoryStream stream(allocator);
	SerializationOptions options;
	options.serialize_default_values = false;

	try {
		BinarySerializer::Serialize(measure_value, stream, options);
		FAIL("Expected non-null MEASURE value serialization to throw");
	} catch (InvalidInputException &ex) {
		REQUIRE(StringUtil::Contains(ex.what(), "MEASURE values are planner-only metadata"));
		REQUIRE(StringUtil::Contains(ex.what(), "Use MEASURE_AGG(measure_column)"));
	}
}

} // namespace duckdb
