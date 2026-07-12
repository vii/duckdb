#include "catch.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/serializer/binary_deserializer.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/measure_definition_key.hpp"

namespace duckdb {

static MeasureDefinitionKey RoundTrip(const MeasureDefinitionKey &key) {
	Allocator allocator;
	MemoryStream stream(allocator);
	BinarySerializer::Serialize(key, stream);
	stream.Rewind();

	BinaryDeserializer deserializer(stream);
	deserializer.Begin();
	auto result = MeasureDefinitionKey::Deserialize(deserializer);
	deserializer.End();
	return result;
}

TEST_CASE("Measure definition keys distinguish lineage and bound instances", "[serialization][measure]") {
	auto lineage = MeasureDefinitionKey::CreateLineage();
	REQUIRE(lineage.HasLineage());
	REQUIRE(!lineage.HasInstance());
	REQUIRE(lineage.SameLineage(lineage));
	REQUIRE(!lineage.SameInstance(lineage));

	auto first_instance = lineage.BindNewInstance();
	auto second_instance = lineage.BindNewInstance();
	REQUIRE(first_instance.HasInstance());
	REQUIRE(first_instance.SameLineage(lineage));
	REQUIRE(first_instance.SameLineage(second_instance));
	REQUIRE(!first_instance.SameInstance(second_instance));
	REQUIRE(first_instance != second_instance);

	auto copied_instance = first_instance;
	REQUIRE(copied_instance == first_instance);
	REQUIRE(copied_instance.SameInstance(first_instance));
	REQUIRE(copied_instance.Hash() == first_instance.Hash());
	REQUIRE(std::hash<MeasureDefinitionKey> {}(copied_instance) ==
	        std::hash<MeasureDefinitionKey> {}(first_instance));

	auto forked_instance = first_instance.ForkInstance();
	REQUIRE(forked_instance.SameLineage(first_instance));
	REQUIRE(!forked_instance.SameInstance(first_instance));

	auto forked_definition = first_instance.ForkDefinition();
	REQUIRE(forked_definition.HasLineage());
	REQUIRE(!forked_definition.HasInstance());
	REQUIRE(!forked_definition.SameLineage(first_instance));
}

TEST_CASE("Measure definition key lifecycle rejects ambiguous transitions", "[serialization][measure]") {
	auto lineage = MeasureDefinitionKey::CreateLineage();
	auto instance = lineage.BindNewInstance();

	REQUIRE_THROWS_AS(lineage.ForkInstance(), InternalException);
	REQUIRE_THROWS_AS(instance.BindNewInstance(), InternalException);
}

TEST_CASE("Measure definition keys serialize without changing identity", "[serialization][measure]") {
	auto lineage = MeasureDefinitionKey::CreateLineage();
	auto lineage_copy = RoundTrip(lineage);
	REQUIRE(lineage_copy == lineage);
	REQUIRE(lineage_copy.SameLineage(lineage));
	REQUIRE(!lineage_copy.HasInstance());

	auto instance = lineage.BindNewInstance();
	auto instance_copy = RoundTrip(instance);
	REQUIRE(instance_copy == instance);
	REQUIRE(instance_copy.SameInstance(instance));
	REQUIRE(instance_copy.Hash() == instance.Hash());
	REQUIRE(instance_copy.ToString() == instance.ToString());
	REQUIRE(StringUtil::Contains(lineage_copy.ToString(), "instance=<unbound>"));
}

} // namespace duckdb
