//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/common/types/measure_definition_key.cpp
//
//===----------------------------------------------------------------------===//

#include "duckdb/common/types/measure_definition_key.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/serializer/deserializer.hpp"
#include "duckdb/common/serializer/serializer.hpp"
#include "duckdb/common/types/hash.hpp"
#include "duckdb/common/types/uuid.hpp"

namespace duckdb {

MeasureDefinitionKey::MeasureDefinitionKey(hugeint_t lineage_id_p, hugeint_t instance_id_p)
    : lineage_id(lineage_id_p), instance_id(instance_id_p) {
}

hugeint_t MeasureDefinitionKey::GenerateIdentifier() {
	auto result = UUID::GenerateRandomUUID();
	if (!IsValidIdentifier(result)) {
		throw InternalException("Generated an invalid measure definition identifier");
	}
	return result;
}

hugeint_t MeasureDefinitionKey::InvalidIdentifier() {
	return hugeint_t(0);
}

bool MeasureDefinitionKey::IsValidIdentifier(const hugeint_t &identifier) {
	return identifier != InvalidIdentifier();
}

MeasureDefinitionKey MeasureDefinitionKey::CreateLineage() {
	return MeasureDefinitionKey(GenerateIdentifier(), InvalidIdentifier());
}

MeasureDefinitionKey MeasureDefinitionKey::BindNewInstance() const {
	if (!HasLineage()) {
		throw InternalException("Cannot bind a measure definition key without a lineage");
	}
	if (HasInstance()) {
		throw InternalException("Cannot bind a measure definition key that already has an instance");
	}
	return MeasureDefinitionKey(lineage_id, GenerateIdentifier());
}

MeasureDefinitionKey MeasureDefinitionKey::ForkInstance() const {
	if (!HasInstance()) {
		throw InternalException("Cannot fork an unbound measure definition instance");
	}
	return MeasureDefinitionKey(lineage_id, GenerateIdentifier());
}

MeasureDefinitionKey MeasureDefinitionKey::ForkDefinition() const {
	if (!HasLineage()) {
		throw InternalException("Cannot fork a measure definition key without a lineage");
	}
	return CreateLineage();
}

bool MeasureDefinitionKey::HasLineage() const {
	return IsValidIdentifier(lineage_id);
}

bool MeasureDefinitionKey::HasInstance() const {
	return HasLineage() && IsValidIdentifier(instance_id);
}

bool MeasureDefinitionKey::SameLineage(const MeasureDefinitionKey &other) const {
	return HasLineage() && other.HasLineage() && lineage_id == other.lineage_id;
}

bool MeasureDefinitionKey::SameInstance(const MeasureDefinitionKey &other) const {
	return HasInstance() && other.HasInstance() && *this == other;
}

bool MeasureDefinitionKey::operator==(const MeasureDefinitionKey &other) const {
	return lineage_id == other.lineage_id && instance_id == other.instance_id;
}

bool MeasureDefinitionKey::operator!=(const MeasureDefinitionKey &other) const {
	return !(*this == other);
}

hash_t MeasureDefinitionKey::Hash() const {
	return CombineHash(duckdb::Hash(lineage_id), duckdb::Hash(instance_id));
}

string MeasureDefinitionKey::ToString() const {
	string result = "lineage=" + UUID::ToString(lineage_id) + ", instance=";
	result += HasInstance() ? UUID::ToString(instance_id) : "<unbound>";
	return result;
}

void MeasureDefinitionKey::Serialize(Serializer &serializer) const {
	if (!HasLineage()) {
		throw InternalException("Cannot serialize a measure definition key without a lineage");
	}
	serializer.WriteProperty<hugeint_t>(100, "lineage_id", lineage_id);
	serializer.WriteProperty<hugeint_t>(101, "instance_id", instance_id);
}

MeasureDefinitionKey MeasureDefinitionKey::Deserialize(Deserializer &deserializer) {
	auto lineage_id = deserializer.ReadProperty<hugeint_t>(100, "lineage_id");
	auto instance_id = deserializer.ReadProperty<hugeint_t>(101, "instance_id");
	MeasureDefinitionKey result(lineage_id, instance_id);
	if (!result.HasLineage()) {
		throw SerializationException("Cannot deserialize a measure definition key without a lineage");
	}
	return result;
}

} // namespace duckdb
