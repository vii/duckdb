//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/common/types/measure_definition_key.hpp
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/hugeint.hpp"

#include <functional>

namespace duckdb {

class Serializer;
class Deserializer;

//! Nominal identity for a measure definition and one of its bound instances.
class DUCKDB_API MeasureDefinitionKey {
public:
	MeasureDefinitionKey(const MeasureDefinitionKey &) = default;
	MeasureDefinitionKey(MeasureDefinitionKey &&) noexcept = default;
	MeasureDefinitionKey &operator=(const MeasureDefinitionKey &) = default;
	MeasureDefinitionKey &operator=(MeasureDefinitionKey &&) noexcept = default;

public:
	//! Creates a new definition lineage without a bound instance.
	static MeasureDefinitionKey CreateLineage();
	//! Binds a lineage-only key to a new instance.
	MeasureDefinitionKey BindNewInstance() const;
	//! Copies a bound definition into a new binding scope.
	MeasureDefinitionKey ForkInstance() const;
	//! Creates a semantically independent definition lineage.
	MeasureDefinitionKey ForkDefinition() const;

	bool HasLineage() const;
	bool HasInstance() const;
	bool SameLineage(const MeasureDefinitionKey &other) const;
	bool SameInstance(const MeasureDefinitionKey &other) const;

	bool operator==(const MeasureDefinitionKey &other) const;
	bool operator!=(const MeasureDefinitionKey &other) const;
	hash_t Hash() const;
	string ToString() const;

	void Serialize(Serializer &serializer) const;
	static MeasureDefinitionKey Deserialize(Deserializer &deserializer);

private:
	MeasureDefinitionKey(hugeint_t lineage_id, hugeint_t instance_id);

	static hugeint_t GenerateIdentifier();
	static hugeint_t InvalidIdentifier();
	static bool IsValidIdentifier(const hugeint_t &identifier);

private:
	hugeint_t lineage_id;
	hugeint_t instance_id;
};

} // namespace duckdb

namespace std {

template <>
struct hash<duckdb::MeasureDefinitionKey> {
	size_t operator()(const duckdb::MeasureDefinitionKey &key) const {
		return key.Hash();
	}
};

} // namespace std
