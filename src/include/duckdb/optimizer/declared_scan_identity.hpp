//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/declared_scan_identity.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/optional.hpp"
#include "duckdb/common/optional_ptr.hpp"
#include "duckdb/common/table_column.hpp"
#include "duckdb/planner/column_binding.hpp"

namespace duckdb {

class ClientContext;
class LogicalGet;
class LogicalOperator;

//! A validated, scan-instance-bound table-function declaration of the complete
//! virtual-column tuple that identifies one emitted leaf-scan row. The tuple
//! may be composite (for example, file index plus row number).
class DeclaredScanIdentity {
public:
	DeclaredScanIdentity(DeclaredScanIdentity &&other) noexcept;
	DeclaredScanIdentity &operator=(DeclaredScanIdentity &&other) noexcept;
	DeclaredScanIdentity(const DeclaredScanIdentity &) = delete;
	DeclaredScanIdentity &operator=(const DeclaredScanIdentity &) = delete;

	//! Return no certificate when the scan has no usable declaration. Empty,
	//! duplicate, non-virtual, empty-column, and table-in/out declarations fail
	//! closed.
	static optional<DeclaredScanIdentity> TryGet(ClientContext &context, const LogicalGet &get);

	const vector<column_t> &ColumnIds() const;
	const vector<TableColumn> &Columns() const;
	//! Compare the complete ordered tuple and its metadata. Certificates remain
	//! bound to their own scan instances even when declarations match.
	bool HasSameDeclaration(const DeclaredScanIdentity &other) const;
	//! Whether the emitted scan bindings include every component of this
	//! identity. Binding order and unrelated payload bindings do not affect
	//! coverage.
	bool CoversBindings(const LogicalGet &get, const vector<ColumnBinding> &bindings) const;

private:
	friend struct DeclaredScanIdentityProjector;
	DeclaredScanIdentity(const LogicalGet &scan, vector<column_t> column_ids, vector<TableColumn> columns);
	static bool Validate(const vector<column_t> &column_ids, const vector<TableColumn> &columns);
	bool MatchesScan(const LogicalGet &scan) const;

	optional_ptr<const LogicalGet> scan;
	vector<column_t> column_ids;
	vector<TableColumn> columns;
};

//! The mutation side of declared scan identities. A caller must first obtain
//! an immutable certificate from DeclaredScanIdentity::TryGet; arbitrary
//! virtual columns cannot be promoted to an identity through this API.
struct DeclaredScanIdentityProjector {
	//! Ensure every identity component is emitted by the scan. Existing hidden
	//! components are added to a non-empty projection map as well as newly added
	//! columns. Returned indexes are in LogicalGet's binding space.
	static vector<ProjectionIndex> EnsureProjected(LogicalGet &get, const DeclaredScanIdentity &identity);
	static vector<ColumnBinding> EnsureProjectedBindings(LogicalGet &get, const DeclaredScanIdentity &identity);
	//! Project the tuple and expose it through `root` as one transaction. A
	//! recoverable visibility failure restores the original scan and path.
	static bool EnsureVisible(unique_ptr<LogicalOperator> &root, LogicalGet &get, const DeclaredScanIdentity &identity,
	                          vector<ColumnBinding> &visible);
};

} // namespace duckdb
