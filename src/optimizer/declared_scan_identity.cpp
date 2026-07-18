//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/optimizer/declared_scan_identity.cpp
//
//
//===----------------------------------------------------------------------===//

#include "duckdb/optimizer/declared_scan_identity.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/unordered_set.hpp"
#include "duckdb/optimizer/logical_column_flow.hpp"
#include "duckdb/planner/operator/logical_get.hpp"

namespace duckdb {

namespace {

bool DeclaredScanIdentityCanExposePath(LogicalOperator &op, const LogicalGet &get, bool &contains_get) {
	if (&op == &get) {
		contains_get = true;
		return true;
	}
	contains_get = false;
	for (idx_t child_idx = 0; child_idx < op.children.size(); child_idx++) {
		bool child_contains_get;
		if (!DeclaredScanIdentityCanExposePath(*op.children[child_idx], get, child_contains_get)) {
			return false;
		}
		if (!child_contains_get) {
			continue;
		}
		if (contains_get || LogicalColumnFlow::OperatorIsHiddenBindingBarrier(op, child_idx)) {
			return false;
		}
		contains_get = true;
	}
	return true;
}

} // namespace

DeclaredScanIdentity::DeclaredScanIdentity(const LogicalGet &scan, vector<column_t> column_ids,
                                           vector<TableColumn> columns)
    : scan(scan), column_ids(std::move(column_ids)), columns(std::move(columns)) {
}

DeclaredScanIdentity::DeclaredScanIdentity(DeclaredScanIdentity &&other) noexcept
    : scan(other.scan), column_ids(std::move(other.column_ids)), columns(std::move(other.columns)) {
	other.scan = nullptr;
}

DeclaredScanIdentity &DeclaredScanIdentity::operator=(DeclaredScanIdentity &&other) noexcept {
	if (this != &other) {
		scan = other.scan;
		column_ids = std::move(other.column_ids);
		columns = std::move(other.columns);
		other.scan = nullptr;
	}
	return *this;
}

bool DeclaredScanIdentity::Validate(const vector<column_t> &column_ids, const vector<TableColumn> &columns) {
	if (column_ids.empty() || column_ids.size() != columns.size()) {
		return false;
	}
	unordered_set<column_t> unique_ids;
	for (idx_t i = 0; i < column_ids.size(); i++) {
		if (column_ids[i] == COLUMN_IDENTIFIER_EMPTY || !IsVirtualColumn(column_ids[i]) ||
		    !unique_ids.insert(column_ids[i]).second || columns[i].type.id() == LogicalTypeId::INVALID) {
			return false;
		}
	}
	return true;
}

optional<DeclaredScanIdentity> DeclaredScanIdentity::TryGet(ClientContext &context, const LogicalGet &get) {
	if (!get.function.get_row_id_columns || !get.children.empty() || !get.projected_input.empty()) {
		return optional<DeclaredScanIdentity>();
	}
	auto column_ids = get.function.get_row_id_columns(context, get.bind_data.get());
	vector<TableColumn> columns;
	columns.reserve(column_ids.size());
	for (auto column_id : column_ids) {
		auto entry = get.virtual_columns.find(column_id);
		if (entry == get.virtual_columns.end()) {
			return optional<DeclaredScanIdentity>();
		}
		columns.push_back(entry->second);
	}
	if (!Validate(column_ids, columns)) {
		return optional<DeclaredScanIdentity>();
	}
	return DeclaredScanIdentity(get, std::move(column_ids), std::move(columns));
}

const vector<column_t> &DeclaredScanIdentity::ColumnIds() const {
	return column_ids;
}

const vector<TableColumn> &DeclaredScanIdentity::Columns() const {
	return columns;
}

bool DeclaredScanIdentity::HasSameDeclaration(const DeclaredScanIdentity &other) const {
	if (!scan || !other.scan || column_ids != other.column_ids || columns.size() != other.columns.size()) {
		return false;
	}
	for (idx_t i = 0; i < columns.size(); i++) {
		if (columns[i].name != other.columns[i].name || columns[i].type != other.columns[i].type) {
			return false;
		}
	}
	return true;
}

bool DeclaredScanIdentity::MatchesScan(const LogicalGet &get) const {
	if (scan.get() != &get || !Validate(column_ids, columns) || !get.function.get_row_id_columns ||
	    !get.children.empty() ||
	    !get.projected_input.empty()) {
		return false;
	}
	for (idx_t i = 0; i < column_ids.size(); i++) {
		auto entry = get.virtual_columns.find(column_ids[i]);
		if (entry == get.virtual_columns.end() || entry->second.name != columns[i].name ||
		    entry->second.type != columns[i].type) {
			return false;
		}
	}
	return true;
}

bool DeclaredScanIdentity::CoversBindings(const LogicalGet &get, const vector<ColumnBinding> &bindings) const {
	if (!MatchesScan(get)) {
		return false;
	}
	unordered_set<column_t> covered;
	for (auto &binding : bindings) {
		if (binding.table_index != get.table_index || binding.column_index >= get.GetColumnIds().size()) {
			continue;
		}
		if (!get.projection_ids.empty()) {
			bool emitted = false;
			for (auto projection_id : get.projection_ids) {
				if (projection_id == binding.column_index) {
					emitted = true;
					break;
				}
			}
			if (!emitted) {
				continue;
			}
		}
		auto &column_index = get.GetColumnIds()[binding.column_index];
		if (column_index.HasPrimaryIndex() && !column_index.HasChildren()) {
			covered.insert(column_index.GetPrimaryIndex());
		}
	}
	for (auto column_id : column_ids) {
		if (covered.find(column_id) == covered.end()) {
			return false;
		}
	}
	return true;
}

vector<ProjectionIndex> DeclaredScanIdentityProjector::EnsureProjected(LogicalGet &get,
                                                                       const DeclaredScanIdentity &identity) {
	if (!identity.MatchesScan(get)) {
		throw InternalException("Declared scan identity certificate is stale or belongs to a different scan");
	}

	auto planned_column_ids = get.GetColumnIds();
	auto planned_projection_ids = get.projection_ids;
	auto planned_types = get.types;
	for (auto projection_id : planned_projection_ids) {
		if (projection_id >= planned_column_ids.size()) {
			throw InternalException("Scan %s has an out-of-range projection id", get.function.name);
		}
	}
	auto types_resolved = !get.types.empty();
	if (types_resolved && get.types.size() != get.GetColumnBindings().size()) {
		throw InternalException("Resolved scan %s has mismatched output bindings and types", get.function.name);
	}

	vector<ProjectionIndex> result;
	result.reserve(identity.ColumnIds().size());
	for (idx_t identity_idx = 0; identity_idx < identity.ColumnIds().size(); identity_idx++) {
		auto identity_column_id = identity.ColumnIds()[identity_idx];
		ProjectionIndex get_column_idx;
		// Prefer an equivalent slot that is already visible through an explicit
		// projection map before considering a hidden duplicate.
		for (auto projection_id : planned_projection_ids) {
			auto &candidate = planned_column_ids[projection_id];
			if (candidate.HasPrimaryIndex() && !candidate.HasChildren() &&
			    candidate.GetPrimaryIndex() == identity_column_id) {
				get_column_idx = projection_id;
				break;
			}
		}
		if (!get_column_idx.IsValid()) {
			for (idx_t i = 0; i < planned_column_ids.size(); i++) {
				auto &candidate = planned_column_ids[i];
				if (candidate.HasPrimaryIndex() && !candidate.HasChildren() &&
				    candidate.GetPrimaryIndex() == identity_column_id) {
					get_column_idx = ProjectionIndex(i);
					break;
				}
			}
		}
		if (!get_column_idx.IsValid()) {
			get_column_idx = ProjectionIndex(planned_column_ids.size());
			planned_column_ids.emplace_back(identity_column_id);
		}

		if (!planned_projection_ids.empty()) {
			bool projected = false;
			for (auto projection_id : planned_projection_ids) {
				if (projection_id == get_column_idx) {
					projected = true;
					break;
				}
			}
			if (!projected) {
				planned_projection_ids.push_back(get_column_idx);
			}
		}
		result.push_back(get_column_idx);
	}
	if (types_resolved) {
		planned_types.clear();
		if (planned_projection_ids.empty()) {
			planned_types.reserve(planned_column_ids.size());
			for (auto &column_id : planned_column_ids) {
				planned_types.push_back(get.GetColumnType(column_id));
			}
		} else {
			planned_types.reserve(planned_projection_ids.size());
			for (auto projection_id : planned_projection_ids) {
				planned_types.push_back(get.GetColumnType(planned_column_ids[projection_id]));
			}
		}
	}
	get.GetMutableColumnIds() = std::move(planned_column_ids);
	get.projection_ids = std::move(planned_projection_ids);
	get.types = std::move(planned_types);
	return result;
}

vector<ColumnBinding> DeclaredScanIdentityProjector::EnsureProjectedBindings(LogicalGet &get,
                                                                             const DeclaredScanIdentity &identity) {
	auto indexes = EnsureProjected(get, identity);
	vector<ColumnBinding> result;
	result.reserve(indexes.size());
	for (auto index : indexes) {
		result.emplace_back(get.table_index, index);
	}
	return result;
}

bool DeclaredScanIdentityProjector::EnsureVisible(unique_ptr<LogicalOperator> &root, LogicalGet &get,
                                                  const DeclaredScanIdentity &identity,
                                                  vector<ColumnBinding> &visible) {
	bool contains_get;
	if (!DeclaredScanIdentityCanExposePath(*root, get, contains_get) || !contains_get) {
		visible.clear();
		return false;
	}
	auto original_column_ids = get.GetColumnIds();
	auto original_projection_ids = get.projection_ids;
	auto original_types = get.types;
	auto restore_scan = [&]() {
		get.GetMutableColumnIds() = std::move(original_column_ids);
		get.projection_ids = std::move(original_projection_ids);
		get.types = std::move(original_types);
	};
	try {
		auto scan_bindings = EnsureProjectedBindings(get, identity);
		if (!LogicalColumnFlow::MakeBindingsVisible(root, scan_bindings, visible)) {
			restore_scan();
			visible.clear();
			return false;
		}
		return true;
	} catch (...) {
		restore_scan();
		visible.clear();
		throw;
	}
}

} // namespace duckdb
