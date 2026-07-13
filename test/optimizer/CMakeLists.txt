add_library_unity(test_optimizer OBJECT common_subplan_nonserializable.cpp
                  declared_scan_identity.cpp filter_pushdown_alias.cpp union_alls.cpp
                  logical_column_flow.cpp logical_column_flow_policy.cpp
                  logical_key_properties.cpp measure_aggregate_call.cpp
                  measure_aggregate_lowering.cpp measure_invocation_preparer.cpp)

set(UNITTEST_OBJECT_FILES
    ${UNITTEST_OBJECT_FILES} $<TARGET_OBJECTS:test_optimizer>
    PARENT_SCOPE)
