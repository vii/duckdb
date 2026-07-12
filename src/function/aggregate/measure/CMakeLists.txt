add_library_unity(duckdb_aggr_measure OBJECT measure_agg.cpp)
set(ALL_OBJECT_FILES
    ${ALL_OBJECT_FILES} $<TARGET_OBJECTS:duckdb_aggr_measure>
    PARENT_SCOPE)
