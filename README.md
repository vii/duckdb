<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="logo/DuckDB_Logo-horizontal.svg">
    <source media="(prefers-color-scheme: dark)" srcset="logo/DuckDB_Logo-horizontal-dark-mode.svg">
    <img alt="DuckDB logo" src="logo/DuckDB_Logo-horizontal.svg" height="100">
  </picture>
</div>
<br>

<p align="center">
  <a href="https://github.com/duckdb/duckdb/actions"><img src="https://github.com/duckdb/duckdb/actions/workflows/Main.yml/badge.svg?branch=main" alt="Github Actions Badge"></a>
  <a href="https://discord.gg/tcvwpjfnZx"><img src="https://shields.io/discord/909674491309850675" alt="discord" /></a>
  <a href="https://github.com/duckdb/duckdb/releases/"><img src="https://img.shields.io/github/v/release/duckdb/duckdb?color=brightgreen&display_name=tag&logo=duckdb&logoColor=white" alt="Latest Release"></a>
</p>

> [!IMPORTANT]
> This is an agent-assisted research prototype.

## DuckDB

DuckDB is a high-performance analytical database system. It is designed to be fast, reliable, portable, and easy to use. DuckDB provides a rich SQL dialect with support far beyond basic SQL. DuckDB supports arbitrary and nested correlated subqueries, window functions, collations, complex types (arrays, structs, maps), and [several extensions designed to make SQL easier to use](https://duckdb.org/docs/current/sql/dialect/friendly_sql.html).

DuckDB is available as a [standalone CLI application](https://duckdb.org/docs/current/clients/cli/overview) and has clients for [Python](https://duckdb.org/docs/current/clients/python/overview), [R](https://duckdb.org/docs/current/clients/r), [Java](https://duckdb.org/docs/current/clients/java), [Wasm](https://duckdb.org/docs/current/clients/wasm/overview), etc., with deep integrations with packages such as [pandas](https://duckdb.org/docs/guides/python/sql_on_pandas) and [dplyr](https://duckdb.org/docs/current/clients/r#duckplyr-dplyr-api).

For more information on using DuckDB, please refer to the [DuckDB documentation](https://duckdb.org/docs/current/).

## Experimental Measures Branch

This branch implements an experimental subset of [Measures in SQL](https://arxiv.org/abs/2406.00251): `MEASURE`, `MEASURE_AGG`, and `SET` context shifts evaluated without multiplying producer values by join fanout. For eligible retained-fanout joins, it also shares producer-side aggregate states across current and modified contexts:

```sql
SELECT fiscal_year, region_id,
       MEASURE_AGG(revenue),
       MEASURE_AGG(revenue AT (SET fiscal_year = fiscal_year - 1))
FROM (
  SELECT fiscal_year, sku_id, MEASURE revenue:SUM(revenue_cents)
  FROM retail_sales
) sales
LEFT JOIN product_channels USING (sku_id)
GROUP BY fiscal_year, region_id;
```

The [BI examples](test/sql/aggregate/aggregates/measure_canonical_bi.test) include vehicle insurance repeated by rides (`3300` naively versus `2100` correctly), order revenue repeated by lines (`280` versus `180`), and campaign budgets repeated by touches (`3000` versus `1500`). On a 10-million-row current/prior-year benchmark with five-way fanout, state pushdown reduced the join from 50 million to 250 thousand rows. Across 20 runs, median runtime improved from `3.749s` to `0.181s` on one thread and from `0.836s` to `0.128s` on four threads; profiled CPU fell 83.0%, peak buffer memory 65.0%, and peak RSS 61.4%, with unchanged scan I/O. See the [benchmark](benchmark/micro/aggregate/measure_state_context.benchmark.in) and [optimizer tests](test/sql/optimizer/measure_state_pushdown.test).

## Installation

If you want to install DuckDB, please see [our installation page](https://duckdb.org/docs/installation/) for instructions.

## Data Import

For CSV files and Parquet files, data import is as simple as referencing the file in the FROM clause:

```sql
SELECT * FROM 'myfile.csv';
SELECT * FROM 'myfile.parquet';
```

Refer to our [Data Import](https://duckdb.org/docs/current/data/overview) section for more information.

## SQL Reference

The documentation contains a [SQL introduction and reference](https://duckdb.org/docs/current/sql/introduction).

## Development

For development, DuckDB requires [CMake](https://cmake.org), Python 3 and a `C++17` compliant compiler. In the root directory, run `make` to compile the sources. For development, use `make debug` to build a non-optimized debug version. You should run `make unit` and `make allunit` to verify that your version works properly after making changes. To test performance, you can run `BUILD_BENCHMARK=1 BUILD_TPCH=1 make` and then perform several standard benchmarks from the root directory by executing `./build/release/benchmark/benchmark_runner`. The details of benchmarks are in our [Benchmark Guide](benchmark/README.md).

Please also refer to our [Build Guide](https://duckdb.org/docs/current/dev/building/overview) and [Contribution Guide](CONTRIBUTING.md).

## Support

See the [Support Options](https://ducklabs.com/support/) page and the dedicated [`endoflife.date`](https://endoflife.date/duckdb) page.
