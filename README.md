# Experimental SQL Measures for DuckDB

> [!IMPORTANT]
> This is an unofficial, agent-assisted research fork for experimental SQL measures work. It is not a DuckDB release
> and should not be treated as production software. The official DuckDB source code, releases, documentation, and issue
> tracker are at [duckdb/duckdb](https://github.com/duckdb/duckdb).

This repository explores an experimental subset of [Measures in SQL](https://arxiv.org/abs/2406.00251) inside DuckDB.
It adds measure declarations, context-sensitive measure invocation, fanout-safe lowering, and an optimizer that can
push and share aggregate states below eligible joins.

The work has two goals:

- preserve the meaning of facts such as revenue, budgets, and inventory when a join repeats their source rows;
- make those queries efficient by aggregating at the producer grain before large join fanouts when it is safe to do so.

## Why Measures?

A conventional aggregate can overcount a value stored at a coarser grain. For example, joining order headers to order
lines repeats each order's booked revenue once per line:

```sql
-- Order 10 has revenue 100 and two lines; order 11 has revenue 80 and one line.
-- This reports 280, although the booked revenue is 180.
SELECT order_month, SUM(booked_revenue)
FROM orders
LEFT JOIN order_lines USING (order_id)
GROUP BY order_month;
```

A measure declares the aggregation at the order producer, then invokes it in the report context:

```sql
SELECT order_month, MEASURE_AGG(bookings)
FROM (
    SELECT order_id,
           order_month,
           MEASURE bookings: SUM(booked_revenue)
    FROM orders
) measured_orders
LEFT JOIN order_lines USING (order_id)
GROUP BY order_month;
```

This returns `180`. The implementation tracks producer identity, not distinct values: two different orders with the
same revenue both contribute, while extra join matches for either order do not. This is deliberately different from
`SUM(DISTINCT booked_revenue)`.

The complete executable version of this example is in the
[canonical BI tests](test/sql/aggregate/aggregates/measure_canonical_bi.test).

## Implemented SQL Surface

| Construct | Purpose |
| --- | --- |
| `MEASURE name: expression` | Declares a named, planner-only measure in an intermediate `SELECT`. |
| `MEASURE_AGG(measure)` | Evaluates the measure in the current grouping and filter context. |
| `measure AT (SET dimension = expression)` | Evaluates the measure after replacing one reporting dimension. |

For example, one measure definition can serve both current-year and prior-year reporting:

```sql
SELECT fiscal_year,
       region_id,
       MEASURE_AGG(revenue) AS current_revenue,
       MEASURE_AGG(revenue AT (SET fiscal_year = fiscal_year - 1)) AS prior_revenue
FROM (
    SELECT fiscal_year,
           sku_id,
           MEASURE revenue: SUM(revenue_cents)
    FROM retail_sales
) measured_sales
LEFT JOIN product_channels USING (sku_id)
GROUP BY fiscal_year, region_id;
```

The measure's definition and output type stay in the logical plan until `MEASURE_AGG` is lowered. A measure is not a
physical value that can be returned or stored by itself.

## How It Works

```text
MEASURE declaration
    -> bind the definition and producer identity
    -> build a canonical fanout-safe aggregate plan
    -> optionally push and share native aggregate states
    -> execute ordinary DuckDB physical operators
```

### Canonical correctness lowering

Every supported `MEASURE_AGG` invocation is first lowered to an ordinary-operator plan. That plan retains a complete
producer row identity, removes duplicates introduced by later joins, and then aggregates at the requested report grain.
This mandatory lowering is the correctness path and still runs when optional optimizers are disabled.

### Aggregate-state pushdown

The `measure_state_pushdown` optimizer recognizes safe, worthwhile producer-retaining equijoins. It can aggregate native
states before the fanout join and can share one producer-side state bank across current and `SET`-modified contexts. Its
proof and cost checks are conservative: when a join, filter, aggregate, or numeric reassociation is not certified, the
optimizer keeps the canonical plan.

To compare the two plans, disable only this optimization:

```sql
SET disabled_optimizers = 'measure_state_pushdown';
```

## Current Scope and Limitations

This branch implements a research subset, not the full proposal from the paper. In particular:

- `MEASURE_AGG` currently requires one direct measure column, optionally with a supported context shift;
- windowed, `DISTINCT`, aggregate-`ORDER BY`, and `EXPORT_STATE` forms of `MEASURE_AGG` are not supported;
- a definition must resolve to one producer scan with a complete row identity; constant, `COUNT(*)`-style, and
  multi-scan definitions need policies that are not implemented yet;
- definitions must contain aggregate operations; subqueries, volatile expressions, and implicitly order-dependent
  aggregates do not yet have a supported lowering;
- one reporting aggregate currently supports one producer bank, cannot mix measure and ordinary aggregate outputs, and
  does not support grouping sets;
- executable context lowering currently supports exactly one `SET` modifier per shifted invocation; parser support for
  `ALL`, `ALL dimension`, `WHERE`, chained shifts, and multiple modifiers is not executable yet;
- `SET` requires a reporting group, an unshifted invocation as an anchor, and a target dimension matching a `GROUP BY`
  expression; its value may reference only reporting groups, and a shifted invocation cannot use `FILTER`;
- `SET` cannot widen a producer context already narrowed by a filter or non-retaining join above the definition;
- state pushdown currently targets certified producer-retaining fanout joins and falls back to canonical lowering for
  unsupported or unprofitable shapes.

These restrictions are intentional fail-closed behavior. Syntax, semantics, plans, and internal APIs may change as the
research evolves.

A complete row identity is a scan-provided key that uniquely identifies every producer row. DuckDB table and Parquet
scans provide one in the covered paths; a table function without a declared identity, such as `range()`, cannot
currently produce an executable measure.

## Correctness Coverage

The measure-specific tests cover:

- order, vehicle, campaign, and inventory fanout examples, including equal-valued producer rows;
- composite producer identities, `NULL` join keys, `NULL` aggregate inputs, grouped and ungrouped reports;
- current, prior, and additional `SET` contexts sharing one state bank;
- retained-side `LEFT` and `RIGHT` joins;
- conservative fallbacks for unsafe joins, filters, low-collapse inputs, and exact-numeric reassociation hazards;
- parsing, binding, plan copying, and expression/type serialization.

The main entry points are the [BI correctness tests](test/sql/aggregate/aggregates/measure_canonical_bi.test),
[binding tests](test/sql/binder/measure_definition.test), and
[state-pushdown optimizer tests](test/sql/optimizer/measure_state_pushdown.test).

## Experimental Results

The checked-in microbenchmarks compare state pushdown with the same measure query using the canonical plan. The
canonical variants disable only `measure_state_pushdown`; both variants assert identical results.

Historical 20-run medians recorded on an AMD 3955WX release build were:

| Workload | Threads | State pushdown | Canonical plan | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 10M taxi rides, five-way vehicle fanout | 1 | `0.159s` | `3.377s` | `21.30x` |
| 10M taxi rides, five-way vehicle fanout | 4 | `0.123s` | `0.683s` | `5.55x` |
| 10M retail rows, current/prior context | 1 | `0.181s` | `3.749s` | `20.66x` |
| 10M retail rows, current/prior context | 4 | `0.128s` | `0.836s` | `6.53x` |

For the current/prior workload, pushdown reduced join output from 50 million rows to 250 thousand rows. In the recorded
four-thread profile it reduced CPU by 83.0%, peak buffer memory by 65.0%, and peak RSS by 61.4%, while scan I/O was
unchanged. These are machine-specific research measurements, not general performance guarantees.

See the [fanout benchmark](benchmark/micro/aggregate/measure_state_fanout.benchmark.in),
[context benchmark](benchmark/micro/aggregate/measure_state_context.benchmark.in), and their neighboring canonical
variants.

## Code pointers

- SQL syntax and AST nodes: `src/parser/expression/measure_*`
- binding and nominal measure types: `src/planner/binder/expression/bind_measure_*` and `src/common/types/`
- mandatory lowering: `src/optimizer/measure_aggregate_lowering.cpp`
- state-pushdown proof, costing, and plan construction: `src/optimizer/measure_state_pushdown*`
- measure regression tests: `test/sql/aggregate/aggregates/`, `test/sql/binder/`, and `test/sql/optimizer/`
- measure microbenchmarks: `benchmark/micro/aggregate/measure_state_*`

## DuckDB

The identity-aware measure semantics, `SET` contexts, canonical lowering, and state pushdown described here are
experimental, agent-assisted work maintained in this fork. Use [duckdb/duckdb](https://github.com/duckdb/duckdb) for
official DuckDB source code, releases, documentation, support, and issue reporting.
