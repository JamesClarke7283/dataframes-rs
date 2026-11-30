**dataframes is the fastest library in all 75 comparisons**, by more than 5% in each. Geometric-mean speed-up over the fastest competitor: **2.58x** (smallest 1.14x, largest 26.23x).

Machine: Intel(R) Xeon(R) 6975P-C · 4 threads · Linux 7.0.0-1018-aws · 2026-11-30 15:46 UTC  
Versions: Polars (Rust crate) 0.55.2 · Arrow (arrow-rs) 60.1.0 · Polars (Python wheel) 2.2.0 · pandas 3.1.1

Times are the mean over the rounds of each round's median (lower is better). The last column is the fastest competitor's time divided by ours.

### 100K rows

| operation | dataframes | Polars (Rust crate) | Polars (Python wheel) | Arrow (arrow-rs) | pandas | vs fastest competitor |
|---|---:|---:|---:|---:|---:|---:|
| compare i64 column to scalar -> mask | **4.00 µs** | 41.12 µs | 17.05 µs | 7.54 µs | 40.53 µs | **1.89x** (Arrow (arrow-rs)) |
| filter i64 column, 1% selected | **7.71 µs** | 43.12 µs | 24.36 µs | 10.03 µs | 139.32 µs | **1.30x** (Arrow (arrow-rs)) |
| filter i64 column, 10% selected | **12.44 µs** | 45.52 µs | 29.87 µs | 15.07 µs | 340.50 µs | **1.21x** (Arrow (arrow-rs)) |
| filter i64 column, 50% selected | **14.22 µs** | 67.63 µs | 39.31 µs | 44.43 µs | 659.45 µs | **2.76x** (Polars (Python wheel)) |
| filter i64 column, 90% selected | **17.15 µs** | 67.28 µs | 42.10 µs | 94.58 µs | 930.98 µs | **2.45x** (Polars (Python wheel)) |
| filter f64 column, 50% selected | **13.92 µs** | 79.02 µs | 40.17 µs | 48.73 µs | 651.03 µs | **2.89x** (Polars (Python wheel)) |
| filter i32 column, 50% selected | **8.29 µs** | 65.18 µs | 20.64 µs | 43.65 µs | 628.12 µs | **2.49x** (Polars (Python wheel)) |
| filter f32 column, 50% selected | **8.34 µs** | 76.11 µs | 22.47 µs | 47.87 µs | 628.86 µs | **2.69x** (Polars (Python wheel)) |
| filter 6-column frame by mask, 10% | **45.18 µs** | 144.49 µs | 196.92 µs | 121.29 µs | 417.90 µs | **2.68x** (Arrow (arrow-rs)) |
| filter 6-column frame by mask, 50% | **98.44 µs** | 202.83 µs | 237.05 µs | 259.69 µs | 1.29 ms | **2.06x** (Polars (Rust crate)) |
| filter frame with a string column, 50% | **101.28 µs** | 189.91 µs | 270.09 µs | 264.01 µs | 1.56 ms | **1.87x** (Polars (Rust crate)) |
| filter 6-column frame by expression, 50% | **89.65 µs** | 197.56 µs | 264.55 µs | 260.18 µs | 1.30 ms | **2.20x** (Polars (Rust crate)) |
| filter frame by `a < x & b < y`, 25% | **76.06 µs** | 212.74 µs | 317.09 µs | 227.07 µs | 615.55 µs | **2.80x** (Polars (Rust crate)) |
| sum of one column over filtered rows | **17.70 µs** | 197.12 µs | 199.03 µs | 49.69 µs | 424.30 µs | **2.81x** (Arrow (arrow-rs)) |
| slice 6-column frame (zero-copy) | **11.3 ns** | 497.0 ns | 989.2 ns | 283.1 ns | 8.05 µs | **25.00x** (Arrow (arrow-rs)) |
| head(10) of 6-column frame | **11.1 ns** | 502.0 ns | 930.3 ns | 284.1 ns | 22.22 µs | **25.66x** (Arrow (arrow-rs)) |
| slice one column (zero-copy) | **17.1 ns** | 52.5 ns | 529.3 ns | 25.4 ns | 5.53 µs | **1.49x** (Arrow (arrow-rs)) |
| 1000 random point look-ups in a column | **489.4 ns** | 1.96 µs | 127.09 µs | 754.9 ns | 60.31 µs | **1.54x** (Arrow (arrow-rs)) |
| 1000 random cell look-ups by column name | **11.81 µs** | 13.74 µs | - | 16.70 µs | - | **1.16x** (Polars (Rust crate)) |
| sum of i64 column | **3.86 µs** | 5.22 µs | 6.68 µs | 5.21 µs | 14.84 µs | **1.35x** (Arrow (arrow-rs)) |
| sum of f64 column | **3.42 µs** | 7.80 µs | 7.46 µs | 5.66 µs | 37.61 µs | **1.66x** (Arrow (arrow-rs)) |
| mean of f64 column | **3.49 µs** | 7.80 µs | 6.90 µs | 5.67 µs | 66.26 µs | **1.62x** (Arrow (arrow-rs)) |
| min and max of f64 column | **7.07 µs** | 25.27 µs | 50.18 µs | 28.72 µs | 115.12 µs | **3.57x** (Polars (Rust crate)) |
| min and max of i64 column | **8.68 µs** | 17.72 µs | 43.33 µs | 12.83 µs | 26.58 µs | **1.48x** (Arrow (arrow-rs)) |
| in-place update x = x*c + d | **7.79 µs** | 12.94 µs | 61.77 µs | 13.16 µs | 27.09 µs | **1.66x** (Polars (Rust crate)) |

### 1M rows

| operation | dataframes | Polars (Rust crate) | Polars (Python wheel) | Arrow (arrow-rs) | pandas | vs fastest competitor |
|---|---:|---:|---:|---:|---:|---:|
| compare i64 column to scalar -> mask | **133.11 µs** | 467.93 µs | 287.91 µs | 271.97 µs | 339.18 µs | **2.04x** (Arrow (arrow-rs)) |
| filter i64 column, 1% selected | **138.06 µs** | 535.16 µs | 497.45 µs | 340.25 µs | 1.07 ms | **2.46x** (Arrow (arrow-rs)) |
| filter i64 column, 10% selected | **191.95 µs** | 715.49 µs | 613.66 µs | 517.79 µs | 2.97 ms | **2.70x** (Arrow (arrow-rs)) |
| filter i64 column, 50% selected | **214.67 µs** | 885.93 µs | 767.20 µs | 703.07 µs | 8.75 ms | **3.28x** (Arrow (arrow-rs)) |
| filter i64 column, 90% selected | **261.89 µs** | 1.00 ms | 839.50 µs | 1.31 ms | 5.50 ms | **3.21x** (Polars (Python wheel)) |
| filter f64 column, 50% selected | **218.94 µs** | 1.34 ms | 768.93 µs | 699.66 µs | 8.41 ms | **3.20x** (Arrow (arrow-rs)) |
| filter i32 column, 50% selected | **101.31 µs** | 757.20 µs | 395.23 µs | 519.41 µs | 8.38 ms | **3.90x** (Polars (Python wheel)) |
| filter f32 column, 50% selected | **99.01 µs** | 967.98 µs | 396.16 µs | 524.62 µs | 8.34 ms | **4.00x** (Polars (Python wheel)) |
| filter 6-column frame by mask, 10% | **742.95 µs** | 1.17 ms | 1.23 ms | 1.68 ms | 3.08 ms | **1.58x** (Polars (Rust crate)) |
| filter 6-column frame by mask, 50% | **1.17 ms** | 1.69 ms | 1.55 ms | 3.76 ms | 17.74 ms | **1.32x** (Polars (Python wheel)) |
| filter frame with a string column, 50% | **1.16 ms** | 1.85 ms | 1.77 ms | 3.63 ms | 18.10 ms | **1.52x** (Polars (Python wheel)) |
| filter 6-column frame by expression, 50% | **1.15 ms** | 1.50 ms | 1.49 ms | 3.83 ms | 16.91 ms | **1.29x** (Polars (Python wheel)) |
| filter frame by `a < x & b < y`, 25% | **1.13 ms** | 1.65 ms | 1.48 ms | 2.91 ms | 5.87 ms | **1.31x** (Polars (Python wheel)) |
| sum of one column over filtered rows | **286.61 µs** | 968.46 µs | 677.93 µs | 835.35 µs | 7.62 ms | **2.37x** (Polars (Python wheel)) |
| slice 6-column frame (zero-copy) | **11.2 ns** | 499.7 ns | 990.6 ns | 286.5 ns | 7.97 µs | **25.50x** (Arrow (arrow-rs)) |
| head(10) of 6-column frame | **11.1 ns** | 497.7 ns | 927.4 ns | 285.6 ns | 21.72 µs | **25.81x** (Arrow (arrow-rs)) |
| slice one column (zero-copy) | **17.6 ns** | 53.0 ns | 532.4 ns | 25.4 ns | 5.52 µs | **1.45x** (Arrow (arrow-rs)) |
| 1000 random point look-ups in a column | **505.3 ns** | 1.96 µs | 125.34 µs | 770.6 ns | 60.91 µs | **1.52x** (Arrow (arrow-rs)) |
| 1000 random cell look-ups by column name | **11.73 µs** | 13.77 µs | - | 16.70 µs | - | **1.17x** (Polars (Rust crate)) |
| sum of i64 column | **122.08 µs** | 267.53 µs | 270.00 µs | 267.44 µs | 284.28 µs | **2.19x** (Arrow (arrow-rs)) |
| sum of f64 column | **131.19 µs** | 267.95 µs | 269.41 µs | 267.45 µs | 646.37 µs | **2.04x** (Arrow (arrow-rs)) |
| mean of f64 column | **125.16 µs** | 267.76 µs | 269.79 µs | 267.51 µs | 935.56 µs | **2.14x** (Arrow (arrow-rs)) |
| min and max of f64 column | **256.73 µs** | 546.89 µs | 586.20 µs | 546.12 µs | 1.86 ms | **2.13x** (Arrow (arrow-rs)) |
| min and max of i64 column | **260.80 µs** | 543.37 µs | 612.66 µs | 543.50 µs | 575.64 µs | **2.08x** (Polars (Rust crate)) |
| in-place update x = x*c + d | **134.88 µs** | 267.43 µs | 1.13 ms | 268.09 µs | 552.78 µs | **1.98x** (Polars (Rust crate)) |

### 10M rows

| operation | dataframes | Polars (Rust crate) | Polars (Python wheel) | Arrow (arrow-rs) | pandas | vs fastest competitor |
|---|---:|---:|---:|---:|---:|---:|
| compare i64 column to scalar -> mask | **1.41 ms** | 12.79 ms | 4.27 ms | 4.60 ms | 4.33 ms | **3.03x** (Polars (Python wheel)) |
| filter i64 column, 1% selected | **1.51 ms** | 13.06 ms | 6.87 ms | 6.24 ms | 15.21 ms | **4.15x** (Arrow (arrow-rs)) |
| filter i64 column, 10% selected | **1.92 ms** | 16.72 ms | 9.20 ms | 9.50 ms | 39.02 ms | **4.78x** (Polars (Python wheel)) |
| filter i64 column, 50% selected | **2.60 ms** | 19.02 ms | 11.52 ms | 11.01 ms | 79.31 ms | **4.24x** (Arrow (arrow-rs)) |
| filter i64 column, 90% selected | **3.33 ms** | 19.76 ms | 12.84 ms | 16.43 ms | 70.13 ms | **3.86x** (Polars (Python wheel)) |
| filter f64 column, 50% selected | **2.59 ms** | 33.13 ms | 11.43 ms | 10.92 ms | 77.12 ms | **4.21x** (Arrow (arrow-rs)) |
| filter i32 column, 50% selected | **1.07 ms** | 20.77 ms | 4.05 ms | 6.39 ms | 73.50 ms | **3.78x** (Polars (Python wheel)) |
| filter f32 column, 50% selected | **1.08 ms** | 24.58 ms | 4.25 ms | 8.09 ms | 74.52 ms | **3.93x** (Polars (Python wheel)) |
| filter 6-column frame by mask, 10% | **14.48 ms** | 26.71 ms | 17.03 ms | 31.69 ms | 59.64 ms | **1.18x** (Polars (Python wheel)) |
| filter 6-column frame by mask, 50% | **17.23 ms** | 31.04 ms | 23.18 ms | 48.51 ms | 112.42 ms | **1.35x** (Polars (Python wheel)) |
| filter frame with a string column, 50% | **17.58 ms** | 33.84 ms | 30.81 ms | 47.13 ms | 156.53 ms | **1.75x** (Polars (Python wheel)) |
| filter 6-column frame by expression, 50% | **16.23 ms** | 20.90 ms | 21.05 ms | 48.73 ms | 112.22 ms | **1.29x** (Polars (Rust crate)) |
| filter frame by `a < x & b < y`, 25% | **17.28 ms** | 25.60 ms | 19.71 ms | 43.81 ms | 83.14 ms | **1.14x** (Polars (Python wheel)) |
| sum of one column over filtered rows | **3.77 ms** | 11.99 ms | 5.13 ms | 12.38 ms | 61.91 ms | **1.36x** (Polars (Python wheel)) |
| slice 6-column frame (zero-copy) | **11.1 ns** | 507.5 ns | 990.2 ns | 290.2 ns | 7.92 µs | **26.23x** (Arrow (arrow-rs)) |
| head(10) of 6-column frame | **11.1 ns** | 500.4 ns | 930.7 ns | 285.5 ns | 21.93 µs | **25.80x** (Arrow (arrow-rs)) |
| slice one column (zero-copy) | **17.3 ns** | 52.8 ns | 535.9 ns | 25.4 ns | 5.42 µs | **1.47x** (Arrow (arrow-rs)) |
| 1000 random point look-ups in a column | **559.0 ns** | 1.98 µs | 125.23 µs | 693.0 ns | 60.27 µs | **1.24x** (Arrow (arrow-rs)) |
| 1000 random cell look-ups by column name | **11.56 µs** | 13.92 µs | - | 16.71 µs | - | **1.20x** (Polars (Rust crate)) |
| sum of i64 column | **1.38 ms** | 3.80 ms | 3.87 ms | 3.90 ms | 5.15 ms | **2.76x** (Polars (Rust crate)) |
| sum of f64 column | **1.39 ms** | 4.65 ms | 3.51 ms | 2.80 ms | 10.73 ms | **2.02x** (Arrow (arrow-rs)) |
| mean of f64 column | **1.37 ms** | 4.49 ms | 3.71 ms | 2.80 ms | 11.85 ms | **2.04x** (Arrow (arrow-rs)) |
| min and max of f64 column | **2.76 ms** | 11.04 ms | 10.27 ms | 14.57 ms | 25.81 ms | **3.73x** (Polars (Python wheel)) |
| min and max of i64 column | **2.76 ms** | 7.42 ms | 11.13 ms | 7.45 ms | 6.39 ms | **2.31x** (pandas) |
| in-place update x = x*c + d | **1.37 ms** | 5.05 ms | 17.52 ms | 4.58 ms | 9.47 ms | **3.35x** (Arrow (arrow-rs)) |
