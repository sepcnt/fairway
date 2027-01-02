use fairytile_schedule::{NetworkOp, NetworkShape};

fn apply(ops: &[NetworkOp], keys: &mut [u16], lanes: usize) {
    for &op in ops {
        let (row, xor, reverse) = match op {
            NetworkOp::Sort2(a, b) => {
                for i in 0..lanes {
                    let (x, y) = (a * lanes + i, b * lanes + i);
                    if keys[x] > keys[y] {
                        keys.swap(x, y);
                    }
                }
                continue;
            }
            NetworkOp::ReverseKeys { row, xor } => (row, xor, true),
            NetworkOp::SortPairsReverse { row, xor } => (row, xor, false),
            NetworkOp::SortPairsDistance { row, distance } => (row, distance, false),
        };
        let row = &mut keys[row * lanes..(row + 1) * lanes];
        for i in 0..lanes {
            let j = i ^ xor;
            if i < j && (reverse || row[i] > row[j]) {
                row.swap(i, j);
            }
        }
    }
}

#[test]
fn schedules_sort_in_row_major_order() {
    for rows in [1, 2, 4, 8, 16] {
        for lanes in [1, 2, 4, 8, 16] {
            let mut ops = Vec::new();
            NetworkShape::new(rows, lanes)
                .unwrap()
                .operations(|op| ops.push(op));
            let len = rows * lanes;
            if len <= 16 {
                // Zero-one principle: every binary input suffices for a comparator network.
                for pattern in 0..1u32 << len {
                    let mut keys: Vec<_> = (0..len).map(|i| ((pattern >> i) & 1) as u16).collect();
                    apply(&ops, &mut keys, lanes);
                    assert!(keys.is_sorted(), "{rows} × {lanes}: {pattern:b}");
                }
            } else {
                for stride in [1, 17, 73] {
                    let mut keys: Vec<_> =
                        (0..len).rev().map(|i| (i * stride % 97) as u16).collect();
                    let mut expected = keys.clone();
                    expected.sort_unstable();
                    apply(&ops, &mut keys, lanes);
                    assert_eq!(keys, expected, "{rows} × {lanes}, stride {stride}");
                }
            }
        }
    }
}
